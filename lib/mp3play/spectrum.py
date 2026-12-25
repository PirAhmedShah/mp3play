"""NumPy-accelerated real-time audio spectrum processor and bar renderer.

Designed to consume raw GStreamer ``spectrum`` FFT magnitude arrays (in dB,
typically ``-80..0`` dB across 64–256 linear bins) at 15–60 FPS with
sub-millisecond per-frame latency.

Features:
- Cached logarithmic frequency band resampling weight matrices (per
  ``(in_bands, out_bars, ...)``) using linear-amplitude band integration.
- Per-band gentle A-weighting + musical high-frequency visual tilt (presence-
  gated so silence never lifts the noise floor).
- Asymmetric exponential smoothing (fast attack, smooth release) + gravity-
  accelerated peak-hold markers.
- Instantaneous and smoothed RMS/VU energy levels in ``[0.0, 1.0]``.
- Smooth ``decay`` / ``decay_step`` falloff for paused or silent states.
- Single-row and multi-row glyph renderers supporting ``bars``, ``mirror``,
  ``peaks``, ``wave``, and ``off``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Sequence
from enum import Enum
from functools import lru_cache
from typing import Any

import numpy as np

__all__ = [
    "BLOCK_CHARS",
    "ColorFn",
    "SpectrumAnalyzer",
    "VALID_STYLES",
    "clear_matrix_cache",
    "matrix_cache_info",
    "render_multi_row",
    "render_single_row",
]

BLOCK_CHARS: str = " ▁▂▃▄▅▆▇█"
VALID_STYLES: tuple[str, ...] = ("bars", "mirror", "peaks", "wave", "off")

# Downward-growing blocks for the lower half of "mirror" mode (all 1-cell wide).
_MIRROR_DOWN_CHARS: tuple[str, ...] = (" ", "▔", "▀", "█")
# Peak sub-row markers (bottom, mid, top of cell; all 1-cell wide).
_PEAK_MARKERS: tuple[str, ...] = ("▁", "─", "▔")
# Single-row wave amplitude glyphs (all 1-cell wide).
_WAVE_SINGLE_CHARS: str = " ·─━▄▆█"

_LN10_OVER_20: np.float32 = np.float32(math.log(10.0) / 20.0)
_20_OVER_LN10: np.float32 = np.float32(20.0 / math.log(10.0))
_MIN_LIN: np.float32 = np.float32(1e-12)
_EPS_ZERO: np.float32 = np.float32(1e-4)
_EPS_ZERO_F: float = 1e-4
_FOUR_F32: np.float32 = np.float32(4.0)
_ONE_F32: np.float32 = np.float32(1.0)
_ZERO_F32: np.float32 = np.float32(0.0)

# Callback signature: (glyph, normalized_level_0_to_1, is_peak) -> styled_glyph
ColorFn = Callable[[str, float, bool], str]


@lru_cache(maxsize=64)
def _build_band_mapping(
    in_bands: int,
    out_bars: int,
    min_freq: float,
    max_freq: float,
    sample_rate: float,
    tilt_db: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build and cache ``(weight_matrix, tilt_offsets_db)`` for FFT resampling.

    Returns read-only ``float32`` arrays:
    - ``weight_matrix``: shape ``(out_bars, in_bands)``, rows normalized to sum to 1.
    - ``tilt_offsets_db``: shape ``(out_bars,)``, gentle A-weighting + visual tilt.
    """
    if in_bands <= 0 or out_bars <= 0:
        w_empty = np.zeros((max(0, out_bars), max(0, in_bands)), dtype=np.float32)
        t_empty = np.zeros((max(0, out_bars),), dtype=np.float32)
        w_empty.setflags(write=False)
        t_empty.setflags(write=False)
        return w_empty, t_empty

    nyquist = max(1000.0, float(sample_rate) * 0.5)
    bin_hz = nyquist / float(in_bands)
    f_low = max(float(min_freq), bin_hz * 0.5)
    f_high = min(float(max_freq), nyquist)
    if f_high <= f_low:
        f_low = bin_hz * 0.5
        f_high = nyquist

    edges_hz = np.geomspace(f_low, f_high, out_bars + 1, dtype=np.float64)
    bin_edges = edges_hz / bin_hz

    weights = np.zeros((out_bars, in_bands), dtype=np.float32)
    if in_bands == 1:
        weights[:, 0] = 1.0
    else:
        for j in range(out_bars):
            b0 = float(bin_edges[j])
            b1 = float(bin_edges[j + 1])
            if b1 - b0 >= 1.0:
                k_start = max(0, int(math.floor(b0)))
                k_end = min(in_bands, int(math.ceil(b1)))
                for k in range(k_start, k_end):
                    ov = min(b1, float(k + 1)) - max(b0, float(k))
                    if ov > 0.0:
                        weights[j, k] = ov
            else:
                # Sub-bin bass region: linearly interpolate between adjacent bin centers.
                center = 0.5 * (b0 + b1) - 0.5
                center = max(0.0, min(float(in_bands - 1), center))
                k0 = int(math.floor(center))
                k1 = min(in_bands - 1, k0 + 1)
                frac = center - k0
                weights[j, k0] += 1.0 - frac
                weights[j, k1] += frac

            row_sum = float(weights[j].sum())
            if row_sum > 0.0:
                weights[j] /= row_sum
            else:
                idx = max(0, min(in_bands - 1, int(0.5 * (b0 + b1))))
                weights[j, idx] = 1.0

    # Per-bar geometric center frequencies for gentle A-weighting + visual tilt.
    centers_hz = np.sqrt(edges_hz[:-1] * edges_hz[1:])
    f2 = centers_hz * centers_hz
    ra_num = (12194.0 ** 2) * (f2 * f2)
    ra_den = (
        (f2 + 20.6 ** 2)
        * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    a_weight_db = 20.0 * np.log10(np.maximum(ra_num / np.maximum(ra_den, 1e-18), 1e-12)) + 2.0
    # Attenuated A-weighting keeps sub-bass musical without pinning at 100%.
    gentle_a = 0.22 * np.clip(a_weight_db, -18.0, 2.0)

    if out_bars == 1:
        log_pos = np.array([0.5], dtype=np.float64)
    else:
        log_pos = np.linspace(0.0, 1.0, out_bars, dtype=np.float64)
    visual_tilt = float(tilt_db) * (log_pos - 0.35)
    tilt_offsets = (gentle_a + visual_tilt).astype(np.float32)

    weights.setflags(write=False)
    tilt_offsets.setflags(write=False)
    return weights, tilt_offsets


def clear_matrix_cache() -> None:
    """Clear the cached logarithmic frequency resampling matrices."""
    _build_band_mapping.cache_clear()


def matrix_cache_info() -> Any:
    """Return ``functools.lru_cache`` statistics for the resampling matrix cache."""
    return _build_band_mapping.cache_info()


def _resample_1d(values: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a 1-D float32 vector to *target_len*."""
    n = values.size
    if target_len <= 0:
        return np.zeros((0,), dtype=np.float32)
    if n == target_len:
        return values.copy()
    if n == 0:
        return np.zeros((target_len,), dtype=np.float32)
    if n == 1:
        return np.full((target_len,), float(values[0]), dtype=np.float32)
    old_x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    return np.interp(new_x, old_x, values).astype(np.float32)


def _normalize_style(style: str | Enum | None) -> str:
    if style is None:
        return "bars"
    if isinstance(style, Enum):
        style = style.value
    if not isinstance(style, str) or not style:
        return "bars"
    key = style.strip().lower()
    return key if key in VALID_STYLES else "bars"


def _require_finite(name: str, value: float) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


class SpectrumAnalyzer:
    """Real-time NumPy audio spectrum processor with smoothing, peaks, and VU meter."""

    def __init__(
        self,
        num_bars: int = 32,
        min_db: float = -72.0,
        max_db: float = -6.0,
        attack: float = 0.65,
        release: float = 0.22,
        peak_hold_frames: int = 10,
        peak_decay: float = 0.035,
        peak_gravity: float = 0.008,
        vu_attack: float = 0.55,
        vu_release: float = 0.18,
        tilt_db: float = 12.0,
        min_freq: float = 40.0,
        max_freq: float = 16000.0,
        sample_rate: float = 44100.0,
        noise_floor: float = 0.015,
    ) -> None:
        min_db_f = _require_finite("min_db", min_db)
        max_db_f = _require_finite("max_db", max_db)
        if max_db_f <= min_db_f:
            raise ValueError(f"max_db ({max_db}) must be greater than min_db ({min_db})")
        sample_rate_f = _require_finite("sample_rate", sample_rate)
        if sample_rate_f <= 0.0:
            raise ValueError(f"sample_rate ({sample_rate}) must be positive")
        attack_f = _require_finite("attack", attack)
        release_f = _require_finite("release", release)
        peak_decay_f = _require_finite("peak_decay", peak_decay)
        peak_gravity_f = _require_finite("peak_gravity", peak_gravity)
        vu_attack_f = _require_finite("vu_attack", vu_attack)
        vu_release_f = _require_finite("vu_release", vu_release)
        tilt_db_f = _require_finite("tilt_db", tilt_db)
        min_freq_f = _require_finite("min_freq", min_freq)
        max_freq_f = _require_finite("max_freq", max_freq)
        noise_floor_f = _require_finite("noise_floor", noise_floor)
        if min_freq_f < 0.0:
            raise ValueError(f"min_freq ({min_freq}) must be non-negative")
        if max_freq_f <= 0.0:
            raise ValueError(f"max_freq ({max_freq}) must be positive")

        self._num_bars: int = max(0, int(num_bars))
        self.min_db: float = min_db_f
        self.max_db: float = max_db_f
        self._min_db_f32: np.float32 = np.float32(self.min_db)
        self._max_db_f32: np.float32 = np.float32(self.max_db)
        self._inv_span_f32: np.float32 = np.float32(1.0 / (self.max_db - self.min_db))
        self._clip_lo_f32: np.float32 = np.float32(self.min_db - 20.0)
        self._clip_hi_f32: np.float32 = np.float32(max(12.0, self.max_db + 12.0))

        self.attack: float = max(0.01, min(1.0, attack_f))
        self.release: float = max(0.01, min(1.0, release_f))
        self._attack_f32: np.float32 = np.float32(self.attack)
        self._release_f32: np.float32 = np.float32(self.release)

        self.peak_hold_frames: int = max(0, int(peak_hold_frames))
        self.peak_decay: float = max(0.0, peak_decay_f)
        self.peak_gravity: float = max(0.0, peak_gravity_f)
        self._peak_decay_f32: np.float32 = np.float32(self.peak_decay)
        self._peak_gravity_f32: np.float32 = np.float32(self.peak_gravity)

        self.vu_attack: float = max(0.01, min(1.0, vu_attack_f))
        self.vu_release: float = max(0.01, min(1.0, vu_release_f))

        self.tilt_db: float = tilt_db_f
        self.min_freq: float = min_freq_f
        self.max_freq: float = max_freq_f
        self.sample_rate: float = sample_rate_f
        self.noise_floor: float = max(0.0, min(0.5, noise_floor_f))
        self._noise_floor_f32: np.float32 = np.float32(self.noise_floor)

        self._bars: np.ndarray = np.zeros((self._num_bars,), dtype=np.float32)
        self._peaks: np.ndarray = np.zeros((self._num_bars,), dtype=np.float32)
        self._peak_hold: np.ndarray = np.zeros((self._num_bars,), dtype=np.int32)
        self._peak_vel: np.ndarray = np.zeros((self._num_bars,), dtype=np.float32)
        # Fast Python-list mirror for small bar counts (typical terminal widths <= 128).
        self._peaks_list: list[float] = [0.0] * self._num_bars
        self._hold_list: list[int] = [0] * self._num_bars
        self._vel_list: list[float] = [0.0] * self._num_bars
        self._peaks_synced: bool = True

        # Reusable scratch buffers to eliminate per-frame NumPy allocations.
        self._buf_in_len: int = 0
        self._buf_in: np.ndarray = np.empty((0,), dtype=np.float32)
        self._buf_band: np.ndarray = np.empty((self._num_bars,), dtype=np.float32)
        self._buf_tmp1: np.ndarray = np.empty((self._num_bars,), dtype=np.float32)
        self._buf_tmp2: np.ndarray = np.empty((self._num_bars,), dtype=np.float32)
        self._buf_target: np.ndarray = np.empty((self._num_bars,), dtype=np.float32)
        self._buf_mask: np.ndarray = np.empty((self._num_bars,), dtype=np.bool_)

        # Cached band mapping lookup to skip lru_cache tuple hashing when unchanged.
        self._map_key: tuple[int, int, float, float, float, float] | None = None
        self._map_weights: np.ndarray | None = None
        self._map_tilt: np.ndarray | None = None

        self._zero_tuple: tuple[float, ...] = (0.0,) * self._num_bars
        self._silent: bool = True
        self._vu: float = 0.0
        self._instant_vu: float = 0.0

    @property
    def num_bars(self) -> int:
        return self._num_bars

    @property
    def bars(self) -> tuple[float, ...]:
        """Current smoothed bar magnitudes in ``[0.0, 1.0]``."""
        if self._silent:
            return self._zero_tuple
        return tuple(self._bars.tolist())

    @property
    def peaks(self) -> tuple[float, ...]:
        """Current gravity-decayed peak-hold positions in ``[0.0, 1.0]``."""
        if self._silent:
            return self._zero_tuple
        if not self._peaks_synced:
            return tuple(self._peaks_list)
        return tuple(self._peaks.tolist())

    @property
    def vu_level(self) -> float:
        """Smoothed RMS/VU energy level in ``[0.0, 1.0]``."""
        return self._vu

    @property
    def instant_vu(self) -> float:
        """Instantaneous (unsmoothed) RMS/VU level of the latest frame."""
        return self._instant_vu

    @property
    def is_silent(self) -> bool:
        """``True`` when all bars, peaks, and VU level have decayed to zero."""
        return self._silent

    def reset(self) -> None:
        """Immediately zero bars, peak markers, velocities, and VU meters."""
        self._bars.fill(0.0)
        self._peaks.fill(0.0)
        self._peak_hold.fill(0)
        self._peak_vel.fill(0.0)
        n = self._num_bars
        self._peaks_list = [0.0] * n
        self._hold_list = [0] * n
        self._vel_list = [0.0] * n
        self._peaks_synced = True
        self._vu = 0.0
        self._instant_vu = 0.0
        self._silent = True

    def _sync_peaks_to_array(self) -> None:
        if not self._peaks_synced:
            self._peaks = np.asarray(self._peaks_list, dtype=np.float32)
            self._peak_hold = np.asarray(self._hold_list, dtype=np.int32)
            self._peak_vel = np.asarray(self._vel_list, dtype=np.float32)
            self._peaks_synced = True

    def _ensure_size(self, num_bars: int) -> None:
        if num_bars == self._num_bars:
            return
        if num_bars <= 0:
            self._num_bars = 0
            self._bars = np.zeros((0,), dtype=np.float32)
            self._peaks = np.zeros((0,), dtype=np.float32)
            self._peak_hold = np.zeros((0,), dtype=np.int32)
            self._peak_vel = np.zeros((0,), dtype=np.float32)
            self._peaks_list = []
            self._hold_list = []
            self._vel_list = []
            self._peaks_synced = True
            self._buf_band = np.empty((0,), dtype=np.float32)
            self._buf_tmp1 = np.empty((0,), dtype=np.float32)
            self._buf_tmp2 = np.empty((0,), dtype=np.float32)
            self._buf_target = np.empty((0,), dtype=np.float32)
            self._buf_mask = np.empty((0,), dtype=np.bool_)
            self._zero_tuple = ()
            self._map_key = None
            return

        if self._silent:
            self._bars = np.zeros((num_bars,), dtype=np.float32)
            self._peaks = np.zeros((num_bars,), dtype=np.float32)
        else:
            self._sync_peaks_to_array()
            self._bars = _resample_1d(self._bars, num_bars)
            self._peaks = np.maximum(_resample_1d(self._peaks, num_bars), self._bars)
        self._peak_hold = np.zeros((num_bars,), dtype=np.int32)
        self._peak_vel = np.zeros((num_bars,), dtype=np.float32)
        self._peaks_list = self._peaks.tolist()
        self._hold_list = [0] * num_bars
        self._vel_list = [0.0] * num_bars
        self._peaks_synced = True
        self._buf_band = np.empty((num_bars,), dtype=np.float32)
        self._buf_tmp1 = np.empty((num_bars,), dtype=np.float32)
        self._buf_tmp2 = np.empty((num_bars,), dtype=np.float32)
        self._buf_target = np.empty((num_bars,), dtype=np.float32)
        self._buf_mask = np.empty((num_bars,), dtype=np.bool_)
        self._zero_tuple = (0.0,) * num_bars
        self._num_bars = num_bars
        self._map_key = None

    def _update_peaks_from_list(self, bars_list: list[float]) -> tuple[tuple[float, ...], bool]:
        """Update gravity-accelerated peak holds for small bar counts and return ``(peaks_tuple, any_nonzero)``."""
        peaks_l = self._peaks_list
        hold_l = self._hold_list
        vel_l = self._vel_list
        hold_frames = self.peak_hold_frames
        p_decay = self.peak_decay
        p_grav = self.peak_gravity
        eps = _EPS_ZERO_F
        any_nz = False

        for i, b in enumerate(bars_list):
            p = peaks_l[i]
            if b >= p:
                peaks_l[i] = b
                hold_l[i] = hold_frames
                vel_l[i] = 0.0
                if b > 0.0:
                    any_nz = True
            elif hold_l[i] > 0:
                hold_l[i] -= 1
                if p > 0.0:
                    any_nz = True
            else:
                v = vel_l[i] + p_grav
                vel_l[i] = v
                np_val = p - (p_decay + v)
                if np_val < b:
                    np_val = b
                if np_val < eps:
                    np_val = 0.0
                else:
                    any_nz = True
                peaks_l[i] = np_val

        self._peaks_synced = False
        return tuple(peaks_l), any_nz

    def _update_peaks_numpy(self) -> tuple[tuple[float, ...], bool]:
        """Vectorized gravity-based peak-hold update for large bar counts."""
        self._sync_peaks_to_array()
        bars = self._bars
        peaks = self._peaks
        hold = self._peak_hold
        vel = self._peak_vel

        exceeded = bars >= peaks
        peaks[exceeded] = bars[exceeded]
        hold[exceeded] = self.peak_hold_frames
        vel[exceeded] = 0.0

        below = ~exceeded
        holding = below & (hold > 0)
        falling = below & ~holding
        hold[holding] -= 1

        if falling.any():
            vel[falling] += self._peak_gravity_f32
            peaks[falling] -= self._peak_decay_f32 + vel[falling]
            np.maximum(peaks, bars, out=peaks)
            np.maximum(peaks, 0.0, out=peaks)
            peaks[peaks < _EPS_ZERO] = 0.0

        any_nz = bool(peaks.any())
        return tuple(peaks.tolist()), any_nz

    def _update_vu(self, instant_vu: float) -> None:
        clamped = 0.0 if instant_vu <= 0.0 else (1.0 if instant_vu >= 1.0 else instant_vu)
        self._instant_vu = clamped
        alpha = self.vu_attack if clamped > self._vu else self.vu_release
        self._vu += alpha * (clamped - self._vu)
        if self._vu < 1e-4:
            self._vu = 0.0
        elif self._vu > 1.0:
            self._vu = 1.0

    def process(
        self,
        magnitudes_db: Iterable[float] | np.ndarray | None,
        num_bars: int | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        """Process one frame of raw GStreamer FFT magnitudes (in dB)."""
        target_bars = self._num_bars if num_bars is None else int(num_bars)
        if target_bars <= 0:
            self._ensure_size(0)
            self._update_vu(0.0)
            self._silent = self._vu == 0.0
            return (), (), self._vu

        if target_bars != self._num_bars:
            self._ensure_size(target_bars)

        if magnitudes_db is None:
            return self.decay(target_bars)

        if isinstance(magnitudes_db, np.ndarray):
            mag = magnitudes_db if magnitudes_db.dtype == np.float32 else magnitudes_db.astype(np.float32, copy=False)
        elif isinstance(magnitudes_db, Sequence) and not isinstance(
            magnitudes_db, (str, bytes, bytearray)
        ):
            mag = np.asarray(magnitudes_db, dtype=np.float32)
        elif hasattr(magnitudes_db, "n_values") and hasattr(magnitudes_db, "get_nth"):
            # Direct support for PyGObject GObject.ValueArray returned by Gst.Structure.get_list().
            n_vals = int(magnitudes_db.n_values)
            get_nth = magnitudes_db.get_nth
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                mag = np.fromiter(
                    (get_nth(i) for i in range(n_vals)),
                    dtype=np.float32,
                    count=n_vals,
                )
        else:
            mag = np.fromiter(magnitudes_db, dtype=np.float32)

        if mag.ndim != 1:
            mag = mag.ravel()
        in_bands = mag.size
        if in_bands == 0:
            return self.decay(target_bars)

        if in_bands != self._buf_in_len:
            self._buf_in = np.empty((in_bands,), dtype=np.float32)
            self._buf_in_len = in_bands
        in_buf = self._buf_in

        # Fast-path finite inputs (99.99% of frames) directly into reusable scratch buffer.
        if np.isfinite(mag).all():
            np.maximum(mag, self._clip_lo_f32, out=in_buf)
            np.minimum(in_buf, self._clip_hi_f32, out=in_buf)
        else:
            sanitized = np.nan_to_num(
                mag,
                copy=True,
                nan=self.min_db,
                neginf=self.min_db,
                posinf=self.max_db,
            )
            np.maximum(sanitized, self._clip_lo_f32, out=in_buf)
            np.minimum(in_buf, self._clip_hi_f32, out=in_buf)

        # Cached log-frequency weight matrix + perceptual tilt offsets.
        map_key = (
            in_bands,
            target_bars,
            self.min_freq,
            self.max_freq,
            self.sample_rate,
            self.tilt_db,
        )
        if map_key == self._map_key and self._map_weights is not None and self._map_tilt is not None:
            weights = self._map_weights
            tilt_offsets = self._map_tilt
        else:
            weights, tilt_offsets = _build_band_mapping(*map_key)
            self._map_key = map_key
            self._map_weights = weights
            self._map_tilt = tilt_offsets

        band_lin = self._buf_band
        tmp1 = self._buf_tmp1
        tmp2 = self._buf_tmp2
        target = self._buf_target

        # Integrate in linear amplitude space (in-place scratch buffers), then map back to dB.
        np.subtract(in_buf, self._max_db_f32, out=in_buf)
        np.multiply(in_buf, _LN10_OVER_20, out=in_buf)
        np.exp(in_buf, out=in_buf)
        np.matmul(weights, in_buf, out=band_lin)
        np.maximum(band_lin, _MIN_LIN, out=band_lin)
        np.log(band_lin, out=tmp1)
        np.multiply(tmp1, _20_OVER_LN10, out=tmp1)
        np.add(tmp1, self._max_db_f32, out=tmp1)  # tmp1 = band_db

        # Presence-gated perceptual A-weighting + visual tilt.
        np.subtract(tmp1, self._min_db_f32, out=tmp2)
        np.multiply(tmp2, self._inv_span_f32, out=tmp2)
        np.maximum(tmp2, _ZERO_F32, out=tmp2)
        np.multiply(tmp2, _FOUR_F32, out=tmp2)
        np.minimum(tmp2, _ONE_F32, out=tmp2)  # tmp2 = gate
        np.multiply(tilt_offsets, tmp2, out=tmp2)

        np.add(tmp1, tmp2, out=target)
        np.subtract(target, self._min_db_f32, out=target)
        np.multiply(target, self._inv_span_f32, out=target)
        np.maximum(target, _ZERO_F32, out=target)
        np.minimum(target, _ONE_F32, out=target)
        if self.noise_floor > 0.0:
            np.less(target, self._noise_floor_f32, out=self._buf_mask)
            target[self._buf_mask] = _ZERO_F32

        # Asymmetric exponential smoothing (fast attack, smooth release) in-place.
        bars = self._bars
        np.subtract(target, bars, out=tmp1)  # tmp1 = diff
        np.greater(tmp1, _ZERO_F32, out=self._buf_mask)
        np.multiply(tmp1, self._release_f32, out=tmp2)
        np.multiply(tmp1, self._attack_f32, out=tmp1)
        np.copyto(tmp2, tmp1, where=self._buf_mask)
        np.add(bars, tmp2, out=bars)
        np.maximum(bars, _ZERO_F32, out=bars)
        np.minimum(bars, _ONE_F32, out=bars)
        np.less(bars, _EPS_ZERO, out=self._buf_mask)
        bars[self._buf_mask] = _ZERO_F32

        # Gravity-based peak hold & RMS VU energy.
        bars_list = bars.tolist()
        if target_bars <= 128:
            peaks_tuple, any_peak_nz = self._update_peaks_from_list(bars_list)
        else:
            peaks_tuple, any_peak_nz = self._update_peaks_numpy()

        instant_vu = math.sqrt(float(np.dot(target, target)) / target_bars)
        self._update_vu(instant_vu)
        self._silent = self._vu == 0.0 and not any_peak_nz and not any(bars_list)

        return tuple(bars_list), peaks_tuple, self._vu

    def decay(
        self,
        num_bars: int | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        """Advance one smooth silence/pause decay step toward zero."""
        target_bars = self._num_bars if num_bars is None else int(num_bars)
        if target_bars <= 0:
            self._ensure_size(0)
            self._update_vu(0.0)
            self._silent = self._vu == 0.0
            return (), (), self._vu

        if target_bars != self._num_bars:
            self._ensure_size(target_bars)

        if self._silent:
            return self._zero_tuple, self._zero_tuple, 0.0

        bars = self._bars
        np.multiply(bars, np.float32(1.0) - self._release_f32, out=bars)
        np.less(bars, _EPS_ZERO, out=self._buf_mask)
        if self._buf_mask.any():
            bars[self._buf_mask] = _ZERO_F32

        bars_list = bars.tolist()
        if target_bars <= 128:
            peaks_tuple, any_peak_nz = self._update_peaks_from_list(bars_list)
        else:
            peaks_tuple, any_peak_nz = self._update_peaks_numpy()

        self._update_vu(0.0)
        if self._vu == 0.0 and not any_peak_nz and not any(bars_list):
            self._silent = True
            return self._zero_tuple, self._zero_tuple, 0.0

        return tuple(bars_list), peaks_tuple, self._vu

    def decay_step(
        self,
        num_bars: int | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        """Alias for :meth:`decay` for paused / inter-track falloff."""
        return self.decay(num_bars)

    def render_bars(
        self,
        width: int | None = None,
        style: str | Enum = "bars",
        color_fn: ColorFn | None = None,
        *,
        height: int = 1,
        gap: str = "",
    ) -> list[str]:
        """Render the analyzer's current state into terminal rows."""
        norm_style = _normalize_style(style)
        if norm_style == "off" or height <= 0:
            return []

        if width is None:
            bars_t = self.bars
            peaks_t = self.peaks
        else:
            w = int(width)
            if w <= 0:
                return []
            gap_w = len(gap)
            n_cols = w if gap_w == 0 else max(1, (w + gap_w) // (1 + gap_w))
            if self._silent:
                zeros = (0.0,) * n_cols
                bars_t = zeros
                peaks_t = zeros
            else:
                self._sync_peaks_to_array()
                bars_t = tuple(_resample_1d(self._bars, n_cols).tolist())
                peaks_t = tuple(_resample_1d(self._peaks, n_cols).tolist())

        if height == 1:
            return [
                render_single_row(
                    bars_t,
                    peaks_t,
                    style=norm_style,
                    color_fn=color_fn,
                    gap=gap,
                )
            ]
        return render_multi_row(
            bars_t,
            peaks_t,
            height=height,
            style=norm_style,
            color_fn=color_fn,
            gap=gap,
        )


# ---------------------------------------------------------------------------
# Glyph rendering helpers
# ---------------------------------------------------------------------------

def _clamp01(v: float) -> float:
    if v <= 0.0 or v != v:  # catches NaN
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def render_single_row(
    bars: Sequence[float],
    peaks: Sequence[float] | None = None,
    style: str | Enum = "bars",
    color_fn: ColorFn | None = None,
    gap: str = "",
) -> str:
    """Render spectrum bars onto a single terminal row.

    Supports ``"bars"``, ``"mirror"``, ``"peaks"``, ``"wave"``, and ``"off"``.
    ``color_fn``, if supplied, is called as ``color_fn(glyph, level, is_peak)``
    for non-space glyphs.
    """
    norm_style = _normalize_style(style)
    if norm_style == "off":
        return ""
    n = len(bars)
    if n == 0:
        return ""

    has_peaks = peaks is not None and len(peaks) >= n
    out: list[str] = []

    if norm_style == "wave":
        clamped = [0.0 if (b <= 0.0 or b != b) else (1.0 if b >= 1.0 else b) for b in bars]
        w_max = len(_WAVE_SINGLE_CHARS) - 1
        wave_chars = _WAVE_SINGLE_CHARS
        for i in range(n):
            v = clamped[i]
            left = clamped[i - 1] if i > 0 else v
            right = clamped[i + 1] if i + 1 < n else v
            smooth = 0.2 * left + 0.6 * v + 0.2 * right
            ch = wave_chars[int(smooth * w_max + 0.5)]
            if color_fn is not None and ch != " ":
                out.append(color_fn(ch, smooth, False))
            else:
                out.append(ch)
        return gap.join(out)

    block_chars = BLOCK_CHARS
    for i in range(n):
        b = bars[i]
        v = 0.0 if (b <= 0.0 or b != b) else (1.0 if b >= 1.0 else b)
        if has_peaks and peaks is not None:
            pk = peaks[i]
            p = 0.0 if (pk <= 0.0 or pk != pk) else (1.0 if pk >= 1.0 else pk)
        else:
            p = v
        is_peak = False

        if norm_style == "peaks" and p > v + 0.09 and p > 0.02:
            idx = int(p * 8.0 + 0.5)
            if idx < 1:
                idx = 1
            elif idx > 8:
                idx = 8
            ch = block_chars[idx]
            level = p
            is_peak = True
        else:
            idx = int(v * 8.0 + 0.5)
            if idx > 8:
                idx = 8
            ch = block_chars[idx]
            level = v

        if color_fn is not None and ch != " ":
            out.append(color_fn(ch, level, is_peak))
        else:
            out.append(ch)

    return gap.join(out)


def render_multi_row(
    bars: Sequence[float],
    peaks: Sequence[float] | None = None,
    height: int = 6,
    style: str | Enum = "bars",
    color_fn: ColorFn | None = None,
    gap: str = "",
) -> list[str]:
    """Render spectrum bars across *height* terminal rows (top to bottom).

    When ``color_fn`` is provided and ``gap == ""``, contiguous non-space runs
    with the same ``(row_level, is_peak)`` are coalesced into a single
    ``color_fn(run, row_level, is_peak)`` call for dramatically reduced ANSI
    overhead while keeping identical visual rendering.
    """
    norm_style = _normalize_style(style)
    if norm_style == "off" or height <= 0:
        return []

    n = len(bars)
    if n == 0:
        return [""] * height

    if height == 1:
        return [
            render_single_row(
                bars,
                peaks,
                style=norm_style,
                color_fn=color_fn,
                gap=gap,
            )
        ]

    clamped_bars = [0.0 if (b <= 0.0 or b != b) else (1.0 if b >= 1.0 else b) for b in bars]
    has_peaks = peaks is not None and len(peaks) >= n
    clamped_peaks = (
        [0.0 if (peaks[i] <= 0.0 or peaks[i] != peaks[i]) else (1.0 if peaks[i] >= 1.0 else peaks[i]) for i in range(n)]
        if has_peaks and peaks is not None
        else None
    )

    # Fast path: completely silent frame produces blank rows immediately.
    if max(clamped_bars) == 0.0 and (
        clamped_peaks is None or max(clamped_peaks) <= 0.01
    ):
        blank = (" " * n) if not gap else gap.join([" "] * n)
        return [blank] * height

    if norm_style == "mirror":
        return _render_mirror(clamped_bars, clamped_peaks, height, color_fn, gap)
    if norm_style == "wave":
        return _render_wave(clamped_bars, height, color_fn, gap)

    # "bars" and "peaks" share the vertical stacked block layout.
    show_peaks = norm_style == "peaks" and clamped_peaks is not None
    peak_rows: list[int] | None = None
    peak_chars: list[str] | None = None

    if show_peaks and clamped_peaks is not None:
        peak_rows = []
        peak_chars = []
        p_mk0, p_mk1, p_mk2 = _PEAK_MARKERS
        h_minus_1 = height - 1
        for p in clamped_peaks:
            if p <= 0.01:
                peak_rows.append(-1)
                peak_chars.append(" ")
            else:
                p_units = p * height
                r_bot = int(p_units - 1e-6)
                if r_bot > h_minus_1:
                    r_bot = h_minus_1
                sub = p_units - r_bot
                if sub < 0.34:
                    mk = p_mk0
                elif sub < 0.67:
                    mk = p_mk1
                else:
                    mk = p_mk2
                peak_rows.append(r_bot)
                peak_chars.append(mk)

    rows: list[str] = []
    bar_units = [b * height for b in clamped_bars]
    inv_h = 1.0 / height
    block_chars = BLOCK_CHARS
    coalesce = color_fn is not None and not gap

    for r in range(height):
        row_from_bottom = height - 1 - r
        row_level = (row_from_bottom + 0.5) * inv_h

        if coalesce and color_fn is not None:
            parts: list[str] = []
            run_chars: list[str] = []
            run_kind = 0  # 0=space, 1=bar, 2=peak

            for i in range(n):
                fill = bar_units[i] - row_from_bottom
                if fill >= 1.0:
                    ch = "█"
                    kind = 1
                elif fill > 0.0:
                    idx = int(fill * 8.0 + 0.5)
                    if idx > 8:
                        idx = 8
                    ch = block_chars[idx]
                    kind = 1 if idx > 0 else 0
                else:
                    ch = " "
                    kind = 0

                if show_peaks and kind == 0 and peak_rows is not None and peak_chars is not None:
                    if peak_rows[i] == row_from_bottom:
                        ch = peak_chars[i]
                        kind = 2

                if kind == run_kind:
                    run_chars.append(ch)
                else:
                    if run_chars:
                        seg = "".join(run_chars)
                        if run_kind == 0:
                            parts.append(seg)
                        else:
                            parts.append(color_fn(seg, row_level, run_kind == 2))
                    run_chars = [ch]
                    run_kind = kind

            if run_chars:
                seg = "".join(run_chars)
                if run_kind == 0:
                    parts.append(seg)
                else:
                    parts.append(color_fn(seg, row_level, run_kind == 2))
            rows.append("".join(parts))
        else:
            cells: list[str] = []
            for i in range(n):
                fill = bar_units[i] - row_from_bottom
                ch = " "
                is_peak = False

                if fill >= 1.0:
                    ch = "█"
                elif fill > 0.0:
                    idx = int(fill * 8.0 + 0.5)
                    if idx > 8:
                        idx = 8
                    ch = block_chars[idx]

                if show_peaks and peak_rows is not None and peak_chars is not None:
                    if peak_rows[i] == row_from_bottom and ch == " ":
                        ch = peak_chars[i]
                        is_peak = True

                if color_fn is not None and ch != " ":
                    cells.append(color_fn(ch, row_level, is_peak))
                else:
                    cells.append(ch)
            rows.append(gap.join(cells))

    return rows


def _render_mirror(
    bars: list[float],
    peaks: list[float] | None,
    height: int,
    color_fn: ColorFn | None,
    gap: str,
) -> list[str]:
    """Render vertically mirrored bars around the horizontal midline."""
    n = len(bars)
    top_rows = (height + 1) // 2
    bot_rows = height - top_rows
    rows: list[str] = []
    block_chars = BLOCK_CHARS
    coalesce = color_fn is not None and not gap

    # Upper half: grows upward from midline using BLOCK_CHARS.
    inv_top = 1.0 / top_rows
    top_units = [b * top_rows for b in bars]
    peak_top_rows: list[int] | None = None
    if peaks is not None:
        top_max = top_rows - 1
        peak_top_rows = [
            -1 if p <= 0.02 else min(top_max, int(p * top_rows - 1e-6))
            for p in peaks
        ]

    for r in range(top_rows):
        dist = top_rows - 1 - r  # 0 at midline, top_rows - 1 at top
        level = (dist + 0.5) * inv_top

        if coalesce and color_fn is not None:
            parts: list[str] = []
            run_chars: list[str] = []
            run_kind = 0  # 0=space, 1=bar, 2=peak

            for i in range(n):
                fill = top_units[i] - dist
                if fill >= 1.0:
                    ch = "█"
                    kind = 1
                elif fill > 0.0:
                    idx = int(fill * 8.0 + 0.5)
                    if idx > 8:
                        idx = 8
                    ch = block_chars[idx]
                    kind = 1 if idx > 0 else 0
                else:
                    ch = " "
                    kind = 0
                if peak_top_rows is not None and kind == 0 and peak_top_rows[i] == dist:
                    ch = "▁"
                    kind = 2

                if kind == run_kind:
                    run_chars.append(ch)
                else:
                    if run_chars:
                        seg = "".join(run_chars)
                        parts.append(seg if run_kind == 0 else color_fn(seg, level, run_kind == 2))
                    run_chars = [ch]
                    run_kind = kind

            if run_chars:
                seg = "".join(run_chars)
                parts.append(seg if run_kind == 0 else color_fn(seg, level, run_kind == 2))
            rows.append("".join(parts))
        else:
            cells: list[str] = []
            for i in range(n):
                fill = top_units[i] - dist
                ch = " "
                is_peak = False
                if fill >= 1.0:
                    ch = "█"
                elif fill > 0.0:
                    idx = int(fill * 8.0 + 0.5)
                    if idx > 8:
                        idx = 8
                    ch = block_chars[idx]
                if peak_top_rows is not None and peak_top_rows[i] == dist and ch == " ":
                    ch = "▁"
                    is_peak = True
                if color_fn is not None and ch != " ":
                    cells.append(color_fn(ch, level, is_peak))
                else:
                    cells.append(ch)
            rows.append(gap.join(cells))

    # Lower half: grows downward from midline using downward-aligned blocks.
    inv_bot = 1.0 / bot_rows
    bot_units = [b * bot_rows for b in bars]
    dn1, dn2, dn3 = _MIRROR_DOWN_CHARS[1], _MIRROR_DOWN_CHARS[2], _MIRROR_DOWN_CHARS[3]

    for d in range(bot_rows):
        level = (d + 0.5) * inv_bot
        if coalesce and color_fn is not None:
            parts = []
            run_chars = []
            run_active = False

            for i in range(n):
                fill = bot_units[i] - d
                if fill >= 0.75:
                    ch = dn3
                    active = True
                elif fill >= 0.35:
                    ch = dn2
                    active = True
                elif fill >= 0.08:
                    ch = dn1
                    active = True
                else:
                    ch = " "
                    active = False

                if active == run_active:
                    run_chars.append(ch)
                else:
                    if run_chars:
                        seg = "".join(run_chars)
                        parts.append(color_fn(seg, level, False) if run_active else seg)
                    run_chars = [ch]
                    run_active = active

            if run_chars:
                seg = "".join(run_chars)
                parts.append(color_fn(seg, level, False) if run_active else seg)
            rows.append("".join(parts))
        else:
            cells = []
            for i in range(n):
                fill = bot_units[i] - d
                if fill >= 0.75:
                    ch = dn3
                elif fill >= 0.35:
                    ch = dn2
                elif fill >= 0.08:
                    ch = dn1
                else:
                    ch = " "
                if color_fn is not None and ch != " ":
                    cells.append(color_fn(ch, level, False))
                else:
                    cells.append(ch)
            rows.append(gap.join(cells))

    return rows


def _render_wave(
    bars: list[float],
    height: int,
    color_fn: ColorFn | None,
    gap: str,
) -> list[str]:
    """Render a continuous waveform contour with soft dotted fill beneath."""
    n = len(bars)
    # Light 3-tap spatial smoothing keeps the contour organic across columns.
    smoothed: list[float] = [0.0] * n
    last_i = n - 1
    for i in range(n):
        c = bars[i]
        l = bars[i - 1] if i > 0 else c
        r = bars[i + 1] if i < last_i else c
        smoothed[i] = 0.2 * l + 0.6 * c + 0.2 * r

    # Map each column's value to continuous row index from bottom [0, height - 1e-6].
    h_minus_1 = height - 1
    crest_pos = [v * height for v in smoothed]
    crest_row = [
        -1 if v <= 0.01 else min(h_minus_1, int(pos - 1e-6))
        for v, pos in zip(smoothed, crest_pos)
    ]

    rows: list[str] = []
    inv_h = 1.0 / height
    coalesce = color_fn is not None and not gap

    for r in range(height):
        row_from_bottom = height - 1 - r
        row_level = (row_from_bottom + 0.5) * inv_h

        if coalesce and color_fn is not None:
            parts: list[str] = []
            run_chars: list[str] = []
            run_kind = 0  # 0=space, 1=fill, 2=crest(peak)

            for i in range(n):
                cr = crest_row[i]
                if cr < 0 or row_from_bottom > cr:
                    ch = " "
                    kind = 0
                elif row_from_bottom == cr:
                    prev_cr = crest_row[i - 1] if i > 0 else cr
                    next_cr = crest_row[i + 1] if i < last_i else cr
                    if prev_cr >= 0 and cr > prev_cr and next_cr >= cr:
                        ch = "╱"
                    elif next_cr >= 0 and next_cr < cr and prev_cr >= cr:
                        ch = "╲"
                    else:
                        sub = crest_pos[i] - cr
                        if sub < 0.34:
                            ch = "▁"
                        elif sub < 0.67:
                            ch = "─"
                        else:
                            ch = "▔"
                    kind = 2
                else:
                    ch = "·"
                    kind = 1

                if kind == run_kind:
                    run_chars.append(ch)
                else:
                    if run_chars:
                        seg = "".join(run_chars)
                        parts.append(seg if run_kind == 0 else color_fn(seg, row_level, run_kind == 2))
                    run_chars = [ch]
                    run_kind = kind

            if run_chars:
                seg = "".join(run_chars)
                parts.append(seg if run_kind == 0 else color_fn(seg, row_level, run_kind == 2))
            rows.append("".join(parts))
        else:
            cells: list[str] = []
            for i in range(n):
                cr = crest_row[i]
                if cr < 0:
                    cells.append(" ")
                    continue

                if row_from_bottom == cr:
                    prev_cr = crest_row[i - 1] if i > 0 else cr
                    next_cr = crest_row[i + 1] if i < last_i else cr
                    if prev_cr >= 0 and cr > prev_cr and next_cr >= cr:
                        ch = "╱"
                    elif next_cr >= 0 and next_cr < cr and prev_cr >= cr:
                        ch = "╲"
                    else:
                        sub = crest_pos[i] - cr
                        if sub < 0.34:
                            ch = "▁"
                        elif sub < 0.67:
                            ch = "─"
                        else:
                            ch = "▔"
                    if color_fn is not None:
                        cells.append(color_fn(ch, row_level, True))
                    else:
                        cells.append(ch)
                elif row_from_bottom < cr:
                    ch = "·"
                    if color_fn is not None:
                        cells.append(color_fn(ch, row_level, False))
                    else:
                        cells.append(ch)
                else:
                    cells.append(" ")
            rows.append(gap.join(cells))

    return rows
