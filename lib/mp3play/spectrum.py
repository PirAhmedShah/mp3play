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
        self._vu: float = 0.0
        self._instant_vu: float = 0.0

    @property
    def num_bars(self) -> int:
        return self._num_bars

    @property
    def bars(self) -> tuple[float, ...]:
        """Current smoothed bar magnitudes in ``[0.0, 1.0]``."""
        return tuple(self._bars.tolist())

    @property
    def peaks(self) -> tuple[float, ...]:
        """Current gravity-decayed peak-hold positions in ``[0.0, 1.0]``."""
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
        if self._vu > 0.0:
            return False
        if self._bars.size == 0:
            return True
        return bool(self._bars.max() == 0.0 and self._peaks.max() == 0.0)

    def reset(self) -> None:
        """Immediately zero bars, peak markers, velocities, and VU meters."""
        self._bars.fill(0.0)
        self._peaks.fill(0.0)
        self._peak_hold.fill(0)
        self._peak_vel.fill(0.0)
        self._vu = 0.0
        self._instant_vu = 0.0

    def _ensure_size(self, num_bars: int) -> None:
        if num_bars == self._num_bars:
            return
        if num_bars <= 0:
            self._num_bars = 0
            self._bars = np.zeros((0,), dtype=np.float32)
            self._peaks = np.zeros((0,), dtype=np.float32)
            self._peak_hold = np.zeros((0,), dtype=np.int32)
            self._peak_vel = np.zeros((0,), dtype=np.float32)
            return
        self._bars = _resample_1d(self._bars, num_bars)
        self._peaks = np.maximum(_resample_1d(self._peaks, num_bars), self._bars)
        self._peak_hold = np.zeros((num_bars,), dtype=np.int32)
        self._peak_vel = np.zeros((num_bars,), dtype=np.float32)
        self._num_bars = num_bars

    def _update_peaks(self) -> None:
        """Vectorized gravity-based peak-hold update."""
        bars = self._bars
        peaks = self._peaks
        hold = self._peak_hold
        vel = self._peak_vel

        exceeded = bars >= peaks
        # Reset hold counter and velocity wherever bars reach or pass the peak.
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
        """Process one frame of raw GStreamer FFT magnitudes (in dB).

        Parameters
        ----------
        magnitudes_db:
            1-D sequence, iterable, or NumPy array of FFT band magnitudes in dB
            (typically ``-80..0`` dB). ``None`` or empty input triggers a smooth
            decay step.
        num_bars:
            Requested number of logarithmic output bars. Defaults to the
            analyzer's current ``num_bars``.

        Returns
        -------
        tuple[tuple[float, ...], tuple[float, ...], float]
            ``(bars, peaks, vu_level)`` with all values clamped to ``[0.0, 1.0]``.
        """
        target_bars = self._num_bars if num_bars is None else int(num_bars)
        if target_bars <= 0:
            self._ensure_size(0)
            self._update_vu(0.0)
            return (), (), self._vu

        self._ensure_size(target_bars)

        if magnitudes_db is None:
            return self.decay(target_bars)

        if isinstance(magnitudes_db, np.ndarray):
            mag = magnitudes_db.astype(np.float32, copy=False)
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

        # Sanitize NaN / +/-inf and bound exponent range to avoid overflow.
        mag = np.nan_to_num(
            mag,
            copy=True,
            nan=self.min_db,
            neginf=self.min_db,
            posinf=self.max_db,
        )
        np.clip(mag, self._clip_lo_f32, self._clip_hi_f32, out=mag)

        # Cached log-frequency weight matrix + perceptual tilt offsets.
        weights, tilt_offsets = _build_band_mapping(
            in_bands,
            target_bars,
            self.min_freq,
            self.max_freq,
            self.sample_rate,
            self.tilt_db,
        )

        # Integrate in linear amplitude space (shifted by max_db for full
        # float32 dynamic range at arbitrary min_db/max_db), then map back to dB.
        lin = np.exp((mag - self._max_db_f32) * _LN10_OVER_20)
        band_lin = weights @ lin
        np.maximum(band_lin, _MIN_LIN, out=band_lin)
        band_db = np.log(band_lin) * _20_OVER_LN10 + self._max_db_f32

        # Presence-gated perceptual A-weighting + visual tilt so silence stays
        # strictly at 0.0 while real music spans bass/mid/treble evenly.
        raw_norm = (band_db - self._min_db_f32) * self._inv_span_f32
        np.clip(raw_norm, 0.0, 1.0, out=raw_norm)
        gate = np.minimum(raw_norm * np.float32(4.0), np.float32(1.0))

        target = (band_db + tilt_offsets * gate - self._min_db_f32) * self._inv_span_f32
        np.clip(target, 0.0, 1.0, out=target)
        if self.noise_floor > 0.0:
            target[target < self._noise_floor_f32] = 0.0

        # Asymmetric exponential smoothing (fast attack, smooth release).
        diff = target - self._bars
        alpha = np.where(diff > 0.0, self._attack_f32, self._release_f32)
        self._bars += alpha * diff
        np.clip(self._bars, 0.0, 1.0, out=self._bars)
        self._bars[self._bars < _EPS_ZERO] = 0.0

        # Gravity-based peak hold & RMS VU energy.
        self._update_peaks()
        instant_vu = math.sqrt(float(np.dot(target, target)) / target.size)
        self._update_vu(instant_vu)

        return tuple(self._bars.tolist()), tuple(self._peaks.tolist()), self._vu

    def decay(
        self,
        num_bars: int | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        """Advance one smooth silence/pause decay step toward zero."""
        target_bars = self._num_bars if num_bars is None else int(num_bars)
        if target_bars <= 0:
            self._ensure_size(0)
            self._update_vu(0.0)
            return (), (), self._vu

        self._ensure_size(target_bars)

        self._bars *= np.float32(1.0) - self._release_f32
        self._bars[self._bars < _EPS_ZERO] = 0.0
        self._update_peaks()
        self._update_vu(0.0)

        return tuple(self._bars.tolist()), tuple(self._peaks.tolist()), self._vu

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
        """Render the analyzer's current state into terminal rows.

        Parameters
        ----------
        width:
            Target visible character width. Defaults to current ``num_bars``.
            When ``width`` differs from ``num_bars``, bars and peaks are
            smoothly resampled for display without mutating analyzer state.
        style:
            One of ``"bars"``, ``"mirror"``, ``"peaks"``, ``"wave"``, ``"off"``.
        color_fn:
            Optional callable ``(glyph, level_0_1, is_peak) -> styled_glyph``.
        height:
            Number of terminal rows (``1`` uses single-row rendering; ``> 1``
            uses multi-row rendering).
        gap:
            Optional separator inserted between adjacent columns (e.g. ``" "``).
        """
        norm_style = _normalize_style(style)
        if norm_style == "off" or height <= 0:
            return []

        if width is None:
            disp_bars = self._bars
            disp_peaks = self._peaks
        else:
            w = int(width)
            if w <= 0:
                return []
            gap_w = len(gap)
            n_cols = w if gap_w == 0 else max(1, (w + gap_w) // (1 + gap_w))
            disp_bars = _resample_1d(self._bars, n_cols)
            disp_peaks = _resample_1d(self._peaks, n_cols)

        bars_t = tuple(disp_bars.tolist())
        peaks_t = tuple(disp_peaks.tolist())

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
        w_max = len(_WAVE_SINGLE_CHARS) - 1
        for i in range(n):
            v = _clamp01(bars[i])
            # Blend slightly with immediate neighbors for a flowing contour.
            left = _clamp01(bars[i - 1]) if i > 0 else v
            right = _clamp01(bars[i + 1]) if i + 1 < n else v
            smooth = 0.2 * left + 0.6 * v + 0.2 * right
            idx = int(smooth * w_max + 0.5)
            ch = _WAVE_SINGLE_CHARS[idx]
            if color_fn is not None and ch != " ":
                out.append(color_fn(ch, smooth, False))
            else:
                out.append(ch)
        return gap.join(out)

    for i in range(n):
        v = _clamp01(bars[i])
        p = _clamp01(peaks[i]) if has_peaks else v
        is_peak = False

        if norm_style == "peaks" and p > v + 0.09 and p > 0.02:
            idx = max(1, min(8, int(p * 8.0 + 0.5)))
            ch = BLOCK_CHARS[idx]
            level = p
            is_peak = True
        else:
            idx = min(8, int(v * 8.0 + 0.5))
            ch = BLOCK_CHARS[idx]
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

    Supports:
    - ``"bars"``: classic vertical eighths-block spectrum bars.
    - ``"peaks"``: vertical bars with sub-row floating peak-hold markers.
    - ``"mirror"``: symmetric reflection growing up and down from center.
    - ``"wave"``: continuous glowing contour skyline with soft dotted fill.
    - ``"off"``: returns ``[]``.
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

    clamped_bars = [_clamp01(b) for b in bars]
    has_peaks = peaks is not None and len(peaks) >= n
    clamped_peaks = [_clamp01(peaks[i]) for i in range(n)] if has_peaks else None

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
        for p in clamped_peaks:
            if p <= 0.01:
                peak_rows.append(-1)
                peak_chars.append(" ")
            else:
                p_units = p * height
                r_bot = min(height - 1, int(p_units - 1e-6))
                sub = p_units - r_bot
                if sub < 0.34:
                    mk = _PEAK_MARKERS[0]
                elif sub < 0.67:
                    mk = _PEAK_MARKERS[1]
                else:
                    mk = _PEAK_MARKERS[2]
                peak_rows.append(r_bot)
                peak_chars.append(mk)

    rows: list[str] = []
    bar_units = [b * height for b in clamped_bars]
    inv_h = 1.0 / height

    for r in range(height):
        row_from_bottom = height - 1 - r
        row_level = (row_from_bottom + 0.5) * inv_h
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
                ch = BLOCK_CHARS[idx]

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

    # Upper half: grows upward from midline using BLOCK_CHARS.
    inv_top = 1.0 / top_rows
    top_units = [b * top_rows for b in bars]
    peak_top_rows: list[int] | None = None
    if peaks is not None:
        peak_top_rows = [
            -1 if p <= 0.02 else min(top_rows - 1, int(p * top_rows - 1e-6))
            for p in peaks
        ]

    for r in range(top_rows):
        dist = top_rows - 1 - r  # 0 at midline, top_rows - 1 at top
        level = (dist + 0.5) * inv_top
        cells: list[str] = []
        for i in range(n):
            fill = top_units[i] - dist
            ch = " "
            is_peak = False
            if fill >= 1.0:
                ch = "█"
            elif fill > 0.0:
                idx = min(8, int(fill * 8.0 + 0.5))
                ch = BLOCK_CHARS[idx]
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
    for d in range(bot_rows):
        level = (d + 0.5) * inv_bot
        cells = []
        for i in range(n):
            fill = bot_units[i] - d
            if fill >= 0.75:
                ch = _MIRROR_DOWN_CHARS[3]
            elif fill >= 0.35:
                ch = _MIRROR_DOWN_CHARS[2]
            elif fill >= 0.08:
                ch = _MIRROR_DOWN_CHARS[1]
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
    smoothed: list[float] = []
    for i in range(n):
        c = bars[i]
        l = bars[i - 1] if i > 0 else c
        r = bars[i + 1] if i + 1 < n else c
        smoothed.append(0.2 * l + 0.6 * c + 0.2 * r)

    # Map each column's value to continuous row index from bottom [0, height - 1e-6].
    crest_pos = [v * height for v in smoothed]
    crest_row = [
        -1 if v <= 0.01 else min(height - 1, int(pos - 1e-6))
        for v, pos in zip(smoothed, crest_pos)
    ]

    rows: list[str] = []
    inv_h = 1.0 / height

    for r in range(height):
        row_from_bottom = height - 1 - r
        row_level = (row_from_bottom + 0.5) * inv_h
        cells: list[str] = []

        for i in range(n):
            cr = crest_row[i]
            if cr < 0:
                cells.append(" ")
                continue

            if row_from_bottom == cr:
                prev_cr = crest_row[i - 1] if i > 0 else cr
                next_cr = crest_row[i + 1] if i + 1 < n else cr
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
