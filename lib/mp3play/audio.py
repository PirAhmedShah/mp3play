"""GStreamer playbin audio engine with full DSP chain, gapless playback, and A/V-synced spectrum.

Audio filter pipeline (attached to ``playbin.audio-filter``):
    audioconvert -> rgvolume -> rglimiter -> scaletempo -> equalizer-10bands
                 -> audiopanorama -> spectrum -> audioconvert

Key engineering invariants (verified on Python 3.14 / PyGObject 3.56.2 / GStreamer 1.28.2):
  - Uses ``playbin`` (not ``playbin3``) with ``AUDIO | SOFT_VOLUME`` flags.
  - ``rgvolume`` uses ``headroom=6.0`` (paired with ``rglimiter``) and a sink-pad
    ``EVENT_DOWNSTREAM`` probe that resets ReplayGain tags on ``STREAM_START`` so
    gapless transitions into untagged tracks never inherit the previous track's gain.
  - Live ReplayGain bypass cancels ``target-gain`` via ``pre-amp`` under an ``RLock``
    and toggles ``rglimiter.enabled`` without dropping the pipeline or losing tags.
  - All seeks use ``playbin.seek(rate, ...)`` (never ``seek_simple``) to preserve
    ``scaletempo`` pitch-corrected playback rate.
  - Tracks ``_next_queued`` / ``_gapless_pending`` under a lock; seeking or changing
    speed after ``about-to-finish`` has queued the next URI cleanly reloads the
    current track instead of aborting into track 2.
  - Extracts ``spectrum`` magnitudes via ``struct.to_string()`` (zero deprecation
    warnings, avoids PyGObject ``GstValueList`` ``TypeError``) and syncs frames
    against ``clock.get_time() - playbin.get_base_time()`` while ``PLAYING``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
import math
import os
import threading
import time
from typing import Any

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GLib", "2.0")
from gi.repository import GLib, Gst  # noqa: E402

from .models import (
    BUILTIN_EQ_PRESETS,
    EQ_BAND_COUNT,
    EQ_MAX_DB,
    EQ_MIN_DB,
    AudioSettings,
    EqPreset,
    LoopPoints,
    PlaybackStatus,
)
from .parsers import GST_SECOND
from .spectrum import SpectrumAnalyzer

__all__ = [
    "AudioEngine",
    "GST_PLAY_FLAG_AUDIO",
    "GST_PLAY_FLAG_SOFT_VOLUME",
    "MIN_SPEED",
    "MAX_SPEED",
    "MIN_VOLUME",
    "MAX_VOLUME",
]

GST_PLAY_FLAG_AUDIO: int = 0x0002
GST_PLAY_FLAG_SOFT_VOLUME: int = 0x0010

MIN_VOLUME: float = 0.0
MAX_VOLUME: float = 2.0
MIN_SPEED: float = 0.25
MAX_SPEED: float = 4.0
MIN_BALANCE: float = -1.0
MAX_BALANCE: float = 1.0

_SPECTRUM_BANDS: int = 128
_SPECTRUM_THRESHOLD_DB: int = -80
_SPECTRUM_INTERVAL_NS: int = 40_000_000  # 40ms (25 Hz)
_SPECTRUM_QUEUE_MAXLEN: int = 64
_SPECTRUM_HOLD_SECS: float = 0.25
_FADE_STEP_MS: int = 25
_EQ_BAND_PROPS: tuple[str, ...] = tuple(f"band{i}" for i in range(EQ_BAND_COUNT))
_RELOAD_PREROLL_TIMEOUT_NS: int = 2 * Gst.SECOND
_SEEK_RETRY_PREROLL_TIMEOUT_NS: int = 1 * Gst.SECOND
_SEEK_SETTLE_TIMEOUT_SECS: float = 0.75
_SEEK_MATCH_TOLERANCE_NS: int = 2 * Gst.SECOND

_GST_INIT_LOCK = threading.Lock()
_GST_INITIALIZED = False


def _ensure_gst_init() -> None:
    global _GST_INITIALIZED
    if _GST_INITIALIZED:
        return
    with _GST_INIT_LOCK:
        if not _GST_INITIALIZED:
            Gst.init(None)
            _GST_INITIALIZED = True


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got bool: {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _clamp_eq_db(value: float) -> float:
    f = _validate_finite_float("gain_db", value)
    clamped = round(max(EQ_MIN_DB, min(EQ_MAX_DB, f)), 2)
    return 0.0 if clamped == 0.0 else clamped


def _parse_spectrum_magnitudes(struct: Gst.Structure) -> list[float] | None:
    """Parse ``magnitude`` float list from a GStreamer ``spectrum`` structure string.

    Avoids ``struct.get_value("magnitude")`` (raises ``TypeError: unknown type
    GstValueList`` on PyGObject 3.56.2) and deprecated ``struct.get_list()``.
    """
    raw = struct.to_string()
    idx = raw.find("magnitude")
    if idx < 0:
        return None
    lb = raw.find("{", idx)
    if lb < 0:
        return None
    rb = raw.find("}", lb + 1)
    if rb < 0:
        return None
    body = raw[lb + 1 : rb].strip()
    if not body:
        return None
    try:
        return list(map(float, body.split(",")))
    except ValueError:
        return None


def _path_to_uri(path: str) -> str:
    abs_path = os.path.abspath(os.path.expanduser(path))
    return GLib.filename_to_uri(abs_path, None)


class AudioEngine:
    """High-reliability GStreamer ``playbin`` audio engine with DSP & spectrum."""

    def __init__(
        self,
        *,
        audio_sink: str | Gst.Element | None = None,
        spectrum_analyzer: SpectrumAnalyzer | None = None,
        settings: AudioSettings | None = None,
        max_consecutive_errors: int = 5,
        on_about_to_finish: Callable[[], str | None] | None = None,
        on_gapless_advance: Callable[[], None] | None = None,
        on_eos: Callable[[], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        on_tags: Callable[[dict[str, Any]], None] | None = None,
        on_state_change: Callable[[PlaybackStatus], None] | None = None,
        on_seeked: Callable[[int], None] | None = None,
    ) -> None:
        _ensure_gst_init()

        if isinstance(max_consecutive_errors, bool) or int(max_consecutive_errors) < 1:
            raise ValueError(
                f"max_consecutive_errors must be >= 1, got {max_consecutive_errors!r}"
            )

        # Callbacks (publicly assignable or configurable via set_callbacks)
        self.on_about_to_finish: Callable[[], str | None] | None = on_about_to_finish
        self.on_gapless_advance: Callable[[], None] | None = on_gapless_advance
        self.on_eos: Callable[[], None] | None = on_eos
        self.on_error: Callable[[str, str], None] | None = on_error
        self.on_tags: Callable[[dict[str, Any]], None] | None = on_tags
        self.on_state_change: Callable[[PlaybackStatus], None] | None = on_state_change
        self.on_seeked: Callable[[int], None] | None = on_seeked

        self.settings: AudioSettings = settings.copy() if settings is not None else AudioSettings()
        if len(self.settings.eq_bands) != EQ_BAND_COUNT:
            self.settings.eq_bands = [0.0] * EQ_BAND_COUNT

        self.loop: LoopPoints = LoopPoints()
        self.spectrum: SpectrumAnalyzer = (
            spectrum_analyzer if spectrum_analyzer is not None else SpectrumAnalyzer()
        )
        self.max_consecutive_errors: int = int(max_consecutive_errors)
        self._consecutive_errors: int = 0

        # Synchronization & gapless state
        self._state_lock = threading.Lock()
        self._rg_lock = threading.RLock()
        self._spectrum_lock = threading.Lock()
        self._rg_probe_tls = threading.local()

        self._closed: bool = False
        self._status: PlaybackStatus = PlaybackStatus.STOPPED
        self._current_path: str | None = None
        self._next_queued: bool = False
        self._gapless_pending: bool = False
        self._queued_next_path: str | None = None
        self._prerolling_for_seek: bool = False
        self._speed: float = max(MIN_SPEED, min(MAX_SPEED, float(self.settings.speed)))
        self.settings.speed = self._speed
        self._generation: int = 0
        self._last_known_duration_ns: int | None = None
        self._last_known_position_ns: int = 0
        self._pending_seek_pos_ns: int | None = None
        self._pending_seek_async_done: bool = False
        self._pending_seek_deadline: float = 0.0

        # ReplayGain state (guarded by _rg_lock)
        self._rg_enabled: bool = bool(self.settings.replay_gain)
        self._rg_user_pre_amp: float = 0.0
        self._rg_updating: bool = False
        self._rg_stream_has_album: bool = False
        self._rg_stream_has_track: bool = False

        # Spectrum A/V sync state
        self._spectrum_queue: deque[tuple[int, list[float]]] = deque(
            maxlen=_SPECTRUM_QUEUE_MAXLEN
        )
        self._last_spectrum_mags: list[float] | None = None
        self._last_spectrum_mono: float = 0.0

        # Smooth fade state (main loop)
        self._fade_source_id: int | None = None
        self._fade_gen: int = 0

        # Build GStreamer playbin + verified DSP audio-filter chain
        self._playbin: Gst.Element = self._make_element("playbin", "mp3play-player")
        self._playbin.set_property("flags", GST_PLAY_FLAG_AUDIO | GST_PLAY_FLAG_SOFT_VOLUME)

        if audio_sink is not None:
            self._configure_audio_sink(audio_sink)

        (
            self._audio_bin,
            self._conv_in,
            self._rgvol,
            self._rglim,
            self._scaletempo,
            self._eq,
            self._panorama,
            self._spectrum_el,
            self._conv_out,
        ) = self._build_audio_filter_bin()
        self._playbin.set_property("audio-filter", self._audio_bin)

        # Attach ReplayGain STREAM_START reset probe & live bypass signal
        rg_sink_pad = self._rgvol.get_static_pad("sink")
        if rg_sink_pad is None:
            raise RuntimeError("rgvolume sink pad unavailable")
        self._rg_probe_id: int = rg_sink_pad.add_probe(
            Gst.PadProbeType.EVENT_DOWNSTREAM,
            self._on_rg_sink_event_probe,
        )
        self._rg_notify_id: int = self._rgvol.connect(
            "notify::target-gain",
            self._on_rg_target_gain_notify,
        )

        # Connect playbin gapless hook and bus watch
        self._atf_handler_id: int = self._playbin.connect(
            "about-to-finish",
            self._on_about_to_finish,
        )
        self._bus: Gst.Bus = self._playbin.get_bus()
        self._bus.add_signal_watch()
        self._bus_handler_id: int = self._bus.connect("message", self._on_bus_message)

        # Apply initial audio settings to DSP elements
        self._apply_initial_settings()

    # ------------------------------------------------------------------
    # Context manager & callback registration
    # ------------------------------------------------------------------

    def __enter__(self) -> AudioEngine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def set_callbacks(
        self,
        *,
        on_about_to_finish: Callable[[], str | None] | None = None,
        on_gapless_advance: Callable[[], None] | None = None,
        on_eos: Callable[[], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        on_tags: Callable[[dict[str, Any]], None] | None = None,
        on_state_change: Callable[[PlaybackStatus], None] | None = None,
        on_seeked: Callable[[int], None] | None = None,
    ) -> None:
        """Bind or replace engine event callbacks."""
        if on_about_to_finish is not None:
            self.on_about_to_finish = on_about_to_finish
        if on_gapless_advance is not None:
            self.on_gapless_advance = on_gapless_advance
        if on_eos is not None:
            self.on_eos = on_eos
        if on_error is not None:
            self.on_error = on_error
        if on_tags is not None:
            self.on_tags = on_tags
        if on_state_change is not None:
            self.on_state_change = on_state_change
        if on_seeked is not None:
            self.on_seeked = on_seeked

    # ------------------------------------------------------------------
    # Properties & diagnostics
    # ------------------------------------------------------------------

    @property
    def status(self) -> PlaybackStatus:
        """Current transport status."""
        return self._status

    @property
    def current_path(self) -> str | None:
        """Absolute path of the active track, or ``None``."""
        with self._state_lock:
            return self._current_path

    @property
    def consecutive_errors(self) -> int:
        """Count of consecutive playback errors since the last clean play."""
        return self._consecutive_errors

    @property
    def error_limit_reached(self) -> bool:
        """``True`` when consecutive errors reached :attr:`max_consecutive_errors`."""
        return self._consecutive_errors >= self.max_consecutive_errors

    def reset_error_count(self) -> None:
        """Manually reset the consecutive error circuit breaker."""
        self._consecutive_errors = 0

    @property
    def is_next_queued(self) -> bool:
        """Whether ``about-to-finish`` has already queued the next gapless URI."""
        with self._state_lock:
            return self._next_queued

    @property
    def rg_target_gain(self) -> float:
        """Current ``rgvolume.target-gain`` (dB)."""
        return float(self._rgvol.get_property("target-gain"))

    @property
    def rg_result_gain(self) -> float:
        """Current ``rgvolume.result-gain`` (dB)."""
        return float(self._rgvol.get_property("result-gain"))

    @property
    def scaletempo_rate(self) -> float:
        """Current active ``scaletempo.rate`` reported by GStreamer."""
        return float(self._scaletempo.get_property("rate"))

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has been called."""
        return self._closed

    # ------------------------------------------------------------------
    # Pipeline construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_element(factory: str, name: str) -> Gst.Element:
        el = Gst.ElementFactory.make(factory, name)
        if el is None:
            raise RuntimeError(
                f"Failed to create GStreamer element '{factory}' (missing plugin?)"
            )
        return el

    def _configure_audio_sink(self, audio_sink: str | Gst.Element) -> None:
        if isinstance(audio_sink, Gst.Element):
            self._playbin.set_property("audio-sink", audio_sink)
            return
        if isinstance(audio_sink, str):
            spec = audio_sink.strip()
            if not spec:
                raise ValueError("audio_sink string must not be empty")
            if " " in spec or "=" in spec:
                sink_el = Gst.parse_bin_from_description(spec, True)
            else:
                sink_el = Gst.ElementFactory.make(spec, "mp3play-audio-sink")
                if sink_el is not None and spec == "fakesink":
                    # Sync against the pipeline clock so timing, rate, and spectrum
                    # A/V sync match real hardware audio sinks during tests.
                    sink_el.set_property("sync", True)
            if sink_el is None:
                raise RuntimeError(f"Failed to create audio sink: {audio_sink!r}")
            self._playbin.set_property("audio-sink", sink_el)
            return
        raise TypeError(f"audio_sink must be str, Gst.Element, or None; got {type(audio_sink)!r}")

    def _build_audio_filter_bin(
        self,
    ) -> tuple[
        Gst.Bin,
        Gst.Element,
        Gst.Element,
        Gst.Element,
        Gst.Element,
        Gst.Element,
        Gst.Element,
        Gst.Element,
        Gst.Element,
    ]:
        audio_bin = Gst.Bin.new("mp3play-audio-filter")
        conv_in = self._make_element("audioconvert", "mp3play-conv-in")
        rgvol = self._make_element("rgvolume", "mp3play-rgvolume")
        rglim = self._make_element("rglimiter", "mp3play-rglimiter")
        scaletempo = self._make_element("scaletempo", "mp3play-scaletempo")
        eq = self._make_element("equalizer-10bands", "mp3play-eq")
        panorama = self._make_element("audiopanorama", "mp3play-panorama")
        spectrum = self._make_element("spectrum", "mp3play-spectrum")
        conv_out = self._make_element("audioconvert", "mp3play-conv-out")

        # Configure ReplayGain headroom (default 0.0 clamps positive gains)
        rgvol.set_property("headroom", 6.0)
        rgvol.set_property("fallback-gain", 0.0)
        rgvol.set_property("pre-amp", 0.0)
        rglim.set_property("enabled", self._rg_enabled)

        # Configure FFT spectrum element (keep multi-channel=False)
        spectrum.set_property("bands", _SPECTRUM_BANDS)
        spectrum.set_property("threshold", _SPECTRUM_THRESHOLD_DB)
        spectrum.set_property("interval", _SPECTRUM_INTERVAL_NS)
        spectrum.set_property("post-messages", True)
        spectrum.set_property("message-magnitude", True)
        spectrum.set_property("multi-channel", False)

        chain = (conv_in, rgvol, rglim, scaletempo, eq, panorama, spectrum, conv_out)
        for el in chain:
            if not audio_bin.add(el):
                raise RuntimeError(f"Failed to add {el.get_name()} to audio-filter bin")
        for upstream, downstream in zip(chain, chain[1:]):
            if not upstream.link(downstream):
                raise RuntimeError(
                    f"Failed to link {upstream.get_name()} -> {downstream.get_name()}"
                )

        sink_pad = conv_in.get_static_pad("sink")
        src_pad = conv_out.get_static_pad("src")
        if sink_pad is None or src_pad is None:
            raise RuntimeError("Failed to locate ghost target pads on audio-filter bin")

        ghost_sink = Gst.GhostPad.new("sink", sink_pad)
        ghost_src = Gst.GhostPad.new("src", src_pad)
        if ghost_sink is None or ghost_src is None:
            raise RuntimeError("Failed to create ghost pads on audio-filter bin")
        audio_bin.add_pad(ghost_sink)
        audio_bin.add_pad(ghost_src)

        return (audio_bin, conv_in, rgvol, rglim, scaletempo, eq, panorama, spectrum, conv_out)

    def _apply_initial_settings(self) -> None:
        vol = max(MIN_VOLUME, min(MAX_VOLUME, float(self.settings.volume)))
        self.settings.volume = round(vol, 4)
        if vol > 0.0 and self.settings.pre_mute_volume <= 0.0:
            self.settings.pre_mute_volume = self.settings.volume
        self._playbin.set_property("volume", self.settings.volume)
        self._playbin.set_property("mute", bool(self.settings.muted))

        pan = max(MIN_BALANCE, min(MAX_BALANCE, float(self.settings.balance)))
        self.settings.balance = 0.0 if pan == 0.0 else round(pan, 4)
        self._panorama.set_property("panorama", self.settings.balance)

        self.settings.eq_bands = [_clamp_eq_db(b) for b in self.settings.eq_bands]
        self._apply_eq_hardware()
        self.set_replay_gain(self.settings.replay_gain)

    # ------------------------------------------------------------------
    # ReplayGain streaming-thread probes & live bypass
    # ------------------------------------------------------------------

    def _on_rg_sink_event_probe(
        self,
        pad: Gst.Pad,
        info: Gst.PadProbeInfo,
    ) -> Gst.PadProbeReturn:
        if getattr(self._rg_probe_tls, "injecting", False):
            return Gst.PadProbeReturn.OK

        event = info.get_event()
        if event is None:
            return Gst.PadProbeReturn.OK

        ev_type = event.type
        if ev_type == Gst.EventType.STREAM_START:
            # GStreamer's rgvolume only clears its internal taglist on EOS/READY,
            # NOT on STREAM_START. Inject neutral RG tags on every new stream so
            # gapless transitions into untagged tracks reset cleanly to fallback-gain.
            with self._rg_lock:
                self._rg_stream_has_album = False
                self._rg_stream_has_track = False
            fallback = float(self._rgvol.get_property("fallback-gain"))
            neutral = Gst.TagList.new_empty()
            neutral.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_TRACK_GAIN, fallback)
            neutral.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_ALBUM_GAIN, fallback)
            neutral.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_TRACK_PEAK, 0.0)
            neutral.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_ALBUM_PEAK, 0.0)
            self._rg_probe_tls.injecting = True
            try:
                pad.send_event(Gst.Event.new_tag(neutral))
            finally:
                self._rg_probe_tls.injecting = False
            return Gst.PadProbeReturn.OK

        if ev_type == Gst.EventType.TAG:
            # Because we injected both neutral track-gain and album-gain at STREAM_START,
            # mirror a single-type gain tag onto the complementary tag if the stream has
            # not yet provided the complementary tag (so album-mode=True still honors
            # track-only RG files and album-mode=False still honors album-only RG files).
            tl = event.parse_tag()
            ok_tg, tg = tl.get_double(Gst.TAG_TRACK_GAIN)
            ok_ag, ag = tl.get_double(Gst.TAG_ALBUM_GAIN)
            ok_tp, tp = tl.get_double(Gst.TAG_TRACK_PEAK)
            ok_ap, ap = tl.get_double(Gst.TAG_ALBUM_PEAK)
            if ok_tg or ok_ag:
                mirror_to_album = False
                mirror_to_track = False
                with self._rg_lock:
                    if ok_ag:
                        self._rg_stream_has_album = True
                    if ok_tg:
                        self._rg_stream_has_track = True
                    if ok_tg and not ok_ag and not self._rg_stream_has_album:
                        mirror_to_album = True
                    elif ok_ag and not ok_tg and not self._rg_stream_has_track:
                        mirror_to_track = True

                if mirror_to_album or mirror_to_track:
                    patched = tl.copy()
                    if mirror_to_album:
                        patched.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_ALBUM_GAIN, tg)
                        if ok_tp:
                            patched.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_ALBUM_PEAK, tp)
                    if mirror_to_track:
                        patched.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_TRACK_GAIN, ag)
                        if ok_ap:
                            patched.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_TRACK_PEAK, ap)
                    self._rg_probe_tls.injecting = True
                    try:
                        pad.send_event(Gst.Event.new_tag(patched))
                    finally:
                        self._rg_probe_tls.injecting = False
                    return Gst.PadProbeReturn.DROP

        return Gst.PadProbeReturn.OK

    def _on_rg_target_gain_notify(self, rgvol: Gst.Element, _pspec: Any) -> None:
        """Keep ``rgvolume`` cancelled in real time when ReplayGain is bypassed.

        Note: fires on the streaming thread when tags arrive and synchronously on
        the caller thread when ``pre-amp`` changes, so guarded by ``RLock`` and a
        re-entrancy flag.
        """
        with self._rg_lock:
            if self._rg_updating or self._rg_enabled:
                return
            cur_target = float(rgvol.get_property("target-gain"))
            cur_pre = float(rgvol.get_property("pre-amp"))
            # In GStreamer rgvolume, target-gain = tag_gain + pre-amp.
            raw_tag_gain = cur_target - cur_pre
            desired_pre = max(-60.0, min(60.0, self._rg_user_pre_amp - raw_tag_gain))
            if abs(desired_pre - cur_pre) > 1e-4:
                self._rg_updating = True
                try:
                    rgvol.set_property("pre-amp", desired_pre)
                finally:
                    self._rg_updating = False

    def _reset_rg_on_null(self) -> None:
        with self._rg_lock:
            self._rg_stream_has_album = False
            self._rg_stream_has_track = False
            self._rg_updating = True
            try:
                self._rgvol.set_property("pre-amp", self._rg_user_pre_amp)
            finally:
                self._rg_updating = False

    # ------------------------------------------------------------------
    # Transport controls
    # ------------------------------------------------------------------

    def _set_status(self, new_status: PlaybackStatus) -> None:
        if new_status == self._status:
            return
        self._status = new_status
        cb = self.on_state_change
        if cb is not None and not self._closed:
            cb(new_status)

    def _clear_spectrum_queue(self) -> None:
        with self._spectrum_lock:
            self._spectrum_queue.clear()
        self._last_spectrum_mags = None
        self._last_spectrum_mono = 0.0

    def load_and_play(
        self,
        path: str,
        start_ns: int = 0,
        paused: bool = False,
    ) -> None:
        """Load ``path`` into the pipeline and start playing (or preroll paused)."""
        if self._closed:
            raise RuntimeError("AudioEngine is closed")
        if not path:
            raise ValueError("path must be non-empty")

        self.cancel_fade()
        abs_path = os.path.abspath(os.path.expanduser(path))
        uri = _path_to_uri(abs_path)
        start = max(0, int(start_ns))

        with self._state_lock:
            self._generation += 1
            self._current_path = abs_path
            self._next_queued = False
            self._gapless_pending = False
            self._queued_next_path = None
            rate = self._speed
            self._last_known_position_ns = start
            self._pending_seek_pos_ns = None
            self._pending_seek_async_done = False
            self._pending_seek_deadline = 0.0
        self._last_known_duration_ns = None

        self._clear_spectrum_queue()
        self._playbin.set_state(Gst.State.NULL)
        self._reset_rg_on_null()
        self._playbin.set_property("uri", uri)

        need_preroll_seek = start > 0 or abs(rate - 1.0) > 1e-6
        if need_preroll_seek:
            with self._state_lock:
                self._prerolling_for_seek = True
            try:
                self._playbin.set_state(Gst.State.PAUSED)
                ret, _state, _pending = self._playbin.get_state(_RELOAD_PREROLL_TIMEOUT_NS)
                if ret != Gst.StateChangeReturn.FAILURE:
                    ok_d, dur = self._playbin.query_duration(Gst.Format.TIME)
                    if ok_d and dur > 0:
                        self._last_known_duration_ns = int(dur)
                        if start > 0:
                            start = min(start, max(0, int(dur) - GST_SECOND))
                    self._mark_seek_pending(start)
                    self._playbin.seek(
                        rate,
                        Gst.Format.TIME,
                        Gst.SeekFlags.FLUSH | Gst.SeekFlags.ACCURATE,
                        Gst.SeekType.SET,
                        start,
                        Gst.SeekType.NONE,
                        0,
                    )
                    if paused:
                        self._playbin.get_state(_SEEK_RETRY_PREROLL_TIMEOUT_NS)
            finally:
                with self._state_lock:
                    self._prerolling_for_seek = False
            if ret != Gst.StateChangeReturn.FAILURE and not paused:
                self._playbin.set_state(Gst.State.PLAYING)
        else:
            self._playbin.set_state(Gst.State.PAUSED if paused else Gst.State.PLAYING)

        self._set_status(PlaybackStatus.PAUSED if paused else PlaybackStatus.PLAYING)

    def pause(self) -> None:
        """Pause playback if currently active."""
        if self._closed or self._status == PlaybackStatus.STOPPED:
            return
        self._playbin.set_state(Gst.State.PAUSED)
        self._set_status(PlaybackStatus.PAUSED)

    def resume(self) -> None:
        """Resume playback from paused state."""
        if self._closed or self.current_path is None:
            return
        self._playbin.set_state(Gst.State.PLAYING)
        self._set_status(PlaybackStatus.PLAYING)

    def toggle_pause(self, force: bool | None = None) -> bool:
        """Toggle pause (or force paused=True / playing=False).

        Returns ``True`` if the engine is now paused, ``False`` otherwise.
        """
        if self._closed:
            return False
        want_paused = (self._status != PlaybackStatus.PAUSED) if force is None else bool(force)
        if want_paused:
            self.pause()
        else:
            self.resume()
        return self._status == PlaybackStatus.PAUSED

    def stop(self) -> None:
        """Stop playback, reset pipeline to ``NULL``, and clear pending gapless state."""
        if self._closed:
            return
        self.cancel_fade()
        with self._state_lock:
            self._generation += 1
            self._next_queued = False
            self._gapless_pending = False
            self._queued_next_path = None
            self._last_known_position_ns = 0
            self._pending_seek_pos_ns = None
            self._pending_seek_async_done = False
            self._pending_seek_deadline = 0.0
        self._last_known_duration_ns = None
        self._clear_spectrum_queue()
        self._playbin.set_state(Gst.State.NULL)
        self._reset_rg_on_null()
        self._set_status(PlaybackStatus.STOPPED)

    def close(self) -> None:
        """Release GStreamer resources, signal handlers, and fade timers (idempotent)."""
        with self._state_lock:
            if self._closed or self._prerolling_for_seek:
                return
            self._closed = True
            self._generation += 1
            self._next_queued = False
            self._gapless_pending = False
            self._queued_next_path = None
            self._last_known_position_ns = 0
            self._pending_seek_pos_ns = None
            self._pending_seek_async_done = False
            self._pending_seek_deadline = 0.0

        self.cancel_fade()

        try:
            if self._bus_handler_id:
                self._bus.disconnect(self._bus_handler_id)
                self._bus_handler_id = 0
            self._bus.remove_signal_watch()
        except Exception:
            pass

        try:
            if self._atf_handler_id:
                self._playbin.disconnect(self._atf_handler_id)
                self._atf_handler_id = 0
        except Exception:
            pass

        try:
            if self._rg_notify_id:
                self._rgvol.disconnect(self._rg_notify_id)
                self._rg_notify_id = 0
        except Exception:
            pass

        try:
            rg_sink = self._rgvol.get_static_pad("sink")
            if rg_sink is not None and self._rg_probe_id:
                rg_sink.remove_probe(self._rg_probe_id)
                self._rg_probe_id = 0
        except Exception:
            pass

        self._clear_spectrum_queue()
        self._playbin.set_state(Gst.State.NULL)
        self._status = PlaybackStatus.STOPPED

    # ------------------------------------------------------------------
    # Seeking & timing
    # ------------------------------------------------------------------

    def _mark_seek_pending(self, target_ns: int) -> None:
        clamped = max(0, int(target_ns))
        with self._state_lock:
            self._last_known_position_ns = clamped
            self._pending_seek_pos_ns = clamped
            self._pending_seek_async_done = False
            self._pending_seek_deadline = time.monotonic() + _SEEK_SETTLE_TIMEOUT_SECS

    def _reset_position_tracking(self, pos_ns: int = 0) -> None:
        clamped = max(0, int(pos_ns))
        with self._state_lock:
            self._last_known_position_ns = clamped
            self._pending_seek_pos_ns = None
            self._pending_seek_async_done = False
            self._pending_seek_deadline = 0.0

    def position_ns(self) -> int:
        """Return current playback position in nanoseconds (``0`` if stopped/unknown).

        Holds the pending seek target (or last known valid position) while a
        flushing seek is in flight so UI progress bars and rapid relative seeks
        never flicker back to ``0`` during GStreamer's async flush/preroll window.
        """
        if self._closed or self._status == PlaybackStatus.STOPPED:
            return 0

        ok, pos = self._playbin.query_position(Gst.Format.TIME)
        queried = int(pos) if ok and pos >= 0 else None

        with self._state_lock:
            pending = self._pending_seek_pos_ns
            if pending is not None:
                expired = time.monotonic() >= self._pending_seek_deadline
                if queried is not None:
                    near_target = (
                        self._pending_seek_async_done
                        and abs(queried - pending) <= _SEEK_MATCH_TOLERANCE_NS
                        and (pending == 0 or queried > 0)
                    )
                    if near_target or expired:
                        self._pending_seek_pos_ns = None
                        self._pending_seek_async_done = False
                        self._last_known_position_ns = queried
                        return queried
                elif expired:
                    self._pending_seek_pos_ns = None
                    self._pending_seek_async_done = False
                    return self._last_known_position_ns
                return pending

            if queried is not None:
                self._last_known_position_ns = queried
                return queried
            return self._last_known_position_ns

    def duration_ns(self) -> int | None:
        """Return current track duration in nanoseconds, or ``None`` if unknown."""
        if self._closed or self._status == PlaybackStatus.STOPPED:
            return None
        cached = self._last_known_duration_ns
        if cached is not None:
            return cached
        ok, dur = self._playbin.query_duration(Gst.Format.TIME)
        if ok and dur > 0:
            dur_int = int(dur)
            with self._state_lock:
                if not self._next_queued:
                    self._last_known_duration_ns = dur_int
            return dur_int
        return self._last_known_duration_ns

    def _reload_current(
        self,
        path: str,
        target_ns: int,
        rate: float,
        *,
        paused: bool,
        clamp_to_dur: bool = True,
    ) -> int:
        """Cleanly reload ``path`` after ``about-to-finish`` already flipped ``uri``."""
        with self._state_lock:
            self._generation += 1
            self._current_path = path
            self._next_queued = False
            self._gapless_pending = False
            self._queued_next_path = None
            self._prerolling_for_seek = True
        self._clear_spectrum_queue()

        clamped = max(0, int(target_ns))
        ret = Gst.StateChangeReturn.FAILURE
        try:
            self._playbin.set_state(Gst.State.NULL)
            self._reset_rg_on_null()
            self._playbin.set_property("uri", _path_to_uri(path))
            self._playbin.set_state(Gst.State.PAUSED)
            ret, _state, _pending = self._playbin.get_state(_RELOAD_PREROLL_TIMEOUT_NS)

            if ret != Gst.StateChangeReturn.FAILURE:
                ok_d, dur = self._playbin.query_duration(Gst.Format.TIME)
                if ok_d and dur > 0:
                    self._last_known_duration_ns = int(dur)
                    if clamp_to_dur:
                        clamped = min(clamped, max(0, int(dur) - GST_SECOND))
                self._mark_seek_pending(clamped)
                self._playbin.seek(
                    rate,
                    Gst.Format.TIME,
                    Gst.SeekFlags.FLUSH | Gst.SeekFlags.ACCURATE,
                    Gst.SeekType.SET,
                    clamped,
                    Gst.SeekType.NONE,
                    0,
                )
                if paused:
                    self._playbin.get_state(_SEEK_RETRY_PREROLL_TIMEOUT_NS)
        finally:
            with self._state_lock:
                self._prerolling_for_seek = False
        if ret != Gst.StateChangeReturn.FAILURE and not paused:
            self._playbin.set_state(Gst.State.PLAYING)
        return clamped

    def _perform_rate_seek(self, rate: float, pos_ns: int) -> bool:
        """Execute a flushing rate-preserving seek, retrying once after preroll if needed."""
        self._clear_spectrum_queue()
        flags = Gst.SeekFlags.FLUSH | Gst.SeekFlags.ACCURATE
        ok = self._playbin.seek(
            rate,
            Gst.Format.TIME,
            flags,
            Gst.SeekType.SET,
            pos_ns,
            Gst.SeekType.NONE,
            0,
        )
        if not ok and self._status in (PlaybackStatus.PLAYING, PlaybackStatus.PAUSED):
            ret, _st, _pend = self._playbin.get_state(_SEEK_RETRY_PREROLL_TIMEOUT_NS)
            if ret != Gst.StateChangeReturn.FAILURE:
                self._clear_spectrum_queue()
                self._mark_seek_pending(pos_ns)
                ok = self._playbin.seek(
                    rate,
                    Gst.Format.TIME,
                    flags,
                    Gst.SeekType.SET,
                    pos_ns,
                    Gst.SeekType.NONE,
                    0,
                )
        return bool(ok)

    def seek(self, pos_ns: int) -> int:
        """Seek accurately to ``pos_ns`` (clamped to ``[0, max(0, dur - 1s)]``).

        Preserves ``scaletempo`` speed, safely reloads the current track if
        ``about-to-finish`` already queued the next URI, clears the spectrum
        queue, and invokes :attr:`on_seeked`.
        """
        if self._closed or self._status == PlaybackStatus.STOPPED:
            return 0

        with self._state_lock:
            need_reload = self._next_queued
            cur_path = self._current_path
            rate = self._speed

        if cur_path is None:
            return 0

        target = max(0, int(pos_ns))
        if need_reload:
            target = self._reload_current(
                cur_path,
                target,
                rate,
                paused=(self._status == PlaybackStatus.PAUSED),
                clamp_to_dur=True,
            )
        else:
            dur = self.duration_ns()
            if dur is not None and dur > 0:
                target = min(target, max(0, dur - GST_SECOND))
            with self._state_lock:
                prev_pos = self._last_known_position_ns
            self._mark_seek_pending(target)
            if not self._perform_rate_seek(rate, target):
                with self._state_lock:
                    self._pending_seek_pos_ns = None
                    self._pending_seek_async_done = False
                    self._last_known_position_ns = prev_pos

        cb = self.on_seeked
        if cb is not None and not self._closed:
            cb(target)
        return target

    # ------------------------------------------------------------------
    # Volume, mute, and smooth fade
    # ------------------------------------------------------------------

    def _apply_volume_raw(self, vol: float) -> float:
        clamped = round(max(MIN_VOLUME, min(MAX_VOLUME, vol)), 4)
        self.settings.volume = clamped
        self._playbin.set_property("volume", clamped)
        return clamped

    def set_volume(self, vol: float) -> float:
        """Set playback volume in ``[0.0, 2.0]``, cancelling any active fade."""
        v = _validate_finite_float("vol", vol)
        clamped = round(max(MIN_VOLUME, min(MAX_VOLUME, v)), 4)
        self.cancel_fade()
        self.settings.volume = clamped
        if clamped > 0.0:
            self.settings.pre_mute_volume = clamped
            if self.settings.muted:
                self.settings.muted = False
                self._playbin.set_property("mute", False)
        self._playbin.set_property("volume", clamped)
        return clamped

    def set_muted(self, muted: bool | None = None) -> bool:
        """Mute, unmute, or toggle mute (when ``muted is None``) with volume memory."""
        want_muted = (not self.settings.muted) if muted is None else bool(muted)
        if want_muted:
            if not self.settings.muted and self.settings.volume > 0.0:
                self.settings.pre_mute_volume = self.settings.volume
            self.settings.muted = True
            self._playbin.set_property("mute", True)
        else:
            self.settings.muted = False
            if self.settings.volume <= 0.0 and self.settings.pre_mute_volume > 0.0:
                self.settings.volume = self.settings.pre_mute_volume
                self._playbin.set_property("volume", self.settings.volume)
            self._playbin.set_property("mute", False)
        return self.settings.muted

    def cancel_fade(self) -> None:
        """Cancel any in-progress volume fade."""
        self._fade_gen += 1
        src_id = self._fade_source_id
        self._fade_source_id = None
        if src_id is not None:
            try:
                GLib.source_remove(src_id)
            except Exception:
                pass

    def fade_to(
        self,
        target_vol: float,
        duration_ms: int = 1000,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        """Smoothly ramp playback volume to ``target_vol`` over ``duration_ms`` ms."""
        if self._closed:
            return
        t_val = _validate_finite_float("target_vol", target_vol)
        target = round(max(MIN_VOLUME, min(MAX_VOLUME, t_val)), 4)
        dur_ms = max(0, int(duration_ms))

        self.cancel_fade()
        start_vol = 0.0 if self.settings.muted else self.settings.volume
        if self.settings.muted and target > 0.0:
            self.settings.muted = False
            self._playbin.set_property("mute", False)

        if dur_ms <= 0 or abs(target - start_vol) < 1e-5:
            self._apply_volume_raw(target)
            if target > 0.0:
                self.settings.pre_mute_volume = target
            if on_done is not None and not self._closed:
                on_done()
            return

        gen = self._fade_gen
        t0 = time.monotonic()
        dur_s = dur_ms / 1000.0

        def _tick() -> bool:
            if self._closed or gen != self._fade_gen:
                return False
            frac = min(1.0, (time.monotonic() - t0) / dur_s)
            cur = start_vol + (target - start_vol) * frac
            self._apply_volume_raw(cur)
            if frac >= 1.0:
                self._fade_source_id = None
                if target > 0.0:
                    self.settings.pre_mute_volume = target
                if on_done is not None and not self._closed:
                    on_done()
                return False
            return True

        self._fade_source_id = GLib.timeout_add(_FADE_STEP_MS, _tick)

    # ------------------------------------------------------------------
    # DSP controls: speed, balance, ReplayGain, 10-band EQ
    # ------------------------------------------------------------------

    def set_speed(self, rate: float) -> float:
        """Set pitch-corrected playback speed (clamped to ``[0.25, 4.0]``)."""
        r = _validate_finite_float("rate", rate)
        clamped = round(max(MIN_SPEED, min(MAX_SPEED, r)), 4)

        with self._state_lock:
            self._speed = clamped
            need_reload = self._next_queued
            cur_path = self._current_path
        self.settings.speed = clamped

        if (
            not self._closed
            and cur_path is not None
            and self._status in (PlaybackStatus.PLAYING, PlaybackStatus.PAUSED)
        ):
            pos = self.position_ns()
            if need_reload:
                self._reload_current(
                    cur_path,
                    pos,
                    clamped,
                    paused=(self._status == PlaybackStatus.PAUSED),
                    clamp_to_dur=True,
                )
            else:
                self._mark_seek_pending(pos)
                if not self._perform_rate_seek(clamped, pos):
                    with self._state_lock:
                        self._pending_seek_pos_ns = None
                        self._pending_seek_async_done = False

        return clamped

    def set_balance(self, pan: float) -> float:
        """Set stereo panorama balance in ``[-1.0, 1.0]`` (left..center..right)."""
        p = _validate_finite_float("pan", pan)
        clamped = round(max(MIN_BALANCE, min(MAX_BALANCE, p)), 4)
        if clamped == 0.0:
            clamped = 0.0
        self.settings.balance = clamped
        self._panorama.set_property("panorama", clamped)
        return clamped

    def set_replay_gain(self, enabled: bool) -> bool:
        """Enable or bypass ReplayGain live without interrupting playback."""
        enabled_b = bool(enabled)
        with self._rg_lock:
            self._rg_enabled = enabled_b
            self.settings.replay_gain = enabled_b
            self._rglim.set_property("enabled", enabled_b)
            self._rg_updating = True
            try:
                if enabled_b:
                    self._rgvol.set_property("pre-amp", self._rg_user_pre_amp)
                else:
                    cur_target = float(self._rgvol.get_property("target-gain"))
                    cur_pre = float(self._rgvol.get_property("pre-amp"))
                    raw_tag_gain = cur_target - cur_pre
                    desired_pre = max(-60.0, min(60.0, self._rg_user_pre_amp - raw_tag_gain))
                    self._rgvol.set_property("pre-amp", desired_pre)
            finally:
                self._rg_updating = False
        return enabled_b

    def set_rg_album_mode(self, album_mode: bool) -> bool:
        """Switch ``rgvolume`` between album-gain and track-gain preference."""
        val = bool(album_mode)
        with self._rg_lock:
            self._rgvol.set_property("album-mode", val)
        return val

    def _apply_eq_hardware(self) -> None:
        enabled = self.settings.eq_enabled
        bands = self.settings.eq_bands
        eq_set = self._eq.set_property
        if enabled:
            for prop_name, gain in zip(_EQ_BAND_PROPS, bands):
                eq_set(prop_name, gain)
        else:
            for prop_name in _EQ_BAND_PROPS:
                eq_set(prop_name, 0.0)

    def get_eq_band_hardware(self, band_idx: int) -> float:
        """Read the active gain (dB) currently applied to ``equalizer-10bands``."""
        if isinstance(band_idx, bool) or not 0 <= int(band_idx) < EQ_BAND_COUNT:
            raise ValueError(f"EQ band index out of range (0-{EQ_BAND_COUNT - 1}): {band_idx!r}")
        return float(self._eq.get_property(_EQ_BAND_PROPS[int(band_idx)]))

    def set_eq_enabled(self, enabled: bool) -> bool:
        """Enable or bypass the 10-band equalizer while preserving band values."""
        enabled_b = bool(enabled)
        self.settings.eq_enabled = enabled_b
        self._apply_eq_hardware()
        return enabled_b

    def set_eq_band(self, band_idx: int, gain_db: float) -> float:
        """Set a single EQ band ``0..9`` gain in dB (clamped to ``[-24.0, +12.0]``)."""
        if isinstance(band_idx, bool) or not isinstance(band_idx, int):
            raise ValueError(f"EQ band index must be an int 0-{EQ_BAND_COUNT - 1}, got {band_idx!r}")
        if not 0 <= band_idx < EQ_BAND_COUNT:
            raise ValueError(f"EQ band index out of range (0-{EQ_BAND_COUNT - 1}): {band_idx}")
        clamped = _clamp_eq_db(gain_db)
        self.settings.eq_bands[band_idx] = clamped
        self.settings.eq_preset = "custom"
        if self.settings.eq_enabled:
            self._eq.set_property(_EQ_BAND_PROPS[band_idx], clamped)
        return clamped

    def set_eq_bands(
        self,
        bands: Sequence[float],
        *,
        preset_name: str = "custom",
    ) -> list[float]:
        """Set all 10 EQ band gains (in dB) at once."""
        if isinstance(bands, (str, bytes)):
            raise ValueError(f"Expected a sequence of {EQ_BAND_COUNT} numeric EQ gains, got {type(bands).__name__}")
        if len(bands) != EQ_BAND_COUNT:
            raise ValueError(f"Expected exactly {EQ_BAND_COUNT} EQ bands, got {len(bands)}")
        clamped = [_clamp_eq_db(v) for v in bands]
        self.settings.eq_bands = clamped
        self.settings.eq_preset = preset_name
        self._apply_eq_hardware()
        return list(clamped)

    def apply_eq_preset(
        self,
        name: str,
        extra_presets: Mapping[str, EqPreset] | None = None,
    ) -> EqPreset:
        """Apply a named EQ preset from ``extra_presets`` or :data:`BUILTIN_EQ_PRESETS`."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Unknown EQ preset: {name!r}")
        key = name.strip().lower()
        preset: EqPreset | None = None
        if extra_presets is not None:
            for k, v in extra_presets.items():
                if k.strip().lower() == key:
                    preset = v
                    break
        if preset is None:
            preset = BUILTIN_EQ_PRESETS.get(key)
        if preset is None:
            raise ValueError(f"Unknown EQ preset: {name!r}")

        self.settings.eq_bands = list(preset.bands)
        self.settings.eq_preset = preset.name
        self._apply_eq_hardware()
        return preset

    def reset_eq(self) -> EqPreset:
        """Reset all 10 EQ bands to the built-in ``flat`` preset."""
        return self.apply_eq_preset("flat")

    # ------------------------------------------------------------------
    # A-B Loop
    # ------------------------------------------------------------------

    def check_ab_loop(self) -> bool:
        """Wrap playback back to ``loop.start_ns`` if ``position >= loop.end_ns``.

        Intended to be called periodically on the main UI/controller tick.
        """
        if self._closed or self._status != PlaybackStatus.PLAYING or not self.loop.active:
            return False
        assert self.loop.start_ns is not None and self.loop.end_ns is not None
        pos = self.position_ns()
        if pos >= self.loop.end_ns:
            self.seek(self.loop.start_ns)
            return True
        return False

    # ------------------------------------------------------------------
    # Real-time A/V-synced spectrum sampling
    # ------------------------------------------------------------------

    def sample_spectrum(
        self,
        num_bars: int = 32,
    ) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        """Sample the A/V-synced spectrum analyzer for ``num_bars`` bars.

        Only queries pipeline clock running-time when ``PLAYING``; smoothly decays
        bars, peaks, and VU meter when ``PAUSED`` or ``STOPPED``.
        """
        if self._closed or self._status != PlaybackStatus.PLAYING:
            return self.spectrum.decay(num_bars)

        now_rt: int | None = None
        clock = self._playbin.get_clock()
        base_time = self._playbin.get_base_time()
        if clock is not None and base_time != Gst.CLOCK_TIME_NONE:
            now_time = clock.get_time()
            if now_time != Gst.CLOCK_TIME_NONE and now_time >= base_time:
                now_rt = int(now_time - base_time)

        chosen: list[float] | None = None
        with self._spectrum_lock:
            q = self._spectrum_queue
            if q:
                if now_rt is None:
                    chosen = q.popleft()[1]
                else:
                    while q and q[0][0] <= now_rt:
                        chosen = q.popleft()[1]
                    if chosen is None and len(q) >= (q.maxlen or _SPECTRUM_QUEUE_MAXLEN):
                        # Fallback for unsynced sinks (e.g. fakesink sync=false)
                        chosen = q.popleft()[1]

        if chosen is not None:
            self._last_spectrum_mags = chosen
            self._last_spectrum_mono = time.monotonic()
            return self.spectrum.process(chosen, num_bars)

        if self._last_spectrum_mags is not None:
            if (time.monotonic() - self._last_spectrum_mono) < _SPECTRUM_HOLD_SECS:
                return self.spectrum.process(self._last_spectrum_mags, num_bars)
            self._last_spectrum_mags = None

        return self.spectrum.decay(num_bars)

    # ------------------------------------------------------------------
    # GStreamer signal & bus handlers
    # ------------------------------------------------------------------

    def _on_about_to_finish(self, playbin: Gst.Element) -> None:
        """Streaming-thread handler that synchronously sets next URI for gapless."""
        with self._state_lock:
            if self._closed or self._prerolling_for_seek:
                return
        # Never pre-queue a different track while an A-B loop is active
        if self.loop.active:
            return

        cb = self.on_about_to_finish
        if cb is None:
            return
        try:
            next_path = cb()
        except Exception:
            return

        if not next_path:
            return

        abs_next = os.path.abspath(os.path.expanduser(next_path))
        try:
            next_uri = _path_to_uri(abs_next)
        except Exception:
            return

        with self._state_lock:
            if self._closed or self._prerolling_for_seek:
                return
            self._next_queued = True
            self._gapless_pending = True
            self._queued_next_path = abs_next

        # Must be called synchronously on the streaming thread for gapless transition
        playbin.set_property("uri", next_uri)

    def _reapply_speed_after_gapless(self, gen: int, speed: float) -> bool:
        """Main-loop idle callback to re-apply non-1.0 playback speed at pos=0."""
        with self._state_lock:
            if self._closed or gen != self._generation:
                return False
            if self._next_queued:
                return False
            cur_speed = self._speed
        if (
            self._status in (PlaybackStatus.PLAYING, PlaybackStatus.PAUSED)
            and abs(cur_speed - 1.0) > 1e-6
        ):
            # Explicitly seek to 0 (never query_position(), which can still report track 1 end)
            self._mark_seek_pending(0)
            self._perform_rate_seek(cur_speed, 0)
        return False

    def _extract_live_tags(self, taglist: Gst.TagList) -> dict[str, Any]:
        tags: dict[str, Any] = {}

        for key, gst_tag in (
            ("title", Gst.TAG_TITLE),
            ("artist", Gst.TAG_ARTIST),
            ("album", Gst.TAG_ALBUM),
            ("album_artist", Gst.TAG_ALBUM_ARTIST),
            ("genre", Gst.TAG_GENRE),
        ):
            ok, val = taglist.get_string(gst_tag)
            if ok and val:
                tags[key] = val

        ok_codec, codec = taglist.get_string(Gst.TAG_AUDIO_CODEC)
        if not ok_codec or not codec:
            ok_codec, codec = taglist.get_string(Gst.TAG_CODEC)
        if ok_codec and codec:
            tags["codec"] = codec

        ok_br, br = taglist.get_uint(Gst.TAG_BITRATE)
        if not ok_br or br == 0:
            ok_br, br = taglist.get_uint(Gst.TAG_NOMINAL_BITRATE)
        if ok_br and br > 0:
            tags["bitrate"] = max(1, int(br) // 1000) if br >= 1000 else int(br)

        ok_tr, tr = taglist.get_uint(Gst.TAG_TRACK_NUMBER)
        if ok_tr and tr > 0:
            tags["track_number"] = int(tr)

        # Read negotiated stream sample_rate / channels from audio-filter sink caps
        sink_pad = self._conv_in.get_static_pad("sink")
        if sink_pad is not None:
            caps = sink_pad.get_current_caps()
            if caps is not None and caps.get_size() > 0:
                st = caps.get_structure(0)
                ok_sr, sr = st.get_int("rate")
                if ok_sr and sr > 0:
                    tags["sample_rate"] = int(sr)
                    self.spectrum.sample_rate = float(sr)
                ok_ch, ch = st.get_int("channels")
                if ok_ch and ch > 0:
                    tags["channels"] = int(ch)

        return tags

    def _on_bus_message(self, _bus: Gst.Bus, msg: Gst.Message) -> bool:
        if self._closed:
            return True

        mtype = msg.type

        if mtype == Gst.MessageType.ELEMENT:
            struct = msg.get_structure()
            if struct is not None and struct.get_name() == "spectrum":
                mags = _parse_spectrum_magnitudes(struct)
                if mags is not None:
                    ok_rt, rt = struct.get_clock_time("running-time")
                    running_time = (
                        int(rt) if (ok_rt and rt != Gst.CLOCK_TIME_NONE) else 0
                    )
                    with self._spectrum_lock:
                        q = self._spectrum_queue
                        # Flushing seeks reset GStreamer running-time to 0; evict any
                        # stale pre-flush messages that arrived later on the bus so
                        # they cannot head-of-line block post-seek A/V sync.
                        if q and running_time + 5_000_000 < q[-1][0]:
                            q.clear()
                        q.append((running_time, mags))
            return True

        if mtype == Gst.MessageType.STREAM_START:
            was_gapless = False
            speed = 1.0
            gen = 0
            with self._state_lock:
                if self._gapless_pending:
                    was_gapless = True
                    self._gapless_pending = False
                    self._next_queued = False
                    if self._queued_next_path is not None:
                        self._current_path = self._queued_next_path
                        self._queued_next_path = None
                    speed = self._speed
                    gen = self._generation
            if was_gapless:
                # Do NOT clear _spectrum_queue on gapless STREAM_START!
                self._last_known_duration_ns = None
                self._reset_position_tracking(0)
                self._consecutive_errors = 0
                if abs(speed - 1.0) > 1e-6:
                    GLib.idle_add(self._reapply_speed_after_gapless, gen, speed)
                cb = self.on_gapless_advance
                if cb is not None and not self._closed:
                    cb()
            return True

        if mtype == Gst.MessageType.DURATION_CHANGED:
            with self._state_lock:
                if not self._next_queued:
                    self._last_known_duration_ns = None
            return True

        if mtype == Gst.MessageType.ASYNC_DONE:
            if msg.src == self._playbin:
                with self._state_lock:
                    if self._pending_seek_pos_ns is not None:
                        self._pending_seek_async_done = True
            return True

        if mtype == Gst.MessageType.STATE_CHANGED:
            if msg.src == self._playbin:
                _old, new_state, _pending = msg.parse_state_changed()
                if new_state == Gst.State.PLAYING:
                    self._consecutive_errors = 0
            return True

        if mtype == Gst.MessageType.TAG:
            cb = self.on_tags
            if cb is not None:
                tl = msg.parse_tag()
                if tl is not None:
                    extracted = self._extract_live_tags(tl)
                    if extracted and not self._closed:
                        cb(extracted)
            return True

        if mtype == Gst.MessageType.EOS:
            if self._status == PlaybackStatus.STOPPED:
                return True
            with self._state_lock:
                self._next_queued = False
                self._gapless_pending = False
                self._queued_next_path = None
            cb = self.on_eos
            if cb is not None and not self._closed:
                cb()
            return True

        if mtype == Gst.MessageType.ERROR:
            if self._status == PlaybackStatus.STOPPED:
                return True
            err, _debug = msg.parse_error()
            err_msg = err.message if err is not None else "GStreamer playback error"
            with self._state_lock:
                failing_path = (
                    self._queued_next_path
                    if self._gapless_pending and self._queued_next_path is not None
                    else self._current_path
                )
                self._next_queued = False
                self._gapless_pending = False
                self._queued_next_path = None
                self._generation += 1
                self._last_known_position_ns = 0
                self._pending_seek_pos_ns = None
                self._pending_seek_async_done = False
                self._pending_seek_deadline = 0.0
            self._consecutive_errors += 1
            self._clear_spectrum_queue()
            self._playbin.set_state(Gst.State.NULL)
            self._reset_rg_on_null()
            self._set_status(PlaybackStatus.STOPPED)
            cb = self.on_error
            if cb is not None and not self._closed:
                cb(err_msg, failing_path or "")
            return True

        return True
