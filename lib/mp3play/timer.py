"""Sleep timer controller supporting time-based and track-count countdowns."""

from __future__ import annotations

import math
import time

from .models import SleepTimerState

__all__ = [
    "VALID_TIMER_ACTIONS",
    "SleepTimer",
]

VALID_TIMER_ACTIONS: tuple[str, ...] = ("pause", "quit")
_INF: float = float("inf")
_NEG_INF: float = float("-inf")
_MONOTONIC = time.monotonic


def _validate_action(action: str) -> str:
    if not isinstance(action, str):
        raise ValueError(f"sleep timer action must be one of {VALID_TIMER_ACTIONS}, got {action!r}")
    norm = action.strip().lower()
    if norm not in VALID_TIMER_ACTIONS:
        raise ValueError(f"sleep timer action must be one of {VALID_TIMER_ACTIONS}, got {action!r}")
    return norm


def _validate_positive_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number, got bool: {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}") from exc
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return f


def _validate_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite number, got bool: {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return f


def _resolve_monotonic(now_monotonic: float | None) -> float:
    if now_monotonic is None:
        return time.monotonic()
    if isinstance(now_monotonic, bool):
        raise ValueError(f"now_monotonic must be finite, got bool: {now_monotonic!r}")
    try:
        now = float(now_monotonic)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"now_monotonic must be finite, got {now_monotonic!r}") from exc
    if not math.isfinite(now):
        raise ValueError(f"now_monotonic must be finite, got {now_monotonic!r}")
    return now


class SleepTimer:
    """Manages countdown sleep timers (wall-clock monotonic seconds or track counts).

    For time-based timers, :meth:`poll` should be invoked periodically on the
    main tick loop:
      - Returns ``"fade"`` **once** when entering the fade-out window
        (``0 < remaining <= fade_out_secs`` and ``fade_out_secs > 0``).
      - Returns ``"trigger"`` once when the countdown reaches zero (and
        automatically deactivates the timer).
      - Returns ``None`` otherwise.

    For track-count timers, :meth:`on_track_finished` should be called whenever
    a track ends; it decrements the counter and returns ``True`` when the final
    allowed track finishes (deactivating the timer).
    """

    __slots__ = (
        "state",
        "_fade_triggered",
        "_last_fmt_secs",
        "_last_fmt_str",
        "_last_fmt_tracks",
        "_last_fmt_tracks_str",
    )

    def __init__(self) -> None:
        self.state: SleepTimerState = SleepTimerState()
        self._fade_triggered: bool = False
        self._last_fmt_secs: int = -1
        self._last_fmt_str: str = ""
        self._last_fmt_tracks: int = -1
        self._last_fmt_tracks_str: str = ""

    @property
    def active(self) -> bool:
        """Whether a sleep timer is currently running."""
        return self.state.active

    @property
    def mode(self) -> str:
        """Current timer mode: ``"time"`` or ``"tracks"``."""
        return self.state.mode

    @property
    def action(self) -> str:
        """Action to execute when the timer expires: ``"pause"`` or ``"quit"``."""
        return self.state.action

    @property
    def fade_triggered(self) -> bool:
        """Whether the fade-out window event has already been emitted."""
        return self._fade_triggered

    def snapshot(self) -> SleepTimerState:
        """Return a detached copy of the current :class:`SleepTimerState`."""
        return self.state.copy()

    def start_seconds(
        self,
        secs: float,
        action: str = "pause",
        fade_secs: float = 5.0,
        *,
        now_monotonic: float | None = None,
    ) -> SleepTimerState:
        """Start (or replace) a time-based sleep timer for ``secs`` seconds."""
        duration = _validate_positive_float("secs", secs)
        norm_action = _validate_action(action)
        fade = _validate_non_negative_float("fade_secs", fade_secs)
        now = _resolve_monotonic(now_monotonic)

        self.state.active = True
        self.state.mode = "time"
        self.state.end_monotonic = now + duration
        self.state.remaining_tracks = 0
        self.state.action = norm_action
        self.state.fade_out_secs = min(fade, duration)
        self._fade_triggered = False
        return self.state.copy()

    def start_tracks(
        self,
        count: int,
        action: str = "pause",
        fade_secs: float = 5.0,
    ) -> SleepTimerState:
        """Start (or replace) a track-count sleep timer for ``count`` tracks."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be a positive integer >= 1, got {count!r}")
        norm_action = _validate_action(action)
        fade = _validate_non_negative_float("fade_secs", fade_secs)

        self.state.active = True
        self.state.mode = "tracks"
        self.state.end_monotonic = 0.0
        self.state.remaining_tracks = count
        self.state.action = norm_action
        self.state.fade_out_secs = fade
        self._fade_triggered = False
        return self.state.copy()

    def cancel(self) -> None:
        """Cancel any active sleep timer and reset countdown state."""
        self.state.active = False
        self.state.end_monotonic = 0.0
        self.state.remaining_tracks = 0
        self._fade_triggered = False

    def on_track_finished(self) -> bool:
        """Decrement a track-count timer; return ``True`` if it just expired."""
        if not self.state.active or self.state.mode != "tracks":
            return False
        self.state.remaining_tracks = max(0, self.state.remaining_tracks - 1)
        if self.state.remaining_tracks <= 0:
            self.state.active = False
            self._fade_triggered = False
            return True
        return False

    def poll(self, now_monotonic: float | None = None) -> str | None:
        """Advance a time-based sleep timer.

        Returns:
          - ``"fade"`` once when entering the fade-out window.
          - ``"trigger"`` once when the timer expires (deactivating it).
          - ``None`` when inactive, track-based, or still counting down.
        """
        st = self.state
        if not st.active or st.mode != "time":
            return None

        if now_monotonic is None:
            now = _MONOTONIC()
        elif type(now_monotonic) is float:
            if now_monotonic != now_monotonic or now_monotonic == _INF or now_monotonic == _NEG_INF:
                raise ValueError(f"now_monotonic must be finite, got {now_monotonic!r}")
            now = now_monotonic
        else:
            now = _resolve_monotonic(now_monotonic)

        rem = st.end_monotonic - now
        if rem <= 0.0:
            st.active = False
            st.end_monotonic = 0.0
            self._fade_triggered = False
            return "trigger"

        fade_secs = st.fade_out_secs
        if fade_secs > 0.0 and rem <= fade_secs and not self._fade_triggered:
            self._fade_triggered = True
            return "fade"

        return None

    def remaining_seconds(self, now_monotonic: float | None = None) -> float:
        """Return remaining seconds for an active time-based timer, else ``0.0``."""
        st = self.state
        if not st.active or st.mode != "time":
            return 0.0
        cur = _MONOTONIC() if now_monotonic is None else now_monotonic
        rem = st.end_monotonic - cur
        return rem if rem > 0.0 else 0.0

    def fade_duration_ms(self, now_monotonic: float | None = None) -> int:
        """Return the effective fade duration in milliseconds for the current timer."""
        st = self.state
        if not st.active or st.fade_out_secs <= 0.0:
            return 0
        if st.mode == "time":
            rem = self.remaining_seconds(now_monotonic)
            secs = st.fade_out_secs if st.fade_out_secs < rem else rem
        else:
            secs = st.fade_out_secs
        return max(0, round(secs * 1000.0))

    def format_remaining(self, now_monotonic: float | None = None) -> str:
        """Format the remaining countdown for status-bar display (empty when inactive)."""
        st = self.state
        if not st.active:
            return ""
        if st.mode == "tracks":
            n = st.remaining_tracks
            if n == 1:
                return "1 track"
            if n == self._last_fmt_tracks:
                return self._last_fmt_tracks_str
            formatted = f"{n} tracks"
            self._last_fmt_tracks = n
            self._last_fmt_tracks_str = formatted
            return formatted

        cur = _MONOTONIC() if now_monotonic is None else now_monotonic
        rem = st.end_monotonic - cur
        if not (rem > 0.0):
            total_s = 0
        else:
            ti = int(rem)
            total_s = ti if rem == ti else ti + 1

        if total_s == self._last_fmt_secs:
            return self._last_fmt_str

        h, tail = divmod(total_s, 3600)
        m, s = divmod(tail, 60)
        formatted = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
        self._last_fmt_secs = total_s
        self._last_fmt_str = formatted
        return formatted
