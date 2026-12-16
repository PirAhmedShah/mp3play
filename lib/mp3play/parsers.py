"""Pure-Python command parsers and display formatters for mp3play.

Preserves full compatibility with original mp3play time, volume, seek,
count, bool, and track syntax while adding rich extensions (speed, balance,
repeat modes, sleep timer durations, 10-band EQ specs, audio formatters).
Does not import GStreamer.
"""

from __future__ import annotations

import math
import re

from .models import (
    EQ_BAND_COUNT,
    EQ_BAND_FREQS,
    EQ_MAX_DB,
    EQ_MIN_DB,
    RepeatMode,
)

__all__ = [
    "GST_SECOND",
    "GST_MSECOND",
    "format_time",
    "parse_time",
    "parse_seek",
    "parse_volume",
    "parse_speed",
    "parse_balance",
    "parse_bool",
    "parse_repeat",
    "parse_count",
    "parse_track_target",
    "parse_duration_spec",
    "parse_eq_band_spec",
    "format_bitrate",
    "format_sample_rate",
    "format_filesize",
]

GST_SECOND: int = 1_000_000_000
GST_MSECOND: int = 1_000_000

_UNSIGNED_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)?|\.\d+)$", re.ASCII)
_SIGNED_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$", re.ASCII)

_TIME_UNIT_RE = re.compile(
    r"^(?:(?P<h>\d+(?:\.\d+)?)h)?"
    r"(?:(?P<m>\d+(?:\.\d+)?)m(?!s))?"
    r"(?:(?P<s>\d+(?:\.\d+)?)s)?"
    r"(?:(?P<ms>\d+(?:\.\d+)?)ms)?$",
    re.ASCII,
)

_DURATION_UNIT_RE = re.compile(
    r"^(?:(?P<h>\d+(?:\.\d+)?)(?:hours?|hrs?|h))?"
    r"(?:(?P<m>\d+(?:\.\d+)?)(?:minutes?|mins?|m(?!s)))?"
    r"(?:(?P<s>\d+(?:\.\d+)?)(?:seconds?|secs?|s))?"
    r"(?:(?P<ms>\d+(?:\.\d+)?)(?:milliseconds?|msecs?|ms))?$",
    re.ASCII,
)

_EQ_FREQ_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(khz|k|hz)?$", re.ASCII)


def _is_ascii_digits(s: str) -> bool:
    return bool(s) and s.isascii() and s.isdigit()


def _secs_to_ns(secs: float, spec: str) -> int:
    if not math.isfinite(secs):
        raise ValueError(f"bad time: {spec}")
    ns_float = secs * GST_SECOND
    if not math.isfinite(ns_float):
        raise ValueError(f"time out of range: {spec}")
    return round(ns_float)


def _parse_finite_float(s: str, err_msg: str, *, allow_sign: bool = True) -> float:
    pattern = _SIGNED_NUM_RE if allow_sign else _UNSIGNED_NUM_RE
    if not pattern.fullmatch(s):
        raise ValueError(err_msg)
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(err_msg)
    return val


def format_time(ns: int | None, show_ms: bool = False) -> str:
    """Format nanoseconds as ``--:--``, ``m:ss``, or ``h:mm:ss`` (with optional ``.mmm``)."""
    if ns is None or ns < 0:
        return "--:--"
    total_ms = int(ns // GST_MSECOND)
    total_s, ms = divmod(total_ms, 1000)
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    base = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    return f"{base}.{ms:03d}" if show_ms else base


def parse_time(spec: str) -> int:
    """Parse a non-negative time specification into nanoseconds.

    Supported formats:
      - Colon notation: ``12:30``, ``1:02:03``, ``12:30.5``
      - Unit notation: ``45m``, ``1h2m3s``, ``90s``, ``500ms``, ``1m500ms``
      - Plain seconds: ``90``, ``12.5``
    """
    s = spec.strip().replace(" ", "").lower()
    if not s:
        raise ValueError("empty time")

    if ":" in s:
        parts = s.split(":")
        if len(parts) > 3 or any(not _UNSIGNED_NUM_RE.fullmatch(p) for p in parts):
            raise ValueError(f"bad time: {spec}")
        secs = 0.0
        for p in parts:
            secs = secs * 60.0 + float(p)
        return _secs_to_ns(secs, spec)

    m = _TIME_UNIT_RE.fullmatch(s)
    if m and any(v is not None for v in m.groupdict().values()):
        h = float(m.group("h")) if m.group("h") is not None else 0.0
        mn = float(m.group("m")) if m.group("m") is not None else 0.0
        sec = float(m.group("s")) if m.group("s") is not None else 0.0
        ms = float(m.group("ms")) if m.group("ms") is not None else 0.0
        total_secs = h * 3600.0 + mn * 60.0 + sec + ms / 1000.0
        return _secs_to_ns(total_secs, spec)

    if _UNSIGNED_NUM_RE.fullmatch(s):
        secs = float(s)
        return _secs_to_ns(secs, spec)

    raise ValueError(f"bad time: {spec}")


def parse_seek(spec: str, current_ns: int, duration_ns: int | None) -> int:
    """Resolve a seek specification into a target position in nanoseconds.

    Supports:
      - Percentage (absolute or relative): ``50%``, ``+10%``, ``-10%``
      - Relative time: ``+30``, ``-15``, ``+1:00``, ``-500ms``
      - Absolute time: ``12:30``, ``1:02:03``, ``90``, ``45m``

    Results are clamped to ``[0, duration_ns]`` when duration is known,
    or ``[0, inf)`` when duration is unknown.
    """
    s = spec.strip()
    if not s:
        raise ValueError("empty seek target")

    if s.endswith("%"):
        if duration_ns is None or duration_ns <= 0:
            raise ValueError("duration unknown")
        body = s[:-1].strip()
        if not body:
            raise ValueError(f"bad percent: {spec}")
        if body[0] in "+-":
            pct = _parse_finite_float(body, f"bad percent: {spec}", allow_sign=True)
            delta_float = duration_ns * (pct / 100.0)
            if not math.isfinite(delta_float):
                raise ValueError(f"percent out of range: {spec}")
            target = current_ns + round(delta_float)
        else:
            pct = _parse_finite_float(body, f"bad percent: {spec}", allow_sign=False)
            pct = max(0.0, min(100.0, pct))
            target = round(duration_ns * (pct / 100.0))
    elif s[0] in "+-":
        sign = -1 if s[0] == "-" else 1
        delta = parse_time(s[1:])
        target = current_ns + sign * delta
    else:
        target = parse_time(s)

    target = max(0, int(target))
    if duration_ns is not None and duration_ns > 0:
        target = min(target, duration_ns)
    return target


def parse_volume(arg: str, current: float = 1.0) -> tuple[float | None, bool | None]:
    """Parse a volume argument into ``(new_volume, mute_override)``.

    Return convention:
      - ``(None, True)``  -> mute (preserve current volume)
      - ``(None, False)`` -> unmute (restore current volume)
      - ``(None, None)``  -> toggle mute state
      - ``(vol, False)``  -> set volume to ``vol`` (clamped 0.0..2.0) and unmute

    Supports: ``mute``, ``unmute``, ``toggle``, ``max``, ``normal``/``reset``,
    absolute percentages/values (``40``, ``40%``, ``0.4``, ``1.5``, ``2%``),
    and relative deltas (``+10``, ``-5%``, ``+0.1``).
    """
    a = arg.strip().lower()
    if not a:
        raise ValueError("empty volume")

    if a in ("mute", "m", "off"):
        return (None, True)
    if a in ("unmute", "on"):
        return (None, False)
    if a == "toggle":
        return (None, None)
    if a == "max":
        return (2.0, False)
    if a in ("default", "normal", "reset"):
        return (1.0, False)

    has_pct = a.endswith("%")
    num_str = a[:-1].strip() if has_pct else a
    if not num_str:
        raise ValueError(f"bad volume: {arg}")

    if num_str[0] in "+-":
        delta = _parse_finite_float(num_str, f"bad volume: {arg}", allow_sign=True)
        if has_pct or abs(delta) >= 1.0:
            delta /= 100.0
        vol = round(max(0.0, min(2.0, current + delta)), 4)
        return (vol, False)

    val = _parse_finite_float(num_str, f"bad volume: {arg}", allow_sign=False)
    if has_pct or val > 2.0:
        val /= 100.0
    vol = round(max(0.0, min(2.0, val)), 4)
    return (vol, False)


def parse_speed(arg: str, current: float = 1.0) -> float:
    """Parse playback speed into a float clamped to ``[0.25, 4.0]``.

    Supports: ``normal``/``reset``/``1x``, ``1.5``, ``1.5x``, ``150%``,
    and relative deltas ``+0.25``, ``-0.1``, ``+25%``, ``-10%``.
    """
    a = arg.strip().lower()
    if not a:
        raise ValueError("empty speed")

    if a in ("normal", "reset", "default", "1x"):
        return 1.0

    has_pct = a.endswith("%")
    if has_pct:
        num_str = a[:-1].strip()
    elif a.endswith("x"):
        num_str = a[:-1].strip()
    else:
        num_str = a

    if not num_str:
        raise ValueError(f"bad speed: {arg}")

    if num_str[0] in "+-":
        delta = _parse_finite_float(num_str, f"bad speed: {arg}", allow_sign=True)
        if has_pct:
            delta /= 100.0
        val = current + delta
    else:
        val = _parse_finite_float(num_str, f"bad speed: {arg}", allow_sign=False)
        if has_pct:
            val /= 100.0

    return round(max(0.25, min(4.0, val)), 4)


def parse_balance(arg: str, current: float = 0.0) -> float:
    """Parse stereo balance into a float clamped to ``[-1.0, 1.0]``.

    Supports:
      - Keywords: ``center``/``c``/``reset`` (0.0), ``left``/``l`` (-1.0), ``right``/``r`` (1.0)
      - Absolute signed values or percentages: ``0``, ``-1``, ``1``, ``-0.5``, ``+0.2``, ``-50%``, ``50%``
      - Explicit relative adjustments: ``+=0.2``, ``-=0.1``, ``+=20%``, ``-=20%``
    """
    a = arg.strip().lower()
    if not a:
        raise ValueError("empty balance")

    if a in ("center", "centre", "c", "reset", "normal"):
        return 0.0
    if a in ("left", "l"):
        return -1.0
    if a in ("right", "r"):
        return 1.0

    if a.startswith("+=") or a.startswith("-="):
        sign = 1.0 if a.startswith("+=") else -1.0
        rest = a[2:].strip()
        has_pct = rest.endswith("%")
        num_str = rest[:-1].strip() if has_pct else rest
        delta = _parse_finite_float(num_str, f"bad balance: {arg}", allow_sign=False)
        if has_pct:
            delta /= 100.0
        val = current + sign * delta
    else:
        has_pct = a.endswith("%")
        num_str = a[:-1].strip() if has_pct else a
        val = _parse_finite_float(num_str, f"bad balance: {arg}", allow_sign=True)
        if has_pct:
            val /= 100.0

    clamped = round(max(-1.0, min(1.0, val)), 4)
    return 0.0 if clamped == 0.0 else clamped


def parse_bool(arg: str) -> bool | None:
    """Parse an optional boolean toggle argument.

    Returns ``None`` on empty input (meaning toggle), ``True`` on
    ``on/1/yes/true``, ``False`` on ``off/0/no/false``, else raises ``ValueError``.
    """
    a = arg.strip().lower()
    if not a:
        return None
    if a in ("on", "1", "yes", "true", "y", "enable", "enabled"):
        return True
    if a in ("off", "0", "no", "false", "n", "disable", "disabled"):
        return False
    raise ValueError(f"expected on/off, got {arg}")


def parse_repeat(arg: str, current: RepeatMode) -> RepeatMode:
    """Parse a repeat mode argument (``off``, ``all``/``on``, ``one``/``1``, ``toggle``/empty)."""
    a = arg.strip().lower()
    if not a or a in ("toggle", "next"):
        return current.next_mode()
    if a in ("off", "none", "0", "no", "false"):
        return RepeatMode.OFF
    if a in ("all", "on", "yes", "true", "playlist", "list"):
        return RepeatMode.ALL
    if a in ("one", "1", "single", "track"):
        return RepeatMode.ONE
    raise ValueError(f"expected off/all/one, got {arg}")


def parse_count(arg: str) -> int:
    """Parse an optional positive integer count (empty -> 1)."""
    a = arg.strip()
    if not a:
        return 1
    if not _is_ascii_digits(a):
        raise ValueError(f"bad count: {arg}")
    return max(1, int(a))


def parse_track_target(arg: str, current_idx: int, total: int) -> int:
    """Parse a 1-based absolute or ``+n``/``-n`` relative track target into a 0-based index.

    Also accepts ``first`` (0) and ``last``/``$`` (``total - 1``).
    Raises ``ValueError`` if syntax is invalid or target is out of bounds.
    """
    if total <= 0:
        raise ValueError("playlist is empty")

    a = arg.strip().lower()
    if not a:
        raise ValueError("empty track number")

    if a == "first":
        return 0
    if a in ("last", "$"):
        return total - 1

    if a[0] in "+-":
        if not _is_ascii_digits(a[1:]):
            raise ValueError(f"bad track: {arg}")
        delta = int(a)
        target = current_idx + delta
        if not 0 <= target < total:
            raise ValueError(f"no track {target + 1} (1-{total})")
        return target

    if _is_ascii_digits(a):
        n = int(a)
        if not 1 <= n <= total:
            raise ValueError(f"no track {n} (1-{total})")
        return n - 1

    raise ValueError(f"bad track: {arg}")


def parse_duration_spec(spec: str) -> float:
    """Parse a positive sleep-timer duration into seconds.

    Convention:
      - Bare numbers default to **minutes** (e.g. ``"15"`` -> ``900.0`` seconds).
      - Explicit units: ``s``/``sec``, ``m``/``min``, ``h``/``hr`` (e.g. ``"30m"``,
        ``"1h"``, ``"90s"``, ``"1h30m"``, ``"2m30s"``).
      - Colon notation: ``"1:30"`` -> ``90.0`` seconds.

    Raises ``ValueError`` if empty, invalid, or ``<= 0``.
    """
    s = spec.strip().replace(" ", "").lower()
    if not s:
        raise ValueError("empty duration")

    if ":" in s:
        secs = parse_time(s) / GST_SECOND
    elif _UNSIGNED_NUM_RE.fullmatch(s):
        mins = float(s)
        if not math.isfinite(mins):
            raise ValueError(f"bad duration: {spec}")
        secs = mins * 60.0
    else:
        m = _DURATION_UNIT_RE.fullmatch(s)
        if not m or not any(v is not None for v in m.groupdict().values()):
            raise ValueError(f"bad duration: {spec}")
        h = float(m.group("h")) if m.group("h") is not None else 0.0
        mn = float(m.group("m")) if m.group("m") is not None else 0.0
        sec = float(m.group("s")) if m.group("s") is not None else 0.0
        ms = float(m.group("ms")) if m.group("ms") is not None else 0.0
        secs = h * 3600.0 + mn * 60.0 + sec + ms / 1000.0

    if not math.isfinite(secs) or secs <= 0.0:
        raise ValueError(f"duration must be positive: {spec}")
    return secs


def parse_eq_band_spec(args: list[str]) -> tuple[int, float]:
    """Parse an equalizer band adjustment ``[band_or_freq, gain_db]``.

    ``band_or_freq`` accepts:
      - Band indices ``0``..``9`` (or ``b0``..``b9``, ``band0``..``band9``)
      - Frequencies like ``60Hz``, ``60``, ``500Hz``, ``1k``, ``1kHz``, ``16k``
        (matched to the nearest band in log2-frequency space)

    ``gain_db`` accepts signed floats with optional ``dB`` suffix, clamped to
    ``[-24.0, +12.0]``.
    """
    if isinstance(args, (str, bytes)) or len(args) != 2:
        raise ValueError("usage: eq band <0-9|freq> <gain_dB>")

    band_raw = args[0].strip().lower()
    gain_raw = args[1].strip().lower()

    if not band_raw or not gain_raw:
        raise ValueError("usage: eq band <0-9|freq> <gain_dB>")

    # Parse band index or frequency
    band_idx: int | None = None
    stripped_prefix = band_raw
    if stripped_prefix.startswith("band"):
        stripped_prefix = stripped_prefix[4:]
    elif stripped_prefix.startswith("b") and _is_ascii_digits(stripped_prefix[1:]):
        stripped_prefix = stripped_prefix[1:]

    if _is_ascii_digits(stripped_prefix):
        idx = int(stripped_prefix)
        if 0 <= idx < EQ_BAND_COUNT:
            band_idx = idx
        elif stripped_prefix != band_raw:
            raise ValueError(f"EQ band out of range (0-{EQ_BAND_COUNT - 1}): {args[0]}")

    if band_idx is None:
        m = _EQ_FREQ_RE.fullmatch(band_raw)
        if not m:
            raise ValueError(f"invalid EQ band/frequency: {args[0]}")
        num = float(m.group(1))
        unit = m.group(2)
        freq = num * 1000.0 if unit in ("k", "khz") else num
        min_freq = 20.0 if unit else 25.0
        if not math.isfinite(freq) or freq < min_freq or freq > 24000.0:
            raise ValueError(f"EQ frequency out of range (20Hz-24kHz): {args[0]}")
        band_idx = min(
            range(EQ_BAND_COUNT),
            key=lambda i: abs(math.log2(freq / EQ_BAND_FREQS[i])),
        )

    # Parse gain in dB
    if gain_raw.endswith("db"):
        gain_num_str = gain_raw[:-2].strip()
    else:
        gain_num_str = gain_raw
    gain_val = _parse_finite_float(gain_num_str, f"bad EQ gain: {args[1]}", allow_sign=True)
    gain_clamped = round(max(EQ_MIN_DB, min(EQ_MAX_DB, gain_val)), 2)
    if gain_clamped == 0.0:
        gain_clamped = 0.0

    return (band_idx, gain_clamped)


def format_bitrate(kbps: int | None) -> str:
    """Format audio bitrate in kbps (e.g. ``'320 kbps'``), or ``''`` if unknown."""
    if kbps is None or kbps <= 0:
        return ""
    return f"{int(kbps)} kbps"


def format_sample_rate(hz: int | None) -> str:
    """Format sample rate in Hz/kHz (e.g. ``'44.1 kHz'``, ``'48 kHz'``), or ``''`` if unknown."""
    if hz is None or hz <= 0:
        return ""
    hz_int = int(hz)
    if hz_int >= 1000:
        if hz_int % 1000 == 0:
            return f"{hz_int // 1000} kHz"
        khz_str = f"{hz_int / 1000.0:.2f}".rstrip("0").rstrip(".")
        return f"{khz_str} kHz"
    return f"{hz_int} Hz"


def format_filesize(nbytes: int) -> str:
    """Format byte size into a human-readable string (e.g. ``'4.2 MB'``)."""
    if nbytes < 0:
        return "0 B"
    if nbytes < 1024:
        return f"{int(nbytes)} B"
    val = float(nbytes)
    for unit in ("KB", "MB", "GB", "TB"):
        val /= 1024.0
        if round(val, 1) < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}"
    return f"{val:.1f} TB"
