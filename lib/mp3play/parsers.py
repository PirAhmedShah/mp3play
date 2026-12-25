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

# Precomputed tables for zero-overhead hot-path formatting & parsing
_TWO_DIGIT: tuple[str, ...] = tuple(f"{i:02d}" for i in range(60))

# Exact log2-space decision boundaries between adjacent EQ bands: sqrt(f_i * f_{i+1})
_EQ_BAND_MIDPOINTS: tuple[float, ...] = tuple(
    math.sqrt(EQ_BAND_FREQS[i] * EQ_BAND_FREQS[i + 1])
    for i in range(EQ_BAND_COUNT - 1)
)

_VOL_KEYWORDS: dict[str, tuple[float | None, bool | None]] = {
    "mute": (None, True),
    "m": (None, True),
    "off": (None, True),
    "unmute": (None, False),
    "on": (None, False),
    "toggle": (None, None),
    "max": (2.0, False),
    "default": (1.0, False),
    "normal": (1.0, False),
    "reset": (1.0, False),
}

_SPEED_RESET: frozenset[str] = frozenset(("normal", "reset", "default", "1x"))

_BALANCE_KEYWORDS: dict[str, float] = {
    "center": 0.0,
    "centre": 0.0,
    "c": 0.0,
    "reset": 0.0,
    "normal": 0.0,
    "left": -1.0,
    "l": -1.0,
    "right": 1.0,
    "r": 1.0,
}

_BOOL_MAP: dict[str, bool] = {
    "on": True,
    "1": True,
    "yes": True,
    "true": True,
    "y": True,
    "enable": True,
    "enabled": True,
    "off": False,
    "0": False,
    "no": False,
    "false": False,
    "n": False,
    "disable": False,
    "disabled": False,
}

_REPEAT_MAP: dict[str, RepeatMode] = {
    "off": RepeatMode.OFF,
    "none": RepeatMode.OFF,
    "0": RepeatMode.OFF,
    "no": RepeatMode.OFF,
    "false": RepeatMode.OFF,
    "all": RepeatMode.ALL,
    "on": RepeatMode.ALL,
    "yes": RepeatMode.ALL,
    "true": RepeatMode.ALL,
    "playlist": RepeatMode.ALL,
    "list": RepeatMode.ALL,
    "one": RepeatMode.ONE,
    "1": RepeatMode.ONE,
    "single": RepeatMode.ONE,
    "track": RepeatMode.ONE,
}

_COMMON_SAMPLE_RATES: dict[int, str] = {
    8000: "8 kHz",
    11025: "11.03 kHz",
    16000: "16 kHz",
    22050: "22.05 kHz",
    24000: "24 kHz",
    32000: "32 kHz",
    44100: "44.1 kHz",
    48000: "48 kHz",
    88200: "88.2 kHz",
    96000: "96 kHz",
    176400: "176.4 kHz",
    192000: "192 kHz",
}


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
    if not s:
        raise ValueError(err_msg)
    # Fast ASCII digits / simple decimal path avoids regex overhead on common inputs
    if s.isascii():
        c0 = s[0]
        if allow_sign and (c0 == "+" or c0 == "-"):
            body = s[1:]
        else:
            body = s
        if body:
            if body.isdigit():
                val = float(s)
                if math.isfinite(val):
                    return val
                raise ValueError(err_msg)
            dot = body.find(".")
            if dot != -1:
                left = body[:dot]
                right = body[dot + 1 :]
                if right and right.isdigit() and (not left or left.isdigit()):
                    val = float(s)
                    if math.isfinite(val):
                        return val
                    raise ValueError(err_msg)
        raise ValueError(err_msg)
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
    if not show_ms:
        total_s = (ns // 1_000_000_000) if type(ns) is int else int(ns // 1_000_000_000)
        if total_s < 3600:
            m, s = divmod(total_s, 60)
            return f"{m}:{_TWO_DIGIT[s]}"
        h, rem = divmod(total_s, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{_TWO_DIGIT[m]}:{_TWO_DIGIT[s]}"
    total_ms = (ns // 1_000_000) if type(ns) is int else int(ns // 1_000_000)
    total_s, ms = divmod(total_ms, 1000)
    if total_s < 3600:
        m, s = divmod(total_s, 60)
        return f"{m}:{_TWO_DIGIT[s]}.{ms:03d}"
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{_TWO_DIGIT[m]}:{_TWO_DIGIT[s]}.{ms:03d}"


def parse_time(spec: str) -> int:
    """Parse a non-negative time specification into nanoseconds.

    Supported formats:
      - Colon notation: ``12:30``, ``1:02:03``, ``12:30.5``
      - Unit notation: ``45m``, ``1h2m3s``, ``90s``, ``500ms``, ``1m500ms``
      - Plain seconds: ``90``, ``12.5``
    """
    s = spec.strip()
    if " " in s:
        s = s.replace(" ", "")
    if not s:
        raise ValueError("empty time")

    if s.isascii():
        # Ultra-fast plain integer seconds path (e.g. "90", "30", "0")
        if s.isdigit():
            if len(s) <= 15:
                return int(s) * GST_SECOND
            return _secs_to_ns(float(s), spec)
        if ":" in s:
            parts = s.split(":")
            plen = len(parts)
            if plen == 2:
                p0, p1 = parts
                if p0.isdigit() and p1.isdigit() and len(p0) <= 10 and len(p1) <= 10:
                    return (int(p0) * 60 + int(p1)) * GST_SECOND
                v0 = _parse_finite_float(p0, f"bad time: {spec}", allow_sign=False)
                v1 = _parse_finite_float(p1, f"bad time: {spec}", allow_sign=False)
                return _secs_to_ns(v0 * 60.0 + v1, spec)
            if plen == 3:
                p0, p1, p2 = parts
                if (
                    p0.isdigit()
                    and p1.isdigit()
                    and p2.isdigit()
                    and len(p0) <= 10
                    and len(p1) <= 10
                    and len(p2) <= 10
                ):
                    return (int(p0) * 3600 + int(p1) * 60 + int(p2)) * GST_SECOND
                v0 = _parse_finite_float(p0, f"bad time: {spec}", allow_sign=False)
                v1 = _parse_finite_float(p1, f"bad time: {spec}", allow_sign=False)
                v2 = _parse_finite_float(p2, f"bad time: {spec}", allow_sign=False)
                return _secs_to_ns(v0 * 3600.0 + v1 * 60.0 + v2, spec)
            raise ValueError(f"bad time: {spec}")

        # Fast plain decimal seconds (e.g. "90.5", ".5") before regex
        last = s[-1]
        if "0" <= last <= "9":
            return _secs_to_ns(_parse_finite_float(s, f"bad time: {spec}", allow_sign=False), spec)

        # Fast single-unit integer path (e.g. "45m", "90s", "500ms", "2h")
        s_low = s.lower()
        if s_low.endswith("ms"):
            num_s = s_low[:-2]
            if num_s.isdigit() and len(num_s) <= 15:
                return int(num_s) * GST_MSECOND
        elif s_low[-1] in ("s", "m", "h"):
            num_s = s_low[:-1]
            if num_s.isdigit() and len(num_s) <= 15:
                u = s_low[-1]
                mult = GST_SECOND if u == "s" else (60 * GST_SECOND if u == "m" else 3600 * GST_SECOND)
                return int(num_s) * mult
    else:
        s_low = s.lower()
        if ":" in s_low:
            parts = s_low.split(":")
            if len(parts) > 3 or any(not _UNSIGNED_NUM_RE.fullmatch(p) for p in parts):
                raise ValueError(f"bad time: {spec}")
            secs = 0.0
            for p in parts:
                secs = secs * 60.0 + float(p)
            return _secs_to_ns(secs, spec)

    m = _TIME_UNIT_RE.fullmatch(s_low)
    if m is not None:
        h_s, m_s, s_s, ms_s = m.groups()
        if h_s is not None or m_s is not None or s_s is not None or ms_s is not None:
            total_secs = (
                (float(h_s) * 3600.0 if h_s is not None else 0.0)
                + (float(m_s) * 60.0 if m_s is not None else 0.0)
                + (float(s_s) if s_s is not None else 0.0)
                + (float(ms_s) * 0.001 if ms_s is not None else 0.0)
            )
            return _secs_to_ns(total_secs, spec)

    if _UNSIGNED_NUM_RE.fullmatch(s_low):
        return _secs_to_ns(float(s_low), spec)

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

    if s[-1] == "%":
        if duration_ns is None or duration_ns <= 0:
            raise ValueError("duration unknown")
        body = s[:-1].strip()
        if not body:
            raise ValueError(f"bad percent: {spec}")
        c0 = body[0]
        if c0 == "+" or c0 == "-":
            pct = _parse_finite_float(body, f"bad percent: {spec}", allow_sign=True)
            delta_float = duration_ns * (pct / 100.0)
            if not math.isfinite(delta_float):
                raise ValueError(f"percent out of range: {spec}")
            target = current_ns + round(delta_float)
        else:
            pct = _parse_finite_float(body, f"bad percent: {spec}", allow_sign=False)
            if pct < 0.0:
                pct = 0.0
            elif pct > 100.0:
                pct = 100.0
            target = round(duration_ns * (pct / 100.0))
    elif s[0] == "+" or s[0] == "-":
        delta = parse_time(s[1:])
        target = current_ns - delta if s[0] == "-" else current_ns + delta
    else:
        target = parse_time(s)

    target = int(target)
    if target < 0:
        target = 0
    if duration_ns is not None and duration_ns > 0 and target > duration_ns:
        target = duration_ns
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

    kw = _VOL_KEYWORDS.get(a)
    if kw is not None:
        return kw

    has_pct = a[-1] == "%"
    num_str = a[:-1].strip() if has_pct else a
    if not num_str:
        raise ValueError(f"bad volume: {arg}")

    c0 = num_str[0]
    if c0 == "+" or c0 == "-":
        delta = _parse_finite_float(num_str, f"bad volume: {arg}", allow_sign=True)
        if has_pct or abs(delta) >= 1.0:
            delta /= 100.0
        v = current + delta
    else:
        val = _parse_finite_float(num_str, f"bad volume: {arg}", allow_sign=False)
        if has_pct or val > 2.0:
            val /= 100.0
        v = val

    if v < 0.0:
        v = 0.0
    elif v > 2.0:
        v = 2.0
    return (round(v, 4), False)


def parse_speed(arg: str, current: float = 1.0) -> float:
    """Parse playback speed into a float clamped to ``[0.25, 4.0]``.

    Supports: ``normal``/``reset``/``1x``, ``1.5``, ``1.5x``, ``150%``,
    and relative deltas ``+0.25``, ``-0.1``, ``+25%``, ``-10%``.
    """
    a = arg.strip().lower()
    if not a:
        raise ValueError("empty speed")

    if a in _SPEED_RESET:
        return 1.0

    last = a[-1]
    has_pct = last == "%"
    if has_pct or last == "x":
        num_str = a[:-1].strip()
    else:
        num_str = a

    if not num_str:
        raise ValueError(f"bad speed: {arg}")

    c0 = num_str[0]
    if c0 == "+" or c0 == "-":
        delta = _parse_finite_float(num_str, f"bad speed: {arg}", allow_sign=True)
        if has_pct:
            delta /= 100.0
        val = current + delta
    else:
        val = _parse_finite_float(num_str, f"bad speed: {arg}", allow_sign=False)
        if has_pct:
            val /= 100.0

    if val < 0.25:
        val = 0.25
    elif val > 4.0:
        val = 4.0
    return round(val, 4)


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

    kw = _BALANCE_KEYWORDS.get(a)
    if kw is not None:
        return kw

    if len(a) >= 2 and a[1] == "=" and (a[0] == "+" or a[0] == "-"):
        sign = 1.0 if a[0] == "+" else -1.0
        rest = a[2:].strip()
        has_pct = bool(rest) and rest[-1] == "%"
        num_str = rest[:-1].strip() if has_pct else rest
        delta = _parse_finite_float(num_str, f"bad balance: {arg}", allow_sign=False)
        if has_pct:
            delta /= 100.0
        val = current + sign * delta
    else:
        has_pct = a[-1] == "%"
        num_str = a[:-1].strip() if has_pct else a
        val = _parse_finite_float(num_str, f"bad balance: {arg}", allow_sign=True)
        if has_pct:
            val /= 100.0

    if val < -1.0:
        val = -1.0
    elif val > 1.0:
        val = 1.0
    clamped = round(val, 4)
    return 0.0 if clamped == 0.0 else clamped


def parse_bool(arg: str) -> bool | None:
    """Parse an optional boolean toggle argument.

    Returns ``None`` on empty input (meaning toggle), ``True`` on
    ``on/1/yes/true``, ``False`` on ``off/0/no/false``, else raises ``ValueError``.
    """
    a = arg.strip().lower()
    if not a:
        return None
    res = _BOOL_MAP.get(a)
    if res is not None:
        return res
    raise ValueError(f"expected on/off, got {arg}")


def parse_repeat(arg: str, current: RepeatMode) -> RepeatMode:
    """Parse a repeat mode argument (``off``, ``all``/``on``, ``one``/``1``, ``toggle``/empty)."""
    a = arg.strip().lower()
    if not a or a == "toggle" or a == "next":
        return current.next_mode()
    res = _REPEAT_MAP.get(a)
    if res is not None:
        return res
    raise ValueError(f"expected off/all/one, got {arg}")


def parse_count(arg: str) -> int:
    """Parse an optional positive integer count (empty -> 1)."""
    a = arg.strip()
    if not a:
        return 1
    if not (a.isascii() and a.isdigit()):
        raise ValueError(f"bad count: {arg}")
    val = int(a)
    return val if val >= 1 else 1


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
    if a == "last" or a == "$":
        return total - 1

    c0 = a[0]
    if c0 == "+" or c0 == "-":
        rest = a[1:]
        if not (rest and rest.isascii() and rest.isdigit()):
            raise ValueError(f"bad track: {arg}")
        target = current_idx + int(a)
        if not 0 <= target < total:
            raise ValueError(f"no track {target + 1} (1-{total})")
        return target

    if a.isascii() and a.isdigit():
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
    s = spec.strip()
    if " " in s:
        s = s.replace(" ", "")
    if not s:
        raise ValueError("empty duration")

    if s.isascii():
        if s.isdigit() and len(s) <= 15:
            secs = float(int(s) * 60)
            if secs <= 0.0:
                raise ValueError(f"duration must be positive: {spec}")
            return secs
        s_low = s.lower()
        if ":" in s_low:
            secs = parse_time(s_low) / GST_SECOND
            if not math.isfinite(secs) or secs <= 0.0:
                raise ValueError(f"duration must be positive: {spec}")
            return secs
        if s_low[-1] in ("s", "m", "h") and not s_low.endswith("ms"):
            num_s = s_low[:-1]
            if num_s.isdigit() and len(num_s) <= 15:
                u = s_low[-1]
                secs = float(int(num_s) * (1 if u == "s" else (60 if u == "m" else 3600)))
                if secs <= 0.0:
                    raise ValueError(f"duration must be positive: {spec}")
                return secs
    else:
        s_low = s.lower()

    if ":" in s_low:
        secs = parse_time(s_low) / GST_SECOND
    elif _UNSIGNED_NUM_RE.fullmatch(s_low):
        mins = float(s_low)
        if not math.isfinite(mins):
            raise ValueError(f"bad duration: {spec}")
        secs = mins * 60.0
    else:
        m = _DURATION_UNIT_RE.fullmatch(s_low)
        if m is None:
            raise ValueError(f"bad duration: {spec}")
        h_s, m_s, s_s, ms_s = m.groups()
        if h_s is None and m_s is None and s_s is None and ms_s is None:
            raise ValueError(f"bad duration: {spec}")
        secs = (
            (float(h_s) * 3600.0 if h_s is not None else 0.0)
            + (float(m_s) * 60.0 if m_s is not None else 0.0)
            + (float(s_s) if s_s is not None else 0.0)
            + (float(ms_s) * 0.001 if ms_s is not None else 0.0)
        )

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
    elif stripped_prefix[0] == "b" and _is_ascii_digits(stripped_prefix[1:]):
        stripped_prefix = stripped_prefix[1:]

    if _is_ascii_digits(stripped_prefix):
        idx = int(stripped_prefix)
        if 0 <= idx < EQ_BAND_COUNT:
            band_idx = idx
        elif stripped_prefix != band_raw:
            raise ValueError(f"EQ band out of range (0-{EQ_BAND_COUNT - 1}): {args[0]}")

    if band_idx is None:
        unit: str | None = None
        if band_raw.endswith("khz"):
            unit = "khz"
            num_s = band_raw[:-3].rstrip(" \t\n\r\f\v")
        elif band_raw.endswith("hz"):
            unit = "hz"
            num_s = band_raw[:-2].rstrip(" \t\n\r\f\v")
        elif band_raw.endswith("k"):
            unit = "k"
            num_s = band_raw[:-1].rstrip(" \t\n\r\f\v")
        else:
            num_s = band_raw
        if not num_s or num_s[0] == ".":
            raise ValueError(f"invalid EQ band/frequency: {args[0]}")
        num = _parse_finite_float(num_s, f"invalid EQ band/frequency: {args[0]}", allow_sign=False)
        freq = num * 1000.0 if (unit == "k" or unit == "khz") else num
        min_freq = 20.0 if unit else 25.0
        if not math.isfinite(freq) or freq < min_freq or freq > 24000.0:
            raise ValueError(f"EQ frequency out of range (20Hz-24kHz): {args[0]}")
        # Precomputed geometric midpoints match argmin_i |log2(freq / f_i)| exactly
        idx_found = 0
        for mid in _EQ_BAND_MIDPOINTS:
            if freq > mid:
                idx_found += 1
            else:
                break
        band_idx = idx_found

    # Parse gain in dB
    gain_num_str = gain_raw[:-2].strip() if gain_raw.endswith("db") else gain_raw
    gain_val = _parse_finite_float(gain_num_str, f"bad EQ gain: {args[1]}", allow_sign=True)
    if gain_val < EQ_MIN_DB:
        gain_val = EQ_MIN_DB
    elif gain_val > EQ_MAX_DB:
        gain_val = EQ_MAX_DB
    gain_clamped = round(gain_val, 2)
    if gain_clamped == 0.0:
        gain_clamped = 0.0

    return (band_idx, gain_clamped)


def format_bitrate(kbps: int | None) -> str:
    """Format audio bitrate in kbps (e.g. ``'320 kbps'``), or ``''`` if unknown."""
    if kbps is None or kbps <= 0:
        return ""
    return f"{kbps} kbps" if type(kbps) is int else f"{int(kbps)} kbps"


def format_sample_rate(hz: int | None) -> str:
    """Format sample rate in Hz/kHz (e.g. ``'44.1 kHz'``, ``'48 kHz'``), or ``''`` if unknown."""
    if hz is None or hz <= 0:
        return ""
    hz_int = hz if type(hz) is int else int(hz)
    cached = _COMMON_SAMPLE_RATES.get(hz_int)
    if cached is not None:
        return cached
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
        return f"{nbytes} B" if type(nbytes) is int else f"{int(nbytes)} B"
    val = nbytes / 1024.0
    if round(val, 1) < 1024.0:
        return f"{val:.1f} KB"
    val /= 1024.0
    if round(val, 1) < 1024.0:
        return f"{val:.1f} MB"
    val /= 1024.0
    if round(val, 1) < 1024.0:
        return f"{val:.1f} GB"
    return f"{val / 1024.0:.1f} TB"
