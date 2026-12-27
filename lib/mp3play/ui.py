"""Rich + TrueColor ANSI terminal UI renderer for mp3play.

Provides ``TerminalRenderer`` supporting:
- Two live-switchable views:
  1. ``ViewMode.COMPACT``: inline 2–3 line HUD in normal terminal scrollback.
  2. ``ViewMode.DASHBOARD``: flicker-free alternate-screen full TUI with
     synchronized updates (``DEC 2026``), differential frame skipping, Pillow
     half-block album art, multi-row spectrum visualizer, gradient progress
     bar with A-B loop range, and modal context panels (``PLAYLIST``,
     ``SEARCH``, ``EQ``, ``HELP``, ``SPOTIFY``).
- Polished ANSI / plain-text static block formatters for CLI/scrollback commands
  (playlist, status, track info, help, equalizer, bookmarks) and exact
  backward-compatible non-TTY track announcements.

Performance design:
- Heavy optional modules (``rich.*``, ``art`` [Pillow/NumPy], ``spectrum``,
  ``spotify``) are imported lazily on first use so ``import mp3play.ui`` stays
  near-instant.
- Strict viewport slicing: off-screen playlist/search/Spotify tracks are never
  formatted or indexed per frame.
- Value-fingerprinted panel & row caches ensure static panels (header, hero,
  playlist, EQ, help, footer, progress) are never rebuilt when unchanged, while
  remaining 100% immune to stale frames on in-place Track/Audio/Loop/Timer/
  Message mutations or theme/size changes.
- Pre-compiled SGR prefixes, progress-bar lookup tables, VU-meter tables,
  resampling plans, cached duration strings, and exact-width box rendering
  eliminate redundant regex ANSI stripping and per-cell color interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import shutil
import sys
import time
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any, TextIO

from .models import (
    EQ_BAND_COUNT,
    EQ_BAND_LABELS,
    EQ_MAX_DB,
    EQ_MIN_DB,
    AudioSettings,
    Bookmark,
    LoopPoints,
    PlaybackStatus,
    PlayerMode,
    PlayerSnapshot,
    RepeatMode,
    SleepTimerState,
    StatusMessage,
    Track,
    ViewMode,
    VisualizerStyle,
)
from .parsers import (
    GST_SECOND,
    format_bitrate,
    format_filesize,
    format_sample_rate,
    format_time,
)
from .themes import (
    ANSI_RESET,
    ColorCapability,
    StyleEngine,
    Theme,
    cell_width,
    detect_color_capability,
    hex_to_rgb,
    rgb_to_ansi16,
    rgb_to_xterm256,
    strip_ansi,
    truncate_cells,
)

if TYPE_CHECKING:
    from rich.console import Console
    from .art import AlbumArtRenderer
    from .spectrum import ColorFn

__all__ = [
    "TerminalRenderer",
]

_ALT_SCREEN_ENTER = "\x1b[?1049h"
_ALT_SCREEN_LEAVE = "\x1b[?1049l"
_CURSOR_HIDE = "\x1b[?25l"
_CURSOR_SHOW = "\x1b[?25h"
_SYNC_BEGIN = "\x1b[?2026h"
_SYNC_END = "\x1b[?2026l"
_CLEAR_EOL = "\x1b[K"
_CLEAR_EOL_CRLF = "\x1b[K\r\n"
_CLEAR_SCREEN_HOME = "\x1b[2J\x1b[H"
_CURSOR_HOME = "\x1b[H"

_LEVEL_ICONS: dict[str, str] = {
    "ok": "✔",
    "err": "✖",
    "info": "▸",
    "warn": "⚠",
}
_LEVEL_COLORS: dict[str, str] = {
    "ok": "success",
    "err": "error",
    "info": "info",
    "warn": "warning",
}
_ACTIVE_STAGE_META: dict[str, tuple[str, str]] = {
    "searching": ("⌕", "warning"),
    "resolving": ("⋯", "warning"),
    "downloading": ("↓", "info"),
    "converting": ("⚙", "accent"),
    "tagging": ("⚙", "secondary"),
    "done": ("✔", "success"),
}
_EIGHTH_BLOCKS: tuple[str, ...] = (" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█")
_STAGE_DISPLAY_PRIORITY: dict[str, int] = {
    "converting": 0,
    "tagging": 0,
    "downloading": 1,
    "resolving": 2,
    "searching": 3,
}


def _format_speed_short(bps: float | None) -> str:
    if bps is None:
        return ""
    try:
        v = float(bps)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(v) or v <= 0.0:
        return ""
    if v >= 1_048_576.0:
        return f"{v / 1_048_576.0:.1f} MB/s"
    if v >= 1024.0:
        return f"{v / 1024.0:.0f} KB/s"
    return f"{int(v)} B/s"


def _summarize_active_stages(
    active_items: Sequence[Any],
) -> tuple[tuple[int, int, int, int], str, str]:
    n_search = 0
    n_resolve = 0
    n_dl = 0
    n_post = 0
    total_bps = 0.0
    for item in active_items:
        stg = getattr(item, "stage", "")
        if stg == "searching":
            n_search += 1
        elif stg == "resolving":
            n_resolve += 1
        elif stg == "downloading":
            n_dl += 1
        else:
            n_post += 1
        sp = getattr(item, "speed_bps", None)
        if isinstance(sp, (int, float)) and math.isfinite(sp) and sp > 0.0:
            total_bps += float(sp)
    speed_txt = _format_speed_short(total_bps) if total_bps > 0.0 else ""
    parts: list[str] = []
    if n_search:
        parts.append(f"{n_search} search")
    if n_resolve:
        parts.append(f"{n_resolve} resolve")
    if n_dl:
        parts.append(f"{n_dl} dl ({speed_txt})" if speed_txt else f"{n_dl} dl")
    if n_post:
        parts.append(f"{n_post} tag")
    return (n_search, n_resolve, n_dl, n_post), speed_txt, " · ".join(parts)


def _select_visible_active_items(
    active_items: Sequence[Any], limit: int
) -> tuple[list[Any], int]:
    if limit <= 0 or not active_items:
        return [], len(active_items)
    n = len(active_items)
    if n <= limit:
        return list(active_items), 0
    indexed = list(enumerate(active_items))
    indexed.sort(
        key=lambda pair: (
            _STAGE_DISPLAY_PRIORITY.get(getattr(pair[1], "stage", ""), 4),
            -_clamp_percent(getattr(pair[1], "percent", 0.0)),
            pair[0],
        )
    )
    chosen = [item for _, item in indexed[:limit]]
    return chosen, n - len(chosen)
_SPOTIFY_BADGE_MAP: dict[str, tuple[str, str]] = {
    "downloaded": ("[NEW]", "success"),
    "existing": ("[LOCAL]", "info"),
    "missing": ("[MISS]", "warning"),
    "failed": ("[FAIL]", "error"),
}

_HELP_LEFT_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "SEEKING & PLAYBACK",
        (
            ("goto 12:30 / +30 / 50%", "Seek time, offset, or %"),
            ("next [n] / prev [n]", "Skip forward / backward"),
            ("t 12 / t +2 / t last", "Jump to track"),
            ("pause / play / q", "Toggle pause / resume / quit"),
            ("ab [a|b|clear]", "A-B section loop"),
        ),
    ),
    (
        "AUDIO & DSP",
        (
            ("vol 70 / +10 / mute", "Volume & mute control"),
            ("speed 1.25 / normal", "Playback rate (0.25-4x)"),
            ("balance L/C/R / +=.2", "Stereo pan"),
            ("eq [preset|set <b> <dB>]", "10-band graphic EQ"),
            ("rg [on|off]", "ReplayGain normalization"),
        ),
    ),
)
_HELP_RIGHT_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "PLAYLIST & SPOTIFY",
        (
            ("spotify [url|format|retry]", "Import, format, quality, retry"),
            ("auth [status|browser|cookies]", "YouTube & Spotify auth"),
            ("add [-r] <path|url> / rm", "Edit playlist live"),
            ("queue / sort / filter", "Queue, sort, live filter"),
            ("bm / fav / timer", "Bookmarks, favs, sleep timer"),
            ("theme / view / viz / art", "Appearance & layout"),
        ),
    ),
    (
        "MENU KEYS (press m)",
        (
            ("space,k  n/p  +/-  M", "Pause, track, vol, mute"),
            (", . < >  [ ] \\  a  f", "Seek, speed, A-B, fav"),
            ("v  z  t  e  b  /  i  r", "View, viz, theme, panels"),
            ("S", "Spotify modal (r/a/f:retry/i)"),
        ),
    ),
)
_HELP_MENU_KEYS: tuple[tuple[str, str], ...] = (
    ("space / k", "Pause / resume"),
    ("n / →, p / ←", "Next / previous track"),
    ("+ / -, ↑ / ↓", "Volume ±5%"),
    ("M", "Toggle mute"),
    (", / . , < / >", "Seek ±5s / ±30s"),
    ("[ / ] / \\", "Speed ±0.1x / reset 1.0x"),
    ("s / l / a / r", "Shuffle / repeat / A-B loop / ReplayGain"),
    ("f / i", "Toggle favorite / track info"),
    ("v / z / t", "Toggle view / cycle visualizer / cycle theme"),
    ("e / b / / / ?", "Open EQ / Playlist / Live Search / Help"),
    ("S", "Spotify import modal (paste, r/a, f:retry failed, i:reasons)"),
    ("m / Esc, q", "Return to NORMAL, Quit"),
)
_KEY_HINT_PAIRS: dict[PlayerMode, tuple[tuple[str, str], ...]] = {
    PlayerMode.NORMAL: (
        ("m", "menu"),
        ("Tab", "complete"),
        ("/", "search"),
        ("Ctrl-S", "live-find"),
        ("?", "help"),
        ("q", "quit"),
    ),
    PlayerMode.MENU: (
        ("Space", "pause"),
        ("n/p", "track"),
        ("+/-", "vol"),
        (",/.", "seek"),
        ("/", "search"),
        ("S", "spotify"),
        ("b", "list"),
        ("e", "EQ"),
        ("a", "A-B"),
        ("f", "fav"),
        ("v", "view"),
        ("z", "viz"),
        ("t", "theme"),
        ("Esc", "normal"),
    ),
    PlayerMode.SEARCH: (
        ("↑/↓", "select"),
        ("Enter", "jump"),
        ("Ctrl-U", "clear"),
        ("Esc", "cancel"),
    ),
    PlayerMode.PLAYLIST: (
        ("j/k", "move"),
        ("Enter", "play"),
        ("q", "queue"),
        ("f", "fav"),
        ("d", "remove"),
        ("/", "search"),
        ("S", "spotify"),
        ("Esc", "back"),
    ),
    PlayerMode.EQ: (
        ("←/→", "band"),
        ("↑/↓", "±1dB"),
        ("p", "preset"),
        ("r", "reset"),
        ("Space", "toggle"),
        ("Esc", "back"),
    ),
    PlayerMode.HELP: (("Esc/q/?", "close help"),),
}

# Lazy-imported callables cached on first use
_lazy_render_single_row: Any = None
_lazy_render_multi_row: Any = None
_lazy_parse_spotify_url: Any = None
_lazy_art_cls: Any = None

# Bounded module-level caches for pure formatting/resampling
_TIME_STR_CACHE: dict[int, str] = {}
_RESAMPLE_PLANS: dict[tuple[int, int], tuple[tuple[int, int, float, float], ...]] = {}
_ZERO_TUPLES: dict[int, tuple[float, ...]] = {}


def _get_spectrum_renderers() -> tuple[Any, Any]:
    global _lazy_render_single_row, _lazy_render_multi_row
    if _lazy_render_single_row is None:
        from .spectrum import render_multi_row, render_single_row

        _lazy_render_single_row = render_single_row
        _lazy_render_multi_row = render_multi_row
    return _lazy_render_single_row, _lazy_render_multi_row


def _get_parse_spotify_url() -> Any:
    global _lazy_parse_spotify_url
    if _lazy_parse_spotify_url is None:
        from .spotify import parse_spotify_url

        _lazy_parse_spotify_url = parse_spotify_url
    return _lazy_parse_spotify_url


def _get_album_art_cls() -> Any:
    global _lazy_art_cls
    if _lazy_art_cls is None:
        from .art import AlbumArtRenderer

        _lazy_art_cls = AlbumArtRenderer
    return _lazy_art_cls


def _format_time_cached(ns: int | None) -> str:
    """Cached ``format_time(ns)`` with exact parity to ``parsers.format_time``."""
    if ns is None or ns < 0:
        return "--:--"
    secs = int(ns // GST_SECOND)
    cached = _TIME_STR_CACHE.get(secs)
    if cached is not None:
        return cached
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    res = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    if len(_TIME_STR_CACHE) >= 8192:
        _TIME_STR_CACHE.clear()
    _TIME_STR_CACHE[secs] = res
    return res


def _clamp01(v: float) -> float:
    f = float(v)
    if f <= 0.0 or f != f:
        return 0.0
    if f >= 1.0:
        return 1.0
    return f


def _clamp_percent(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f) or f <= 0.0:
        return 0.0
    if f >= 100.0:
        return 100.0
    return f


def _get_resample_plan(n: int, target: int) -> tuple[tuple[int, int, float, float], ...]:
    key = (n, target)
    plan = _RESAMPLE_PLANS.get(key)
    if plan is not None:
        return plan
    scale = (n - 1) / max(1, target - 1)
    n_last = n - 1
    entries: list[tuple[int, int, float, float]] = []
    for i in range(target):
        pos = i * scale
        lo = int(pos)
        hi = n_last if lo >= n_last else lo + 1
        frac = pos - lo
        entries.append((lo, hi, 1.0 - frac, frac))
    plan = tuple(entries)
    if len(_RESAMPLE_PLANS) >= 256:
        _RESAMPLE_PLANS.clear()
    _RESAMPLE_PLANS[key] = plan
    return plan


def _resample_values(values: Sequence[float], target: int) -> tuple[float, ...]:
    """Linearly resample a numeric sequence to *target* length in ``[0.0, 1.0]``."""
    if target <= 0:
        return ()
    n = len(values)
    if n == 0:
        z = _ZERO_TUPLES.get(target)
        if z is None:
            z = (0.0,) * target
            if len(_ZERO_TUPLES) < 256:
                _ZERO_TUPLES[target] = z
        return z
    if n == target:
        return tuple(
            0.0 if (f <= 0.0 or f != f) else (1.0 if f >= 1.0 else f)
            for f in map(float, values)
        )
    if n == 1:
        return (_clamp01(values[0]),) * target
    src = [
        0.0 if (f <= 0.0 or f != f) else (1.0 if f >= 1.0 else f)
        for f in map(float, values)
    ]
    plan = _get_resample_plan(n, target)
    return tuple(
        1.0 if (val := src[lo] * w_lo + src[hi] * w_hi) > 1.0 else val
        for lo, hi, w_lo, w_hi in plan
    )


def _format_channels(ch: int | None) -> str:
    if ch is None or ch <= 0:
        return ""
    if ch == 1:
        return "Mono"
    if ch == 2:
        return "Stereo"
    if ch == 6:
        return "5.1"
    if ch == 8:
        return "7.1"
    return f"{ch}ch"


def _format_balance_short(bal: float) -> str:
    if abs(bal) < 0.005:
        return "C"
    pct = int(round(abs(bal) * 100))
    return f"L{pct}%" if bal < 0 else f"R{pct}%"


def _format_timer_short(timer: SleepTimerState, now: float | None = None) -> str:
    if not timer.active:
        return ""
    if timer.mode == "tracks":
        return f"◷{timer.remaining_tracks}t"
    rem = int(math.ceil(timer.remaining_seconds(now)))
    if rem >= 3600:
        h, r = divmod(rem, 3600)
        m = r // 60
        return f"◷{h}h{m:02d}m"
    m, s = divmod(rem, 60)
    return f"◷{m}:{s:02d}"


def _is_eq_non_flat(audio: AudioSettings) -> bool:
    if not audio.eq_enabled:
        return False
    for b in audio.eq_bands:
        if abs(b) >= 0.05:
            return True
    return False


def _plain_width(s: str) -> int:
    """Fast cell width for strings known to be ANSI-free (ASCII fast path)."""
    if not s:
        return 0
    if s.isascii() and s.isprintable():
        return len(s)
    return cell_width(s)


def _fit_cells(text: str, width: int, *, pad: bool = False, ellipsis: str = "…") -> str:
    """Ensure *text* has display width ``<= width``, optionally right-padded to ``width``."""
    if width <= 0:
        return ""
    if not text:
        return " " * width if pad else ""
    if text.isascii() and text.isprintable():
        cw = len(text)
        if cw > width:
            text = truncate_cells(text, width, ellipsis=ellipsis)
            cw = cell_width(text)
        if pad and cw < width:
            return text + (" " * (width - cw))
        return text
    cw = cell_width(text)
    if cw > width:
        text = truncate_cells(text, width, ellipsis=ellipsis)
        cw = cell_width(text)
    if pad and cw < width:
        text += " " * (width - cw)
    return text


def _join_lr(left: str, right: str, width: int, *, min_gap: int = 1) -> str:
    """Compose *left* and *right* aligned text on a single line of exact *width*."""
    if width <= 0:
        return ""
    rw = cell_width(right)
    if rw >= width:
        return _fit_cells(right, width, pad=True)
    max_left = max(0, width - rw - min_gap)
    left_fit = _fit_cells(left, max_left) if max_left > 0 else ""
    lw = cell_width(left_fit)
    gap = max(0, width - lw - rw)
    return left_fit + (" " * gap) + right


def _find_focus_pos(items: Sequence[tuple[int, Track, bool]], target_idx: int) -> int:
    """Find position of *target_idx* in *items* in O(1) for full/windowed lists."""
    total = len(items)
    if total == 0:
        return 0
    if 0 <= target_idx < total and items[target_idx][0] == target_idx:
        return target_idx
    off = target_idx - items[0][0]
    if 0 <= off < total and items[off][0] == target_idx:
        return off
    for pos_i, (item_idx, _, _) in enumerate(items):
        if item_idx == target_idx:
            return pos_i
    return max(0, min(target_idx, total - 1))


@dataclass(frozen=True, slots=True)
class _ProgressBarTable:
    """Precomputed styled cells and prefix/suffix runs for a progress bar width."""

    width: int
    show_knob: bool
    plain: bool
    filled_cells: tuple[str, ...]
    filled_prefixes: tuple[str, ...]
    empty_runs: tuple[str, ...]
    knob_cell: str
    a_cell: str
    b_cell: str
    loop_filled_cell: str
    loop_empty_cell: str
    empty_cell: str
    loop_filled_prefix: str
    loop_empty_prefix: str
    empty_prefix: str
    fill_ch: str
    empty_ch: str
    loop_empty_ch: str


class TerminalRenderer:
    """Flicker-free, responsive, themeable terminal renderer for mp3play."""

    def __init__(
        self,
        stream: TextIO | Any | None = None,
        theme_name: str = "catppuccin",
        capability: ColorCapability | None = None,
        is_tty: bool | None = None,
    ) -> None:
        self.stream: Any = sys.stdout if stream is None else stream

        if is_tty is None:
            isatty_fn = getattr(self.stream, "isatty", None)
            try:
                self.is_tty: bool = bool(callable(isatty_fn) and isatty_fn())
            except (OSError, ValueError):
                self.is_tty = False
        else:
            self.is_tty = bool(is_tty)

        if capability is None:
            if not self.is_tty:
                self.capability = ColorCapability.NONE
            else:
                self.capability = detect_color_capability(self.stream)
        else:
            self.capability = capability

        self.style = StyleEngine(theme_name, self.capability)
        self._art: AlbumArtRenderer | None = None

        self._in_alt_screen: bool = False
        self._cursor_hidden: bool = False
        self._inline_lines: int = 0
        self._needs_reset: bool = False
        self._last_frame: str | None = None
        self._last_lines: list[str] | None = None
        self._last_size: tuple[int, int] = (0, 0)

        # Style & render caches (initialized in _rebuild_style_caches)
        self._cache_theme: Theme | None = None
        self._cache_cap: ColorCapability | None = None
        self._rebuild_style_caches(self.style.theme, self.capability)

    @property
    def art(self) -> AlbumArtRenderer:
        """Lazily-initialized album cover renderer (defers Pillow/NumPy import)."""
        if self._art is None:
            art_cls = _get_album_art_cls()
            self._art = art_cls(self.style.theme, self.capability)
        return self._art

    @art.setter
    def art(self, value: AlbumArtRenderer) -> None:
        self._art = value

    def _sgr_prefix(
        self,
        fg: str | None = None,
        bg: str | None = None,
        *,
        bold: bool = False,
        dim: bool = False,
        italic: bool = False,
    ) -> str:
        """Extract the exact ANSI SGR prefix emitted by ``self.style.paint``."""
        if self.capability == ColorCapability.NONE:
            return ""
        sample = self.style.paint(
            "\x00", fg=fg, bg=bg, bold=bold, dim=dim, italic=italic
        )
        idx = sample.find("\x00")
        return sample[:idx] if idx > 0 else ""

    def _rgb_fg_prefix(self, r: int, g: int, b: int) -> str:
        cap = self.capability
        if cap == ColorCapability.TRUECOLOR:
            return f"\x1b[38;2;{r};{g};{b}m"
        if cap == ColorCapability.ANSI256:
            return f"\x1b[38;5;{rgb_to_xterm256(r, g, b)}m"
        if cap == ColorCapability.ANSI16:
            return f"\x1b[{rgb_to_ansi16(r, g, b)}m"
        return ""

    def _rebuild_style_caches(self, theme: Theme, cap: ColorCapability) -> None:
        """Pre-compile style tokens and clear all theme/capability-dependent caches."""
        self._cache_theme = theme
        self._cache_cap = cap
        style = self.style
        plain = cap == ColorCapability.NONE

        # Pre-rendered mode pills with exact cell widths
        self._mode_pills: dict[PlayerMode, tuple[str, int]] = {}
        for mode in PlayerMode:
            label = mode.value.upper()
            if plain:
                pill = f"[{label}]"
            elif mode == PlayerMode.NORMAL:
                pill = style.paint(f" {label} ", fg=theme.mode_normal_fg, bg=theme.mode_normal_bg, bold=True)
            elif mode == PlayerMode.MENU:
                pill = style.paint(f" {label} ", fg=theme.mode_menu_fg, bg=theme.mode_menu_bg, bold=True)
            elif mode == PlayerMode.SEARCH:
                pill = style.paint(f" {label} ", fg=theme.mode_search_fg, bg=theme.mode_search_bg, bold=True)
            elif mode == PlayerMode.PLAYLIST:
                pill = style.paint(f" {label} ", fg=theme.mode_playlist_fg, bg=theme.mode_playlist_bg, bold=True)
            elif mode == PlayerMode.EQ:
                pill = style.paint(f" {label} ", fg=theme.mode_search_fg, bg=theme.accent, bold=True)
            elif mode == PlayerMode.SPOTIFY:
                pill = style.paint(f" {label} ", fg=theme.mode_normal_fg, bg=theme.success, bold=True)
            else:
                pill = style.paint(f" {label} ", fg=theme.mode_normal_fg, bg=theme.info, bold=True)
            self._mode_pills[mode] = (pill, len(label) + 2)

        # Pre-rendered playback status icons
        self._state_icons: dict[PlaybackStatus, str] = {
            PlaybackStatus.PLAYING: style.paint(PlaybackStatus.PLAYING.symbol, fg="success", bold=True),
            PlaybackStatus.PAUSED: style.paint(PlaybackStatus.PAUSED.symbol, fg="warning", bold=True),
            PlaybackStatus.BUFFERING: style.paint(PlaybackStatus.BUFFERING.symbol, fg="info", bold=True),
            PlaybackStatus.STOPPED: style.paint(PlaybackStatus.STOPPED.symbol, fg="muted"),
        }

        # Pre-rendered header brand & theme tag
        if plain:
            self._brand_str = "[♪ mp3play]"
            self._brand_w = 11
        else:
            self._brand_str = style.paint(" ♪ mp3play ", fg=theme.mode_normal_fg, bg=theme.primary, bold=True)
            self._brand_w = 11
        self._theme_tag_str = style.paint(f" {theme.name}", fg="muted")
        self._theme_tag_w = len(theme.name) + 1
        self._header_left_full = self._brand_str + self._theme_tag_str
        self._header_left_full_w = self._brand_w + self._theme_tag_w

        # Pre-compiled common SGR prefixes for hot row formatters
        self._p_border = self._sgr_prefix("border")
        self._p_text = self._sgr_prefix("text")
        self._p_text_bold = self._sgr_prefix("text", bold=True)
        self._p_text_dim = self._sgr_prefix("text_dim")
        self._p_muted = self._sgr_prefix("muted")
        self._p_primary = self._sgr_prefix("primary")
        self._p_primary_bold = self._sgr_prefix("primary", bold=True)
        self._p_secondary_bold = self._sgr_prefix("secondary", bold=True)
        self._p_accent = self._sgr_prefix("accent")
        self._p_accent_bold = self._sgr_prefix("accent", bold=True)
        self._p_success_bold = self._sgr_prefix("success", bold=True)
        self._p_highlight = self._sgr_prefix(theme.highlight_fg, theme.highlight_bg, bold=True)
        self._p_info = self._sgr_prefix("info")
        self._p_info_bold = self._sgr_prefix("info", bold=True)
        self._p_warning_bold = self._sgr_prefix("warning", bold=True)
        self._p_error_bold = self._sgr_prefix("error", bold=True)
        self._p_fav = self._sgr_prefix("favorite")

        # Pre-rendered single-char symbols / badges
        self._box_vl_cache: dict[str, str] = {"border": style.paint("│", fg="border")}
        self._sym_play_cur = style.paint("▶", fg="success", bold=True)
        self._sym_sel = style.paint("▸", fg="accent")
        self._sym_space_muted = style.paint(" ", fg="muted")
        self._sym_queue = style.paint("⊕", fg="secondary", bold=True)
        self._sym_fav = style.paint("★", fg="favorite")
        self._sym_dot_sep = style.paint(" · ", fg="muted")
        self._badge_shuffle_hdr = style.paint("⤨", fg="info", bold=True)
        self._badge_rep_all_hdr = style.paint(RepeatMode.ALL.symbol, fg="accent", bold=True)
        self._badge_rep_one_hdr = style.paint(RepeatMode.ONE.symbol, fg="accent", bold=True)
        self._badge_shuffle_cmp = style.paint("⤨", fg="info")
        self._badge_rep_all_cmp = style.paint(RepeatMode.ALL.symbol, fg="accent")
        self._badge_rep_one_cmp = style.paint(RepeatMode.ONE.symbol, fg="accent")
        self._badge_eq_cmp = style.paint("EQ", fg="accent")
        self._vol_mute_str = style.paint("✕ MUTE", fg="error", bold=True)

        # Pre-decoded RGB triples for spectrum visualizer & fast ColorFn
        self._viz_rgb: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]] = (
            hex_to_rgb(theme.viz_low),
            hex_to_rgb(theme.viz_mid),
            hex_to_rgb(theme.viz_high),
        )
        self._viz_peak_prefix = self._sgr_prefix(theme.viz_peak, bold=True)
        self._viz_peak_glyph_cache: dict[str, str] = {}
        self._viz_level_prefix_cache: dict[float, str] = {}
        self._viz_cell_cache: dict[tuple[str, str], str] = {}
        self._viz_rgb_prefix_cache: dict[tuple[int, int, int], str] = {}
        self._cached_viz_color_fn: ColorFn | None = self._build_viz_color_fn()

        # Widget / table caches
        self._vu_cache: dict[int, tuple[str, ...]] = {}
        self._vol_gauge_cache: dict[tuple[bool, int, int, int], tuple[str, int]] = {}
        self._progress_bar_tables: dict[tuple[int, bool], _ProgressBarTable] = {}
        self._progress_bar_cache: dict[tuple[int, bool, int, int, int | None, int | None], str] = {}
        self._key_hints_cache: dict[tuple[PlayerMode, str, int | None], str] = {}
        self._box_bot_cache: dict[tuple[int, str], str] = {}
        self._box_blank_cache: dict[tuple[int, str], str] = {}
        self._box_top_cache: dict[tuple[str, str, int, str, str], str] = {}

        # Panel & row caches
        self._cache_header: tuple[Any, str] | None = None
        self._cache_hero: dict[tuple[int, int, bool], tuple[Any, Any, tuple[str, ...]]] = {}
        self._cache_hero_strip: tuple[Any, tuple[str, ...]] | None = None
        self._cache_progress: tuple[Any, tuple[str, ...]] | None = None
        self._cache_playlist: tuple[Any, tuple[str, ...]] | None = None
        self._playlist_row_cache: dict[Any, str] = {}
        self._cache_search: tuple[Any, tuple[str, ...]] | None = None
        self._search_row_cache: dict[Any, str] = {}
        self._cache_eq: tuple[Any, tuple[str, ...]] | None = None
        self._cache_help: dict[tuple[int, int], tuple[str, ...]] = {}
        self._cache_spotify: tuple[Any, tuple[str, ...]] | None = None
        self._spotify_row_cache: dict[Any, str] = {}
        self._cache_viz: tuple[Any, tuple[str, ...]] | None = None
        self._cache_footer: tuple[Any, tuple[str, ...]] | None = None
        self._cache_compact_l1: tuple[Any, str] | None = None
        self._cache_compact_viz: tuple[Any, str] | None = None
        self._cache_compact_bot: tuple[Any, str] | None = None
        self._rich_console_cache: dict[tuple[int, bool], tuple[Any, io.StringIO]] = {}
        self._last_lines = None

    def _sync_style_caches(self) -> None:
        theme = self.style.theme
        cap = self.capability
        if theme is not self._cache_theme or cap != self._cache_cap or self.style.capability != cap:
            self._rebuild_style_caches(theme, cap)

    def _build_viz_color_fn(self) -> ColorFn | None:
        if self.capability == ColorCapability.NONE:
            return None
        (r1, g1, b1), (r2, g2, b2), (r3, g3, b3) = self._viz_rgb
        dr12, dg12, db12 = r2 - r1, g2 - g1, b2 - b1
        dr23, dg23, db23 = r3 - r2, g3 - g2, b3 - b2
        cap = self.capability
        peak_prefix = self._viz_peak_prefix
        peak_glyph_cache = self._viz_peak_glyph_cache
        level_prefix_cache = self._viz_level_prefix_cache
        cell_cache = self._viz_cell_cache
        rgb_prefix_cache = self._viz_rgb_prefix_cache
        reset = ANSI_RESET

        def _level_prefix(level: float) -> str:
            pref = level_prefix_cache.get(level)
            if pref is not None:
                return pref
            if level <= 0.0 or level != level:
                rgb = (r1, g1, b1)
            elif level >= 1.0:
                rgb = (r3, g3, b3)
            elif level <= 0.5:
                u = level * 2.0
                rgb = (
                    int(r1 + dr12 * u + 0.5),
                    int(g1 + dg12 * u + 0.5),
                    int(b1 + db12 * u + 0.5),
                )
            else:
                u = (level - 0.5) * 2.0
                rgb = (
                    int(r2 + dr23 * u + 0.5),
                    int(g2 + dg23 * u + 0.5),
                    int(b2 + db23 * u + 0.5),
                )
            pref = rgb_prefix_cache.get(rgb)
            if pref is None:
                r, g, b = rgb
                if cap == ColorCapability.TRUECOLOR:
                    pref = f"\x1b[38;2;{r};{g};{b}m"
                elif cap == ColorCapability.ANSI256:
                    pref = f"\x1b[38;5;{rgb_to_xterm256(r, g, b)}m"
                else:
                    pref = f"\x1b[{rgb_to_ansi16(r, g, b)}m"
                if len(rgb_prefix_cache) >= 2048:
                    rgb_prefix_cache.clear()
                rgb_prefix_cache[rgb] = pref
            if len(level_prefix_cache) >= 1024:
                level_prefix_cache.clear()
            level_prefix_cache[level] = pref
            return pref

        def _color(glyph: str, level: float, is_peak: bool) -> str:
            if not glyph:
                return ""
            if is_peak:
                if len(glyph) == 1:
                    res = peak_glyph_cache.get(glyph)
                    if res is not None:
                        return res
                    res = f"{peak_prefix}{glyph}{reset}"
                    if len(peak_glyph_cache) < 256:
                        peak_glyph_cache[glyph] = res
                    return res
                return f"{peak_prefix}{glyph}{reset}"
            if len(glyph) == 1:
                pref = _level_prefix(level)
                ck = (glyph, pref)
                res = cell_cache.get(ck)
                if res is not None:
                    return res
                res = f"{pref}{glyph}{reset}"
                if len(cell_cache) >= 2048:
                    cell_cache.clear()
                cell_cache[ck] = res
                return res
            pref = _level_prefix(level)
            return f"{pref}{glyph}{reset}"

        return _color

    @property
    def theme_name(self) -> str:
        return self.style.theme.name

    @property
    def in_alt_screen(self) -> bool:
        return self._in_alt_screen

    def set_theme(self, theme_name: str) -> None:
        """Switch active color theme and invalidate cached frame."""
        self.style.set_theme(theme_name)
        if self._art is not None:
            self._art.set_theme(self.style.theme)
        self._last_frame = None
        self._last_lines = None
        self._rebuild_style_caches(self.style.theme, self.capability)

    def set_capability(self, capability: ColorCapability) -> None:
        """Update terminal color capability and invalidate cached frame."""
        self.capability = capability
        self.style.set_capability(capability)
        if self._art is not None:
            self._art.set_capability(capability)
        self._last_frame = None
        self._last_lines = None
        self._rebuild_style_caches(self.style.theme, self.capability)

    def get_size(self) -> tuple[int, int]:
        """Return ``(columns, rows)`` terminal dimensions."""
        sz = shutil.get_terminal_size((80, 24))
        return max(1, sz.columns), max(1, sz.lines)

    def _write(self, data: str) -> None:
        if data:
            self.stream.write(data)

    def _flush(self) -> None:
        flush = getattr(self.stream, "flush", None)
        if callable(flush):
            flush()

    # ------------------------------------------------------------------
    # Screen / Alt-buffer lifecycle
    # ------------------------------------------------------------------

    def enter_alt_screen(self) -> None:
        """Enter the alternate screen buffer and hide cursor (idempotent)."""
        if not self.is_tty or self._in_alt_screen:
            return
        if self._inline_lines > 0:
            self.clear_inline()
        self._write(_ALT_SCREEN_ENTER + _CURSOR_HIDE + _CLEAR_SCREEN_HOME)
        self._flush()
        self._in_alt_screen = True
        self._cursor_hidden = True
        self._needs_reset = True
        self._last_frame = None
        self._last_lines = None

    def leave_alt_screen(self) -> None:
        """Leave the alternate screen buffer and restore cursor (idempotent)."""
        if not self.is_tty or not self._in_alt_screen:
            return
        self._write(_CURSOR_SHOW + _ALT_SCREEN_LEAVE)
        self._flush()
        self._in_alt_screen = False
        self._cursor_hidden = False
        self._last_frame = None
        self._last_lines = None

    def clear_inline(self) -> None:
        """Erase any previously drawn inline COMPACT HUD lines cleanly."""
        if not self.is_tty or self._inline_lines <= 0:
            self._inline_lines = 0
            return
        n = self._inline_lines
        parts: list[str] = []
        if n > 1:
            parts.append(f"\x1b[{n - 1}A")
        for idx in range(n):
            parts.append("\r" + _CLEAR_EOL)
            if idx + 1 < n:
                parts.append("\n")
        if n > 1:
            parts.append(f"\x1b[{n - 1}A\r")
        else:
            parts.append("\r")
        self._write("".join(parts))
        self._flush()
        self._inline_lines = 0
        self._last_frame = None
        self._last_lines = None

    def print_block(self, text: str) -> None:
        """Print a multi-line static output block without corrupting inline HUD."""
        if self._inline_lines > 0:
            self.clear_inline()
        payload = text.rstrip("\n") + "\n"
        self._write(payload)
        self._flush()
        if "\x1b" in payload:
            self._needs_reset = True
        self._last_frame = None
        self._last_lines = None

    def cleanup(self) -> None:
        """Restore terminal cursor, leave alt screen, clear inline HUD, reset SGR.

        Strictly idempotent: subsequent calls after cleanup perform no writes.
        """
        if not self.is_tty:
            self._inline_lines = 0
            self._in_alt_screen = False
            self._cursor_hidden = False
            self._needs_reset = False
            self._last_frame = None
            self._last_lines = None
            return
        was_active = self._in_alt_screen or self._inline_lines > 0 or self._cursor_hidden or self._needs_reset
        if self._in_alt_screen:
            self.leave_alt_screen()
        elif self._inline_lines > 0:
            self.clear_inline()
        tail = ""
        if self._cursor_hidden:
            tail += _CURSOR_SHOW
            self._cursor_hidden = False
        if was_active and self.capability != ColorCapability.NONE:
            tail += ANSI_RESET
        self._needs_reset = False
        if tail:
            self._write(tail)
            self._flush()
        self._last_frame = None
        self._last_lines = None

    # ------------------------------------------------------------------
    # Live frame render entry point (with differential frame skipping)
    # ------------------------------------------------------------------

    def render(
        self,
        snapshot: PlayerSnapshot,
        *,
        size: tuple[int, int] | None = None,
        force: bool = False,
        now: float | None = None,
    ) -> bool:
        """Render *snapshot* to ``self.stream``.

        Returns ``True`` if a frame was written, ``False`` if skipped because
        output was identical to the previous frame or stream is non-TTY.
        """
        if not self.is_tty:
            return False

        if snapshot.theme_name and snapshot.theme_name != self.style.theme.name:
            self.set_theme(snapshot.theme_name)
        else:
            self._sync_style_caches()

        cols, rows = size if size is not None else self.get_size()
        cols = max(1, int(cols))
        rows = max(1, int(rows))
        if (cols, rows) != self._last_size:
            self._last_size = (cols, rows)
            self._last_frame = None
            self._last_lines = None

        if snapshot.view_mode == ViewMode.DASHBOARD:
            if not self._in_alt_screen:
                self.enter_alt_screen()
            lines = self.render_dashboard_lines(snapshot, cols, rows, now=now)
            if not force and self._last_frame is not None and lines == self._last_lines:
                return False
            body = (_CLEAR_EOL_CRLF.join(lines) + _CLEAR_EOL) if lines else ""
            if not force and body == self._last_frame:
                self._last_lines = lines
                return False
            self._write(_SYNC_BEGIN + _CURSOR_HOME + body + _SYNC_END)
            self._flush()
            self._needs_reset = True
            self._last_frame = body
            self._last_lines = lines
            return True

        # COMPACT inline HUD
        if self._in_alt_screen:
            self.leave_alt_screen()

        lines = self.render_compact_lines(snapshot, cols, rows, now=now)
        if (
            not force
            and self._last_frame is not None
            and len(lines) == self._inline_lines
            and lines == self._last_lines
        ):
            return False
        frame_key = "\n".join(lines)
        if not force and frame_key == self._last_frame and len(lines) == self._inline_lines:
            self._last_lines = lines
            return False

        prev_n = self._inline_lines
        out: list[str] = [_SYNC_BEGIN]
        if prev_n > 1:
            out.append(f"\x1b[{prev_n - 1}A")

        n_lines = len(lines)
        for idx, line in enumerate(lines):
            out.append("\r" + _CLEAR_EOL + line)
            if idx + 1 < n_lines:
                out.append("\n")

        extra = prev_n - n_lines
        if extra > 0:
            for _ in range(extra):
                out.append("\n\r" + _CLEAR_EOL)
            out.append(f"\x1b[{extra}A")

        out.append(_SYNC_END)
        self._write("".join(out))
        self._flush()
        self._inline_lines = n_lines
        self._needs_reset = True
        self._last_frame = frame_key
        self._last_lines = lines
        return True

    # ------------------------------------------------------------------
    # Shared atomic visual widgets
    # ------------------------------------------------------------------

    def _viz_color_fn(self) -> ColorFn | None:
        self._sync_style_caches()
        return self._cached_viz_color_fn

    def _render_mode_pill(self, mode: PlayerMode) -> str:
        return self._mode_pills[mode][0]

    def _render_status_toast(self, msg: StatusMessage, now: float | None = None) -> str:
        if not msg.is_visible(now):
            return ""
        icon = _LEVEL_ICONS.get(msg.level, "▸")
        color = _LEVEL_COLORS.get(msg.level, "info")
        return self.style.paint(f"{icon} {msg.text}", fg=color, bold=(msg.level == "err"))

    def _render_state_icon(self, status: PlaybackStatus) -> str:
        return self._state_icons[status]

    def _get_vu_table(self, width: int) -> tuple[str, ...]:
        w = max(2, width)
        table = self._vu_cache.get(w)
        if table is not None:
            return table
        style = self.style
        plain = self.capability == ColorCapability.NONE
        peak_hex = style.theme.viz_peak
        prefix = style.paint("VU ", fg="muted")
        filled_cells = [
            "▰"
            if plain
            else style.paint(
                "▰",
                fg=peak_hex if ((i + 0.5) / w) >= 0.85 else style.viz_color((i + 0.5) / w),
            )
            for i in range(w)
        ]
        entries: list[str] = []
        for filled in range(w + 1):
            empty_n = w - filled
            empty_s = (
                "▱" * empty_n
                if (plain or empty_n == 0)
                else style.paint("▱" * empty_n, fg="bar_empty")
            )
            entries.append(prefix + "".join(filled_cells[:filled]) + empty_s)
        table = tuple(entries)
        if len(self._vu_cache) >= 16:
            self._vu_cache.clear()
        self._vu_cache[w] = table
        return table

    def _render_vu_meter(self, level: float, width: int = 8) -> str:
        self._sync_style_caches()
        w = max(2, width)
        filled = int(round(_clamp01(level) * w))
        return self._get_vu_table(w)[filled]

    def _vol_gauge_with_width(
        self, audio: AudioSettings, *, bar_width: int = 6
    ) -> tuple[str, int]:
        if audio.muted:
            return self._vol_mute_str, 6
        pct = int(round(audio.volume * 100))
        if bar_width <= 0:
            bw = 0
            filled = 0
        else:
            bw = bar_width
            frac = max(0.0, min(1.0, audio.volume / 1.5))
            filled = int(round(frac * bw))
        key = (False, pct, bw, filled)
        cached = self._vol_gauge_cache.get(key)
        if cached is not None:
            return cached
        if pct > 150:
            vol_fg = "error"
        elif pct > 100:
            vol_fg = "warning"
        else:
            vol_fg = "success"
        label_plain = f"♪ {pct:3d}%"
        label = self.style.paint(label_plain, fg=vol_fg, bold=(pct > 100))
        if bw <= 0:
            res = (label, len(label_plain))
        else:
            empty = bw - filled
            bar = (
                (self.style.paint("━" * filled, fg=vol_fg) if filled else "")
                + (self.style.paint("─" * empty, fg="bar_empty") if empty else "")
            )
            res = (f"{label} {bar}", len(label_plain) + 1 + bw)
        if len(self._vol_gauge_cache) >= 256:
            self._vol_gauge_cache.clear()
        self._vol_gauge_cache[key] = res
        return res

    def _render_volume_gauge(self, audio: AudioSettings, *, bar_width: int = 6) -> str:
        return self._vol_gauge_with_width(audio, bar_width=bar_width)[0]

    def _get_progress_bar_table(self, width: int, show_knob: bool) -> _ProgressBarTable:
        key = (width, show_knob)
        tbl = self._progress_bar_tables.get(key)
        if tbl is not None:
            return tbl

        t = self.style.theme
        plain = self.capability == ColorCapability.NONE
        fill_ch = "━" if show_knob else "█"
        empty_ch = "─" if show_knob else "░"
        loop_empty_ch = empty_ch if plain else "╌"

        if plain:
            filled_cells = (fill_ch,) * width
            filled_prefixes = tuple(fill_ch * k for k in range(width + 1))
            empty_runs = tuple(empty_ch * k for k in range(width + 1))
            knob_cell = "●"
            a_cell = "["
            b_cell = "]"
            loop_filled_cell = fill_ch
            loop_empty_cell = empty_ch
            empty_cell = empty_ch
            loop_filled_prefix = ""
            loop_empty_prefix = ""
            empty_prefix = ""
        else:
            r1, g1, b1 = hex_to_rgb(t.bar_filled)
            r2, g2, b2 = hex_to_rgb(t.secondary)
            r3, g3, b3 = hex_to_rgb(t.accent)
            dr12, dg12, db12 = r2 - r1, g2 - g1, b2 - b1
            dr23, dg23, db23 = r3 - r2, g3 - g2, b3 - b2
            denom = max(1, width - 1)

            cell_prefixes: list[str] = []
            cells_list: list[str] = []
            for i in range(width):
                pos_t = i / denom
                if pos_t <= 0.0:
                    r, g, b = r1, g1, b1
                elif pos_t >= 1.0:
                    r, g, b = r3, g3, b3
                elif pos_t <= 0.5:
                    u = pos_t * 2.0
                    r = int(r1 + dr12 * u + 0.5)
                    g = int(g1 + dg12 * u + 0.5)
                    b = int(b1 + db12 * u + 0.5)
                else:
                    u = (pos_t - 0.5) * 2.0
                    r = int(r2 + dr23 * u + 0.5)
                    g = int(g2 + dg23 * u + 0.5)
                    b = int(b2 + db23 * u + 0.5)
                pref = self._rgb_fg_prefix(r, g, b)
                cell_prefixes.append(pref)
                cells_list.append(f"{pref}{fill_ch}{ANSI_RESET}" if pref else fill_ch)

            # Build run-coalesced filled prefixes so identical adjacent SGR codes merge
            prefixes_list: list[str] = [""]
            acc_parts: list[str] = []
            prev_pref: str | None = None
            run_len = 0
            for i in range(width):
                pref = cell_prefixes[i]
                if pref == prev_pref:
                    run_len += 1
                else:
                    if run_len > 0 and prev_pref is not None:
                        acc_parts.append(
                            f"{prev_pref}{fill_ch * run_len}{ANSI_RESET}"
                            if prev_pref
                            else (fill_ch * run_len)
                        )
                    prev_pref = pref
                    run_len = 1
                tail = (
                    f"{prev_pref}{fill_ch * run_len}{ANSI_RESET}"
                    if prev_pref
                    else (fill_ch * run_len)
                )
                prefixes_list.append("".join(acc_parts) + tail)

            filled_cells = tuple(cells_list)
            filled_prefixes = tuple(prefixes_list)
            empty_prefix = self._sgr_prefix(t.bar_empty)
            empty_runs = tuple(
                ""
                if k == 0
                else (f"{empty_prefix}{empty_ch * k}{ANSI_RESET}" if empty_prefix else empty_ch * k)
                for k in range(width + 1)
            )
            knob_cell = self.style.paint("●", fg=t.bar_knob, bold=True)
            a_cell = self.style.paint("[", fg=t.loop_marker, bold=True)
            b_cell = self.style.paint("]", fg=t.loop_marker, bold=True)
            loop_filled_prefix = self._sgr_prefix(t.loop_marker)
            loop_empty_prefix = loop_filled_prefix
            loop_filled_cell = (
                f"{loop_filled_prefix}{fill_ch}{ANSI_RESET}" if loop_filled_prefix else fill_ch
            )
            loop_empty_cell = (
                f"{loop_empty_prefix}{loop_empty_ch}{ANSI_RESET}"
                if loop_empty_prefix
                else loop_empty_ch
            )
            empty_cell = empty_runs[1]

        tbl = _ProgressBarTable(
            width=width,
            show_knob=show_knob,
            plain=plain,
            filled_cells=filled_cells,
            filled_prefixes=filled_prefixes,
            empty_runs=empty_runs,
            knob_cell=knob_cell,
            a_cell=a_cell,
            b_cell=b_cell,
            loop_filled_cell=loop_filled_cell,
            loop_empty_cell=loop_empty_cell,
            empty_cell=empty_cell,
            loop_filled_prefix=loop_filled_prefix,
            loop_empty_prefix=loop_empty_prefix,
            empty_prefix=empty_prefix,
            fill_ch=fill_ch,
            empty_ch=empty_ch,
            loop_empty_ch=loop_empty_ch,
        )
        if len(self._progress_bar_tables) >= 32:
            self._progress_bar_tables.clear()
        self._progress_bar_tables[key] = tbl
        return tbl

    def _render_progress_bar_quantized(
        self,
        w: int,
        show_knob: bool,
        filled_count: int,
        knob_pos: int,
        a_idx: int | None,
        b_idx: int | None,
    ) -> str:
        tbl = self._get_progress_bar_table(w, show_knob)
        if a_idx is None and b_idx is None:
            if knob_pos >= 0:
                return (
                    tbl.filled_prefixes[knob_pos]
                    + tbl.knob_cell
                    + tbl.empty_runs[w - 1 - knob_pos]
                )
            return tbl.filled_prefixes[filled_count] + tbl.empty_runs[w - filled_count]

        ck = (w, show_knob, filled_count, knob_pos, a_idx, b_idx)
        cached = self._progress_bar_cache.get(ck)
        if cached is not None:
            return cached

        lo_loop = min(a_idx, b_idx) if (a_idx is not None and b_idx is not None) else -1
        hi_loop = max(a_idx, b_idx) if (a_idx is not None and b_idx is not None) else -2
        cells: list[str] = []
        plain = tbl.plain
        filled_cells = tbl.filled_cells
        i = 0
        while i < w:
            if i == knob_pos:
                cells.append(tbl.knob_cell)
                i += 1
            elif a_idx is not None and i == a_idx:
                cells.append(tbl.a_cell)
                i += 1
            elif b_idx is not None and i == b_idx:
                cells.append(tbl.b_cell)
                i += 1
            elif i < filled_count:
                if lo_loop <= i <= hi_loop:
                    # Coalesce contiguous loop-filled run
                    start = i
                    i += 1
                    while (
                        i < filled_count
                        and i <= hi_loop
                        and i != knob_pos
                        and i != a_idx
                        and i != b_idx
                    ):
                        i += 1
                    run_n = i - start
                    if plain or not tbl.loop_filled_prefix:
                        cells.append(tbl.fill_ch * run_n)
                    else:
                        cells.append(f"{tbl.loop_filled_prefix}{tbl.fill_ch * run_n}{ANSI_RESET}")
                else:
                    cells.append(filled_cells[i])
                    i += 1
            else:
                if lo_loop <= i <= hi_loop:
                    start = i
                    i += 1
                    while (
                        i < w
                        and i <= hi_loop
                        and i != knob_pos
                        and i != a_idx
                        and i != b_idx
                    ):
                        i += 1
                    run_n = i - start
                    if plain or not tbl.loop_empty_prefix:
                        cells.append(tbl.loop_empty_ch * run_n)
                    else:
                        cells.append(
                            f"{tbl.loop_empty_prefix}{tbl.loop_empty_ch * run_n}{ANSI_RESET}"
                        )
                else:
                    start = i
                    i += 1
                    while (
                        i < w
                        and not (lo_loop <= i <= hi_loop)
                        and i != knob_pos
                        and i != a_idx
                        and i != b_idx
                    ):
                        i += 1
                    cells.append(tbl.empty_runs[i - start])

        res = "".join(cells)
        if len(self._progress_bar_cache) >= 64:
            self._progress_bar_cache.clear()
        self._progress_bar_cache[ck] = res
        return res

    def _render_progress_bar(
        self,
        frac: float,
        width: int,
        *,
        loop: LoopPoints | None = None,
        duration_ns: int | None = None,
        show_knob: bool = True,
    ) -> str:
        self._sync_style_caches()
        w = max(4, width)
        f = _clamp01(frac)
        knob_pos = min(w - 1, int(f * (w - 1) + 0.5)) if show_knob and w >= 6 else -1
        filled_count = int(f * w) if not show_knob else knob_pos

        a_idx: int | None = None
        b_idx: int | None = None
        if loop is not None and duration_ns and duration_ns > 0:
            if loop.start_ns is not None:
                a_idx = max(0, min(w - 1, int((loop.start_ns / duration_ns) * (w - 1) + 0.5)))
            if loop.end_ns is not None:
                b_idx = max(0, min(w - 1, int((loop.end_ns / duration_ns) * (w - 1) + 0.5)))

        return self._render_progress_bar_quantized(
            w, show_knob, filled_count, knob_pos, a_idx, b_idx
        )

    def _render_granular_bar(self, frac: float, width: int) -> str:
        """Render a sub-cell 8x-precision progress bar using Unicode eighth blocks."""
        self._sync_style_caches()
        w = max(4, width)
        f = _clamp01(frac)
        total_eighths = int(round(f * w * 8))
        full = min(w, total_eighths // 8)
        rem = 0 if full >= w else (total_eighths % 8)
        empty = max(0, w - full - (1 if rem > 0 else 0))

        plain = self.style.capability == ColorCapability.NONE
        if plain:
            mid = _EIGHTH_BLOCKS[rem] if rem > 0 else ""
            return ("█" * full) + mid + ("░" * empty)

        tbl = self._get_progress_bar_table(w, False)
        out_parts: list[str] = []
        if full > 0:
            out_parts.append(tbl.filled_prefixes[full])
        if rem > 0:
            out_parts.append(self.style.paint(_EIGHTH_BLOCKS[rem], fg="accent"))
        if empty > 0:
            out_parts.append(tbl.empty_runs[empty])
        return "".join(out_parts)

    def _render_input_widget(
        self,
        buf: str,
        cursor: int,
        hint: str,
        max_width: int,
        *,
        force_slash: bool = False,
        prompt: str | None = None,
        prompt_fg: str = "primary",
    ) -> str:
        """Render styled command/search prompt with visible cursor and ghost hint."""
        if max_width <= 2:
            return ""
        if prompt is not None:
            prompt_plain = prompt
            prompt_styled = self.style.paint(prompt, fg=prompt_fg, bold=True)
            body = buf
            cur = max(0, min(cursor, len(body)))
        elif force_slash:
            prompt_plain = "/ "
            prompt_styled = self.style.paint("/", fg="accent", bold=True) + " "
            body = buf
            cur = max(0, min(cursor, len(body)))
        elif buf.startswith("/"):
            prompt_plain = "/"
            prompt_styled = self.style.paint("/", fg="accent", bold=True)
            body = buf[1:]
            cur = max(0, min(cursor - 1, len(body)))
        elif buf.startswith(":"):
            prompt_plain = "❯ "
            prompt_styled = self.style.paint("❯ ", fg="primary", bold=True)
            body = buf[1:]
            cur = max(0, min(cursor - 1, len(body)))
        else:
            prompt_plain = "❯ "
            prompt_styled = self.style.paint("❯ ", fg="primary", bold=True)
            body = buf
            cur = max(0, min(cursor, len(body)))

        avail = max(1, max_width - _plain_width(prompt_plain))
        before = body[:cur]
        at_cur = body[cur : cur + 1]
        after = body[cur + 1 :] if at_cur else ""

        max_before = max(0, avail - 2)
        while _plain_width(before) > max_before and before:
            before = before[1:]

        used = _plain_width(before)
        if at_cur:
            cursor_glyph = (
                self.style.paint(at_cur, fg="mode_normal_fg", bg="primary", bold=True)
                if self.capability != ColorCapability.NONE
                else at_cur
            )
            used += _plain_width(at_cur)
        else:
            cursor_glyph = (
                self.style.paint("▏", fg="primary", bold=True)
                if self.capability != ColorCapability.NONE
                else "_"
            )
            used += 1

        rem = max(0, avail - used)
        after_fit = truncate_cells(after, rem, ellipsis="") if rem > 0 and after else ""
        rem -= _plain_width(after_fit)

        hint_styled = ""
        if hint and not after and rem > 0:
            hint_fit = truncate_cells(hint, rem, ellipsis="")
            if hint_fit:
                hint_styled = self.style.paint(hint_fit, fg="muted", dim=True)

        rendered = (
            prompt_styled
            + self.style.paint(before, fg="text")
            + cursor_glyph
            + self.style.paint(after_fit, fg="text")
            + hint_styled
        )
        return _fit_cells(rendered, max_width, ellipsis="")

    def _box(
        self,
        title_left: str,
        body_lines: Sequence[str],
        width: int,
        *,
        title_right: str = "",
        border_fg: str = "border",
        title_fg: str = "primary",
        pre_fitted: bool = False,
        title_right_w: int | None = None,
    ) -> list[str]:
        """Render a rounded Unicode panel box with exact visual width *width*."""
        if width < 4:
            return [_fit_cells(line, width) for line in body_lines]
        inner_w = width - 2
        b_col = border_fg

        # Top border (cached by exact parameters)
        top_key = (title_left, title_right, width, b_col, title_fg)
        top_line = self._box_top_cache.get(top_key)
        if top_line is None:
            tl_text = f" {title_left} " if title_left else ""
            tr_text = f" {title_right} " if title_right else ""
            tl_w = _plain_width(tl_text) if tl_text else 0
            if not tr_text:
                tr_w = 0
            elif title_right_w is not None:
                tr_w = title_right_w + 2
            else:
                tr_w = cell_width(tr_text)

            if tl_w + tr_w + 2 > inner_w:
                if tr_w > 0 and inner_w > tl_w + 3:
                    tr_text = truncate_cells(tr_text, inner_w - tl_w - 2)
                    tr_w = cell_width(tr_text)
                else:
                    tr_text = ""
                    tr_w = 0
                    tl_text = truncate_cells(tl_text, max(0, inner_w - 2))
                    tl_w = cell_width(tl_text)

            left_bar = "─" if tl_w else ""
            right_bar = "─" if tr_w else ""
            mid_len = max(0, inner_w - len(left_bar) - tl_w - tr_w - len(right_bar))
            raw_top = (
                self.style.paint("╭" + left_bar, fg=b_col)
                + (self.style.paint(tl_text, fg=title_fg, bold=True) if tl_text else "")
                + self.style.paint("─" * mid_len, fg=b_col)
                + (tr_text if "\x1b" in tr_text else self.style.paint(tr_text, fg="text_dim"))
                + self.style.paint(right_bar + "╮", fg=b_col)
            )
            if len(left_bar) + tl_w + mid_len + tr_w + len(right_bar) == inner_w:
                top_line = raw_top
            else:
                top_line = _fit_cells(raw_top, width)
            if len(self._box_top_cache) >= 128:
                self._box_top_cache.clear()
            self._box_top_cache[top_key] = top_line

        vl = self._box_vl_cache.get(b_col)
        if vl is None:
            vl = self.style.paint("│", fg=b_col)
            self._box_vl_cache[b_col] = vl

        bot_key = (width, b_col)
        bot_line = self._box_bot_cache.get(bot_key)
        if bot_line is None:
            bot_line = self.style.paint("╰" + ("─" * inner_w) + "╯", fg=b_col)
            if len(self._box_bot_cache) >= 64:
                self._box_bot_cache.clear()
            self._box_bot_cache[bot_key] = bot_line

        rows: list[str] = [top_line]
        if pre_fitted:
            rows.extend(f"{vl}{line}{vl}" for line in body_lines)
        else:
            blank_row = self._box_blank_cache.get(bot_key)
            if blank_row is None:
                blank_row = f"{vl}{' ' * inner_w}{vl}"
                if len(self._box_blank_cache) >= 64:
                    self._box_blank_cache.clear()
                self._box_blank_cache[bot_key] = blank_row
            for line in body_lines:
                if not line:
                    rows.append(blank_row)
                else:
                    fitted = _fit_cells(line, inner_w, pad=True)
                    rows.append(f"{vl}{fitted}{vl}")

        rows.append(bot_line)
        return rows

    # ------------------------------------------------------------------
    # View 1: COMPACT inline HUD (2–3 lines)
    # ------------------------------------------------------------------

    def render_compact_lines(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        height: int,
        *,
        now: float | None = None,
    ) -> list[str]:
        """Build 2–3 inline HUD lines guaranteed to fit within ``(width, height)``."""
        self._sync_style_caches()
        w = max(1, int(width))
        h = max(1, int(height))

        if now is None and (
            (snapshot.timer.active and snapshot.timer.mode == "time")
            or bool(snapshot.message.text)
        ):
            now = time.monotonic()

        lines: list[str] = [self._compact_line1(snapshot, w, now=now)]

        show_viz = snapshot.visualizer != VisualizerStyle.OFF and h >= 6 and w >= 28
        if show_viz and len(lines) + 2 <= h:
            lines.append(self._compact_viz_line(snapshot, w))

        if len(lines) < h:
            lines.append(self._compact_bottom_line(snapshot, w, now=now))

        return lines[:h]

    def _compact_line1(
        self, snapshot: PlayerSnapshot, width: int, *, now: float | None = None
    ) -> str:
        dur = snapshot.duration_ns
        pos = max(0, snapshot.position_ns)
        frac = min(1.0, pos / dur) if dur and dur > 0 else 0.0
        pct = int(round(frac * 100))

        pos_txt = _format_time_cached(pos)
        dur_txt = _format_time_cached(dur)
        time_len = len(pos_txt) + 1 + len(dur_txt)

        tmr = _format_timer_short(snapshot.timer, now)
        eq_nf = _is_eq_non_flat(snapshot.audio)
        track = snapshot.track
        track_fav = bool(track is not None and track.favorite)
        title_raw = track.display_label if track is not None else "No track"
        total = max(0, snapshot.total_tracks)
        loop = snapshot.loop

        # Compute badge plain widths without ANSI stripping
        badge_count = 0
        badge_plain_w = 0
        if snapshot.shuffle:
            badge_count += 1
            badge_plain_w += 1
        if snapshot.repeat != RepeatMode.OFF:
            badge_count += 1
            badge_plain_w += len(snapshot.repeat.symbol)
        if snapshot.queue_len > 0:
            q_txt = f"Q:{snapshot.queue_len}"
            badge_count += 1
            badge_plain_w += len(q_txt)
        else:
            q_txt = ""
        if abs(snapshot.audio.speed - 1.0) >= 0.005:
            spd_txt = f"{snapshot.audio.speed:g}x"
            badge_count += 1
            badge_plain_w += len(spd_txt)
        else:
            spd_txt = ""
        if eq_nf:
            badge_count += 1
            badge_plain_w += 2
        if track_fav:
            badge_count += 1
            badge_plain_w += 1
        if tmr:
            badge_count += 1
            badge_plain_w += len(tmr)
        if loop.has_a or loop.has_b:
            ab_tag = "A-B" if loop.active else ("A·" if loop.has_a else "·B")
            badge_count += 1
            badge_plain_w += len(ab_tag) + 2
        else:
            ab_tag = ""

        idx_text = f"{snapshot.track_index + 1}/{total}" if total > 0 else "0/0"
        badge_w_full = badge_plain_w + max(0, badge_count - 1)
        if width < 48:
            bar_w = max(5, min(10, width - time_len - len(idx_text) - 18))
        else:
            bar_w = max(8, min(24, width - time_len - len(idx_text) - badge_w_full - 30))

        show_bar = bar_w >= 4 and width >= 34
        if show_bar:
            bw_eff = max(4, bar_w)
            filled_count = int(frac * bw_eff)
            a_idx: int | None = None
            b_idx: int | None = None
            if dur and dur > 0:
                if loop.start_ns is not None:
                    a_idx = max(0, min(bw_eff - 1, int((loop.start_ns / dur) * (bw_eff - 1) + 0.5)))
                if loop.end_ns is not None:
                    b_idx = max(0, min(bw_eff - 1, int((loop.end_ns / dur) * (bw_eff - 1) + 0.5)))
        else:
            bw_eff = 0
            filled_count = 0
            a_idx = None
            b_idx = None

        key = (
            width,
            snapshot.status,
            pos_txt,
            dur_txt,
            pct,
            show_bar,
            bw_eff,
            filled_count,
            a_idx,
            b_idx,
            snapshot.shuffle,
            snapshot.repeat,
            q_txt,
            spd_txt,
            eq_nf,
            track_fav,
            tmr,
            ab_tag,
            idx_text,
            title_raw,
        )
        cached = self._cache_compact_l1
        if cached is not None and cached[0] == key:
            return cached[1]

        state_s = self._state_icons[snapshot.status]
        time_s = (
            self.style.paint(pos_txt, fg="info")
            + self.style.paint("/", fg="muted")
            + self.style.paint(dur_txt, fg="text_dim")
        )

        badges: list[str] = []
        badge_ws: list[int] = []
        if snapshot.shuffle:
            badges.append(self._badge_shuffle_cmp)
            badge_ws.append(1)
        if snapshot.repeat == RepeatMode.ALL:
            badges.append(self._badge_rep_all_cmp)
            badge_ws.append(len(RepeatMode.ALL.symbol))
        elif snapshot.repeat == RepeatMode.ONE:
            badges.append(self._badge_rep_one_cmp)
            badge_ws.append(len(RepeatMode.ONE.symbol))
        if q_txt:
            badges.append(self.style.paint(q_txt, fg="secondary"))
            badge_ws.append(len(q_txt))
        if spd_txt:
            badges.append(self.style.paint(spd_txt, fg="warning"))
            badge_ws.append(len(spd_txt))
        if eq_nf:
            badges.append(self._badge_eq_cmp)
            badge_ws.append(2)
        if track_fav:
            badges.append(self._sym_fav)
            badge_ws.append(1)
        if tmr:
            badges.append(self.style.paint(tmr, fg="warning"))
            badge_ws.append(len(tmr))
        if ab_tag:
            badges.append(self.style.paint(f"[{ab_tag}]", fg="loop_marker"))
            badge_ws.append(len(ab_tag) + 2)

        idx_s = self.style.paint(idx_text, fg="primary")
        pct_s = self.style.paint(f"{pct:3d}%", fg="secondary")

        if width < 48:
            used_badges = badges[:2]
            used_badge_ws = badge_ws[:2]
        else:
            used_badges = badges
            used_badge_ws = badge_ws
        badge_str = " ".join(used_badges)
        badge_str_w = sum(used_badge_ws) + max(0, len(used_badge_ws) - 1)

        bar_s = (
            self._render_progress_bar_quantized(bw_eff, False, filled_count, -1, a_idx, b_idx)
            if show_bar
            else ""
        )

        prefix_parts = [state_s, time_s]
        prefix_w = 1 + 2 + time_len
        if bar_s:
            prefix_parts.append(bar_s)
            prefix_w += 2 + bw_eff
        if width >= 44:
            prefix_parts.append(pct_s)
            prefix_w += 2 + 4
        if badge_str:
            prefix_parts.append(badge_str)
            prefix_w += 2 + badge_str_w
        prefix_parts.append(idx_s)
        prefix_w += 2 + len(idx_text)
        prefix = "  ".join(prefix_parts)

        rem = width - prefix_w - 2
        if rem >= 4:
            title_fit = truncate_cells(title_raw, rem)
            res = f"{prefix}  {self.style.paint(title_fit, fg='text', bold=True)}"
        else:
            res = _fit_cells(prefix, width)

        self._cache_compact_l1 = (key, res)
        return res

    def _compact_viz_line(self, snapshot: PlayerSnapshot, width: int) -> str:
        vol_bar_w = 5 if width >= 56 else 0
        vu_w = 6 if width >= 52 else 4
        vu_filled = int(round(_clamp01(snapshot.vu_level) * vu_w))
        vol_s, vol_w = self._vol_gauge_with_width(snapshot.audio, bar_width=vol_bar_w)

        key = (
            width,
            snapshot.visualizer,
            snapshot.spectrum_bars,
            snapshot.spectrum_peaks,
            vu_filled,
            vol_s,
        )
        cached = self._cache_compact_viz
        if cached is not None and cached[0] == key:
            return cached[1]

        vu_s = self._get_vu_table(vu_w)[vu_filled]
        right = f"{vu_s}  {vol_s}"
        right_w = (3 + vu_w) + 2 + vol_w
        spec_w = max(6, width - right_w - 3)
        bars = _resample_values(snapshot.spectrum_bars, spec_w)
        if snapshot.spectrum_peaks:
            peaks = (
                bars
                if snapshot.spectrum_peaks is snapshot.spectrum_bars
                else _resample_values(snapshot.spectrum_peaks, spec_w)
            )
        else:
            peaks = bars
        render_single_row, _ = _get_spectrum_renderers()
        spec_s = render_single_row(
            bars,
            peaks,
            style=snapshot.visualizer,
            color_fn=self._cached_viz_color_fn,
        )
        if snapshot.visualizer != VisualizerStyle.OFF and width >= right_w + 9:
            res = f"{spec_s}   {right}"
        else:
            res = _join_lr(spec_s, right, width, min_gap=2)
        self._cache_compact_viz = (key, res)
        return res

    def _compact_bottom_line(
        self, snapshot: PlayerSnapshot, width: int, *, now: float | None = None
    ) -> str:
        mode = snapshot.mode
        msg = snapshot.message
        toast_key = (msg.text, msg.level) if msg.is_visible(now) else None

        if mode == PlayerMode.NORMAL and snapshot.input_buffer:
            mode_key: Any = (
                "in",
                snapshot.input_buffer,
                snapshot.cursor_pos,
                snapshot.completion_hint,
            )
        elif mode == PlayerMode.SEARCH:
            mode_key = ("srch", snapshot.search_query, len(snapshot.search_matches))
        elif mode == PlayerMode.SPOTIFY:
            phase = snapshot.spotify_phase or "input"
            if phase == "input":
                mode_key = (
                    "sp_in",
                    snapshot.input_buffer,
                    snapshot.cursor_pos,
                    snapshot.spotify_error,
                    toast_key,
                )
            elif phase == "working":
                mode_key = ("sp_wk", snapshot.spotify_progress, toast_key)
            elif phase == "choice":
                mode_key = ("sp_ch", snapshot.spotify_summary, toast_key)
            else:
                mode_key = ("sp_other", phase)
        else:
            mode_key = ("std", toast_key)

        key = (width, mode, mode_key)
        cached = self._cache_compact_bot
        if cached is not None and cached[0] == key:
            return cached[1]

        pill, pill_w = self._mode_pills[mode]
        avail = width - pill_w - 2
        if avail <= 0:
            res = _fit_cells(pill, width) if pill_w > width else pill
            self._cache_compact_bot = (key, res)
            return res

        if mode == PlayerMode.NORMAL and snapshot.input_buffer:
            inp = self._render_input_widget(
                snapshot.input_buffer,
                snapshot.cursor_pos,
                snapshot.completion_hint,
                avail,
            )
            res = f"{pill}  {inp}"
        elif mode == PlayerMode.SEARCH:
            mcount_txt = f"({len(snapshot.search_matches)})"
            mcount = self.style.paint(mcount_txt, fg="info")
            q_avail = max(4, avail - len(mcount_txt) - 2)
            inp = self._render_input_widget(
                snapshot.search_query,
                len(snapshot.search_query),
                "",
                q_avail,
                force_slash=True,
            )
            res = _fit_cells(f"{pill}  {inp}  {mcount}", width)
        elif mode == PlayerMode.SPOTIFY:
            phase = snapshot.spotify_phase or "input"
            if phase == "input":
                if snapshot.input_buffer:
                    parsed = _get_parse_spotify_url()(snapshot.input_buffer)
                    if parsed is not None:
                        tag_txt = f"[{parsed[0]}]"
                        tag = self.style.paint(tag_txt, fg="success", bold=True)
                        tag_w = len(tag_txt) + 2
                    else:
                        tag = ""
                        tag_w = 0
                    inp_avail = max(4, avail - tag_w)
                    inp = self._render_input_widget(
                        snapshot.input_buffer,
                        snapshot.cursor_pos,
                        "",
                        inp_avail,
                        prompt="♪ ",
                        prompt_fg="success",
                    )
                    res = _fit_cells(f"{pill}  {inp}  {tag}" if tag else f"{pill}  {inp}", width)
                elif snapshot.spotify_error:
                    err_s = self.style.paint(f"✖ {snapshot.spotify_error}", fg="error", bold=True)
                    res = f"{pill}  {_fit_cells(err_s, avail)}"
                elif toast_key is not None:
                    toast = self._render_status_toast(msg, now=now)
                    res = f"{pill}  {_fit_cells(toast, avail)}"
                else:
                    hint = self._mode_hint_text(PlayerMode.SPOTIFY, compact=True)
                    if avail >= 10:
                        res = f"{pill}  {_fit_cells(self.style.paint(hint, fg='muted'), avail)}"
                    else:
                        res = pill
            elif phase == "working":
                prog = snapshot.spotify_progress or (
                    msg.text if toast_key is not None else "Resolving Spotify link…"
                )
                res = f"{pill}  {_fit_cells(self.style.paint(f'▸ {prog}', fg='info', bold=True), avail)}"
            elif phase == "choice":
                summary = snapshot.spotify_summary or (
                    msg.text if toast_key is not None else "Spotify ready"
                )
                has_fail = "failed" in summary.lower()
                hint_tail = (
                    "r:replace a:add f:retry Esc:cancel"
                    if has_fail
                    else "r:replace a:add Esc:cancel"
                )
                choice_s = self.style.paint(
                    f"✔ {summary} · {hint_tail}",
                    fg="warning" if has_fail else "success",
                    bold=True,
                )
                res = f"{pill}  {_fit_cells(choice_s, avail)}"
            else:
                res = pill
        elif toast_key is not None:
            toast = self._render_status_toast(msg, now=now)
            res = f"{pill}  {_fit_cells(toast, avail)}"
        else:
            hint = self._mode_hint_text(mode, compact=True)
            if hint and avail >= 10:
                res = f"{pill}  {_fit_cells(self.style.paint(hint, fg='muted'), avail)}"
            else:
                res = pill

        self._cache_compact_bot = (key, res)
        return res

    # ------------------------------------------------------------------
    # View 2: DASHBOARD alternate-screen TUI
    # ------------------------------------------------------------------

    def render_dashboard_lines(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        height: int,
        *,
        now: float | None = None,
    ) -> list[str]:
        """Build exact *height* lines of the full dashboard TUI, all ``<= width``."""
        self._sync_style_caches()
        w = max(1, int(width))
        h = max(1, int(height))

        if now is None and (
            (snapshot.timer.active and snapshot.timer.mode == "time")
            or bool(snapshot.message.text)
        ):
            now = time.monotonic()

        header_line = self._dash_header(snapshot, w, now=now)
        footer_lines = self._dash_footer(snapshot, w, include_hints=(h >= 14), now=now)
        progress_lines = self._dash_progress_panel(snapshot, w, boxed=(h >= 16))

        fixed_h = 1 + len(footer_lines) + len(progress_lines)
        rem = max(0, h - fixed_h)

        middle: list[str]
        if rem > 0:
            mode = snapshot.mode
            if mode in (
                PlayerMode.PLAYLIST,
                PlayerMode.SEARCH,
                PlayerMode.EQ,
                PlayerMode.HELP,
                PlayerMode.SPOTIFY,
            ):
                middle = self._dash_modal_middle(snapshot, w, rem, now=now)
            else:
                middle = self._dash_main_middle(snapshot, w, rem)
        else:
            middle = []

        all_lines = [header_line, *middle, *progress_lines, *footer_lines]
        n = len(all_lines)
        if n < h:
            all_lines.extend([""] * (h - n))
        elif n > h:
            del all_lines[h:]
        return all_lines

    def _dash_header(
        self, snapshot: PlayerSnapshot, width: int, *, now: float | None = None
    ) -> str:
        total = max(0, snapshot.total_tracks)
        tmr = _format_timer_short(snapshot.timer, now)
        show_vol = width >= 52
        vol_s, vol_w = (
            self._vol_gauge_with_width(snapshot.audio, bar_width=0)
            if show_vol
            else ("", 0)
        )
        key = (
            width,
            snapshot.track_index,
            total,
            snapshot.shuffle,
            snapshot.repeat,
            snapshot.queue_len,
            tmr,
            vol_s,
        )
        cached = self._cache_header
        if cached is not None and cached[0] == key:
            return cached[1]

        if width >= 54:
            left = self._header_left_full
            left_w = self._header_left_full_w
        else:
            left = self._brand_str
            left_w = self._brand_w

        pills: list[str] = []
        right_w = 0
        idx_s = f"{snapshot.track_index + 1}/{total}" if total > 0 else "0/0"
        pills.append(self.style.paint(idx_s, fg="primary", bold=True))
        right_w += len(idx_s)

        if snapshot.shuffle:
            pills.append(self._badge_shuffle_hdr)
            right_w += 3  # 2 sep + 1 glyph
        if snapshot.repeat == RepeatMode.ALL:
            pills.append(self._badge_rep_all_hdr)
            right_w += 2 + len(RepeatMode.ALL.symbol)
        elif snapshot.repeat == RepeatMode.ONE:
            pills.append(self._badge_rep_one_hdr)
            right_w += 2 + len(RepeatMode.ONE.symbol)
        if snapshot.queue_len > 0:
            q_s = f"Q:{snapshot.queue_len}"
            pills.append(self.style.paint(q_s, fg="secondary", bold=True))
            right_w += 2 + len(q_s)
        if tmr:
            pills.append(self.style.paint(tmr, fg="warning", bold=True))
            right_w += 2 + len(tmr)
        if show_vol:
            pills.append(vol_s)
            right_w += 2 + vol_w

        right = "  ".join(pills)
        if left_w + 1 + right_w <= width:
            res = left + (" " * (width - left_w - right_w)) + right
        else:
            res = _join_lr(left, right, width, min_gap=1)

        self._cache_header = (key, res)
        return res

    def _dash_main_middle(
        self, snapshot: PlayerSnapshot, width: int, avail_h: int
    ) -> list[str]:
        """Allocate vertical budget across Hero, Visualizer, and Playlist Preview."""
        show_viz = snapshot.visualizer != VisualizerStyle.OFF and avail_h >= 8
        show_playlist = bool(snapshot.playlist_items) and avail_h >= 15

        if show_viz and show_playlist:
            hero_h = min(10, max(6, avail_h // 3))
            viz_h = min(8, max(4, (avail_h - hero_h) // 2))
            pl_h = max(4, avail_h - hero_h - viz_h)
            if hero_h + viz_h + pl_h > avail_h:
                pl_h = max(0, avail_h - hero_h - viz_h)
        elif show_viz:
            hero_h = min(10, max(5, avail_h // 2 + 1))
            viz_h = max(3, avail_h - hero_h)
            if hero_h + viz_h > avail_h:
                hero_h = max(3, avail_h - viz_h)
            pl_h = 0
        elif show_playlist:
            hero_h = min(10, max(5, avail_h // 2))
            viz_h = 0
            pl_h = max(4, avail_h - hero_h)
        else:
            hero_h = avail_h
            viz_h = 0
            pl_h = 0

        lines: list[str] = []
        if hero_h >= 3:
            lines.extend(self._dash_hero_panel(snapshot, width, hero_h))
        elif hero_h > 0:
            lines.extend(self._dash_compact_hero_strip(snapshot, width, hero_h))

        if viz_h >= 3:
            lines.extend(self._dash_viz_panel(snapshot, width, viz_h))

        if pl_h >= 4:
            lines.extend(
                self._dash_playlist_panel(snapshot, width, pl_h, interactive=False)
            )

        if len(lines) < avail_h:
            lines.extend([""] * (avail_h - len(lines)))
        return lines[:avail_h]

    def _dash_modal_middle(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        avail_h: int,
        *,
        now: float | None = None,
    ) -> list[str]:
        """Render optional mini Now-Playing strip + active modal Context Panel."""
        lines: list[str] = []
        if avail_h >= 13:
            strip_h = 4
            lines.extend(self._dash_hero_panel(snapshot, width, strip_h, allow_art=False))
            ctx_h = avail_h - strip_h
        else:
            ctx_h = avail_h

        mode = snapshot.mode
        if mode == PlayerMode.PLAYLIST:
            lines.extend(self._dash_playlist_panel(snapshot, width, ctx_h, interactive=True))
        elif mode == PlayerMode.SEARCH:
            lines.extend(self._dash_search_panel(snapshot, width, ctx_h))
        elif mode == PlayerMode.EQ:
            lines.extend(self._dash_eq_panel(snapshot, width, ctx_h))
        elif mode == PlayerMode.HELP:
            lines.extend(self._dash_help_panel(width, ctx_h))
        elif mode == PlayerMode.SPOTIFY:
            lines.extend(self._dash_spotify_panel(snapshot, width, ctx_h, now=now))

        if len(lines) < avail_h:
            lines.extend([""] * (avail_h - len(lines)))
        return lines[:avail_h]

    def _dash_compact_hero_strip(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        track = snapshot.track
        if track is None:
            tk: Any = None
        else:
            tk = (
                track.path,
                track.favorite,
                track.meta.title,
                track.meta.artist,
                track.meta.album_artist,
            )
        key = (width, height, snapshot.status, tk)
        cached = self._cache_hero_strip
        if cached is not None and cached[0] == key:
            return list(cached[1])

        state = self._state_icons[snapshot.status]
        title = track.display_title if track else "No track loaded"
        artist = track.display_artist if track else ""
        fav = (" " + self._sym_fav) if (track and track.favorite) else ""
        row1 = f" {state} {self.style.paint(title, fg='text', bold=True)}{fav}"
        rows = [_fit_cells(row1, width)]
        if height >= 2:
            sub = artist or (track.filename if track else "")
            rows.append(_fit_cells("   " + self.style.paint(sub, fg="secondary"), width))
        out = tuple(rows[:height])
        self._cache_hero_strip = (key, out)
        return list(out)

    def _dash_hero_panel(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        height: int,
        *,
        allow_art: bool = True,
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(1, width - 2)
        track = snapshot.track
        use_art = allow_art and snapshot.show_art and width >= 66 and inner_h >= 4

        if track is None:
            track_key: Any = None
        else:
            m = track.meta
            track_key = (
                track.path,
                track.favorite,
                track.play_count if inner_h >= 7 else 0,
                m.title,
                m.artist,
                m.album_artist,
                m.album,
                m.year,
                m.genre,
                m.codec,
                m.bitrate,
                m.sample_rate,
                m.channels,
                m.file_size,
            )

        if inner_h >= 5 and snapshot.next_track is not None:
            nt = snapshot.next_track
            next_key: Any = (nt.path, nt.meta.title, nt.meta.artist, nt.meta.album_artist)
        else:
            next_key = None

        if inner_h >= 4:
            a = snapshot.audio
            audio_key: Any = (
                a.speed,
                a.eq_enabled,
                a.eq_preset,
                _is_eq_non_flat(a),
                a.replay_gain,
                a.balance,
            )
            loop_key: Any = (snapshot.loop.start_ns, snapshot.loop.end_ns)
        else:
            audio_key = None
            loop_key = None

        slot = (width, height, allow_art)
        key = (use_art, snapshot.status, track_key, next_key, audio_key, loop_key)
        cover_bytes = snapshot.cover_bytes if use_art else None

        cached = self._cache_hero.get(slot)
        if cached is not None and cached[0] == key:
            cached_cover = cached[1]
            if cover_bytes is cached_cover or (
                isinstance(cover_bytes, bytes)
                and isinstance(cached_cover, bytes)
                and cover_bytes == cached_cover
            ):
                return list(cached[2])

        art_lines: list[str] = []
        art_w = 0
        if use_art:
            art_h = min(8, inner_h)
            art_w = min(20, max(8, art_h * 2))
            art_lines = self.art.render_cover(
                cover_bytes,
                width=art_w,
                height=art_h,
                capability=self.capability,
            )

        info_w = max(8, inner_w - (art_w + 3 if use_art else 2))
        info_lines: list[str] = []

        if track is None:
            info_lines.append(self.style.paint("No track loaded", fg="muted", italic=True))
        else:
            state = self._state_icons[snapshot.status]
            fav = (" " + self.style.paint("★", fg="favorite", bold=True)) if track.favorite else ""
            title_s = self.style.paint(track.display_title, fg="text", bold=True)
            info_lines.append(f"{state} {title_s}{fav}")

            meta_parts: list[str] = []
            if track.display_artist:
                meta_parts.append(self.style.paint(track.display_artist, fg="secondary", bold=True))
            if track.meta.album:
                meta_parts.append(self.style.paint(track.meta.album, fg="text_dim"))
            if track.meta.year:
                meta_parts.append(self.style.paint(f"({track.meta.year})", fg="muted"))
            if track.meta.genre:
                meta_parts.append(self.style.paint(f"[{track.meta.genre}]", fg="info"))
            if meta_parts:
                info_lines.append(self._sym_dot_sep.join(meta_parts))
            else:
                info_lines.append(self.style.paint(track.filename, fg="text_dim"))

            specs: list[str] = []
            codec = (track.meta.codec or track.ext.lstrip(".")).upper()
            if codec:
                specs.append(self.style.paint(codec, fg="primary", bold=True))
            br = format_bitrate(track.meta.bitrate)
            if br:
                specs.append(self.style.paint(br, fg="info"))
            sr = format_sample_rate(track.meta.sample_rate)
            if sr:
                specs.append(self.style.paint(sr, fg="info"))
            ch = _format_channels(track.meta.channels)
            if ch:
                specs.append(self.style.paint(ch, fg="text_dim"))
            if track.meta.file_size > 0:
                specs.append(self.style.paint(format_filesize(track.meta.file_size), fg="muted"))
            if specs and inner_h >= 3:
                info_lines.append(self._sym_dot_sep.join(specs))

            if inner_h >= 4:
                chips: list[str] = []
                spd = snapshot.audio.speed
                chips.append(
                    self.style.paint(
                        f"{spd:g}x",
                        fg="warning" if abs(spd - 1.0) >= 0.005 else "text_dim",
                    )
                )
                eq_label = (
                    f"EQ:{snapshot.audio.eq_preset}"
                    if snapshot.audio.eq_enabled
                    else "EQ:off"
                )
                chips.append(
                    self.style.paint(
                        eq_label,
                        fg="accent" if _is_eq_non_flat(snapshot.audio) else "text_dim",
                    )
                )
                if snapshot.audio.replay_gain:
                    chips.append(self.style.paint("RG", fg="success"))
                bal_s = _format_balance_short(snapshot.audio.balance)
                chips.append(
                    self.style.paint(
                        f"Pan:{bal_s}",
                        fg="warning" if bal_s != "C" else "muted",
                    )
                )
                if snapshot.loop.has_a or snapshot.loop.has_b:
                    a_t = _format_time_cached(snapshot.loop.start_ns)
                    b_t = _format_time_cached(snapshot.loop.end_ns)
                    chips.append(self.style.paint(f"A-B:{a_t}-{b_t}", fg="loop_marker", bold=True))
                info_lines.append("  ".join(chips))

            if inner_h >= 5:
                if snapshot.next_track is not None:
                    nxt = self.style.paint("Next: ", fg="muted") + self.style.paint(
                        snapshot.next_track.display_label, fg="text_dim"
                    )
                else:
                    nxt = self.style.paint("Next: —", fg="muted")
                info_lines.append(nxt)

            if inner_h >= 7:
                plays = f"Plays: {track.play_count}" if track.play_count > 0 else ""
                extra = f"{track.filename}" + (f"  ·  {plays}" if plays else "")
                info_lines.append(self.style.paint(extra, fg="muted", dim=True))

        body: list[str] = []
        if use_art:
            top_pad = max(0, (inner_h - len(art_lines)) // 2)
            info_pad = max(0, (inner_h - len(info_lines)) // 2)
            blank_art = " " * art_w
            for row in range(inner_h):
                ai = row - top_pad
                ii = row - info_pad
                left_c = (
                    _fit_cells(art_lines[ai], art_w, pad=True, ellipsis="")
                    if 0 <= ai < len(art_lines)
                    else blank_art
                )
                right_c = (
                    _fit_cells(info_lines[ii], info_w)
                    if 0 <= ii < len(info_lines)
                    else ""
                )
                body.append(f" {left_c}  {right_c}")
        else:
            for row in range(inner_h):
                line = _fit_cells(info_lines[row], info_w) if row < len(info_lines) else ""
                body.append(f" {line}")

        status_word = snapshot.status.value.upper()
        status_fg = (
            "success"
            if snapshot.status == PlaybackStatus.PLAYING
            else ("warning" if snapshot.status == PlaybackStatus.PAUSED else "muted")
        )
        res = self._box(
            "Now Playing",
            body,
            width,
            title_right=self.style.paint(status_word, fg=status_fg, bold=True),
            title_right_w=len(status_word),
        )
        if len(self._cache_hero) >= 4:
            self._cache_hero.clear()
        self._cache_hero[slot] = (key, cover_bytes, tuple(res))
        return res

    def _dash_viz_panel(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(4, width - 4)
        vu_w = 10 if width >= 60 else 6
        vu_filled = int(round(_clamp01(snapshot.vu_level) * vu_w))

        key = (
            width,
            height,
            snapshot.visualizer,
            snapshot.spectrum_bars,
            snapshot.spectrum_peaks,
            vu_filled,
        )
        cached = self._cache_viz
        if cached is not None and cached[0] == key:
            return list(cached[1])

        bars = _resample_values(snapshot.spectrum_bars, inner_w)
        if snapshot.spectrum_peaks:
            peaks = (
                bars
                if snapshot.spectrum_peaks is snapshot.spectrum_bars
                else _resample_values(snapshot.spectrum_peaks, inner_w)
            )
        else:
            peaks = bars
        _, render_multi_row = _get_spectrum_renderers()
        rows = render_multi_row(
            bars,
            peaks,
            height=inner_h,
            style=snapshot.visualizer,
            color_fn=self._cached_viz_color_fn,
        )

        can_pre_fit = (
            width >= 8
            and snapshot.visualizer != VisualizerStyle.OFF
            and len(rows) == inner_h
        )
        if can_pre_fit:
            body = [f" {r} " for r in rows]
        else:
            if len(rows) < inner_h:
                rows.extend([""] * (inner_h - len(rows)))
            body = [
                f" {_fit_cells(r, inner_w, pad=True, ellipsis='')} "
                for r in rows[:inner_h]
            ]

        vu_str = self._get_vu_table(vu_w)[vu_filled]
        res = self._box(
            f"Spectrum · {snapshot.visualizer.value}",
            body,
            width,
            title_right=vu_str,
            title_fg="secondary",
            pre_fitted=can_pre_fit,
            title_right_w=3 + vu_w,
        )
        self._cache_viz = (key, tuple(res))
        return res

    def _dash_progress_panel(
        self, snapshot: PlayerSnapshot, width: int, *, boxed: bool = True
    ) -> list[str]:
        dur = snapshot.duration_ns
        pos = max(0, snapshot.position_ns)
        frac = min(1.0, pos / dur) if dur and dur > 0 else 0.0
        pct = int(round(frac * 100))
        rem_ns = max(0, dur - pos) if dur and dur > 0 else None

        pos_txt = _format_time_cached(pos)
        dur_txt = _format_time_cached(dur)
        rem_txt = _format_time_cached(rem_ns) if (rem_ns is not None and width >= 54 and boxed) else ""

        vol_bar_w = (8 if width >= 68 else (4 if width >= 52 else 0)) if boxed else 0
        vol_s, vol_w = self._vol_gauge_with_width(snapshot.audio, bar_width=vol_bar_w)

        loop = snapshot.loop
        if boxed:
            inner_w = max(8, width - 4)
            bar_w = inner_w
            ab_txt = (
                f"A-B {_format_time_cached(loop.start_ns)}–{_format_time_cached(loop.end_ns)}"
                if (loop.has_a or loop.has_b) and width >= 62
                else ""
            )
        else:
            left_plain_w = 1 + len(pos_txt) + 1 + len(dur_txt)
            right_plain_w = 4 + 2 + vol_w + 1
            bar_w = max(6, width - left_plain_w - right_plain_w - 2)
            ab_txt = ""

        bw_eff = max(4, bar_w)
        knob_pos = min(bw_eff - 1, int(frac * (bw_eff - 1) + 0.5)) if bw_eff >= 6 else -1
        filled_count = knob_pos if knob_pos >= 0 else int(frac * bw_eff)

        a_idx: int | None = None
        b_idx: int | None = None
        if dur and dur > 0:
            if loop.start_ns is not None:
                a_idx = max(0, min(bw_eff - 1, int((loop.start_ns / dur) * (bw_eff - 1) + 0.5)))
            if loop.end_ns is not None:
                b_idx = max(0, min(bw_eff - 1, int((loop.end_ns / dur) * (bw_eff - 1) + 0.5)))

        key = (
            width,
            boxed,
            pos_txt,
            dur_txt,
            rem_txt,
            pct,
            bw_eff,
            knob_pos,
            filled_count,
            a_idx,
            b_idx,
            ab_txt,
            vol_s,
        )
        cached = self._cache_progress
        if cached is not None and cached[0] == key:
            return list(cached[1])

        pos_s = self.style.paint(pos_txt, fg="info", bold=True)
        dur_s = self.style.paint(dur_txt, fg="text_dim")
        pct_s = self.style.paint(f"{pct:3d}%", fg="secondary", bold=True)
        bar_s = self._render_progress_bar_quantized(
            bw_eff, True, filled_count, knob_pos, a_idx, b_idx
        )

        if not boxed:
            left_info = f" {pos_s}/{dur_s}"
            right_info = f"{pct_s}  {vol_s} "
            res = [_fit_cells(f"{left_info} {bar_s} {right_info}", width)]
        else:
            rem_s = self.style.paint(f" (-{rem_txt})", fg="muted") if rem_txt else ""
            ab_s = ("  " + self.style.paint(ab_txt, fg="loop_marker")) if ab_txt else ""
            left_meta = f"{pos_s} / {dur_s}{rem_s}  {pct_s}{ab_s}"
            left_meta_w = (
                len(pos_txt)
                + 3
                + len(dur_txt)
                + (len(rem_txt) + 4 if rem_txt else 0)
                + 2
                + 4
                + (len(ab_txt) + 2 if ab_txt else 0)
            )
            if left_meta_w + 1 + vol_w <= inner_w:
                meta_row = left_meta + (" " * (inner_w - left_meta_w - vol_w)) + vol_s
            else:
                meta_row = _join_lr(left_meta, vol_s, inner_w, min_gap=1)
            can_pre_fit = width >= 12
            res = self._box(
                "",
                [f" {bar_s} ", f" {meta_row} "],
                width,
                border_fg="border",
                pre_fitted=can_pre_fit,
            )

        self._cache_progress = (key, tuple(res))
        return res

    def _dash_playlist_panel(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        height: int,
        *,
        interactive: bool,
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(8, width - 4)
        items = snapshot.playlist_items
        total = len(items)

        if total == 0:
            body = [" " + self.style.paint("(playlist is empty)", fg="muted", italic=True)]
            body.extend([""] * (inner_h - 1))
            return self._box("Playlist", body, width, title_fg="accent")

        target_idx = snapshot.playlist_cursor if interactive else snapshot.track_index
        focus_pos = _find_focus_pos(items, target_idx)
        focus_idx = items[focus_pos][0]

        if total <= inner_h:
            start = 0
        else:
            start = max(0, min(focus_pos - inner_h // 2, total - inner_h))

        # Strict viewport slicing: NEVER touch off-screen tracks!
        visible = items[start : start + inner_h]
        disp_total = max(snapshot.total_tracks, total)
        cur_idx = snapshot.track_index

        vis_key = tuple(
            (
                idx,
                is_queued,
                trk.favorite,
                trk.path,
                trk.meta.title,
                trk.meta.artist,
                trk.meta.album_artist,
                trk.meta.duration_ns,
            )
            for idx, trk, is_queued in visible
        )
        panel_key = (
            width,
            height,
            interactive,
            cur_idx,
            focus_idx,
            disp_total,
            snapshot.queue_len,
            vis_key,
        )
        cached = self._cache_playlist
        if cached is not None and cached[0] == panel_key:
            return list(cached[1])

        plain = self.capability == ColorCapability.NONE
        row_cache = self._playlist_row_cache
        can_pre_fit = width >= 12
        blank_inner = " " * (width - 2) if can_pre_fit else ""

        rows: list[str] = []
        p_suc_b = self._p_success_bold
        p_mut = self._p_muted
        p_pri = self._p_primary
        p_pri_b = self._p_primary_bold
        p_txt = self._p_text
        p_txt_b = self._p_text_bold
        p_dim = self._p_text_dim
        p_hl = self._p_highlight
        reset = ANSI_RESET

        for i_vis, (idx, track, is_queued) in enumerate(visible):
            is_cur = idx == cur_idx
            is_sel = interactive and idx == focus_idx
            vk = vis_key[i_vis]
            rk = (inner_w, is_cur, is_sel, vk)
            cached_row = row_cache.get(rk)
            if cached_row is not None:
                rows.append(cached_row)
                continue

            dur_str = _format_time_cached(track.meta.duration_ns) if track.meta.duration_ns else ""
            marker = "▶" if is_cur else ("▸" if is_sel else " ")
            q_badge = "⊕" if is_queued else " "
            fav_badge = "★" if track.favorite else " "
            num_str = f"{idx + 1:3d}."

            prefix_plain = f"{marker} {num_str} {q_badge}{fav_badge} "
            prefix_w = len(prefix_plain)
            dur_plain_w = len(dur_str)
            dur_w = dur_plain_w + 1 if dur_str else 0
            label_w = max(4, inner_w - prefix_w - dur_w)
            label_fit = truncate_cells(track.display_label, label_w)
            label_fit_w = _plain_width(label_fit)

            max_left = inner_w - dur_plain_w - 1
            if is_sel and not plain:
                if dur_plain_w < inner_w and prefix_w + label_fit_w <= max_left:
                    gap = inner_w - prefix_w - label_fit_w - dur_plain_w
                    line_plain = prefix_plain + label_fit + (" " * gap) + dur_str
                else:
                    line_plain = _join_lr(prefix_plain + label_fit, dur_str, inner_w)
                styled = f"{p_hl}{line_plain}{reset}" if p_hl else line_plain
                row_str = f" {styled} "
            elif plain:
                if dur_plain_w < inner_w and prefix_w + label_fit_w <= max_left:
                    gap = inner_w - prefix_w - label_fit_w - dur_plain_w
                    row_str = f" {prefix_plain}{label_fit}{' ' * gap}{dur_str} "
                else:
                    row_str = f" {_join_lr(prefix_plain + label_fit, dur_str, inner_w)} "
            else:
                m_s = (
                    self._sym_play_cur
                    if is_cur
                    else (self._sym_sel if is_sel else self._sym_space_muted)
                )
                n_pref = p_suc_b if is_cur else p_mut
                n_s = f"{n_pref}{num_str}{reset}" if n_pref else num_str
                q_s = self._sym_queue if is_queued else " "
                f_s = self._sym_fav if track.favorite else " "
                if is_cur:
                    l_pref = p_pri_b
                elif is_sel:
                    l_pref = p_txt_b
                else:
                    l_pref = p_txt
                l_s = f"{l_pref}{label_fit}{reset}" if (l_pref and label_fit) else label_fit
                d_s = f"{p_dim}{dur_str}{reset}" if (p_dim and dur_str) else dur_str
                left_s = f"{m_s} {n_s} {q_s}{f_s} {l_s}"
                if dur_plain_w < inner_w and prefix_w + label_fit_w <= max_left:
                    gap = inner_w - prefix_w - label_fit_w - dur_plain_w
                    row_str = f" {left_s}{' ' * gap}{d_s} "
                else:
                    row_str = f" {_join_lr(left_s, d_s, inner_w)} "

            if len(row_cache) >= 256:
                row_cache.clear()
            row_cache[rk] = row_str
            rows.append(row_str)

        while len(rows) < inner_h:
            rows.append(blank_inner)

        title = "Playlist Browser" if interactive else "Up Next & Playlist"
        right = f"{focus_idx + 1}/{disp_total}" + (
            f" · Q:{snapshot.queue_len}" if snapshot.queue_len else ""
        )
        res = self._box(
            title,
            rows,
            width,
            title_right=right,
            title_fg="accent",
            pre_fitted=can_pre_fit,
            title_right_w=len(right),
        )
        self._cache_playlist = (panel_key, tuple(res))
        return res

    def _dash_search_panel(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(8, width - 4)
        matches = snapshot.search_matches
        n_matches = len(matches)
        list_h = max(0, inner_h - 1)

        # Slice ONLY visible matches first; NEVER build an O(N) dict over all playlist_items!
        vis_entries: list[tuple[int, int, Track | None]] = []
        sel = 0
        if list_h > 0 and n_matches > 0:
            sel = max(0, min(snapshot.playlist_cursor, n_matches - 1))
            start = (
                0
                if n_matches <= list_h
                else max(0, min(sel - list_h // 2, n_matches - list_h))
            )
            items = snapshot.playlist_items
            n_items = len(items)
            base_idx = items[0][0] if n_items else 0
            by_idx: dict[int, Track] | None = None
            for pos, m_idx in enumerate(matches[start : start + list_h], start=start):
                trk: Track | None = None
                if n_items:
                    if 0 <= m_idx < n_items and items[m_idx][0] == m_idx:
                        trk = items[m_idx][1]
                    elif 0 <= (off := m_idx - base_idx) < n_items and items[off][0] == m_idx:
                        trk = items[off][1]
                    elif pos < n_items and items[pos][0] == m_idx:
                        trk = items[pos][1]
                    else:
                        if by_idx is None:
                            by_idx = {idx: t for idx, t, _ in items}
                        trk = by_idx.get(m_idx)
                vis_entries.append((pos, m_idx, trk))

        vis_key = tuple(
            (
                pos,
                m_idx,
                None
                if trk is None
                else (
                    trk.path,
                    trk.meta.title,
                    trk.meta.artist,
                    trk.meta.album_artist,
                    trk.meta.duration_ns,
                ),
            )
            for pos, m_idx, trk in vis_entries
        )
        panel_key = (width, height, snapshot.search_query, n_matches, sel, vis_key)
        cached = self._cache_search
        if cached is not None and cached[0] == panel_key:
            return list(cached[1])

        query_bar = self._render_input_widget(
            snapshot.search_query,
            len(snapshot.search_query),
            "",
            inner_w,
            force_slash=True,
        )
        rows: list[str] = [f" {query_bar} "]

        if list_h > 0:
            if not n_matches:
                msg = (
                    "No tracks match your query."
                    if snapshot.search_query
                    else "Type to fuzzy-search tracks by title, artist, album, or filename…"
                )
                rows.append(" " + self.style.paint(msg, fg="muted", italic=True))
            else:
                plain = self.capability == ColorCapability.NONE
                row_cache = self._search_row_cache
                p_acc = self._p_accent
                p_mut = self._p_muted
                p_txt = self._p_text
                p_txt_b = self._p_text_bold
                p_dim = self._p_text_dim
                p_hl = self._p_highlight
                reset = ANSI_RESET

                for i_vis, (pos, m_idx, trk) in enumerate(vis_entries):
                    is_sel = pos == sel
                    rk = (inner_w, is_sel, vis_key[i_vis])
                    cached_row = row_cache.get(rk)
                    if cached_row is not None:
                        rows.append(cached_row)
                        continue

                    label = trk.display_label if trk is not None else f"Track #{m_idx + 1}"
                    dur_s = (
                        _format_time_cached(trk.meta.duration_ns)
                        if (trk is not None and trk.meta.duration_ns)
                        else ""
                    )
                    prefix = f"{'▸' if is_sel else ' '} {m_idx + 1:3d}. "
                    prefix_w = len(prefix)
                    dur_w = len(dur_s)
                    label_fit = truncate_cells(label, max(4, inner_w - prefix_w - dur_w - 1))
                    label_fit_w = _plain_width(label_fit)
                    max_left = inner_w - dur_w - 1

                    if is_sel and not plain:
                        if dur_w < inner_w and prefix_w + label_fit_w <= max_left:
                            gap = inner_w - prefix_w - label_fit_w - dur_w
                            plain_row = prefix + label_fit + (" " * gap) + dur_s
                        else:
                            plain_row = _join_lr(prefix + label_fit, dur_s, inner_w)
                        row_str = f" {p_hl}{plain_row}{reset} " if p_hl else f" {plain_row} "
                    elif plain:
                        if dur_w < inner_w and prefix_w + label_fit_w <= max_left:
                            gap = inner_w - prefix_w - label_fit_w - dur_w
                            row_str = f" {prefix}{label_fit}{' ' * gap}{dur_s} "
                        else:
                            row_str = f" {_join_lr(prefix + label_fit, dur_s, inner_w)} "
                    else:
                        pr_p = p_acc if is_sel else p_mut
                        lb_p = p_txt_b if is_sel else p_txt
                        left_s = (
                            (f"{pr_p}{prefix}{reset}" if pr_p else prefix)
                            + (f"{lb_p}{label_fit}{reset}" if (lb_p and label_fit) else label_fit)
                        )
                        right_s = f"{p_dim}{dur_s}{reset}" if (p_dim and dur_s) else dur_s
                        if dur_w < inner_w and prefix_w + label_fit_w <= max_left:
                            gap = inner_w - prefix_w - label_fit_w - dur_w
                            row_str = f" {left_s}{' ' * gap}{right_s} "
                        else:
                            row_str = f" {_join_lr(left_s, right_s, inner_w)} "

                    if len(row_cache) >= 256:
                        row_cache.clear()
                    row_cache[rk] = row_str
                    rows.append(row_str)

        while len(rows) < inner_h:
            rows.append("")

        right = f"{n_matches} match" + ("" if n_matches == 1 else "es")
        res = self._box(
            "Live Search",
            rows[:inner_h],
            width,
            title_right=right,
            title_fg="secondary",
            title_right_w=len(right),
        )
        self._cache_search = (panel_key, tuple(res))
        return res

    def _dash_eq_panel(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(20, width - 4)
        audio = snapshot.audio
        bands = [
            0.0 if (not math.isfinite(b) or abs(b) < 0.05) else float(b)
            for b in audio.eq_bands[:EQ_BAND_COUNT]
        ]
        while len(bands) < EQ_BAND_COUNT:
            bands.append(0.0)
        bands_t = tuple(bands)
        sel = max(0, min(EQ_BAND_COUNT - 1, snapshot.eq_selected_band))

        panel_key = (width, height, audio.eq_enabled, audio.eq_preset, bands_t, sel)
        cached = self._cache_eq
        if cached is not None and cached[0] == panel_key:
            return list(cached[1])

        state_word = "ON" if audio.eq_enabled else "OFF"
        state_tag = (
            self.style.paint("ON", fg="success", bold=True)
            if audio.eq_enabled
            else self.style.paint("OFF", fg="error", bold=True)
        )
        right = f"Preset: {audio.eq_preset} · {state_tag}"
        right_w = len(f"Preset: {audio.eq_preset} · {state_word}")

        if inner_h < 3:
            compact_parts = [
                self.style.paint(
                    f"{EQ_BAND_LABELS[i]}:{bands_t[i]:+.0f}",
                    fg="accent" if i == sel else "text_dim",
                    bold=(i == sel),
                )
                for i in range(EQ_BAND_COUNT)
            ]
            compact_rows = [" " + " ".join(compact_parts)]
            while len(compact_rows) < inner_h:
                compact_rows.append("")
            res = self._box(
                "10-Band Graphic Equalizer",
                compact_rows[:inner_h],
                width,
                title_right=right,
                title_fg="accent",
                title_right_w=right_w,
            )
            self._cache_eq = (panel_key, tuple(res))
            return res

        col_w = max(3, min(6, (inner_w - 6) // EQ_BAND_COUNT))
        left_axis_w = 5 if inner_w >= 10 * col_w + 6 else 0
        bar_rows = max(1, min(11, inner_h - 3 if inner_h >= 6 else inner_h - 2))

        span = EQ_MAX_DB - EQ_MIN_DB
        zero_row = int(round((EQ_MAX_DB / span) * (bar_rows - 1)))
        val_rows = [
            max(0, min(bar_rows - 1, int(round(((EQ_MAX_DB - val) / span) * (bar_rows - 1)))))
            for val in bands_t
        ]
        plain = self.capability == ColorCapability.NONE

        rows: list[str] = []
        db_parts = [" " * left_axis_w]
        for i, val in enumerate(bands_t):
            txt = f"{val:+.0f}"[:col_w].center(col_w)
            fg = "accent" if i == sel else ("success" if val > 0.05 else ("info" if val < -0.05 else "muted"))
            db_parts.append(self.style.paint(txt, fg=fg, bold=(i == sel)))
        rows.append(" " + "".join(db_parts))

        # Pre-paint repeated EQ slider cells
        sel_knob = self.style.paint("◆".center(col_w), fg="accent", bold=True)
        norm_knob = self.style.paint("●".center(col_w), fg="bar_knob", bold=True)
        sel_bar_cell = self.style.paint("┃".center(col_w), fg="accent", bold=True)
        zero_dash_cell = self.style.paint("─" * col_w, fg="border")
        empty_pipe_cell = self.style.paint("│".center(col_w), fg="bar_empty")
        bar_glyph_centered = "█".center(col_w)

        for r in range(bar_rows):
            row_db = EQ_MAX_DB - (r / max(1, bar_rows - 1)) * span
            lvl = max(0.0, min(1.0, (row_db - EQ_MIN_DB) / span))
            # Hoist row-level bar cell out of band loop (10x fewer viz_color calls)
            row_bar_cell = (
                bar_glyph_centered
                if plain
                else self.style.paint(bar_glyph_centered, fg=self.style.viz_color(lvl))
            )

            if left_axis_w:
                if r == 0:
                    axis = "+12dB"
                elif r == zero_row:
                    axis = "  0dB"
                elif r == bar_rows - 1:
                    axis = "-24dB"
                else:
                    axis = "     "
                line_parts = [self.style.paint(axis[:left_axis_w], fg="muted")]
            else:
                line_parts = []

            for i, val in enumerate(bands_t):
                is_sel = i == sel
                val_row = val_rows[i]
                if r == val_row:
                    line_parts.append(sel_knob if is_sel else norm_knob)
                elif (val >= 0 and val_row < r <= zero_row) or (val < 0 and zero_row <= r < val_row):
                    line_parts.append(sel_bar_cell if is_sel else row_bar_cell)
                elif r == zero_row:
                    line_parts.append(zero_dash_cell)
                else:
                    line_parts.append(empty_pipe_cell)

            rows.append(" " + "".join(line_parts))

        freq_parts = [" " * left_axis_w]
        for i, lbl in enumerate(EQ_BAND_LABELS):
            raw_lbl = lbl.replace("Hz", "") if col_w <= 3 else lbl
            short = raw_lbl[:col_w].center(col_w)
            if i == sel and not plain:
                freq_parts.append(
                    self.style.paint(
                        short,
                        fg=self.style.theme.highlight_fg,
                        bg=self.style.theme.highlight_bg,
                        bold=True,
                    )
                )
            else:
                freq_parts.append(
                    self.style.paint(short, fg="primary" if i == sel else "text_dim", bold=(i == sel))
                )
        rows.append(" " + "".join(freq_parts))

        if len(rows) < inner_h:
            ptr_parts = [" " * left_axis_w]
            for i in range(EQ_BAND_COUNT):
                ptr_parts.append(
                    self.style.paint("▲".center(col_w), fg="accent", bold=True)
                    if i == sel
                    else (" " * col_w)
                )
            rows.append(" " + "".join(ptr_parts))

        if len(rows) < inner_h:
            rows.append(
                " "
                + self.style.paint(
                    "←/→ band · ↑/↓ ±1dB · 0-9 jump · p preset · r flat · space toggle · Esc close",
                    fg="muted",
                )
            )

        while len(rows) < inner_h:
            rows.append("")

        res = self._box(
            "10-Band Graphic Equalizer",
            rows[:inner_h],
            width,
            title_right=right,
            title_fg="accent",
            title_right_w=right_w,
        )
        self._cache_eq = (panel_key, tuple(res))
        return res

    def _dash_help_panel(self, width: int, height: int) -> list[str]:
        hk = (width, height)
        cached = self._cache_help.get(hk)
        if cached is not None:
            return list(cached)

        inner_h = max(1, height - 2)
        inner_w = max(10, width - 4)
        add_section_gap = inner_h >= 13

        def _fmt_col(
            sections: Sequence[tuple[str, Sequence[tuple[str, str]]]], col_w: int
        ) -> list[str]:
            out: list[str] = []
            key_w = min(24, max(12, col_w // 2))
            for sec_i, (heading, pairs) in enumerate(sections):
                if sec_i > 0 and add_section_gap:
                    out.append("")
                out.append(self.style.paint(heading, fg="primary", bold=True))
                for k, desc in pairs:
                    k_fit = truncate_cells(k, key_w)
                    pad = " " * max(1, key_w - _plain_width(k_fit) + 1)
                    out.append(
                        " "
                        + self.style.paint(k_fit, fg="accent")
                        + pad
                        + self.style.paint(desc, fg="text_dim")
                    )
            return out

        rows: list[str] = []
        if inner_w >= 76:
            half = (inner_w - 3) // 2
            l_lines = _fmt_col(_HELP_LEFT_SECTIONS, half)
            r_lines = _fmt_col(_HELP_RIGHT_SECTIONS, half)
            n_rows = max(len(l_lines), len(r_lines))
            sep = self.style.paint(" │ ", fg="border")
            for i in range(min(inner_h, n_rows)):
                lc = _fit_cells(l_lines[i] if i < len(l_lines) else "", half, pad=True)
                rc = _fit_cells(r_lines[i] if i < len(r_lines) else "", half)
                rows.append(f" {lc}{sep}{rc}")
        else:
            combined = _fmt_col(_HELP_LEFT_SECTIONS + _HELP_RIGHT_SECTIONS, inner_w)
            rows = [f" {_fit_cells(line, inner_w)}" for line in combined[:inner_h]]

        while len(rows) < inner_h:
            rows.append("")

        res = self._box(
            "Help & Keybindings",
            rows[:inner_h],
            width,
            title_right="Esc / q / ? to close",
            title_fg="info",
            title_right_w=20,
        )
        if len(self._cache_help) >= 8:
            self._cache_help.clear()
        self._cache_help[hk] = tuple(res)
        return res

    def _render_spotify_preview_rows(
        self,
        preview: Sequence[tuple[str, str, str]],
        cursor: int,
        list_h: int,
        inner_w: int,
    ) -> list[str]:
        if list_h <= 0 or not preview:
            return []
        total = len(preview)
        sel = max(0, min(cursor, total - 1))
        start = 0 if total <= list_h else max(0, min(sel - list_h // 2, total - list_h))
        plain = self.capability == ColorCapability.NONE
        row_cache = self._spotify_row_cache
        p_hl = self._p_highlight
        reset = ANSI_RESET

        out: list[str] = []
        for pos, (status, label, detail) in enumerate(
            preview[start : start + list_h], start=start
        ):
            is_sel = pos == sel
            rk = (inner_w, pos, is_sel, status, label, detail)
            cached_row = row_cache.get(rk)
            if cached_row is not None:
                out.append(cached_row)
                continue

            tag_txt, tag_fg = _SPOTIFY_BADGE_MAP.get(status, ("[?]", "muted"))
            prefix = f"{'▸' if is_sel else ' '} {pos + 1:3d}. "
            detail_cap = (inner_w // 2) if status == "failed" else (inner_w // 3)
            right_txt = (
                truncate_cells(detail, max(0, detail_cap))
                if (detail and inner_w >= 44)
                else ""
            )
            right_w = _plain_width(right_txt) if right_txt else 0
            used_w = len(prefix) + len(tag_txt) + 1 + (right_w + 2 if right_txt else 0)
            label_w = max(4, inner_w - used_w)
            label_fit = truncate_cells(label, label_w)
            label_fit_w = _plain_width(label_fit)
            left_plain_w = len(prefix) + len(tag_txt) + 1 + label_fit_w
            max_left = inner_w - right_w - 1

            if is_sel and not plain:
                plain_left = f"{prefix}{tag_txt} {label_fit}"
                if right_w < inner_w and left_plain_w <= max_left:
                    gap = inner_w - left_plain_w - right_w
                    plain_row = plain_left + (" " * gap) + right_txt
                else:
                    plain_row = _join_lr(plain_left, right_txt, inner_w)
                row_str = f" {p_hl}{plain_row}{reset} " if p_hl else f" {plain_row} "
            else:
                left_s = (
                    self.style.paint(prefix, fg="accent" if is_sel else "muted")
                    + self.style.paint(tag_txt, fg=tag_fg, bold=(status in ("downloaded", "failed")))
                    + " "
                    + self.style.paint(label_fit, fg="text", bold=is_sel)
                )
                right_s = self.style.paint(right_txt, fg="muted") if right_txt else ""
                if right_w < inner_w and left_plain_w <= max_left:
                    gap = inner_w - left_plain_w - right_w
                    row_str = f" {left_s}{' ' * gap}{right_s} "
                else:
                    row_str = f" {_join_lr(left_s, right_s, inner_w)} "

            if len(row_cache) >= 256:
                row_cache.clear()
            row_cache[rk] = row_str
            out.append(row_str)
        return out

    def _dash_spotify_panel(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        height: int,
        *,
        now: float | None = None,
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(4, width - 4)
        phase = snapshot.spotify_phase or "input"
        music_dir = snapshot.spotify_music_dir or "~/Music"
        fmt_label = snapshot.spotify_format or "opus 320k"

        # Compute exact phase-specific fingerprint (slicing only visible preview/active rows)
        if phase == "input":
            prev = snapshot.spotify_preview
            has_failed_prev = any(r[0] == "failed" for r in prev) if prev else False
            rem_h_est = max(0, inner_h - (2 if inner_h >= 2 else 1))
            if has_failed_prev and rem_h_est >= 2:
                rem_h_est -= 1
            if rem_h_est > 0 and prev:
                n_prev = len(prev)
                sel = max(0, min(snapshot.spotify_cursor, n_prev - 1))
                st = 0 if n_prev <= rem_h_est else max(0, min(sel - rem_h_est // 2, n_prev - rem_h_est))
                vis_prev: Any = (st, sel, tuple(prev[st : st + rem_h_est]))
            else:
                vis_prev = None
            panel_key: Any = (
                width,
                height,
                phase,
                music_dir,
                fmt_label,
                snapshot.input_buffer,
                snapshot.cursor_pos,
                snapshot.spotify_error,
                has_failed_prev,
                vis_prev,
            )
        elif phase == "working":
            prog = snapshot.spotify_progress or (
                snapshot.message.text if snapshot.message.is_visible(now) else "Resolving Spotify link…"
            )
            overall_pct: float | None = None
            if snapshot.spotify_overall_percent is not None:
                try:
                    raw_ov = float(snapshot.spotify_overall_percent)
                    if math.isfinite(raw_ov):
                        overall_pct = max(0.0, min(100.0, raw_ov))
                except (TypeError, ValueError):
                    overall_pct = None
            active_items = snapshot.spotify_active_downloads
            stage_counts, agg_speed_txt, stage_summary_txt = _summarize_active_stages(active_items)
            show_stage_row = bool(stage_summary_txt) and inner_h >= 4
            header_rows_est = 1 + (1 if overall_pct is not None else 0) + (1 if show_stage_row else 0)
            avail_active_max = max(0, inner_h - header_rows_est)
            if len(active_items) > avail_active_max and avail_active_max >= 2:
                vis_cap_est = avail_active_max - 1
            else:
                vis_cap_est = avail_active_max
            vis_active_est, _ = _select_visible_active_items(active_items, vis_cap_est)
            vis_active_key = tuple(
                (
                    item.label,
                    _clamp_percent(item.percent),
                    item.stage,
                    getattr(item, "detail", ""),
                    _format_speed_short(getattr(item, "speed_bps", None)),
                )
                for item in vis_active_est
            )
            panel_key = (
                width,
                height,
                phase,
                music_dir,
                fmt_label,
                prog,
                overall_pct,
                len(active_items),
                stage_counts,
                agg_speed_txt,
                vis_active_key,
            )
        else:
            summary = snapshot.spotify_summary or (
                snapshot.message.text if snapshot.message.is_visible(now) else "Spotify import ready"
            )
            prev = snapshot.spotify_preview
            n_prev = len(prev)
            failed_count = sum(1 for r in prev if r[0] == "failed") if prev else 0
            header_rows = 2 if inner_h >= 2 else 1
            sel_fail_detail = ""
            if failed_count > 0 and prev and header_rows + 2 <= inner_h:
                sel_chk = max(0, min(snapshot.spotify_cursor, n_prev - 1))
                if prev[sel_chk][0] == "failed" and prev[sel_chk][2]:
                    sel_fail_detail = prev[sel_chk][2]
                    header_rows += 1
            list_h_est = max(0, inner_h - header_rows)
            if list_h_est > 0 and prev:
                sel = max(0, min(snapshot.spotify_cursor, n_prev - 1))
                st = 0 if n_prev <= list_h_est else max(0, min(sel - list_h_est // 2, n_prev - list_h_est))
                vis_prev = (st, sel, tuple(prev[st : st + list_h_est]))
            else:
                vis_prev = None
            panel_key = (
                width,
                height,
                phase,
                music_dir,
                fmt_label,
                summary,
                n_prev,
                failed_count,
                sel_fail_detail,
                vis_prev,
            )

        cached = self._cache_spotify
        if cached is not None and cached[0] == panel_key:
            return list(cached[1])

        rows: list[str] = []
        if phase == "input":
            ghost = (
                "https://open.spotify.com/track|album|playlist/…"
                if not snapshot.input_buffer
                else ""
            )
            inp = self._render_input_widget(
                snapshot.input_buffer,
                snapshot.cursor_pos,
                ghost,
                inner_w,
                prompt="♪ ",
                prompt_fg="success",
            )
            rows.append(" " + inp)

            if inner_h >= 2:
                if snapshot.spotify_error:
                    rows.append(
                        " "
                        + self.style.paint(
                            f"✖ {snapshot.spotify_error}", fg="error", bold=True
                        )
                    )
                elif snapshot.input_buffer.strip():
                    parsed = _get_parse_spotify_url()(snapshot.input_buffer)
                    if parsed is not None:
                        kind, item_id = parsed
                        rows.append(
                            " "
                            + self.style.paint(
                                f"✔ Valid Spotify {kind} ({item_id[:16]}) — press Enter to import",
                                fg="success",
                                bold=True,
                            )
                        )
                    else:
                        is_tl = False
                        if snapshot.input_buffer.strip().strip("\"'").lower().endswith(".json"):
                            from .tracklist import is_tracklist_file

                            is_tl = is_tracklist_file(snapshot.input_buffer)
                        if is_tl:
                            rows.append(
                                " "
                                + self.style.paint(
                                    "✔ Valid mp3play tracklist file — press Enter to import",
                                    fg="success",
                                    bold=True,
                                )
                            )
                        else:
                            rows.append(
                                " "
                                + self.style.paint(
                                    "▸ Waiting for a Spotify link or .mp3play.json tracklist…",
                                    fg="warning",
                                )
                            )
                else:
                    rows.append(
                        " "
                        + self.style.paint(
                            "Paste a Spotify track, album, or playlist link and press Enter",
                            fg="muted",
                        )
                    )

            rem_h = inner_h - len(rows)
            if rem_h > 0 and snapshot.spotify_preview:
                has_failed_prev = any(r[0] == "failed" for r in snapshot.spotify_preview)
                if has_failed_prev and rem_h >= 2:
                    retry_bar = (
                        self.style.paint("[Ctrl-R]", fg="warning", bold=True)
                        + self.style.paint(" retry failed  ", fg="text")
                        + self.style.paint("[↑/↓]", fg="secondary", bold=True)
                        + self.style.paint(" inspect  ", fg="muted")
                        + self.style.paint("[Esc]", fg="muted", bold=True)
                        + self.style.paint(" cancel", fg="muted")
                    )
                    rows.append(" " + retry_bar)
                    rem_h = inner_h - len(rows)
                rows.extend(
                    self._render_spotify_preview_rows(
                        snapshot.spotify_preview,
                        snapshot.spotify_cursor,
                        rem_h,
                        inner_w,
                    )
                )
            else:
                if len(rows) < inner_h:
                    rows.append(
                        " "
                        + self.style.paint("Library: ", fg="muted")
                        + self.style.paint(music_dir, fg="info")
                        + self.style.paint("  ·  Mode: ", fg="muted")
                        + self.style.paint(fmt_label, fg="secondary")
                    )
                if len(rows) < inner_h:
                    mode_note = (
                        "Download disabled (--no-download): matching existing local files only"
                        if fmt_label == "local-only"
                        else "Existing local matches are reused; only missing tracks are downloaded"
                    )
                    rows.append(" " + self.style.paint(mode_note, fg="text_dim"))
                if len(rows) < inner_h:
                    rows.append(
                        " "
                        + self.style.paint(
                            "Accepts open.spotify.com/track|album|playlist/... and spotify:... URIs",
                            fg="muted",
                        )
                    )
            title = "Spotify Import"
            title_right = f"{fmt_label} · {music_dir}"
        elif phase == "working":
            rows.append(" " + self.style.paint(f"▸ {prog}", fg="info", bold=True))

            if overall_pct is not None and len(rows) < inner_h:
                pct_int = int(round(overall_pct))
                if inner_w >= 28:
                    pct_txt = f"{pct_int:3d}% est."
                    bar_w = max(4, inner_w - len("Overall ") - len(pct_txt) - 1)
                    bar_s = self._render_granular_bar(overall_pct / 100.0, bar_w)
                    rows.append(
                        " "
                        + self.style.paint("Overall ", fg="muted", bold=True)
                        + bar_s
                        + " "
                        + self.style.paint(pct_txt, fg="secondary", bold=True)
                    )
                else:
                    rows.append(
                        " "
                        + self.style.paint(
                            f"Overall {pct_int}% est.", fg="secondary", bold=True
                        )
                    )

            if show_stage_row and len(rows) < inner_h:
                rows.append(
                    " "
                    + self.style.paint("Stages: ", fg="muted")
                    + self.style.paint(
                        truncate_cells(stage_summary_txt, max(4, inner_w - 8)),
                        fg="text_dim",
                    )
                )

            if active_items and len(rows) < inner_h:
                avail_active = inner_h - len(rows)
                if len(active_items) > avail_active and avail_active >= 2:
                    visible_active, hidden_count = _select_visible_active_items(
                        active_items, avail_active - 1
                    )
                else:
                    visible_active, hidden_count = _select_visible_active_items(
                        active_items, avail_active
                    )

                for item in visible_active:
                    icon, icon_fg = _ACTIVE_STAGE_META.get(item.stage, ("↓", "info"))
                    item_pct = _clamp_percent(item.percent)
                    pct_str = f"{int(round(item_pct)):3d}%"
                    sp_txt = _format_speed_short(getattr(item, "speed_bps", None))
                    det_txt = str(getattr(item, "detail", "") or "").strip()
                    note_txt = ""
                    if inner_w >= 64:
                        if sp_txt:
                            note_txt = sp_txt
                        elif det_txt and not det_txt.endswith("%"):
                            note_txt = truncate_cells(det_txt, 22)
                    if inner_w >= 44:
                        mini_w = 12 if inner_w >= 64 else 8
                        bar_s = self._render_granular_bar(item_pct / 100.0, mini_w)
                        if note_txt:
                            note_w = _plain_width(note_txt)
                            right_s = (
                                self.style.paint(note_txt, fg="muted")
                                + " "
                                + bar_s
                                + " "
                                + self.style.paint(pct_str, fg="secondary", bold=True)
                            )
                            right_w = note_w + 1 + mini_w + 1 + len(pct_str)
                        else:
                            right_s = bar_s + " " + self.style.paint(pct_str, fg="secondary", bold=True)
                            right_w = mini_w + 1 + len(pct_str)
                        label_w = max(4, inner_w - right_w - 4)
                    else:
                        right_s = self.style.paint(pct_str, fg="secondary", bold=True)
                        right_w = len(pct_str)
                        label_w = max(2, inner_w - right_w - 4)
                    label_fit = truncate_cells(item.label, label_w)
                    label_fit_w = _plain_width(label_fit)
                    left_s = (
                        self.style.paint(icon, fg=icon_fg, bold=True)
                        + " "
                        + self.style.paint(label_fit, fg="text")
                    )
                    left_w = 2 + label_fit_w
                    if right_w < inner_w and left_w <= inner_w - right_w - 1:
                        gap = inner_w - left_w - right_w
                        rows.append(f" {left_s}{' ' * gap}{right_s} ")
                    else:
                        rows.append(f" {_join_lr(left_s, right_s, inner_w)} ")

                if hidden_count > 0 and len(rows) < inner_h:
                    rows.append(
                        " "
                        + self.style.paint(
                            f"… +{hidden_count} more", fg="muted", italic=True
                        )
                    )

            if len(rows) < inner_h:
                rows.append(
                    " "
                    + self.style.paint("Library: ", fg="muted")
                    + self.style.paint(music_dir, fg="info")
                    + self.style.paint("  ·  Mode: ", fg="muted")
                    + self.style.paint(fmt_label, fg="secondary")
                )
            if not active_items and len(rows) < inner_h:
                rows.append(
                    " "
                    + self.style.paint(
                        "Matching local library and downloading missing tracks in the background…",
                        fg="muted",
                    )
                )
            if len(rows) < inner_h:
                rows.append(
                    " "
                    + self.style.paint(
                        "Playback continues uninterrupted · Press Esc to cancel",
                        fg="text_dim",
                    )
                )
            title = "Spotify Import · Working"
            title_right = (
                f"{int(round(overall_pct))}% · Esc cancel"
                if overall_pct is not None
                else "Esc cancel"
            )
        else:
            failed_count = sum(1 for r in snapshot.spotify_preview if r[0] == "failed")
            rows.append(
                " "
                + self.style.paint(
                    f"✔ {summary}",
                    fg="warning" if failed_count else "success",
                    bold=True,
                )
            )
            if inner_h >= 2:
                if failed_count > 0:
                    action_bar = (
                        self.style.paint("[r]", fg="accent", bold=True)
                        + self.style.paint(" replace  ", fg="text")
                        + self.style.paint("[a]", fg="accent", bold=True)
                        + self.style.paint(" add  ", fg="text")
                        + self.style.paint("[f]", fg="warning", bold=True)
                        + self.style.paint(f" retry failed ({failed_count})  ", fg="text")
                        + self.style.paint("[i]", fg="info", bold=True)
                        + self.style.paint(" reasons  ", fg="text")
                        + self.style.paint("[Esc]", fg="muted", bold=True)
                        + self.style.paint(" cancel", fg="muted")
                    )
                else:
                    action_bar = (
                        self.style.paint("[r]", fg="accent", bold=True)
                        + self.style.paint(" replace playlist  ", fg="text")
                        + self.style.paint("[a]", fg="accent", bold=True)
                        + self.style.paint(" add to current  ", fg="text")
                        + self.style.paint("[↑/↓]", fg="secondary", bold=True)
                        + self.style.paint(" browse  ", fg="muted")
                        + self.style.paint("[Esc]", fg="muted", bold=True)
                        + self.style.paint(" cancel", fg="muted")
                    )
                rows.append(" " + action_bar)
            if failed_count > 0 and len(rows) + 2 <= inner_h and snapshot.spotify_preview:
                sel_idx = max(
                    0, min(snapshot.spotify_cursor, len(snapshot.spotify_preview) - 1)
                )
                sel_status, _sel_lbl, sel_detail = snapshot.spotify_preview[sel_idx]
                if sel_status == "failed" and sel_detail:
                    rows.append(
                        " "
                        + self.style.paint("✖ ", fg="error", bold=True)
                        + self.style.paint(
                            truncate_cells(sel_detail, max(4, inner_w - 2)),
                            fg="warning",
                        )
                    )
            list_h = inner_h - len(rows)
            if list_h > 0 and snapshot.spotify_preview:
                rows.extend(
                    self._render_spotify_preview_rows(
                        snapshot.spotify_preview,
                        snapshot.spotify_cursor,
                        list_h,
                        inner_w,
                    )
                )
            title = "Spotify Import · Ready"
            if failed_count > 0:
                title_right = f"{n_prev} item(s) · {failed_count} failed · r/a/f/i/Esc"
            else:
                title_right = f"{n_prev} item(s) · r/a/Esc" if n_prev else "r / a / Esc"

        while len(rows) < inner_h:
            rows.append("")
        res = self._box(
            title,
            rows[:inner_h],
            width,
            title_right=title_right,
            title_fg="success" if phase != "working" else "info",
        )
        self._cache_spotify = (panel_key, tuple(res))
        return res

    def _dash_footer(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        *,
        include_hints: bool,
        now: float | None = None,
    ) -> list[str]:
        mode = snapshot.mode
        msg = snapshot.message
        toast_key = (msg.text, msg.level) if msg.is_visible(now) else None

        if mode == PlayerMode.NORMAL:
            mode_key: Any = (
                (snapshot.input_buffer, snapshot.cursor_pos, snapshot.completion_hint)
                if snapshot.input_buffer
                else None
            )
        elif mode == PlayerMode.SEARCH:
            mode_key = len(snapshot.search_matches)
        elif mode == PlayerMode.SPOTIFY:
            mode_key = (
                snapshot.spotify_phase,
                snapshot.spotify_progress,
                snapshot.spotify_summary,
                snapshot.spotify_error,
            )
        elif mode == PlayerMode.PLAYLIST:
            mode_key = (snapshot.total_tracks, len(snapshot.playlist_items), snapshot.playlist_cursor)
        elif mode == PlayerMode.EQ:
            sel = max(0, min(EQ_BAND_COUNT - 1, snapshot.eq_selected_band))
            bands = snapshot.audio.eq_bands
            gain = bands[sel] if sel < len(bands) else 0.0
            mode_key = (sel, snapshot.audio.eq_enabled, snapshot.audio.eq_preset, gain)
        else:
            mode_key = None

        footer_key = (width, include_hints, mode, toast_key, mode_key)
        cached = self._cache_footer
        if cached is not None and cached[0] == footer_key:
            return list(cached[1])

        pill, pill_w = self._mode_pills[mode]
        avail = max(0, width - pill_w - 2)

        if mode == PlayerMode.NORMAL:
            if snapshot.input_buffer:
                body = self._render_input_widget(
                    snapshot.input_buffer,
                    snapshot.cursor_pos,
                    snapshot.completion_hint,
                    avail,
                )
            else:
                toast = self._render_status_toast(msg, now=now) if toast_key is not None else ""
                body = toast or self.style.paint(
                    "Type a command (Tab completes) · /search · spotify · m for MENU · ? for HELP",
                    fg="muted",
                )
        elif mode == PlayerMode.SEARCH:
            toast = self._render_status_toast(msg, now=now) if toast_key is not None else ""
            body = toast or self.style.paint(
                f"Live fuzzy search · {len(snapshot.search_matches)} match(es)",
                fg="secondary",
            )
        elif mode == PlayerMode.SPOTIFY:
            phase = snapshot.spotify_phase or "input"
            if phase == "working" and snapshot.spotify_progress:
                body = self.style.paint(f"▸ {snapshot.spotify_progress}", fg="info", bold=True)
            elif phase == "choice" and snapshot.spotify_summary:
                body = self.style.paint(f"✔ {snapshot.spotify_summary}", fg="success", bold=True)
            elif phase == "input" and snapshot.spotify_error:
                body = self.style.paint(f"✖ {snapshot.spotify_error}", fg="error", bold=True)
            else:
                toast = self._render_status_toast(msg, now=now) if toast_key is not None else ""
                body = toast or self.style.paint(
                    self._mode_status_summary(snapshot), fg="text_dim"
                )
        else:
            toast = self._render_status_toast(msg, now=now) if toast_key is not None else ""
            if toast:
                body = toast
            elif include_hints:
                body = self.style.paint(self._mode_status_summary(snapshot), fg="text_dim")
            else:
                body = self.style.paint(
                    self._mode_hint_text(mode, compact=True), fg="muted"
                )

        lines = [_fit_cells(f"{pill}  {_fit_cells(body, avail)}", width)]
        if include_hints:
            hints = self._styled_key_hints(
                mode,
                spotify_phase=snapshot.spotify_phase,
                max_width=max(1, width - 1),
            )
            lines.append(_fit_cells(" " + hints, width))
        self._cache_footer = (footer_key, tuple(lines))
        return lines

    def _mode_status_summary(self, snapshot: PlayerSnapshot) -> str:
        mode = snapshot.mode
        if mode == PlayerMode.MENU:
            return "Playback shortcuts active · press Esc or m for NORMAL"
        if mode == PlayerMode.PLAYLIST:
            total = max(snapshot.total_tracks, len(snapshot.playlist_items))
            cur = min(snapshot.playlist_cursor + 1, total) if total > 0 else 0
            return f"Playlist browser · selection {cur}/{total}"
        if mode == PlayerMode.EQ:
            sel = max(0, min(EQ_BAND_COUNT - 1, snapshot.eq_selected_band))
            bands = snapshot.audio.eq_bands
            gain = bands[sel] if sel < len(bands) else 0.0
            state = "ON" if snapshot.audio.eq_enabled else "OFF"
            return (
                f"Equalizer ({state}) · Preset: {snapshot.audio.eq_preset} · "
                f"Band {sel} ({EQ_BAND_LABELS[sel]}): {gain:+.1f} dB"
            )
        if mode == PlayerMode.HELP:
            return "Command & keybinding reference"
        if mode == PlayerMode.SPOTIFY:
            phase = snapshot.spotify_phase or "input"
            if phase == "working":
                return snapshot.spotify_progress or "Importing Spotify link in background…"
            if phase == "choice":
                return snapshot.spotify_summary or "Spotify import ready · r replace · a add · Esc cancel"
            return "Paste a Spotify track, album, or playlist link and press Enter"
        return self._mode_hint_text(mode, compact=True)

    def _mode_hint_text(self, mode: PlayerMode, *, compact: bool = False) -> str:
        if mode == PlayerMode.NORMAL:
            return (
                "m:menu  /:search  spotify  Tab:complete  ?:help"
                if compact
                else "m menu · / search · spotify · ? help"
            )
        if mode == PlayerMode.MENU:
            return "space:pause n/p:track +/-:vol ,/.:seek v:view z:viz t:theme b:list e:eq /:search S:spotify q:quit"
        if mode == PlayerMode.SEARCH:
            return "type:filter  ↑/↓:select  Enter:play  Esc:cancel"
        if mode == PlayerMode.PLAYLIST:
            return "j/k:move  Enter:play  q:queue  f:fav  d:remove  /:search  Esc:back"
        if mode == PlayerMode.EQ:
            return "←/→:band  ↑/↓:±1dB  p:preset  r:flat  space:toggle  Esc:back"
        if mode == PlayerMode.SPOTIFY:
            return "paste Spotify link · Enter import · ↑/↓ browse · r replace · a add · Esc cancel"
        return "Esc / q / ?:close help"

    def _styled_key_hints(
        self,
        mode: PlayerMode,
        *,
        spotify_phase: str = "input",
        max_width: int | None = None,
    ) -> str:
        phase_key = spotify_phase if mode == PlayerMode.SPOTIFY else ""
        ck = (mode, phase_key, max_width)
        cached = self._key_hints_cache.get(ck)
        if cached is not None:
            return cached

        if mode == PlayerMode.SPOTIFY:
            if spotify_phase == "working":
                pairs: Sequence[tuple[str, str]] = (("Esc", "cancel import"),)
            elif spotify_phase == "choice":
                pairs = (
                    ("r", "replace"),
                    ("a", "add"),
                    ("↑/↓", "browse"),
                    ("Esc", "cancel"),
                )
            else:
                pairs = (
                    ("Ctrl-V", "paste"),
                    ("Enter", "import"),
                    ("Ctrl-U", "clear"),
                    ("Esc", "cancel"),
                )
        else:
            pairs = _KEY_HINT_PAIRS.get(mode, ())

        parts = [
            self.style.paint(k, fg="accent", bold=True)
            + self.style.paint(f":{desc}", fg="muted")
            for k, desc in pairs
        ]
        wide = "  ".join(parts)
        if max_width is not None:
            wide_w = sum(_plain_width(k) + 1 + _plain_width(desc) for k, desc in pairs) + max(
                0, (len(parts) - 1) * 2
            )
            res = " ".join(parts) if wide_w > max_width else wide
        else:
            res = wide

        if len(self._key_hints_cache) >= 64:
            self._key_hints_cache.clear()
        self._key_hints_cache[ck] = res
        return res

    # ------------------------------------------------------------------
    # Rich / Fast ANSI Static Block Formatters
    # ------------------------------------------------------------------

    def _make_rich_console(
        self, width: int | None = None, *, use_color: bool | None = None
    ) -> tuple[Console, io.StringIO]:
        """Lazily construct (or reuse) a Rich ``Console`` bound to a ``StringIO``."""
        self._sync_style_caches()
        from rich.console import Console

        colored = (
            (self.capability != ColorCapability.NONE)
            if use_color is None
            else bool(use_color)
        )
        w = max(24, int(width if width is not None else self.get_size()[0]))
        ck = (w, colored)
        cached = self._rich_console_cache.get(ck)
        if cached is not None:
            console, buf = cached
            buf.seek(0)
            buf.truncate(0)
            return console, buf

        buf = io.StringIO()
        if colored:
            color_sys = self.style.rich_color_system() or "standard"
            console = Console(
                file=buf,
                width=w,
                force_terminal=True,
                color_system=color_sys,
                theme=self.style.to_rich_theme(),
                highlight=False,
                legacy_windows=False,
            )
        else:
            console = Console(
                file=buf,
                width=w,
                force_terminal=False,
                color_system=None,
                no_color=True,
                highlight=False,
                legacy_windows=False,
            )
        if len(self._rich_console_cache) >= 8:
            self._rich_console_cache.clear()
        self._rich_console_cache[ck] = (console, buf)
        return console, buf

    @staticmethod
    def format_noninteractive_track(track: Track, pos: int, total: int) -> str:
        """Exact backward-compatible non-TTY track line: ``▶ <filename>  (<pos+1>/<total>)``."""
        return f"▶ {track.filename}  ({pos + 1}/{total})"

    def render_playlist_block(
        self,
        tracks_with_idx: Sequence[Any],
        current_pos: int,
        queued_indices: Collection[int] = (),
        *,
        use_color: bool | None = None,
    ) -> str:
        """Render playlist listing cleanly in both colored TTY and plain/NO_COLOR modes."""
        self._sync_style_caches()
        colored = (
            (self.capability != ColorCapability.NONE)
            if use_color is None
            else bool(use_color)
        )
        queued_set = set(queued_indices) if queued_indices else ()

        normalized: list[tuple[int, Track, bool]] = []
        for fallback_i, item in enumerate(tracks_with_idx):
            if isinstance(item, Track):
                normalized.append((fallback_i, item, fallback_i in queued_set))
            elif len(item) == 2:
                idx_i = int(item[0])
                normalized.append((idx_i, item[1], idx_i in queued_set))
            else:
                idx_i = int(item[0])
                normalized.append((idx_i, item[1], bool(item[2]) or idx_i in queued_set))

        if not normalized:
            return "(empty playlist)"

        if not colored:
            lines: list[str] = []
            for idx, track, is_q in normalized:
                is_cur = idx == current_pos
                mark = "=" if is_cur else " "
                badges = ("*" if track.favorite else "") + ("+" if is_q else "")
                badge_str = f"[{badges}] " if badges else ""
                dur_str = (
                    f"  [{_format_time_cached(track.meta.duration_ns)}]"
                    if track.meta.duration_ns
                    else ""
                )
                lines.append(f"{mark} {idx + 1:3d}. {badge_str}{track.display_label}{dur_str}")
            return "\n".join(lines)

        # Direct ANSI table (matches SIMPLE_HEAD layout without Rich Table O(N) overhead)
        width = max(36, self.get_size()[0])
        num_w = max(4, len(str(max(idx for idx, _, _ in normalized) + 1)))
        # Columns: " " + mark(2) + "  " + #(num_w) + "  " + Track(track_w) + "  " + Flags(5) + "  " + Time(7)
        fixed_w = 1 + 2 + 2 + num_w + 2 + 2 + 5 + 2 + 7
        track_w = max(12, width - fixed_w)
        total_w = min(width, fixed_w + track_w)

        p_title = self._p_primary_bold
        p_border = self._p_border
        p_suc_b = self._p_success_bold
        p_mut = self._p_muted
        p_pri_b = self._p_primary_bold
        p_txt = self._p_text
        p_sec_b = self._p_secondary_bold
        p_fav = self._p_fav
        p_dim = self._p_text_dim
        reset = ANSI_RESET

        hdr_plain = (
            f"   {'#':>{num_w}}  {'Track':<{track_w}}  {'Flags':^5}  {'Time':>7}"
        )
        header = f"{p_title}{hdr_plain}{reset}" if p_title else hdr_plain
        rule_plain = "─" * total_w
        rule = f"{p_border}{rule_plain}{reset}" if p_border else rule_plain

        mark_cur = f"{p_suc_b}▶ {reset}" if p_suc_b else "▶ "
        mark_norm = "  "
        flag_q = f"  {p_sec_b}⊕{reset}  " if p_sec_b else "  ⊕  "
        flag_f = f"  {p_fav}★{reset}  " if p_fav else "  ★  "
        flag_qf = (
            f" {p_sec_b}⊕{reset} {p_fav}★{reset} "
            if (p_sec_b or p_fav)
            else " ⊕ ★ "
        )
        flag_none = "     "

        out_lines: list[str] = [header, rule]
        for idx, track, is_q in normalized:
            is_cur = idx == current_pos
            mark = mark_cur if is_cur else mark_norm
            num_txt = f"{idx + 1:>{num_w}}"
            n_pref = p_suc_b if is_cur else p_mut
            num = f"{n_pref}{num_txt}{reset}" if n_pref else num_txt

            lbl = track.display_label
            if lbl.isascii() and lbl.isprintable():
                if len(lbl) > track_w:
                    lbl_fit = lbl[: max(0, track_w - 1)] + "…"
                    lbl_pad = ""
                else:
                    lbl_fit = lbl
                    lbl_pad = " " * (track_w - len(lbl))
            else:
                lbl_fit = truncate_cells(lbl, track_w)
                lbl_w = cell_width(lbl_fit)
                lbl_pad = " " * max(0, track_w - lbl_w)
            t_pref = p_pri_b if is_cur else p_txt
            label_s = (f"{t_pref}{lbl_fit}{reset}" if t_pref else lbl_fit) + lbl_pad

            if is_q and track.favorite:
                flags = flag_qf
            elif is_q:
                flags = flag_q
            elif track.favorite:
                flags = flag_f
            else:
                flags = flag_none

            dur_raw = _format_time_cached(track.meta.duration_ns) if track.meta.duration_ns else "--:--"
            dur_txt = f"{dur_raw:>7}"
            dur_s = f"{p_dim}{dur_txt}{reset}" if p_dim else dur_txt
            out_lines.append(f" {mark} {num}  {label_s}  {flags}  {dur_s}")

        return "\n".join(out_lines)

    def render_status_block(self, snapshot: PlayerSnapshot) -> str:
        """Render detailed player status summary."""
        self._sync_style_caches()
        dur = snapshot.duration_ns
        pos = max(0, snapshot.position_ns)
        pct = int(round(100.0 * pos / dur)) if dur and dur > 0 else 0
        track_str = (
            f"{snapshot.track_index + 1}/{snapshot.total_tracks}  {snapshot.track.display_label}"
            if snapshot.track is not None
            else "none"
        )
        vol_pct = int(round(snapshot.audio.volume * 100))
        vol_str = f"{vol_pct}% (muted)" if snapshot.audio.muted else f"{vol_pct}%"
        ab_str = (
            f"{_format_time_cached(snapshot.loop.start_ns)} -> {_format_time_cached(snapshot.loop.end_ns)}"
            if (snapshot.loop.has_a or snapshot.loop.has_b)
            else "off"
        )
        tmr_str = _format_timer_short(snapshot.timer) or "off"

        rows: list[tuple[str, str]] = [
            ("track", track_str),
            ("time", f"{_format_time_cached(pos)} / {_format_time_cached(dur)}  ({pct}%)"),
            ("state", snapshot.status.value),
            ("mode", f"{snapshot.mode.value} ({snapshot.view_mode.value})"),
            ("volume", vol_str),
            ("speed", f"{snapshot.audio.speed:g}x"),
            ("balance", _format_balance_short(snapshot.audio.balance)),
            ("shuffle", "on" if snapshot.shuffle else "off"),
            ("repeat", snapshot.repeat.value),
            ("eq", f"{snapshot.audio.eq_preset} ({'on' if snapshot.audio.eq_enabled else 'off'})"),
            ("replaygain", "on" if snapshot.audio.replay_gain else "off"),
            ("a-b loop", ab_str),
            ("queue", str(snapshot.queue_len)),
            ("timer", tmr_str),
            ("theme", snapshot.theme_name),
        ]

        if self.capability == ColorCapability.NONE:
            return "\n".join(f"{k:>10} : {v}" for k, v in rows)

        max_w = max(36, self.get_size()[0])
        val_max = max(_plain_width(v) for _, v in rows)
        box_w = min(max_w, max(24, 11 + 2 + val_max + 4))
        val_w = max(8, box_w - 17)
        p_mut = self._p_muted
        p_txt = self._p_text
        reset = ANSI_RESET
        body = [
            f" {p_mut}{k:>11}{reset}  {p_txt}{truncate_cells(v, val_w)}{reset}"
            for k, v in rows
        ]
        return "\n".join(self._box("Player Status", body, box_w, title_fg="primary"))

    def render_track_info_block(
        self, track: Track, cover_bytes: bytes | None = None
    ) -> str:
        """Render complete technical metadata and optional album cover art for *track*."""
        self._sync_style_caches()
        m = track.meta
        rows: list[tuple[str, str]] = [
            ("Title", track.display_title),
            ("Artist", track.display_artist or "—"),
            ("Album", m.album or "—"),
            ("Genre", m.genre or "—"),
            ("Year", m.year or "—"),
            (
                "Track",
                (
                    f"#{m.track_number}"
                    + (f" (Disc {m.disc_number})" if m.disc_number else "")
                )
                if m.track_number
                else "—",
            ),
            ("Duration", _format_time_cached(m.duration_ns)),
            ("Codec", (m.codec or track.ext.lstrip(".")).upper() or "—"),
            ("Bitrate", format_bitrate(m.bitrate) or "—"),
            ("Sample Rate", format_sample_rate(m.sample_rate) or "—"),
            ("Channels", _format_channels(m.channels) or "—"),
            ("File Size", format_filesize(m.file_size) if m.file_size > 0 else "—"),
            ("Favorite", "Yes (★)" if track.favorite else "No"),
            ("Plays", str(track.play_count)),
            ("Path", track.path),
        ]

        art_lines: list[str] = []
        if cover_bytes:
            art_lines = self.art.render_cover(
                cover_bytes, width=16, height=8, capability=self.capability
            )

        if self.capability == ColorCapability.NONE:
            out: list[str] = []
            if art_lines:
                out.extend(art_lines)
                out.append("")
            out.extend(f"{k:>12} : {v}" for k, v in rows)
            return "\n".join(out)

        max_w = max(44, self.get_size()[0])
        art_w = 16 if art_lines else 0
        art_pad = (art_w + 2) if art_lines else 0
        val_max = max(_plain_width(v) for _, v in rows)
        title_str = f"Track Info · {track.filename}"
        box_w = min(max_w, max(_plain_width(title_str) + 6, art_pad + 12 + 2 + val_max + 4))
        val_w = max(10, box_w - art_pad - 18)

        p_mut = self._p_muted
        p_txt = self._p_text
        p_pri_b = self._p_primary_bold
        p_fav = self._p_fav
        reset = ANSI_RESET

        meta_lines: list[str] = []
        for k, v in rows:
            v_fit = truncate_cells(v, val_w)
            if k == "Title":
                vp = p_pri_b
            elif k == "Favorite" and track.favorite:
                vp = p_fav
            else:
                vp = p_txt
            meta_lines.append(f"{p_mut}{k:>12}{reset}  {vp}{v_fit}{reset}")

        body: list[str] = []
        if art_lines:
            blank_art = " " * art_w
            n_total = max(len(art_lines), len(meta_lines))
            for i in range(n_total):
                a_s = art_lines[i] if i < len(art_lines) else blank_art
                m_s = meta_lines[i] if i < len(meta_lines) else ""
                body.append(f" {a_s}  {m_s}")
        else:
            body = [f" {ln}" for ln in meta_lines]

        return "\n".join(self._box(title_str, body, box_w, title_fg="primary"))

    def render_help_block(self, commands: Sequence[Any]) -> str:
        """Render categorized command and keybinding reference."""
        self._sync_style_caches()
        grouped: dict[str, list[Any]] = {}
        for cmd in commands:
            cat = getattr(cmd, "category", "General")
            grouped.setdefault(cat, []).append(cmd)

        if self.capability == ColorCapability.NONE:
            out: list[str] = ["mp3play — Command & Keybinding Reference", ""]
            out.append("NORMAL MODE")
            out.append("  Type commands, Enter executes, Tab completes, Esc clears, /text searches.")
            out.append("  Bare shortcuts: seek (+30, -15, 50%, 12:30, 90) or paste a Spotify URL/URI.")
            out.append("")
            for cat, specs in grouped.items():
                out.append(cat.upper())
                for spec in specs:
                    aliases = f" ({', '.join(spec.aliases)})" if getattr(spec, "aliases", ()) else ""
                    out.append(f"  {spec.usage:<32} {spec.summary}{aliases}")
                out.append("")
            out.append("MENU MODE (press m in NORMAL)")
            for k, desc in _HELP_MENU_KEYS:
                out.append(f"  {k:<22} {desc}")
            return "\n".join(out)

        width = max(48, self.get_size()[0])
        p_pri_b = self._p_primary_bold
        p_sec = self.style.paint("\x00", fg="secondary").split("\x00", 1)[0]
        p_acc_b = self._p_accent_bold
        p_mut = self._p_muted
        p_txt = self._p_text
        p_bor = self._p_border
        reset = ANSI_RESET

        rule = f"{p_bor}{'─' * min(width, 96)}{reset}"
        out_lines: list[str] = []
        for cat, specs in grouped.items():
            if out_lines:
                out_lines.append("")
            out_lines.append(f"{p_pri_b}{cat}{reset}")
            usage_w = max(24, max((_plain_width(s.usage) for s in specs), default=24))
            alias_w = 16
            out_lines.append(
                f"{p_sec}{'Usage':<{usage_w}}  {'Aliases':<{alias_w}}  Description{reset}"
            )
            out_lines.append(rule)
            for spec in specs:
                al = ", ".join(getattr(spec, "aliases", ()))
                al_fit = truncate_cells(al, alias_w)
                al_pad = " " * max(0, alias_w - _plain_width(al_fit))
                u_pad = " " * max(0, usage_w - _plain_width(spec.usage))
                out_lines.append(
                    f"{p_acc_b}{spec.usage}{reset}{u_pad}  {p_mut}{al_fit}{reset}{al_pad}  {p_txt}{spec.summary}{reset}"
                )

        out_lines.append("")
        out_lines.append(f"{p_pri_b}MENU Mode Keys (press m in NORMAL){reset}")
        out_lines.append(rule)
        for k, desc in _HELP_MENU_KEYS:
            k_pad = " " * max(0, 22 - _plain_width(k))
            out_lines.append(f"{p_acc_b}{k}{reset}{k_pad}  {p_txt}{desc}{reset}")

        return "\n".join(out_lines)

    def render_eq_block(self, audio: AudioSettings) -> str:
        """Render 10-band equalizer settings as a clean bar chart."""
        self._sync_style_caches()
        bands = [
            0.0 if (not math.isfinite(b) or abs(b) < 0.05) else float(b)
            for b in audio.eq_bands[:EQ_BAND_COUNT]
        ]
        while len(bands) < EQ_BAND_COUNT:
            bands.append(0.0)
        status = "ON" if audio.eq_enabled else "OFF"

        bar_w = 24
        zero_pos = int(round((abs(EQ_MIN_DB) / (EQ_MAX_DB - EQ_MIN_DB)) * bar_w))

        def _make_bar(gain: float) -> str:
            pos = int(round(((gain - EQ_MIN_DB) / (EQ_MAX_DB - EQ_MIN_DB)) * bar_w))
            pos = max(0, min(bar_w, pos))
            chars = ["─"] * (bar_w + 1)
            chars[zero_pos] = "┼"
            lo, hi = (zero_pos, pos) if pos >= zero_pos else (pos, zero_pos)
            for idx in range(lo, hi + 1):
                chars[idx] = "█"
            chars[pos] = "●"
            return "".join(chars)

        if self.capability == ColorCapability.NONE:
            lines = [f"Equalizer: {status}  |  Preset: {audio.eq_preset}"]
            for i, (lbl, val) in enumerate(zip(EQ_BAND_LABELS, bands)):
                lines.append(f"  {i}. {lbl:>5}  [{_make_bar(val)}]  {val:+5.1f} dB")
            return "\n".join(lines)

        title = f"10-Band EQ · {audio.eq_preset} ({status})"
        box_w = max(50, _plain_width(title) + 6)
        p_mut = self._p_muted
        p_suc = self.style.paint("\x00", fg="success").split("\x00", 1)[0]
        p_inf = self._p_info
        reset = ANSI_RESET

        body: list[str] = []
        for i, (lbl, val) in enumerate(zip(EQ_BAND_LABELS, bands)):
            cp = p_suc if val > 0.05 else (p_inf if val < -0.05 else p_mut)
            bar = _make_bar(val)
            body.append(
                f" {p_mut}{i}. {lbl:>5}{reset}  {cp}{bar}{reset}  {cp}{val:+5.1f} dB{reset}"
            )
        return "\n".join(self._box(title, body, box_w, title_fg="primary"))

    def render_bookmarks_block(self, bookmarks: Sequence[Bookmark]) -> str:
        """Render saved timestamp bookmarks."""
        self._sync_style_caches()
        if not bookmarks:
            return "No bookmarks saved."

        if self.capability == ColorCapability.NONE:
            lines = ["Bookmarks:"]
            for bm in bookmarks:
                fname = bm.track_path.rsplit("/", 1)[-1]
                note = f" — {bm.note}" if bm.note else ""
                lines.append(
                    f"  {bm.name:<16} {_format_time_cached(bm.position_ns):>8}  {fname}{note}"
                )
            return "\n".join(lines)

        max_w = max(48, self.get_size()[0])
        name_w = max(12, min(24, max(_plain_width(bm.name) for bm in bookmarks)))
        time_w = 9
        fnames = [bm.track_path.rsplit("/", 1)[-1] for bm in bookmarks]
        track_w = max(12, min(36, max(_plain_width(f) for f in fnames)))
        note_w = max(8, min(32, max((_plain_width(bm.note) for bm in bookmarks), default=8)))
        inner_need = 2 + name_w + 2 + time_w + 2 + track_w + 2 + note_w + 2
        box_w = min(max_w, max(48, inner_need + 2))

        p_pri_b = self._p_primary_bold
        p_acc_b = self._p_accent_bold
        p_inf = self._p_info
        p_txt = self._p_text
        p_dim = self._p_text_dim
        p_bor = self._p_border
        reset = ANSI_RESET

        hdr = f" {p_pri_b}{'Name':<{name_w}}  {'Time':>{time_w}}  {'Track':<{track_w}}  Note{reset}"
        rule = f" {p_bor}{'─' * max(1, box_w - 4)}{reset}"
        body: list[str] = [hdr, rule]
        for bm, fname in zip(bookmarks, fnames):
            n_fit = truncate_cells(bm.name, name_w)
            n_pad = " " * max(0, name_w - _plain_width(n_fit))
            t_str = f"{_format_time_cached(bm.position_ns):>{time_w}}"
            f_fit = truncate_cells(fname, track_w)
            f_pad = " " * max(0, track_w - _plain_width(f_fit))
            note_fit = truncate_cells(bm.note, note_w) if bm.note else ""
            body.append(
                f" {p_acc_b}{n_fit}{reset}{n_pad}  {p_inf}{t_str}{reset}  "
                f"{p_txt}{f_fit}{reset}{f_pad}  {p_dim}{note_fit}{reset}"
            )
        return "\n".join(self._box("Bookmarks", body, box_w, title_fg="primary"))
