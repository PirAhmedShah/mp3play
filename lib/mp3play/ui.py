"""Rich + TrueColor ANSI terminal UI renderer for mp3play.

Provides ``TerminalRenderer`` supporting:
- Two live-switchable views:
  1. ``ViewMode.COMPACT``: inline 2–3 line HUD in normal terminal scrollback.
  2. ``ViewMode.DASHBOARD``: flicker-free alternate-screen full TUI with
     synchronized updates (``DEC 2026``), differential frame skipping, Pillow
     half-block album art, multi-row spectrum visualizer, gradient progress
     bar with A-B loop range, and modal context panels (``PLAYLIST``,
     ``SEARCH``, ``EQ``, ``HELP``).
- Polished Rich / plain-text static block formatters for CLI/scrollback commands
  (playlist, status, track info, help, equalizer, bookmarks) and exact
  backward-compatible non-TTY track announcements.
"""

from __future__ import annotations

import io
import math
import shutil
import sys
import time
from collections.abc import Collection, Sequence
from typing import Any, TextIO

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .art import AlbumArtRenderer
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
    format_bitrate,
    format_filesize,
    format_sample_rate,
    format_time,
)
from .spectrum import ColorFn, render_multi_row, render_single_row
from .themes import (
    ANSI_RESET,
    ColorCapability,
    StyleEngine,
    cell_width,
    detect_color_capability,
    strip_ansi,
    truncate_cells,
)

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


def _clamp01(v: float) -> float:
    f = float(v)
    if math.isnan(f) or f <= 0.0:
        return 0.0
    if f >= 1.0:
        return 1.0
    return f


def _resample_values(values: Sequence[float], target: int) -> tuple[float, ...]:
    """Linearly resample a numeric sequence to *target* length in ``[0.0, 1.0]``."""
    if target <= 0:
        return ()
    n = len(values)
    if n == 0:
        return (0.0,) * target
    if n == target:
        return tuple(_clamp01(v) for v in values)
    if n == 1:
        return (_clamp01(values[0]),) * target
    out: list[float] = []
    scale = (n - 1) / max(1, target - 1)
    for i in range(target):
        pos = i * scale
        lo = int(pos)
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        v_lo = _clamp01(values[lo])
        v_hi = _clamp01(values[hi])
        out.append(_clamp01(v_lo * (1.0 - frac) + v_hi * frac))
    return tuple(out)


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
    return audio.eq_enabled and any(abs(b) >= 0.05 for b in audio.eq_bands)


def _fit_cells(text: str, width: int, *, pad: bool = False, ellipsis: str = "…") -> str:
    """Ensure *text* has display width ``<= width``, optionally right-padded to ``width``."""
    if width <= 0:
        return ""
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
        self.art = AlbumArtRenderer(self.style.theme, self.capability)

        self._in_alt_screen: bool = False
        self._cursor_hidden: bool = False
        self._inline_lines: int = 0
        self._needs_reset: bool = False
        self._last_frame: str | None = None
        self._last_size: tuple[int, int] = (0, 0)

    @property
    def theme_name(self) -> str:
        return self.style.theme.name

    @property
    def in_alt_screen(self) -> bool:
        return self._in_alt_screen

    def set_theme(self, theme_name: str) -> None:
        """Switch active color theme and invalidate cached frame."""
        self.style.set_theme(theme_name)
        self.art.set_theme(self.style.theme)
        self._last_frame = None

    def set_capability(self, capability: ColorCapability) -> None:
        """Update terminal color capability and invalidate cached frame."""
        self.capability = capability
        self.style.set_capability(capability)
        self.art.set_capability(capability)
        self._last_frame = None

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

    def leave_alt_screen(self) -> None:
        """Leave the alternate screen buffer and restore cursor (idempotent)."""
        if not self.is_tty or not self._in_alt_screen:
            return
        self._write(_CURSOR_SHOW + _ALT_SCREEN_LEAVE)
        self._flush()
        self._in_alt_screen = False
        self._cursor_hidden = False
        self._last_frame = None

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

        cols, rows = size if size is not None else self.get_size()
        cols = max(1, int(cols))
        rows = max(1, int(rows))
        if (cols, rows) != self._last_size:
            self._last_size = (cols, rows)
            self._last_frame = None

        if snapshot.view_mode == ViewMode.DASHBOARD:
            if not self._in_alt_screen:
                self.enter_alt_screen()
            lines = self.render_dashboard_lines(snapshot, cols, rows, now=now)
            body = "\r\n".join(line + _CLEAR_EOL for line in lines)
            if not force and body == self._last_frame:
                return False
            self._write(_SYNC_BEGIN + _CURSOR_HOME + body + _SYNC_END)
            self._flush()
            self._needs_reset = True
            self._last_frame = body
            return True

        # COMPACT inline HUD
        if self._in_alt_screen:
            self.leave_alt_screen()

        lines = self.render_compact_lines(snapshot, cols, rows, now=now)
        frame_key = "\n".join(lines)
        if not force and frame_key == self._last_frame and len(lines) == self._inline_lines:
            return False

        prev_n = self._inline_lines
        out: list[str] = [_SYNC_BEGIN]
        if prev_n > 1:
            out.append(f"\x1b[{prev_n - 1}A")

        for idx, line in enumerate(lines):
            out.append("\r" + _CLEAR_EOL + line)
            if idx + 1 < len(lines):
                out.append("\n")

        extra = prev_n - len(lines)
        if extra > 0:
            for _ in range(extra):
                out.append("\n\r" + _CLEAR_EOL)
            out.append(f"\x1b[{extra}A")

        out.append(_SYNC_END)
        self._write("".join(out))
        self._flush()
        self._inline_lines = len(lines)
        self._needs_reset = True
        self._last_frame = frame_key
        return True

    # ------------------------------------------------------------------
    # Shared atomic visual widgets
    # ------------------------------------------------------------------

    def _viz_color_fn(self) -> ColorFn | None:
        if self.capability == ColorCapability.NONE:
            return None
        style = self.style
        peak_hex = style.theme.viz_peak

        def _color(glyph: str, level: float, is_peak: bool) -> str:
            if is_peak:
                return style.paint(glyph, fg=peak_hex, bold=True)
            return style.paint(glyph, fg=style.viz_color(level))

        return _color

    def _render_mode_pill(self, mode: PlayerMode) -> str:
        t = self.style.theme
        label = mode.value.upper()
        if self.capability == ColorCapability.NONE:
            return f"[{label}]"
        if mode == PlayerMode.NORMAL:
            return self.style.paint(f" {label} ", fg=t.mode_normal_fg, bg=t.mode_normal_bg, bold=True)
        if mode == PlayerMode.MENU:
            return self.style.paint(f" {label} ", fg=t.mode_menu_fg, bg=t.mode_menu_bg, bold=True)
        if mode == PlayerMode.SEARCH:
            return self.style.paint(f" {label} ", fg=t.mode_search_fg, bg=t.mode_search_bg, bold=True)
        if mode == PlayerMode.PLAYLIST:
            return self.style.paint(f" {label} ", fg=t.mode_playlist_fg, bg=t.mode_playlist_bg, bold=True)
        if mode == PlayerMode.EQ:
            return self.style.paint(f" {label} ", fg=t.mode_search_fg, bg=t.accent, bold=True)
        return self.style.paint(f" {label} ", fg=t.mode_normal_fg, bg=t.info, bold=True)

    def _render_status_toast(self, msg: StatusMessage, now: float | None = None) -> str:
        if not msg.is_visible(now):
            return ""
        icon = _LEVEL_ICONS.get(msg.level, "▸")
        color = _LEVEL_COLORS.get(msg.level, "info")
        return self.style.paint(f"{icon} {msg.text}", fg=color, bold=(msg.level == "err"))

    def _render_state_icon(self, status: PlaybackStatus) -> str:
        sym = status.symbol
        if status == PlaybackStatus.PLAYING:
            return self.style.paint(sym, fg="success", bold=True)
        if status == PlaybackStatus.PAUSED:
            return self.style.paint(sym, fg="warning", bold=True)
        if status == PlaybackStatus.BUFFERING:
            return self.style.paint(sym, fg="info", bold=True)
        return self.style.paint(sym, fg="muted")

    def _render_vu_meter(self, level: float, width: int = 8) -> str:
        w = max(2, width)
        lvl = _clamp01(level)
        filled = int(round(lvl * w))
        parts: list[str] = []
        for i in range(w):
            if i < filled:
                t_pos = (i + 0.5) / w
                if self.capability == ColorCapability.NONE:
                    parts.append("▰")
                else:
                    c = self.style.theme.viz_peak if t_pos >= 0.85 else self.style.viz_color(t_pos)
                    parts.append(self.style.paint("▰", fg=c))
            else:
                parts.append(self.style.paint("▱", fg="bar_empty"))
        return self.style.paint("VU ", fg="muted") + "".join(parts)

    def _render_volume_gauge(self, audio: AudioSettings, *, bar_width: int = 6) -> str:
        if audio.muted:
            return self.style.paint("✕ MUTE", fg="error", bold=True)
        pct = int(round(audio.volume * 100))
        if pct > 150:
            vol_fg = "error"
        elif pct > 100:
            vol_fg = "warning"
        else:
            vol_fg = "success"
        label = self.style.paint(f"♪ {pct:3d}%", fg=vol_fg, bold=(pct > 100))
        if bar_width <= 0:
            return label
        frac = max(0.0, min(1.0, audio.volume / 1.5))
        filled = int(round(frac * bar_width))
        bar = (
            self.style.paint("━" * filled, fg=vol_fg)
            + self.style.paint("─" * (bar_width - filled), fg="bar_empty")
        )
        return f"{label} {bar}"

    def _render_progress_bar(
        self,
        frac: float,
        width: int,
        *,
        loop: LoopPoints | None = None,
        duration_ns: int | None = None,
        show_knob: bool = True,
    ) -> str:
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

        t = self.style.theme
        plain = self.capability == ColorCapability.NONE
        cells: list[str] = []
        for i in range(w):
            in_loop = (
                a_idx is not None
                and b_idx is not None
                and min(a_idx, b_idx) <= i <= max(a_idx, b_idx)
            )
            if i == knob_pos:
                ch = "●"
                cells.append(ch if plain else self.style.paint(ch, fg=t.bar_knob, bold=True))
            elif a_idx is not None and i == a_idx:
                ch = "["
                cells.append(ch if plain else self.style.paint(ch, fg=t.loop_marker, bold=True))
            elif b_idx is not None and i == b_idx:
                ch = "]"
                cells.append(ch if plain else self.style.paint(ch, fg=t.loop_marker, bold=True))
            elif i < filled_count:
                ch = "━" if show_knob else "█"
                if plain:
                    cells.append(ch)
                elif in_loop:
                    cells.append(self.style.paint(ch, fg=t.loop_marker))
                else:
                    pos_t = i / max(1, w - 1)
                    grad = self.style.gradient_color(pos_t, t.bar_filled, t.secondary, t.accent)
                    cells.append(self.style.paint(ch, fg=grad))
            else:
                ch = "─" if show_knob else "░"
                if plain:
                    cells.append(ch)
                elif in_loop:
                    cells.append(self.style.paint("╌", fg=t.loop_marker))
                else:
                    cells.append(self.style.paint(ch, fg=t.bar_empty))
        return "".join(cells)

    def _render_input_widget(
        self,
        buf: str,
        cursor: int,
        hint: str,
        max_width: int,
        *,
        force_slash: bool = False,
    ) -> str:
        """Render styled command/search prompt with visible cursor and ghost hint."""
        if max_width <= 2:
            return ""
        if force_slash:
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

        avail = max(1, max_width - cell_width(prompt_plain))
        # Window body horizontally so cursor is always visible
        before = body[:cur]
        at_cur = body[cur : cur + 1]
        after = body[cur + 1 :] if at_cur else ""

        # Trim left of `before` if it would push cursor past avail - 1
        while cell_width(before) > max(0, avail - 2) and before:
            before = before[1:]

        used = cell_width(before)
        if at_cur:
            cursor_glyph = (
                self.style.paint(at_cur, fg="mode_normal_fg", bg="primary", bold=True)
                if self.capability != ColorCapability.NONE
                else at_cur
            )
            used += cell_width(at_cur)
        else:
            cursor_glyph = (
                self.style.paint("▏", fg="primary", bold=True)
                if self.capability != ColorCapability.NONE
                else "_"
            )
            used += 1

        rem = max(0, avail - used)
        after_fit = truncate_cells(after, rem, ellipsis="") if rem > 0 and after else ""
        rem -= cell_width(after_fit)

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
    ) -> list[str]:
        """Render a rounded Unicode panel box with exact visual width *width*."""
        if width < 4:
            return [_fit_cells(line, width) for line in body_lines]
        inner_w = width - 2
        b_col = border_fg

        # Top border: ╭─ Title ──────── Right ─╮
        tl_text = f" {title_left} " if title_left else ""
        tr_text = f" {title_right} " if title_right else ""
        tl_w = cell_width(tl_text)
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
        top_line = (
            self.style.paint("╭" + left_bar, fg=b_col)
            + (self.style.paint(tl_text, fg=title_fg, bold=True) if tl_text else "")
            + self.style.paint("─" * mid_len, fg=b_col)
            + (tr_text if "\x1b" in tr_text else self.style.paint(tr_text, fg="text_dim"))
            + self.style.paint(right_bar + "╮", fg=b_col)
        )
        rows = [_fit_cells(top_line, width)]

        vl = self.style.paint("│", fg=b_col)
        for line in body_lines:
            fitted = _fit_cells(line, inner_w, pad=True)
            rows.append(f"{vl}{fitted}{vl}")

        bot_line = self.style.paint("╰" + ("─" * inner_w) + "╯", fg=b_col)
        rows.append(_fit_cells(bot_line, width))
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
        w = max(1, int(width))
        h = max(1, int(height))

        lines: list[str] = [self._compact_line1(snapshot, w, now=now)]

        show_viz = snapshot.visualizer != VisualizerStyle.OFF and h >= 6 and w >= 28
        if show_viz and len(lines) + 2 <= h:
            lines.append(self._compact_viz_line(snapshot, w))

        if len(lines) < h:
            lines.append(self._compact_bottom_line(snapshot, w, now=now))

        return [_fit_cells(line, w) for line in lines[:h]]

    def _compact_line1(
        self, snapshot: PlayerSnapshot, width: int, *, now: float | None = None
    ) -> str:
        dur = snapshot.duration_ns
        pos = max(0, snapshot.position_ns)
        frac = min(1.0, pos / dur) if dur and dur > 0 else 0.0
        pct = int(round(frac * 100))

        state_s = self._render_state_icon(snapshot.status)
        time_plain = f"{format_time(pos)}/{format_time(dur)}"
        time_s = (
            self.style.paint(format_time(pos), fg="info")
            + self.style.paint("/", fg="muted")
            + self.style.paint(format_time(dur), fg="text_dim")
        )

        # Compact status badges
        badges: list[str] = []
        if snapshot.shuffle:
            badges.append(self.style.paint("⤨", fg="info"))
        if snapshot.repeat != RepeatMode.OFF:
            badges.append(self.style.paint(snapshot.repeat.symbol, fg="accent"))
        if snapshot.queue_len > 0:
            badges.append(self.style.paint(f"Q:{snapshot.queue_len}", fg="secondary"))
        if abs(snapshot.audio.speed - 1.0) >= 0.005:
            badges.append(self.style.paint(f"{snapshot.audio.speed:g}x", fg="warning"))
        if _is_eq_non_flat(snapshot.audio):
            badges.append(self.style.paint("EQ", fg="accent"))
        if snapshot.track is not None and snapshot.track.favorite:
            badges.append(self.style.paint("★", fg="favorite"))
        tmr = _format_timer_short(snapshot.timer, now)
        if tmr:
            badges.append(self.style.paint(tmr, fg="warning"))
        if snapshot.loop.has_a or snapshot.loop.has_b:
            ab_tag = "A-B" if snapshot.loop.active else ("A·" if snapshot.loop.has_a else "·B")
            badges.append(self.style.paint(f"[{ab_tag}]", fg="loop_marker"))

        total = max(0, snapshot.total_tracks)
        idx_text = f"{snapshot.track_index + 1}/{total}" if total > 0 else "0/0"
        idx_s = self.style.paint(idx_text, fg="primary")
        pct_s = self.style.paint(f"{pct:3d}%", fg="secondary")

        # Adapt bar & badges smoothly to narrow widths
        if width < 48:
            bar_w = max(5, min(10, width - len(time_plain) - len(idx_text) - 18))
            badge_str = " ".join(badges[:2])
        else:
            badge_str = " ".join(badges)
            badge_w = cell_width(badge_str)
            bar_w = max(8, min(24, width - len(time_plain) - len(idx_text) - badge_w - 30))

        bar_s = (
            self._render_progress_bar(
                frac, bar_w, loop=snapshot.loop, duration_ns=dur, show_knob=False
            )
            if bar_w >= 4 and width >= 34
            else ""
        )

        prefix_parts = [state_s, time_s]
        if bar_s:
            prefix_parts.append(bar_s)
        if width >= 44:
            prefix_parts.append(pct_s)
        if badge_str:
            prefix_parts.append(badge_str)
        prefix_parts.append(idx_s)
        prefix = "  ".join(prefix_parts)

        title_raw = snapshot.track.display_label if snapshot.track is not None else "No track"
        rem = width - cell_width(prefix) - 2
        if rem >= 4:
            title_fit = truncate_cells(title_raw, rem)
            return f"{prefix}  {self.style.paint(title_fit, fg='text', bold=True)}"
        return _fit_cells(prefix, width)

    def _compact_viz_line(self, snapshot: PlayerSnapshot, width: int) -> str:
        vol_s = self._render_volume_gauge(
            snapshot.audio, bar_width=5 if width >= 56 else 0
        )
        vu_s = self._render_vu_meter(snapshot.vu_level, width=6 if width >= 52 else 4)
        right = f"{vu_s}  {vol_s}"
        right_w = cell_width(right)
        spec_w = max(6, width - right_w - 3)
        bars = _resample_values(snapshot.spectrum_bars, spec_w)
        peaks = (
            _resample_values(snapshot.spectrum_peaks, spec_w)
            if snapshot.spectrum_peaks
            else bars
        )
        spec_s = render_single_row(
            bars,
            peaks,
            style=snapshot.visualizer,
            color_fn=self._viz_color_fn(),
        )
        return _join_lr(spec_s, right, width, min_gap=2)

    def _compact_bottom_line(
        self, snapshot: PlayerSnapshot, width: int, *, now: float | None = None
    ) -> str:
        pill = self._render_mode_pill(snapshot.mode)
        pill_w = cell_width(pill)
        avail = max(0, width - pill_w - 2)

        if snapshot.mode == PlayerMode.NORMAL and snapshot.input_buffer:
            inp = self._render_input_widget(
                snapshot.input_buffer,
                snapshot.cursor_pos,
                snapshot.completion_hint,
                avail,
            )
            return f"{pill}  {inp}"

        if snapshot.mode == PlayerMode.SEARCH:
            mcount = self.style.paint(f"({len(snapshot.search_matches)})", fg="info")
            q_avail = max(4, avail - cell_width(mcount) - 2)
            inp = self._render_input_widget(
                snapshot.search_query,
                len(snapshot.search_query),
                "",
                q_avail,
                force_slash=True,
            )
            return f"{pill}  {inp}  {mcount}"

        if snapshot.mode == PlayerMode.SPOTIFY:
            if snapshot.spotify_phase == "input":
                if snapshot.input_buffer:
                    inp = self._render_input_widget(
                        snapshot.input_buffer,
                        snapshot.cursor_pos,
                        "",
                        avail,
                    )
                    return f"{pill}  {inp}"
                hint = self._mode_hint_text(PlayerMode.SPOTIFY, compact=True)
                if avail >= 10:
                    return f"{pill}  {_fit_cells(self.style.paint(hint, fg='muted'), avail)}"
            toast = self._render_status_toast(snapshot.message, now=now)
            if toast:
                return f"{pill}  {_fit_cells(toast, avail)}"
            hint = self._mode_hint_text(PlayerMode.SPOTIFY, compact=True)
            if avail >= 10:
                return f"{pill}  {_fit_cells(self.style.paint(hint, fg='muted'), avail)}"
            return pill

        toast = self._render_status_toast(snapshot.message, now=now)
        if toast:
            return f"{pill}  {_fit_cells(toast, avail)}"

        hint = self._mode_hint_text(snapshot.mode, compact=True)
        if hint and avail >= 10:
            return f"{pill}  {_fit_cells(self.style.paint(hint, fg='muted'), avail)}"
        return pill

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
        w = max(1, int(width))
        h = max(1, int(height))

        header_line = self._dash_header(snapshot, w, now=now)
        footer_lines = self._dash_footer(snapshot, w, include_hints=(h >= 14), now=now)
        progress_lines = self._dash_progress_panel(snapshot, w, boxed=(h >= 16))

        fixed_h = 1 + len(footer_lines) + len(progress_lines)
        rem = max(0, h - fixed_h)

        middle: list[str] = []
        if rem > 0:
            if snapshot.mode in (
                PlayerMode.PLAYLIST,
                PlayerMode.SEARCH,
                PlayerMode.EQ,
                PlayerMode.HELP,
                PlayerMode.SPOTIFY,
            ):
                middle = self._dash_modal_middle(snapshot, w, rem)
            else:
                middle = self._dash_main_middle(snapshot, w, rem)

        all_lines = [header_line, *middle, *progress_lines, *footer_lines]
        # Guarantee exact height without overflowing
        if len(all_lines) < h:
            all_lines.extend([""] * (h - len(all_lines)))
        elif len(all_lines) > h:
            all_lines = all_lines[:h]

        return [_fit_cells(line, w) for line in all_lines]

    def _dash_header(
        self, snapshot: PlayerSnapshot, width: int, *, now: float | None = None
    ) -> str:
        t = self.style.theme
        if self.capability == ColorCapability.NONE:
            brand = "[♪ mp3play]"
        else:
            brand = self.style.paint(" ♪ mp3play ", fg=t.mode_normal_fg, bg=t.primary, bold=True)

        theme_tag = self.style.paint(f" {self.style.theme.name}", fg="muted")
        left = brand + (theme_tag if width >= 54 else "")

        pills: list[str] = []
        total = max(0, snapshot.total_tracks)
        idx_s = f"{snapshot.track_index + 1}/{total}" if total > 0 else "0/0"
        pills.append(self.style.paint(idx_s, fg="primary", bold=True))

        if snapshot.shuffle:
            pills.append(self.style.paint("⤨", fg="info", bold=True))
        if snapshot.repeat != RepeatMode.OFF:
            pills.append(self.style.paint(snapshot.repeat.symbol, fg="accent", bold=True))
        if snapshot.queue_len > 0:
            pills.append(self.style.paint(f"Q:{snapshot.queue_len}", fg="secondary", bold=True))
        tmr = _format_timer_short(snapshot.timer, now)
        if tmr:
            pills.append(self.style.paint(tmr, fg="warning", bold=True))
        if width >= 52:
            pills.append(self._render_volume_gauge(snapshot.audio, bar_width=0))

        right = "  ".join(pills)
        return _join_lr(left, right, width, min_gap=1)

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
        self, snapshot: PlayerSnapshot, width: int, avail_h: int
    ) -> list[str]:
        """Render optional mini Now-Playing strip + active modal Context Panel."""
        lines: list[str] = []
        if avail_h >= 13:
            strip_h = 4
            lines.extend(self._dash_hero_panel(snapshot, width, strip_h, allow_art=False))
            ctx_h = avail_h - strip_h
        else:
            ctx_h = avail_h

        if snapshot.mode == PlayerMode.PLAYLIST:
            lines.extend(self._dash_playlist_panel(snapshot, width, ctx_h, interactive=True))
        elif snapshot.mode == PlayerMode.SEARCH:
            lines.extend(self._dash_search_panel(snapshot, width, ctx_h))
        elif snapshot.mode == PlayerMode.EQ:
            lines.extend(self._dash_eq_panel(snapshot, width, ctx_h))
        elif snapshot.mode == PlayerMode.HELP:
            lines.extend(self._dash_help_panel(width, ctx_h))
        elif snapshot.mode == PlayerMode.SPOTIFY:
            lines.extend(self._dash_spotify_panel(snapshot, width, ctx_h))

        if len(lines) < avail_h:
            lines.extend([""] * (avail_h - len(lines)))
        return lines[:avail_h]

    def _dash_compact_hero_strip(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        track = snapshot.track
        state = self._render_state_icon(snapshot.status)
        title = track.display_title if track else "No track loaded"
        artist = track.display_artist if track else ""
        fav = (" " + self.style.paint("★", fg="favorite")) if (track and track.favorite) else ""
        row1 = f" {state} {self.style.paint(title, fg='text', bold=True)}{fav}"
        rows = [_fit_cells(row1, width)]
        if height >= 2:
            sub = artist or (track.filename if track else "")
            rows.append(_fit_cells("   " + self.style.paint(sub, fg="secondary"), width))
        return rows[:height]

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
        art_lines: list[str] = []
        art_w = 0
        if use_art:
            art_h = min(8, inner_h)
            art_w = min(20, max(8, art_h * 2))
            art_lines = self.art.render_cover(
                snapshot.cover_bytes,
                width=art_w,
                height=art_h,
                capability=self.capability,
            )

        info_w = max(8, inner_w - (art_w + 3 if use_art else 2))
        info_lines: list[str] = []

        if track is None:
            info_lines.append(self.style.paint("No track loaded", fg="muted", italic=True))
        else:
            state = self._render_state_icon(snapshot.status)
            fav = (" " + self.style.paint("★", fg="favorite", bold=True)) if track.favorite else ""
            title_s = self.style.paint(track.display_title, fg="text", bold=True)
            info_lines.append(f"{state} {title_s}{fav}")

            # Artist · Album · Year · Genre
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
                info_lines.append(self.style.paint(" · ", fg="muted").join(meta_parts))
            else:
                info_lines.append(self.style.paint(track.filename, fg="text_dim"))

            # Audio spec pills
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
                info_lines.append(self.style.paint(" · ", fg="muted").join(specs))

            # DSP chips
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
                    a_t = format_time(snapshot.loop.start_ns)
                    b_t = format_time(snapshot.loop.end_ns)
                    chips.append(self.style.paint(f"A-B:{a_t}-{b_t}", fg="loop_marker", bold=True))
                info_lines.append("  ".join(chips))

            # Up-Next preview
            if inner_h >= 5:
                if snapshot.next_track is not None:
                    nxt = self.style.paint("Next: ", fg="muted") + self.style.paint(
                        snapshot.next_track.display_label, fg="text_dim"
                    )
                else:
                    nxt = self.style.paint("Next: —", fg="muted")
                info_lines.append(nxt)

            # Extra detail line when tall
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
        return self._box(
            "Now Playing",
            body,
            width,
            title_right=self.style.paint(status_word, fg=status_fg, bold=True),
        )

    def _dash_viz_panel(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(4, width - 4)
        bars = _resample_values(snapshot.spectrum_bars, inner_w)
        peaks = (
            _resample_values(snapshot.spectrum_peaks, inner_w)
            if snapshot.spectrum_peaks
            else bars
        )
        rows = render_multi_row(
            bars,
            peaks,
            height=inner_h,
            style=snapshot.visualizer,
            color_fn=self._viz_color_fn(),
        )
        if len(rows) < inner_h:
            rows.extend([""] * (inner_h - len(rows)))
        body = [f" {_fit_cells(r, inner_w, pad=True, ellipsis='')} " for r in rows[:inner_h]]
        vu_w = 10 if width >= 60 else 6
        return self._box(
            f"Spectrum · {snapshot.visualizer.value}",
            body,
            width,
            title_right=self._render_vu_meter(snapshot.vu_level, width=vu_w),
            title_fg="secondary",
        )

    def _dash_progress_panel(
        self, snapshot: PlayerSnapshot, width: int, *, boxed: bool = True
    ) -> list[str]:
        dur = snapshot.duration_ns
        pos = max(0, snapshot.position_ns)
        frac = min(1.0, pos / dur) if dur and dur > 0 else 0.0
        pct = int(round(frac * 100))
        rem_ns = max(0, dur - pos) if dur and dur > 0 else None

        pos_s = self.style.paint(format_time(pos), fg="info", bold=True)
        dur_s = self.style.paint(format_time(dur), fg="text_dim")
        rem_s = (
            self.style.paint(f" (-{format_time(rem_ns)})", fg="muted")
            if rem_ns is not None and width >= 54
            else ""
        )
        pct_s = self.style.paint(f"{pct:3d}%", fg="secondary", bold=True)

        if not boxed:
            vol_s = self._render_volume_gauge(snapshot.audio, bar_width=0)
            left_info = f" {pos_s}/{dur_s}"
            right_info = f"{pct_s}  {vol_s} "
            bar_w = max(6, width - cell_width(left_info) - cell_width(right_info) - 2)
            bar_s = self._render_progress_bar(
                frac, bar_w, loop=snapshot.loop, duration_ns=dur, show_knob=True
            )
            return [_fit_cells(f"{left_info} {bar_s} {right_info}", width)]

        inner_w = max(8, width - 4)
        bar_s = self._render_progress_bar(
            frac, inner_w, loop=snapshot.loop, duration_ns=dur, show_knob=True
        )
        vol_bar_w = 8 if width >= 68 else (4 if width >= 52 else 0)
        vol_s = self._render_volume_gauge(snapshot.audio, bar_width=vol_bar_w)

        ab_s = ""
        if (snapshot.loop.has_a or snapshot.loop.has_b) and width >= 62:
            a_t = format_time(snapshot.loop.start_ns)
            b_t = format_time(snapshot.loop.end_ns)
            ab_s = "  " + self.style.paint(f"A-B {a_t}–{b_t}", fg="loop_marker")

        left_meta = f"{pos_s} / {dur_s}{rem_s}  {pct_s}{ab_s}"
        meta_row = _join_lr(left_meta, vol_s, inner_w, min_gap=1)
        return self._box(
            "",
            [f" {bar_s} ", f" {meta_row} "],
            width,
            border_fg="border",
        )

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
        focus_pos: int | None = None
        for pos_i, (item_idx, _, _) in enumerate(items):
            if item_idx == target_idx:
                focus_pos = pos_i
                break
        if focus_pos is None:
            focus_pos = max(0, min(target_idx, total - 1))
        focus_idx = items[focus_pos][0]

        # Compute clean scroll window keeping focus centered/visible
        if total <= inner_h:
            start = 0
        else:
            start = max(0, min(focus_pos - inner_h // 2, total - inner_h))

        visible = items[start : start + inner_h]
        t = self.style.theme
        rows: list[str] = []
        for idx, track, is_queued in visible:
            is_cur = idx == snapshot.track_index
            is_sel = interactive and idx == focus_idx
            dur_str = format_time(track.meta.duration_ns) if track.meta.duration_ns else ""

            marker = "▶" if is_cur else ("▸" if is_sel else " ")
            q_badge = "⊕" if is_queued else " "
            fav_badge = "★" if track.favorite else " "
            num_str = f"{idx + 1:3d}."

            prefix_plain = f"{marker} {num_str} {q_badge}{fav_badge} "
            dur_w = len(dur_str) + 1 if dur_str else 0
            label_w = max(4, inner_w - len(prefix_plain) - dur_w)
            label_fit = truncate_cells(track.display_label, label_w)

            if is_sel and self.capability != ColorCapability.NONE:
                line_plain = _join_lr(prefix_plain + label_fit, dur_str, inner_w)
                styled = self.style.paint(
                    line_plain, fg=t.highlight_fg, bg=t.highlight_bg, bold=True
                )
                rows.append(f" {styled} ")
            else:
                m_s = self.style.paint(
                    marker, fg="success" if is_cur else ("accent" if is_sel else "muted"), bold=is_cur
                )
                n_s = self.style.paint(num_str, fg="success" if is_cur else "muted", bold=is_cur)
                q_s = self.style.paint(q_badge, fg="secondary", bold=True) if is_queued else " "
                f_s = self.style.paint(fav_badge, fg="favorite") if track.favorite else " "
                l_s = self.style.paint(
                    label_fit,
                    fg="primary" if is_cur else "text",
                    bold=is_cur or is_sel,
                )
                d_s = self.style.paint(dur_str, fg="text_dim") if dur_str else ""
                left_s = f"{m_s} {n_s} {q_s}{f_s} {l_s}"
                rows.append(f" {_join_lr(left_s, d_s, inner_w)} ")

        while len(rows) < inner_h:
            rows.append("")

        title = "Playlist Browser" if interactive else "Up Next & Playlist"
        disp_total = max(snapshot.total_tracks, total)
        right = f"{focus_idx + 1}/{disp_total}" + (f" · Q:{snapshot.queue_len}" if snapshot.queue_len else "")
        return self._box(title, rows, width, title_right=right, title_fg="accent")

    def _dash_search_panel(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(8, width - 4)
        matches = snapshot.search_matches
        by_idx = {idx: (trk, qd) for idx, trk, qd in snapshot.playlist_items}

        query_bar = self._render_input_widget(
            snapshot.search_query,
            len(snapshot.search_query),
            "",
            inner_w,
            force_slash=True,
        )
        rows: list[str] = [f" {query_bar} "]
        list_h = max(0, inner_h - 1)

        if list_h > 0:
            if not matches:
                msg = (
                    "No tracks match your query."
                    if snapshot.search_query
                    else "Type to fuzzy-search tracks by title, artist, album, or filename…"
                )
                rows.append(" " + self.style.paint(msg, fg="muted", italic=True))
            else:
                sel = max(0, min(snapshot.playlist_cursor, len(matches) - 1))
                start = (
                    0
                    if len(matches) <= list_h
                    else max(0, min(sel - list_h // 2, len(matches) - list_h))
                )
                t = self.style.theme
                for pos, m_idx in enumerate(matches[start : start + list_h], start=start):
                    entry = by_idx.get(m_idx)
                    label = entry[0].display_label if entry else f"Track #{m_idx + 1}"
                    dur_s = (
                        format_time(entry[0].meta.duration_ns)
                        if entry and entry[0].meta.duration_ns
                        else ""
                    )
                    is_sel = pos == sel
                    prefix = f"{'▸' if is_sel else ' '} {m_idx + 1:3d}. "
                    label_fit = truncate_cells(
                        label, max(4, inner_w - len(prefix) - len(dur_s) - 1)
                    )
                    if is_sel and self.capability != ColorCapability.NONE:
                        plain_row = _join_lr(prefix + label_fit, dur_s, inner_w)
                        rows.append(
                            " "
                            + self.style.paint(
                                plain_row, fg=t.highlight_fg, bg=t.highlight_bg, bold=True
                            )
                            + " "
                        )
                    else:
                        left_s = (
                            self.style.paint(prefix, fg="accent" if is_sel else "muted")
                            + self.style.paint(label_fit, fg="text", bold=is_sel)
                        )
                        rows.append(
                            f" {_join_lr(left_s, self.style.paint(dur_s, fg='text_dim'), inner_w)} "
                        )

        while len(rows) < inner_h:
            rows.append("")

        right = f"{len(matches)} match" + ("" if len(matches) == 1 else "es")
        return self._box("Live Search", rows[:inner_h], width, title_right=right, title_fg="secondary")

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
        sel = max(0, min(EQ_BAND_COUNT - 1, snapshot.eq_selected_band))

        state_tag = (
            self.style.paint("ON", fg="success", bold=True)
            if audio.eq_enabled
            else self.style.paint("OFF", fg="error", bold=True)
        )
        right = f"Preset: {audio.eq_preset} · {state_tag}"

        if inner_h < 3:
            compact_parts = [
                self.style.paint(
                    f"{EQ_BAND_LABELS[i]}:{bands[i]:+.0f}",
                    fg="accent" if i == sel else "text_dim",
                    bold=(i == sel),
                )
                for i in range(EQ_BAND_COUNT)
            ]
            compact_rows = [" " + " ".join(compact_parts)]
            while len(compact_rows) < inner_h:
                compact_rows.append("")
            return self._box(
                "10-Band Graphic Equalizer",
                compact_rows[:inner_h],
                width,
                title_right=right,
                title_fg="accent",
            )

        # Column width per band (10 bands): 3..6 chars depending on terminal width
        col_w = max(3, min(6, (inner_w - 6) // EQ_BAND_COUNT))
        left_axis_w = 5 if inner_w >= 10 * col_w + 6 else 0
        bar_rows = max(1, min(11, inner_h - 3 if inner_h >= 6 else inner_h - 2))

        # Row index representing 0.0 dB (top=0 is +12 dB, bottom=bar_rows-1 is -24 dB)
        span = EQ_MAX_DB - EQ_MIN_DB
        zero_row = int(round((EQ_MAX_DB / span) * (bar_rows - 1)))

        rows: list[str] = []
        # dB numeric header row
        db_parts = [" " * left_axis_w]
        for i, val in enumerate(bands):
            txt = f"{val:+.0f}"[:col_w].center(col_w)
            fg = "accent" if i == sel else ("success" if val > 0.05 else ("info" if val < -0.05 else "muted"))
            db_parts.append(self.style.paint(txt, fg=fg, bold=(i == sel)))
        rows.append(" " + "".join(db_parts))

        # Vertical slider rows
        for r in range(bar_rows):
            row_db = EQ_MAX_DB - (r / max(1, bar_rows - 1)) * span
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

            for i, val in enumerate(bands):
                is_sel = i == sel
                val_row = int(round(((EQ_MAX_DB - val) / span) * (bar_rows - 1)))
                val_row = max(0, min(bar_rows - 1, val_row))

                if r == val_row:
                    glyph = "◆" if is_sel else "●"
                    cell = glyph.center(col_w)
                    color = "accent" if is_sel else "bar_knob"
                    line_parts.append(self.style.paint(cell, fg=color, bold=True))
                elif (val >= 0 and val_row < r <= zero_row) or (val < 0 and zero_row <= r < val_row):
                    glyph = "┃" if is_sel else "█"
                    cell = glyph.center(col_w)
                    lvl = max(0.0, min(1.0, (row_db - EQ_MIN_DB) / span))
                    color = "accent" if is_sel else (
                        self.style.viz_color(lvl) if self.capability != ColorCapability.NONE else None
                    )
                    line_parts.append(self.style.paint(cell, fg=color, bold=is_sel))
                elif r == zero_row:
                    cell = ("─" * col_w)
                    line_parts.append(self.style.paint(cell, fg="border"))
                else:
                    cell = "│".center(col_w)
                    line_parts.append(self.style.paint(cell, fg="bar_empty"))

            rows.append(" " + "".join(line_parts))

        # Frequency label row
        freq_parts = [" " * left_axis_w]
        for i, lbl in enumerate(EQ_BAND_LABELS):
            raw_lbl = lbl.replace("Hz", "") if col_w <= 3 else lbl
            short = raw_lbl[:col_w].center(col_w)
            if i == sel and self.capability != ColorCapability.NONE:
                freq_parts.append(
                    self.style.paint(
                        short,
                        fg=self.style.theme.highlight_fg,
                        bg=self.style.theme.highlight_bg,
                        bold=True,
                    )
                )
            else:
                freq_parts.append(self.style.paint(short, fg="primary" if i == sel else "text_dim", bold=(i == sel)))
        rows.append(" " + "".join(freq_parts))

        # Active band pointer + instructions when space allows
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

        return self._box(
            "10-Band Graphic Equalizer",
            rows[:inner_h],
            width,
            title_right=right,
            title_fg="accent",
        )

    def _dash_help_panel(self, width: int, height: int) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(10, width - 4)

        left_sections = [
            ("SEEKING & PLAYBACK", [
                ("goto 12:30 / +30 / 50%", "Seek time, offset, or %"),
                ("next [n] / prev [n]", "Skip forward / backward"),
                ("t 12 / t +2 / t last", "Jump to track"),
                ("pause / play / q", "Toggle pause / resume / quit"),
                ("ab [a|b|clear]", "A-B section loop"),
            ]),
            ("AUDIO & DSP", [
                ("vol 70 / +10 / mute", "Volume & mute control"),
                ("speed 1.25 / normal", "Playback rate (0.25-4x)"),
                ("balance L/C/R / +=.2", "Stereo pan"),
                ("eq [preset|set <b> <dB>]", "10-band graphic EQ"),
                ("rg [on|off]", "ReplayGain normalization"),
            ]),
        ]
        right_sections = [
            ("PLAYLIST & UTILITY", [
                ("queue / qadd / qclear", "Up-next track queue"),
                ("sort <key> [desc]", "Sort playlist"),
                ("filter <query|clear>", "Live playlist filter"),
                ("add [-r] <path> / rm", "Edit playlist live"),
                ("bm [name|load|del|list]", "Timestamp bookmarks"),
                ("fav [list|filter]", "Favorites"),
                ("timer 30m | 3t | off", "Sleep timer"),
                ("theme / view / viz / art", "Appearance & layout"),
            ]),
            ("MENU KEYS (press m)", [
                ("space,k  n/p  +/-  M", "Pause, track, vol, mute"),
                (", . < >  [ ] \\  a  f", "Seek, speed, A-B, fav"),
                ("v  z  t  e  b  /  i  r", "View, viz, theme, panels"),
                ("S", "Import Spotify link (add/replace)"),
            ]),
        ]

        def _fmt_col(sections: list[tuple[str, list[tuple[str, str]]]], col_w: int) -> list[str]:
            out: list[str] = []
            key_w = min(24, max(12, col_w // 2))
            for heading, pairs in sections:
                out.append(self.style.paint(heading, fg="primary", bold=True))
                for k, desc in pairs:
                    k_fit = truncate_cells(k, key_w)
                    pad = " " * max(1, key_w - cell_width(k_fit) + 1)
                    out.append(
                        " "
                        + self.style.paint(k_fit, fg="accent")
                        + pad
                        + self.style.paint(desc, fg="text_dim")
                    )
                out.append("")
            return out

        rows: list[str] = []
        if inner_w >= 76:
            half = (inner_w - 3) // 2
            l_lines = _fmt_col(left_sections, half)
            r_lines = _fmt_col(right_sections, half)
            n_rows = max(len(l_lines), len(r_lines))
            sep = self.style.paint(" │ ", fg="border")
            for i in range(min(inner_h, n_rows)):
                lc = _fit_cells(l_lines[i] if i < len(l_lines) else "", half, pad=True)
                rc = _fit_cells(r_lines[i] if i < len(r_lines) else "", half)
                rows.append(f" {lc}{sep}{rc}")
        else:
            combined = _fmt_col(left_sections + right_sections, inner_w)
            rows = [f" {_fit_cells(line, inner_w)}" for line in combined[:inner_h]]

        while len(rows) < inner_h:
            rows.append("")

        return self._box(
            "Help & Keybindings",
            rows[:inner_h],
            width,
            title_right="Esc / q / ? to close",
            title_fg="info",
        )

    def _dash_spotify_panel(
        self, snapshot: PlayerSnapshot, width: int, height: int
    ) -> list[str]:
        inner_h = max(1, height - 2)
        inner_w = max(8, width - 4)
        phase = snapshot.spotify_phase or "input"
        rows: list[str] = []

        if phase == "input":
            inp = self._render_input_widget(
                snapshot.input_buffer,
                snapshot.cursor_pos,
                "",
                inner_w,
            )
            rows.append(" " + inp)
            if inner_h >= 2:
                rows.append(
                    " "
                    + self.style.paint(
                        "Paste a Spotify track or playlist link and press Enter",
                        fg="muted",
                    )
                )
            if inner_h >= 3:
                rows.append(
                    " "
                    + self.style.paint(
                        "Existing ~/Music matches are reused; only missing songs are downloaded",
                        fg="text_dim",
                    )
                )
            if inner_h >= 4:
                rows.append(" " + self.style.paint("Esc cancel", fg="muted"))
        else:
            msg = snapshot.message.text if snapshot.message.is_visible() else ""
            if phase == "working":
                title = "Importing from Spotify…"
                if not msg:
                    msg = "Resolving link and checking ~/Music…"
                rows.append(" " + self.style.paint(msg, fg="info", bold=True))
                if inner_h >= 3:
                    rows.append(
                        " "
                        + self.style.paint(
                            "Downloads run in the background; Esc cancels the import",
                            fg="muted",
                        )
                    )
            else:
                title = "Spotify Import Ready"
                rows.append(" " + self.style.paint(msg or "Choose an action", fg="success", bold=True))
                if inner_h >= 2:
                    rows.append(
                        " "
                        + self.style.paint("r replace playlist", fg="accent", bold=True)
                        + "   "
                        + self.style.paint("a add to current playlist", fg="accent", bold=True)
                        + "   "
                        + self.style.paint("Esc cancel", fg="muted")
                    )
            rows = [_fit_cells(r, inner_w) for r in rows]

        while len(rows) < inner_h:
            rows.append("")
        title = "Spotify Import" if phase == "input" else (
            "Importing from Spotify" if phase == "working" else "Spotify Import Ready"
        )
        return self._box(
            title,
            rows[:inner_h],
            width,
            title_right="Esc cancel" if phase in ("input", "working") else "r / a / Esc",
            title_fg="accent",
        )

    def _dash_footer(
        self,
        snapshot: PlayerSnapshot,
        width: int,
        *,
        include_hints: bool,
        now: float | None = None,
    ) -> list[str]:
        pill = self._render_mode_pill(snapshot.mode)
        pill_w = cell_width(pill)
        avail = max(0, width - pill_w - 2)

        if snapshot.mode == PlayerMode.NORMAL:
            if snapshot.input_buffer:
                body = self._render_input_widget(
                    snapshot.input_buffer,
                    snapshot.cursor_pos,
                    snapshot.completion_hint,
                    avail,
                )
            else:
                toast = self._render_status_toast(snapshot.message, now=now)
                body = toast or self.style.paint(
                    "Type a command (Tab completes) · /search · m for MENU · ? for HELP",
                    fg="muted",
                )
        elif snapshot.mode == PlayerMode.SEARCH:
            toast = self._render_status_toast(snapshot.message, now=now)
            body = toast or self.style.paint(
                f"Live fuzzy search · {len(snapshot.search_matches)} match(es)",
                fg="secondary",
            )
        elif snapshot.mode == PlayerMode.SPOTIFY:
            toast = self._render_status_toast(snapshot.message, now=now)
            if toast:
                body = toast
            elif snapshot.spotify_phase == "input":
                body = (
                    self._render_input_widget(
                        snapshot.input_buffer,
                        snapshot.cursor_pos,
                        "",
                        avail,
                    )
                    if snapshot.input_buffer
                    else self.style.paint(
                        self._mode_hint_text(PlayerMode.SPOTIFY, compact=True), fg="muted"
                    )
                )
            else:
                body = self.style.paint(
                    self._mode_hint_text(PlayerMode.SPOTIFY, compact=True), fg="muted"
                )
        else:
            toast = self._render_status_toast(snapshot.message, now=now)
            if toast:
                body = toast
            elif include_hints:
                body = self.style.paint(self._mode_status_summary(snapshot), fg="text_dim")
            else:
                body = self.style.paint(
                    self._mode_hint_text(snapshot.mode, compact=True), fg="muted"
                )

        lines = [_fit_cells(f"{pill}  {_fit_cells(body, avail)}", width)]
        if include_hints:
            hints = self._styled_key_hints(snapshot.mode)
            lines.append(_fit_cells(" " + hints, width))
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
            return f"Equalizer ({state}) · Preset: {snapshot.audio.eq_preset} · Band {sel} ({EQ_BAND_LABELS[sel]}): {gain:+.1f} dB"
        if mode == PlayerMode.HELP:
            return "Command & keybinding reference"
        if mode == PlayerMode.SPOTIFY:
            phase = snapshot.spotify_phase or "input"
            if phase == "working":
                return "Importing Spotify link in background…"
            if phase == "choice":
                return "Spotify import ready · r replace · a add · Esc cancel"
            return "Paste a Spotify link and press Enter"
        return self._mode_hint_text(mode, compact=True)

    def _mode_hint_text(self, mode: PlayerMode, *, compact: bool = False) -> str:
        if mode == PlayerMode.NORMAL:
            return "m:menu  /:search  Tab:complete  ?:help" if compact else "m menu · / search · ? help"
        if mode == PlayerMode.MENU:
            return "space:pause n/p:track +/-:vol ,/.:seek v:view z:viz t:theme b:list e:eq /:search q:quit"
        if mode == PlayerMode.SEARCH:
            return "type:filter  ↑/↓:select  Enter:play  Esc:cancel"
        if mode == PlayerMode.PLAYLIST:
            return "j/k:move  Enter:play  q:queue  f:fav  d:remove  /:search  Esc:back"
        if mode == PlayerMode.EQ:
            return "←/→:band  ↑/↓:±1dB  p:preset  r:flat  space:toggle  Esc:back"
        if mode == PlayerMode.SPOTIFY:
            return "paste Spotify link · Enter fetch · r replace · a add · Esc cancel"
        return "Esc / q / ?:close help"

    def _styled_key_hints(self, mode: PlayerMode) -> str:
        pairs_map: dict[PlayerMode, list[tuple[str, str]]] = {
            PlayerMode.NORMAL: [
                ("m", "menu"),
                ("Tab", "complete"),
                ("/", "search"),
                ("Ctrl-S", "live-find"),
                ("?", "help"),
                ("q", "quit"),
            ],
            PlayerMode.MENU: [
                ("Space", "pause"),
                ("n/p", "track"),
                ("+/-", "vol"),
                (",/.", "seek"),
                ("a", "A-B"),
                ("f", "fav"),
                ("v", "view"),
                ("z", "viz"),
                ("t", "theme"),
                ("e", "EQ"),
                ("b", "list"),
                ("/", "search"),
                ("Esc", "normal"),
            ],
            PlayerMode.SEARCH: [
                ("↑/↓", "select"),
                ("Enter", "jump"),
                ("Ctrl-U", "clear"),
                ("Esc", "cancel"),
            ],
            PlayerMode.PLAYLIST: [
                ("j/k", "move"),
                ("Enter", "play"),
                ("q", "queue"),
                ("f", "fav"),
                ("d", "remove"),
                ("/", "search"),
                ("Esc", "back"),
            ],
            PlayerMode.EQ: [
                ("←/→", "band"),
                ("↑/↓", "±1dB"),
                ("p", "preset"),
                ("r", "reset"),
                ("Space", "toggle"),
                ("Esc", "back"),
            ],
            PlayerMode.HELP: [
                ("Esc/q/?", "close help"),
            ],
            PlayerMode.SPOTIFY: [
                ("Enter", "fetch link"),
                ("r", "replace playlist"),
                ("a", "add to playlist"),
                ("Esc", "cancel"),
            ],
        }
        parts: list[str] = []
        for k, desc in pairs_map.get(mode, []):
            parts.append(
                self.style.paint(k, fg="accent", bold=True)
                + self.style.paint(f":{desc}", fg="muted")
            )
        return "  ".join(parts)

    # ------------------------------------------------------------------
    # Rich / Plain-text Static Block Formatters
    # ------------------------------------------------------------------

    def _make_rich_console(
        self, width: int | None = None, *, use_color: bool | None = None
    ) -> tuple[Console, io.StringIO]:
        colored = (
            (self.capability != ColorCapability.NONE)
            if use_color is None
            else bool(use_color)
        )
        w = width if width is not None else self.get_size()[0]
        buf = io.StringIO()
        if colored:
            color_sys = self.style.rich_color_system() or "standard"
            console = Console(
                file=buf,
                width=max(24, int(w)),
                force_terminal=True,
                color_system=color_sys,
                theme=self.style.to_rich_theme(),
                highlight=False,
                legacy_windows=False,
            )
        else:
            console = Console(
                file=buf,
                width=max(24, int(w)),
                force_terminal=False,
                color_system=None,
                no_color=True,
                highlight=False,
                legacy_windows=False,
            )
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
        colored = (
            (self.capability != ColorCapability.NONE)
            if use_color is None
            else bool(use_color)
        )
        queued_set = set(queued_indices)

        normalized: list[tuple[int, Track, bool]] = []
        for fallback_i, item in enumerate(tracks_with_idx):
            if isinstance(item, Track):
                normalized.append((fallback_i, item, fallback_i in queued_set))
            elif len(item) == 2:
                idx, trk = item
                normalized.append((int(idx), trk, int(idx) in queued_set))
            else:
                idx, trk, qd = item[0], item[1], bool(item[2])
                normalized.append((int(idx), trk, qd or int(idx) in queued_set))

        if not normalized:
            return "(empty playlist)"

        if not colored:
            lines: list[str] = []
            for idx, track, is_q in normalized:
                is_cur = idx == current_pos
                mark = "=" if is_cur else " "
                badges = ("*" if track.favorite else "") + ("+" if is_q else "")
                badge_str = f"[{badges}] " if badges else ""
                dur_str = f"  [{format_time(track.meta.duration_ns)}]" if track.meta.duration_ns else ""
                lines.append(f"{mark} {idx + 1:3d}. {badge_str}{track.display_label}{dur_str}")
            return "\n".join(lines)

        console, buf = self._make_rich_console(use_color=True)
        table = Table(
            box=box.SIMPLE_HEAD,
            show_header=True,
            header_style="title",
            border_style="border",
            pad_edge=False,
        )
        table.add_column("", width=2, no_wrap=True)
        table.add_column("#", justify="right", style="muted", width=4, no_wrap=True)
        table.add_column("Track", ratio=3, overflow="ellipsis")
        table.add_column("Flags", width=5, justify="center", no_wrap=True)
        table.add_column("Time", justify="right", style="dim", width=7, no_wrap=True)

        for idx, track, is_q in normalized:
            is_cur = idx == current_pos
            mark = Text("▶", style="bold success") if is_cur else Text(" ")
            num = Text(f"{idx + 1}", style="bold success" if is_cur else "muted")
            title_style = "bold primary" if is_cur else "text"
            label = Text(track.display_label, style=title_style)
            flags = Text()
            if is_q:
                flags.append("⊕", style="bold secondary")
            if track.favorite:
                if is_q:
                    flags.append(" ")
                flags.append("★", style="favorite")
            dur = format_time(track.meta.duration_ns) if track.meta.duration_ns else "--:--"
            table.add_row(mark, num, label, flags, dur)

        console.print(table)
        return buf.getvalue().rstrip("\n")

    def render_status_block(self, snapshot: PlayerSnapshot) -> str:
        """Render detailed player status summary."""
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
            f"{format_time(snapshot.loop.start_ns)} -> {format_time(snapshot.loop.end_ns)}"
            if (snapshot.loop.has_a or snapshot.loop.has_b)
            else "off"
        )
        tmr_str = _format_timer_short(snapshot.timer) or "off"

        rows: list[tuple[str, str]] = [
            ("track", track_str),
            ("time", f"{format_time(pos)} / {format_time(dur)}  ({pct}%)"),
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

        console, buf = self._make_rich_console()
        table = Table(box=None, show_header=False, pad_edge=False)
        table.add_column("Key", justify="right", style="muted", width=11, no_wrap=True)
        table.add_column("Value", style="text")
        for k, v in rows:
            table.add_row(Text(k), Text(v))
        console.print(
            Panel(
                table,
                title=Text("Player Status", style="title"),
                border_style="border",
                box=box.ROUNDED,
                expand=False,
            )
        )
        return buf.getvalue().rstrip("\n")

    def render_track_info_block(
        self, track: Track, cover_bytes: bytes | None = None
    ) -> str:
        """Render complete technical metadata and optional album cover art for *track*."""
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
            ("Duration", format_time(m.duration_ns)),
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

        console, buf = self._make_rich_console()
        meta_table = Table(box=None, show_header=False, pad_edge=False)
        meta_table.add_column("Field", justify="right", style="muted", width=12, no_wrap=True)
        meta_table.add_column("Value", style="text")
        for k, v in rows:
            val_style = "bold primary" if k == "Title" else ("favorite" if k == "Favorite" and track.favorite else "text")
            meta_table.add_row(k, Text(v, style=val_style))

        content: Any = meta_table
        if art_lines:
            grid = Table.grid(padding=(0, 2))
            grid.add_column(no_wrap=True)
            grid.add_column()
            art_renderable = Text.from_ansi("\n".join(art_lines))
            grid.add_row(art_renderable, meta_table)
            content = grid

        console.print(
            Panel(
                content,
                title=Text(f"Track Info · {track.filename}", style="title"),
                border_style="border",
                box=box.ROUNDED,
                expand=False,
            )
        )
        return buf.getvalue().rstrip("\n")

    def render_help_block(self, commands: Sequence[Any]) -> str:
        """Render categorized command and keybinding reference."""
        grouped: dict[str, list[Any]] = {}
        for cmd in commands:
            cat = getattr(cmd, "category", "General")
            grouped.setdefault(cat, []).append(cmd)

        menu_keys = [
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
            ("m / Esc, q", "Return to NORMAL, Quit"),
        ]

        if self.capability == ColorCapability.NONE:
            out: list[str] = ["mp3play — Command & Keybinding Reference", ""]
            out.append("NORMAL MODE")
            out.append("  Type commands, Enter executes, Tab completes, Esc clears, /text searches.")
            out.append("  Bare seek shortcuts: +30, -15, 50%, 12:30, 1h2m3s, 90")
            out.append("")
            for cat, specs in grouped.items():
                out.append(cat.upper())
                for spec in specs:
                    aliases = f" ({', '.join(spec.aliases)})" if getattr(spec, "aliases", ()) else ""
                    out.append(f"  {spec.usage:<32} {spec.summary}{aliases}")
                out.append("")
            out.append("MENU MODE (press m in NORMAL)")
            for k, desc in menu_keys:
                out.append(f"  {k:<22} {desc}")
            return "\n".join(out)

        console, buf = self._make_rich_console()
        for cat, specs in grouped.items():
            table = Table(
                title=Text(cat, style="title"),
                title_justify="left",
                box=box.SIMPLE,
                show_header=True,
                header_style="subtitle",
                border_style="border",
                pad_edge=False,
            )
            table.add_column("Usage", style="key", min_width=24)
            table.add_column("Aliases", style="muted", width=16)
            table.add_column("Description", style="text")
            for spec in specs:
                al = ", ".join(getattr(spec, "aliases", ()))
                table.add_row(Text(spec.usage), Text(al), Text(spec.summary))
            console.print(table)

        menu_table = Table(
            title=Text("MENU Mode Keys (press m in NORMAL)", style="title"),
            title_justify="left",
            box=box.SIMPLE,
            show_header=False,
            border_style="border",
            pad_edge=False,
        )
        menu_table.add_column("Keys", style="key", width=22)
        menu_table.add_column("Action", style="text")
        for k, desc in menu_keys:
            menu_table.add_row(Text(k), Text(desc))
        console.print(menu_table)
        return buf.getvalue().rstrip("\n")

    def render_eq_block(self, audio: AudioSettings) -> str:
        """Render 10-band equalizer settings as a clean bar chart."""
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

        console, buf = self._make_rich_console()
        table = Table(box=None, show_header=False, pad_edge=False)
        table.add_column("Band", style="muted", width=9, no_wrap=True)
        table.add_column("Meter", no_wrap=True)
        table.add_column("Gain", justify="right", width=9, no_wrap=True)
        for i, (lbl, val) in enumerate(zip(EQ_BAND_LABELS, bands)):
            color = "success" if val > 0.05 else ("info" if val < -0.05 else "muted")
            table.add_row(
                f"{i}. {lbl:>5}",
                Text(_make_bar(val), style=color),
                Text(f"{val:+5.1f} dB", style=color),
            )
        console.print(
            Panel(
                table,
                title=Text(f"10-Band EQ · {audio.eq_preset} ({status})", style="title"),
                border_style="border",
                box=box.ROUNDED,
                expand=False,
            )
        )
        return buf.getvalue().rstrip("\n")

    def render_bookmarks_block(self, bookmarks: Sequence[Bookmark]) -> str:
        """Render saved timestamp bookmarks."""
        if not bookmarks:
            return "No bookmarks saved."

        if self.capability == ColorCapability.NONE:
            lines = ["Bookmarks:"]
            for bm in bookmarks:
                fname = bm.track_path.rsplit("/", 1)[-1]
                note = f" — {bm.note}" if bm.note else ""
                lines.append(
                    f"  {bm.name:<16} {format_time(bm.position_ns):>8}  {fname}{note}"
                )
            return "\n".join(lines)

        console, buf = self._make_rich_console()
        table = Table(
            box=box.SIMPLE_HEAD,
            show_header=True,
            header_style="title",
            border_style="border",
            pad_edge=False,
        )
        table.add_column("Name", style="key", min_width=12)
        table.add_column("Time", style="info", justify="right", width=9, no_wrap=True)
        table.add_column("Track", style="text", ratio=2, overflow="ellipsis")
        table.add_column("Note", style="dim", ratio=1, overflow="ellipsis")

        for bm in bookmarks:
            fname = bm.track_path.rsplit("/", 1)[-1]
            table.add_row(
                Text(bm.name),
                Text(format_time(bm.position_ns)),
                Text(fname),
                Text(bm.note),
            )

        console.print(
            Panel(
                table,
                title=Text("Bookmarks", style="title"),
                border_style="border",
                box=box.ROUNDED,
                expand=False,
            )
        )
        return buf.getvalue().rstrip("\n")
