"""Command-line interface and entry point for mp3play."""

from __future__ import annotations

import math
import os
import sys
import time
from typing import TYPE_CHECKING, Any, TextIO

from . import __version__

if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence
    from .config import XdgPaths
    from .models import ImportProgress, RepeatMode, SortKey, ViewMode, VisualizerStyle

__all__ = [
    "build_parser",
    "parse_timer_flag",
    "main",
]

_SORT_CHOICES: tuple[str, ...] = (
    "name",
    "title",
    "artist",
    "album",
    "duration",
    "track",
    "year",
    "path",
    "modified",
    "random",
)

_TRACK_TIMER_UNITS: frozenset[str] = frozenset(("track", "tracks", "trk", "trks", "t"))

# Lazily cached helpers to keep `import mp3play.cli` ultra-fast
_sort_map_cache: dict[str, SortKey] | None = None
_theme_text_helpers: tuple[Any, Any] | None = None


def build_importer(*args: Any, **kwargs: Any) -> Any:
    """Lazy module-level wrapper around ``spotify_import.build_importer``.

    Preserves ``mock.patch("mp3play.cli.build_importer", ...)`` compatibility
    without eagerly importing Spotify/downloader dependencies at CLI startup.
    """
    from .spotify_import import build_importer as _build_importer

    return _build_importer(*args, **kwargs)


def _get_sort_map() -> dict[str, SortKey]:
    global _sort_map_cache
    if _sort_map_cache is None:
        from .models import SortKey

        _sort_map_cache = {
            "name": SortKey.NAME,
            "title": SortKey.TITLE,
            "artist": SortKey.ARTIST,
            "album": SortKey.ALBUM,
            "duration": SortKey.DURATION,
            "track": SortKey.TRACK_NUM,
            "year": SortKey.YEAR,
            "path": SortKey.PATH,
            "modified": SortKey.MODIFIED,
            "random": SortKey.RANDOM,
        }
    return _sort_map_cache


def _get_theme_text_helpers() -> tuple[Any, Any]:
    global _theme_text_helpers
    if _theme_text_helpers is None:
        from .themes import cell_width, truncate_cells

        _theme_text_helpers = (cell_width, truncate_cells)
    return _theme_text_helpers


def _parse_timer_tracks_body(body: str) -> int | None:
    """Match ``^(\\d+)\\s*(?:tracks?|trks?|t)$`` (ASCII) without importing ``re``."""
    n = len(body)
    i = 0
    while i < n and "0" <= body[i] <= "9":
        i += 1
    if i == 0:
        return None
    j = i
    while j < n and body[j] in " \t\n\r\f\v":
        j += 1
    if body[j:] in _TRACK_TIMER_UNITS:
        return int(body[:i])
    return None


def parse_timer_flag(spec: str) -> tuple[str, float | int, str]:
    """Parse CLI ``--timer`` spec like ``'30m'``, ``'3t'``, or ``'15m quit'``.

    Returns ``(mode, value, action)`` where ``mode`` is ``"time"`` or ``"tracks"``.
    """
    toks = spec.strip().split()
    if not toks:
        raise ValueError("empty timer specification")
    action = "pause"
    rest: list[str] = []
    for tok in toks:
        tl = tok.lower()
        if tl in ("quit", "exit"):
            action = "quit"
        elif tl == "pause":
            action = "pause"
        else:
            rest.append(tok)
    if not rest:
        raise ValueError(f"invalid timer specification: {spec}")
    body = " ".join(rest).strip().lower()
    track_count = _parse_timer_tracks_body(body)
    if track_count is not None:
        if track_count <= 0:
            raise ValueError(f"track count must be positive: {spec}")
        return ("tracks", track_count, action)
    from .parsers import parse_duration_spec

    secs = parse_duration_spec(body)
    return ("time", secs, action)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``argparse.ArgumentParser`` preserving 100% classic flags + utilities."""
    import argparse

    ap = argparse.ArgumentParser(
        prog="mp3play",
        description="High-performance modal terminal audio player: a folder is a playlist.",
    )
    ap.add_argument(
        "paths",
        nargs="*",
        help="audio files, directories, .m3u/.m3u8/.pls playlists, or Spotify track/album/playlist links",
    )

    # Classic flags (100% backward compatible)
    ap.add_argument("-s", "--shuffle", action="store_true", help="shuffle the playlist")
    ap.add_argument("-r", "--recursive", action="store_true", help="descend into subfolders")
    ap.add_argument("-l", "--repeat", action="store_true", help="repeat playlist forever")
    ap.add_argument(
        "-v",
        "--volume",
        type=float,
        default=None,
        help="initial volume, 0.0-2.0 (values > 2 are read as %%)",
    )
    ap.add_argument(
        "-n",
        "--list",
        action="store_true",
        help="print the play order and exit",
    )

    # Playback & audio DSP
    ap.add_argument("--repeat-one", action="store_true", help="repeat the current track")
    ap.add_argument(
        "--repeat-mode",
        choices=("off", "all", "one"),
        default=None,
        help="explicit repeat mode (off, all, one)",
    )
    ap.add_argument(
        "--speed",
        type=float,
        default=None,
        help="initial playback speed (0.25-4.0)",
    )
    ap.add_argument(
        "--eq",
        type=str,
        default=None,
        help="initial 10-band EQ preset name or 'off'",
    )
    ap.add_argument(
        "--no-rg",
        action="store_true",
        help="disable ReplayGain loudness normalization",
    )

    # Appearance & TUI
    ap.add_argument(
        "--theme",
        type=str,
        default=None,
        help="color theme name (see --themes)",
    )
    view_grp = ap.add_mutually_exclusive_group()
    view_grp.add_argument("--compact", action="store_true", help="start in compact inline HUD view")
    view_grp.add_argument("--dashboard", action="store_true", help="start in full dashboard TUI view")
    ap.add_argument(
        "--viz",
        choices=("bars", "mirror", "peaks", "wave", "off"),
        default=None,
        help="spectrum visualizer style",
    )
    ap.add_argument("--no-viz", action="store_true", help="disable spectrum visualizer")
    ap.add_argument("--no-art", action="store_true", help="disable terminal album cover art")
    ap.add_argument("--no-mpris", action="store_true", help="disable MPRIS D-Bus integration")

    # Session, sorting, filtering, timer
    ap.add_argument(
        "--resume",
        action="store_true",
        help="resume the last saved playback session",
    )
    ap.add_argument(
        "--sort",
        choices=_SORT_CHOICES,
        default=None,
        help="sort collected playlist by key",
    )
    ap.add_argument("--desc", action="store_true", help="sort in descending order")
    ap.add_argument("--filter", type=str, default=None, help="filter playlist by query")
    ap.add_argument(
        "--timer",
        type=str,
        default=None,
        help="sleep timer specification (e.g. 30m, 3t, '45m quit')",
    )

    # Utility / non-playback inspection actions
    ap.add_argument(
        "--export",
        type=str,
        default=None,
        metavar="FILE",
        help="export collected playlist to .m3u8 or .pls and exit",
    )
    ap.add_argument(
        "--info",
        action="store_true",
        help="inspect audio metadata of given files and exit",
    )
    ap.add_argument(
        "--themes",
        action="store_true",
        help="list available color themes and exit",
    )
    ap.add_argument(
        "--presets",
        action="store_true",
        help="list available 10-band EQ presets and exit",
    )
    # Spotify importing / downloads
    ap.add_argument(
        "--music-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="local library directory for Spotify imports (default: ~/Music or config music_dir)",
    )
    ap.add_argument(
        "--no-download",
        action="store_true",
        help="resolve Spotify links using only existing files in --music-dir; do not download",
    )
    ap.add_argument(
        "--tui-import",
        action="store_true",
        help="open the TUI immediately and download/import Spotify links or .mp3play.json tracklists inside the TUI",
    )
    ap.add_argument(
        "--download-format",
        "--format",
        dest="download_format",
        type=str,
        default=None,
        metavar="FMT",
        help="audio format for Spotify downloads (opus, m4a, mp3, flac; default: opus or config download_format)",
    )
    ap.add_argument(
        "--download-quality",
        "--quality",
        dest="download_quality",
        type=str,
        default=None,
        metavar="QUAL",
        help="audio quality/bitrate for transcoded Spotify downloads (128, 192, 256, 320, best/0; default: 320 or config download_quality)",
    )
    ap.add_argument(
        "--cookies-from-browser",
        dest="cookies_from_browser",
        type=str,
        default=None,
        metavar="BROWSER",
        help="browser name (or BROWSER:PROFILE) passed to yt-dlp for YouTube authentication (e.g. firefox, chrome)",
    )
    ap.add_argument(
        "--cookies",
        dest="cookies_file",
        type=str,
        default=None,
        metavar="FILE",
        help="Netscape cookies.txt file passed to yt-dlp for YouTube authentication",
    )
    ap.add_argument(
        "--spotify-client-id",
        dest="spotify_client_id",
        type=str,
        default=None,
        metavar="ID",
        help="Spotify Web API client ID (combine with --spotify-client-secret and --save-auth to persist)",
    )
    ap.add_argument(
        "--spotify-client-secret",
        dest="spotify_client_secret",
        type=str,
        default=None,
        metavar="SECRET",
        help="Spotify Web API client secret (combine with --spotify-client-id and --save-auth to persist)",
    )
    ap.add_argument(
        "--auth-status",
        action="store_true",
        help="show YouTube (yt-dlp) and Spotify Web API authentication status and exit",
    )
    ap.add_argument(
        "--save-auth",
        "--save-config",
        dest="save_auth",
        action="store_true",
        help="persist provided --download-format, --download-quality, or YouTube/Spotify auth flags to config",
    )
    ap.add_argument(
        "--auth-clear",
        choices=("all", "youtube", "browser", "cookies", "spotify"),
        default=None,
        help="clear persisted authentication settings (all, youtube, browser, cookies, or spotify)",
    )
    ap.add_argument(
        "--version",
        action="store_true",
        help="print version and exit",
    )
    return ap


def _normalize_cli_volume(raw: float | None) -> float | None:
    if raw is None:
        return None
    val = raw / 100.0 if raw > 2.0 else raw
    return round(max(0.0, min(2.0, val)), 4)


def _resolve_repeat(args: argparse.Namespace, fallback: RepeatMode | None = None) -> RepeatMode:
    from .models import RepeatMode

    if args.repeat_mode is not None:
        return RepeatMode(args.repeat_mode)
    if args.repeat_one:
        return RepeatMode.ONE
    if args.repeat:
        return RepeatMode.ALL
    return RepeatMode.OFF if fallback is None else fallback


def _print_themes(out: TextIO) -> None:
    from .themes import THEMES, list_themes

    for name in list_themes():
        theme = THEMES[name]
        desc = getattr(theme, "description", "")
        line = f"  {name:<16} {desc}" if desc else f"  {name}"
        print(line.rstrip(), file=out)


def _print_presets(out: TextIO) -> None:
    from .models import BUILTIN_EQ_PRESETS

    for name, preset in BUILTIN_EQ_PRESETS.items():
        gains = " ".join(f"{g:+4.1f}" for g in preset.bands)
        print(f"  {name:<12} [{gains}] dB", file=out)


def _mask_cli_secret(value: str) -> str:
    s = value.strip()
    if not s:
        return ""
    if len(s) <= 6:
        return "*" * len(s)
    return f"{s[:4]}…{s[-2:]}"


def _print_auth_status(config: Any, xdg_paths: XdgPaths, out: TextIO) -> None:
    env_browser = os.environ.get("MP3PLAY_COOKIES_FROM_BROWSER", "").strip()
    cfg_browser = str(getattr(config, "ytdlp_cookies_from_browser", "") or "").strip()
    env_cookies = os.environ.get("MP3PLAY_COOKIES", "").strip()
    cfg_cookies = str(getattr(config, "ytdlp_cookies_file", "") or "").strip()

    yt_browser = env_browser or cfg_browser
    yt_browser_src = "env" if env_browser else ("config" if cfg_browser else "")
    yt_cookies = env_cookies or cfg_cookies
    yt_cookies_src = "env" if env_cookies else ("config" if cfg_cookies else "")
    yt_parts: list[str] = []
    if yt_browser:
        b_disp = yt_browser
        try:
            from .downloader import (
                list_chromium_profiles,
                resolve_browser_cookie_spec,
            )

            norm_b, (b_name, b_prof, _kr, _ct), note = resolve_browser_cookie_spec(
                yt_browser
            )
            if note:
                b_disp = f"{yt_browser} -> {norm_b}"
            elif b_prof:
                for folder, disp in list_chromium_profiles(b_name):
                    if folder == b_prof and disp:
                        b_disp = f"{yt_browser} ({disp})"
                        break
        except Exception:
            pass
        yt_parts.append(f"browser:{b_disp} ({yt_browser_src})")
    if yt_cookies:
        exp = os.path.expanduser(yt_cookies)
        flag = "ok" if os.path.isfile(exp) else "missing!"
        yt_parts.append(f"file:{yt_cookies} ({yt_cookies_src}, {flag})")
    yt_label = ", ".join(yt_parts) if yt_parts else "unauthenticated"

    env_cid = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    env_csec = os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()
    cfg_cid = str(getattr(config, "spotify_client_id", "") or "").strip()
    cfg_csec = str(getattr(config, "spotify_client_secret", "") or "").strip()
    sp_cid = env_cid or cfg_cid
    sp_csec = env_csec or cfg_csec
    if sp_cid and sp_csec:
        sp_src = "env" if (env_cid and env_csec) else ("config" if (cfg_cid and cfg_csec) else "mixed")
        sp_label = f"Web API ({_mask_cli_secret(sp_cid)}, {sp_src})"
    elif sp_cid or sp_csec:
        sp_label = "incomplete (need both client_id and client_secret)"
    else:
        sp_label = "public embed (unauthenticated)"

    fmt = str(getattr(config, "download_format", "opus") or "opus").strip().lower() or "opus"
    qual = str(getattr(config, "download_quality", "320") or "320").strip()
    if fmt == "flac":
        fmt_label = "flac (lossless)"
    elif qual == "0":
        fmt_label = f"{fmt} (best)"
    elif qual in {"128", "192", "256", "320"}:
        fmt_label = f"{fmt} ({qual}k)"
    else:
        fmt_label = fmt
    print("Authentication Status:", file=out)
    print(f"  youtube    : {yt_label}", file=out)
    print(f"  spotify    : {sp_label}", file=out)
    print(f"  format     : {fmt_label}", file=out)
    print(f"  config     : {xdg_paths.config_file}", file=out)


def _build_importer_compat(
    config: Any,
    *,
    xdg_cache_dir: Any,
    music_dir: str | None,
    download_missing: bool,
    supported_exts: tuple[str, ...],
) -> Any:
    return build_importer(
        config,
        xdg_cache_dir=xdg_cache_dir,
        music_dir=music_dir,
        download_missing=download_missing,
        supported_exts=supported_exts,
    )


_CLI_STAGE_ICONS: dict[str, str] = {
    "searching": "⌕",
    "resolving": "⋯",
    "downloading": "↓",
    "converting": "⚙",
    "tagging": "⚙",
    "done": "✔",
}
_CLI_EIGHTH_BLOCKS: tuple[str, ...] = (" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█")


def _render_cli_bar(pct: float, bar_w: int) -> str:
    w = max(4, bar_w)
    total_eighths = int(round((_clamp_percent(pct) / 100.0) * w * 8))
    full = min(w, total_eighths // 8)
    rem = 0 if full >= w else (total_eighths % 8)
    empty = max(0, w - full - (1 if rem > 0 else 0))
    mid = _CLI_EIGHTH_BLOCKS[rem] if rem > 0 else ""
    return ("█" * full) + mid + ("░" * empty)


def _format_cli_speed(bps: float | None) -> str:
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


def _clamp_percent(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f) or f <= 0.0:
        return 0.0
    if f >= 100.0:
        return 100.0
    return f


def _truncate_cli_text(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    cell_width, truncate_cells = _get_theme_text_helpers()
    if cell_width(text) <= max_len:
        return text
    return truncate_cells(text, max_len)


class _CliDownloadProgressDisplay:
    """Thread-safe stderr progress display for CLI Spotify downloads.

    - TTY stderr: live-updating multi-line block (throttled <= 10 Hz) showing
      overall progress bar + ``% est.`` and each active track's stage & ``%``.
    - Non-TTY stderr: clean throttled plain-text lines with zero ANSI escapes.
    """

    def __init__(
        self,
        stream: TextIO,
        *,
        is_tty: bool | None = None,
        min_interval: float = 0.10,
        width: int | None = None,
        max_active_lines: int = 6,
    ) -> None:
        import threading

        self._stream = stream
        if is_tty is not None:
            self._is_tty = bool(is_tty)
        else:
            isatty_fn = getattr(stream, "isatty", None)
            try:
                self._is_tty = bool(callable(isatty_fn) and isatty_fn())
            except (OSError, ValueError):
                self._is_tty = False
        self._min_interval = max(0.0, float(min_interval))
        self._fixed_width = width
        self._max_active_lines = max(1, int(max_active_lines))
        self._lock = threading.Lock()
        self._rendered_lines: int = 0
        self._received_structured: bool = False
        self._last_render_at: float = 0.0
        self._last_phase: str = ""
        self._last_completed: int = -1
        self._last_active_sig: tuple[tuple[str, str, str], ...] = ()
        self._last_printed_pct: float = -100.0
        self._last_plain_line: str = ""

    def _cols(self) -> int:
        if self._fixed_width is not None:
            return max(20, int(self._fixed_width))
        import shutil

        try:
            return max(20, shutil.get_terminal_size((80, 24)).columns)
        except Exception:
            return 80

    def _flush_locked(self) -> None:
        flush = getattr(self._stream, "flush", None)
        if callable(flush):
            flush()

    def _clear_tty_block_locked(self) -> None:
        prev = self._rendered_lines
        if not self._is_tty or prev <= 0:
            self._rendered_lines = 0
            return
        parts: list[str] = []
        if prev > 1:
            parts.append(f"\x1b[{prev - 1}A")
        for i in range(prev):
            parts.append("\r\x1b[K")
            if i + 1 < prev:
                parts.append("\n")
        if prev > 1:
            parts.append(f"\x1b[{prev - 1}A")
        parts.append("\r")
        self._stream.write("".join(parts))
        self._flush_locked()
        self._rendered_lines = 0

    def _render_tty_lines_locked(self, lines: list[str]) -> None:
        cols = self._cols()
        fit_lines = [_truncate_cli_text(ln, max(16, cols - 1)) for ln in lines]
        if not fit_lines:
            self._clear_tty_block_locked()
            return
        prev = self._rendered_lines
        out: list[str] = []
        if prev > 1:
            out.append(f"\x1b[{prev - 1}A")
        for i, line in enumerate(fit_lines):
            out.append("\r\x1b[K" + line)
            if i + 1 < len(fit_lines):
                out.append("\n")
        extra = prev - len(fit_lines)
        if extra > 0:
            for _ in range(extra):
                out.append("\n\r\x1b[K")
            out.append(f"\x1b[{extra}A")
        self._stream.write("".join(out))
        self._flush_locked()
        self._rendered_lines = len(fit_lines)

    def _build_tty_lines(self, progress: ImportProgress) -> list[str]:
        cols = self._cols()
        if progress.phase in ("downloading", "done") and progress.total > 0:
            pct = _clamp_percent(progress.overall_percent)
            pct_i = int(round(pct))
            bar_w = 20 if cols >= 72 else (12 if cols >= 52 else 8)
            bar = _render_cli_bar(pct, bar_w)
            active_n = len(progress.active)
            extra = f" · {progress.existing} local" if progress.existing > 0 else ""
            header = (
                f"mp3play: [{bar}] {pct_i:3d}% est. "
                f"({progress.completed}/{progress.total} done · {active_n} active{extra})"
            )
        else:
            header = f"mp3play: {progress.message or progress.phase}"

        lines = [header]
        if progress.active:
            cell_width, _ = _get_theme_text_helpers()
            visible = progress.active[: self._max_active_lines]
            hidden = len(progress.active) - len(visible)
            max_line = max(20, cols - 1)
            for item in visible:
                icon = _CLI_STAGE_ICONS.get(item.stage, "↓")
                item_pct = int(round(_clamp_percent(item.percent)))
                sp_txt = _format_cli_speed(getattr(item, "speed_bps", None))
                det_txt = str(getattr(item, "detail", "") or "").strip()
                if sp_txt:
                    suffix = f" {item_pct:3d}% ({item.stage} · {sp_txt})"
                elif det_txt and not det_txt.endswith("%"):
                    suffix = f" {item_pct:3d}% ({item.stage}: {det_txt})"
                else:
                    suffix = f" {item_pct:3d}% ({item.stage})"
                label_w = max(8, max_line - 4 - len(suffix))
                label_fit = _truncate_cli_text(item.label, label_w)
                pad = " " * max(0, label_w - cell_width(label_fit))
                lines.append(f"  {icon} {label_fit}{pad}{suffix}")
            if hidden > 0:
                lines.append(f"  … +{hidden} more")
        return lines

    def _format_plain_line(self, progress: ImportProgress) -> str:
        if progress.phase == "downloading" and progress.total > 0:
            pct_i = int(round(_clamp_percent(progress.overall_percent)))
            active_bits = [
                f"{item.label} {int(round(_clamp_percent(item.percent)))}%"
                for item in progress.active[:3]
            ]
            if len(progress.active) > 3:
                active_bits.append(f"+{len(progress.active) - 3}")
            active_tail = f": {' · '.join(active_bits)}" if active_bits else ""
            return (
                f"mp3play: Downloading {pct_i}% est. "
                f"[{progress.completed}/{progress.total}] "
                f"({len(progress.active)} active){active_tail}"
            )
        if progress.phase == "done" and progress.total > 0:
            pct_i = int(round(_clamp_percent(progress.overall_percent)))
            return (
                f"mp3play: Downloaded {pct_i}% est. "
                f"[{progress.completed}/{progress.total}]"
            )
        msg = (progress.message or "").strip()
        return f"mp3play: {msg}" if msg else ""

    def on_status(self, progress: ImportProgress) -> None:
        now = time.monotonic()
        with self._lock:
            self._received_structured = True
            active_sig = tuple(
                (item.label, item.stage, str(getattr(item, "detail", "") or ""))
                for item in progress.active
            )
            phase_changed = progress.phase != self._last_phase
            completed_changed = progress.completed != self._last_completed
            active_changed = active_sig != self._last_active_sig
            is_done = progress.phase == "done"
            pct = _clamp_percent(progress.overall_percent)

            if self._is_tty:
                should_draw = (
                    phase_changed
                    or completed_changed
                    or active_changed
                    or is_done
                    or (now - self._last_render_at) >= self._min_interval
                )
                if not should_draw:
                    return
                self._render_tty_lines_locked(self._build_tty_lines(progress))
                self._last_render_at = now
                self._last_phase = progress.phase
                self._last_completed = progress.completed
                self._last_active_sig = active_sig
                self._last_printed_pct = pct
                return

            pct_jump = (
                progress.phase == "downloading"
                and (pct - self._last_printed_pct) >= 10.0
            )
            should_print = phase_changed or completed_changed or is_done or pct_jump
            if not should_print:
                return
            line = self._format_plain_line(progress)
            if not line or line == self._last_plain_line:
                return
            print(line, file=self._stream, flush=True)
            self._last_render_at = now
            self._last_phase = progress.phase
            self._last_completed = progress.completed
            self._last_active_sig = active_sig
            self._last_printed_pct = pct
            self._last_plain_line = line

    def on_message(self, msg: str) -> None:
        with self._lock:
            if self._received_structured:
                return
            text = str(msg).strip()
            if not text:
                return
            line = f"mp3play: {text}"
            if self._is_tty:
                self._render_tty_lines_locked([line])
                self._last_render_at = time.monotonic()
            else:
                print(line, file=self._stream, flush=True)
                self._last_plain_line = line

    def warn(self, msg: str) -> None:
        with self._lock:
            self._clear_tty_block_locked()
            print(msg, file=self._stream, flush=True)

    def finish(self) -> None:
        with self._lock:
            self._clear_tty_block_locked()


def _call_with_optional_status_cb(
    fn: Any,
    *args: Any,
    status_cb: Any = None,
    **kwargs: Any,
) -> Any:
    if status_cb is None:
        return fn(*args, **kwargs)
    import inspect

    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_status_cb = "status_cb" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_status_cb = True
    if accepts_status_cb:
        try:
            return fn(*args, status_cb=status_cb, **kwargs)
        except TypeError as exc:
            if "status_cb" not in str(exc):
                raise
    return fn(*args, **kwargs)


def _stdin_is_tty() -> bool:
    isatty_fn = getattr(sys.stdin, "isatty", None)
    try:
        return bool(callable(isatty_fn) and isatty_fn())
    except (OSError, ValueError):
        return False


def _emit_import_failures(
    result: Any,
    warn_cb: Any,
) -> None:
    failures = getattr(result, "failures", None) or ()
    if not failures:
        return
    for failure in failures:
        summary = getattr(failure, "actionable_summary", "") or failure.reason
        retry_tag = " [retryable]" if getattr(failure, "retryable", False) else ""
        warn_cb(
            f"mp3play: failed to download {failure.track.artist} - "
            f"{failure.track.title}: {summary}{retry_tag}"
        )
    fmt_summary = getattr(result, "format_failure_summary", None)
    if callable(fmt_summary):
        overview = fmt_summary()
        if overview:
            warn_cb(f"mp3play: {overview}")


def _resolve_failed_downloads_interactive(
    importer: Any,
    result: Any,
    *,
    warn_cb: Any,
    progress_cb: Any,
    status_cb: Any = None,
    prompt_stream: TextIO | None = None,
    input_fn: Any = None,
) -> tuple[Any, bool]:
    """Prompt an interactive CLI user on failed downloads: retry, continue, or quit.

    Returns ``(final_result, user_aborted)``.
    """
    retry_fn = getattr(importer, "retry_failed", None)
    if not callable(retry_fn):
        return result, False
    read_choice = input_fn if callable(input_fn) else input
    out_err = sys.stderr if prompt_stream is None else prompt_stream

    current = result
    while getattr(current, "failures", None):
        total_failed = len(current.failures)
        retryable_n = len(getattr(current, "retryable_failures", ()) or ())
        ok_n = len(getattr(current, "paths", ()) or ())

        opts: list[str] = []
        if retryable_n > 0:
            opts.append(f"[r]etry retryable ({retryable_n})")
        opts.append(f"[a]ll failed ({total_failed})")
        if ok_n > 0:
            opts.append(f"[c]ontinue with {ok_n} track(s)")
        opts.append("[q]uit")
        default_key = "c" if ok_n > 0 else "q"
        prompt = f"mp3play: {' / '.join(opts)} [{default_key}]: "

        try:
            out_err.write(prompt)
            flush = getattr(out_err, "flush", None)
            if callable(flush):
                flush()
            choice = str(read_choice("")).strip().lower()
        except (EOFError, KeyboardInterrupt, OSError):
            return current, False

        if not choice:
            choice = default_key

        if choice in ("q", "quit", "exit"):
            return current, True
        if choice in ("c", "continue", "s", "skip"):
            return current, False
        if choice in ("r", "retry") and retryable_n > 0:
            current = _call_with_optional_status_cb(
                retry_fn,
                current,
                only_retryable=True,
                progress_cb=progress_cb,
                status_cb=status_cb,
            )
            _emit_import_failures(current, warn_cb)
            continue
        if choice in ("a", "all"):
            current = _call_with_optional_status_cb(
                retry_fn,
                current,
                only_retryable=False,
                progress_cb=progress_cb,
                status_cb=status_cb,
            )
            _emit_import_failures(current, warn_cb)
            continue
        warn_cb("mp3play: choose r (retryable), a (all failed), c (continue), or q (quit)")

    return current, False


def _is_import_source(raw: str) -> bool:
    """Return True if ``raw`` is a Spotify URL/URI or a local ``.mp3play.json`` tracklist."""
    low = raw.strip().strip("\"'").lower()
    if "spotify" in low:
        from .spotify import is_spotify_url

        if is_spotify_url(raw):
            return True
    if low.endswith(".json"):
        from .tracklist import is_tracklist_file

        if is_tracklist_file(raw):
            return True
    return False


def _collect_with_spotify(
    raw_paths: Sequence[str | os.PathLike[str]],
    *,
    recursive: bool,
    exts: Sequence[str],
    config: Any,
    xdg_paths: XdgPaths,
    music_dir: str | None,
    download_missing: bool,
    warn_cb: Any,
    progress_cb: Any,
    status_cb: Any = None,
    interactive_failures: bool = False,
    prompt_stream: TextIO | None = None,
    input_fn: Any = None,
) -> list[str]:
    """Collect local paths while expanding Spotify links & tracklists in argument order."""
    from .playlist import collect_paths

    # Fast negative check: Spotify URLs/URIs contain "spotify"; tracklists end with ".json"
    str_paths = [os.fspath(p) for p in raw_paths]
    has_import_candidate = any(
        ("spotify" in s.lower()) or s.strip().strip("\"'").lower().endswith(".json")
        for s in str_paths
    )
    if not has_import_candidate:
        return collect_paths(
            str_paths,
            recursive=recursive,
            exts=exts,
            warn_cb=warn_cb,
        )

    spotify_indices: list[tuple[int, str]] = [
        (idx, raw_s)
        for idx, raw_s in enumerate(str_paths)
        if _is_import_source(raw_s)
    ]
    if not spotify_indices:
        return collect_paths(
            str_paths,
            recursive=recursive,
            exts=exts,
            warn_cb=warn_cb,
        )

    importer = _build_importer_compat(
        config,
        xdg_cache_dir=xdg_paths.cache_dir,
        music_dir=music_dir,
        download_missing=download_missing,
        supported_exts=tuple(exts),
    )
    collected: list[str] = []
    local_seen: set[str] = set()
    spotify_results: dict[int, Any] = {}

    try:
        import_urls_fn = getattr(importer, "import_urls", None)
        if len(spotify_indices) > 1 and callable(import_urls_fn):
            try:
                batch_results = list(
                    _call_with_optional_status_cb(
                        import_urls_fn,
                        [u for _, u in spotify_indices],
                        progress_cb=progress_cb,
                        status_cb=status_cb,
                    )
                )
                if len(batch_results) == len(spotify_indices):
                    for (idx, _), res in zip(spotify_indices, batch_results):
                        spotify_results[idx] = res
            except Exception:
                # Fall back to per-URL import_url so one failing link does not abort others.
                spotify_results.clear()

        spotify_idx_set = {idx for idx, _ in spotify_indices}
        for idx, raw_s in enumerate(str_paths):
            if idx in spotify_idx_set:
                if idx in spotify_results:
                    result = spotify_results[idx]
                else:
                    try:
                        result = _call_with_optional_status_cb(
                            importer.import_url,
                            raw_s,
                            progress_cb=progress_cb,
                            status_cb=status_cb,
                        )
                    except Exception as exc:
                        warn_cb(f"mp3play: Spotify import failed: {exc}")
                        continue
                for tr in result.missing:
                    warn_cb(
                        f"mp3play: not found in {importer.music_dir}: {tr.artist} - {tr.title}"
                    )
                if getattr(result, "failures", None):
                    _emit_import_failures(result, warn_cb)
                    if interactive_failures:
                        result, aborted = _resolve_failed_downloads_interactive(
                            importer,
                            result,
                            warn_cb=warn_cb,
                            progress_cb=progress_cb,
                            status_cb=status_cb,
                            prompt_stream=prompt_stream,
                            input_fn=input_fn,
                        )
                        if aborted:
                            return []
                # Preserve playlist order and repeated entries as-is.
                collected.extend(result.paths)
            else:
                local = collect_paths(
                    [raw_s],
                    recursive=recursive,
                    exts=exts,
                    warn_cb=warn_cb,
                )
                for path in local:
                    if path not in local_seen:
                        local_seen.add(path)
                        collected.append(path)
    finally:
        close_fn = getattr(importer, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
    return collected


def main(
    argv: Sequence[str] | None = None,
    *,
    xdg_paths: XdgPaths | None = None,
    audio_sink: str | Any | None = None,
    is_tty: bool | None = None,
    stream: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entry point returning an integer exit code (0 on success)."""
    out = sys.stdout if stream is None else stream
    err = sys.stderr if stderr is None else stderr

    # Exact single-flag fast paths: skip argparse & all heavy module imports
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if len(raw_argv) == 1:
        single = raw_argv[0]
        if single == "--version":
            print(f"mp3play {__version__}", file=out)
            return 0
        if single == "--themes":
            _print_themes(out)
            return 0
        if single == "--presets":
            _print_presets(out)
            return 0

    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    # Immediate informational actions (zero GStreamer / audio overhead)
    if args.version:
        print(f"mp3play {__version__}", file=out)
        return 0

    if args.themes:
        _print_themes(out)
        return 0

    if args.presets:
        _print_presets(out)
        return 0

    # Validate explicit theme / eq / timer flags early
    if args.theme is not None:
        from .themes import THEMES, list_themes

        t_key = args.theme.strip().lower().replace("_", "-").replace(" ", "-")
        if t_key not in THEMES:
            print(
                f"mp3play: unknown theme '{args.theme}' (available: {', '.join(list_themes())})",
                file=err,
            )
            return 2
        args.theme = t_key

    if args.eq is not None:
        from .models import BUILTIN_EQ_PRESETS

        eq_key = args.eq.strip().lower()
        if eq_key != "off" and eq_key not in BUILTIN_EQ_PRESETS:
            print(
                f"mp3play: unknown EQ preset '{args.eq}' (available: {', '.join(BUILTIN_EQ_PRESETS.keys())}, off)",
                file=err,
            )
            return 2
        args.eq = eq_key

    timer_parsed: tuple[str, float | int, str] | None = None
    if args.timer is not None:
        try:
            timer_parsed = parse_timer_flag(args.timer)
        except ValueError as exc:
            print(f"mp3play: invalid --timer: {exc}", file=err)
            return 2

    if args.speed is not None and not (0.25 <= args.speed <= 4.0):
        args.speed = max(0.25, min(4.0, args.speed))

    if args.download_format is not None:
        from .models import DOWNLOAD_FORMATS

        fmt_clean = args.download_format.strip().lstrip(".").lower()
        if fmt_clean not in DOWNLOAD_FORMATS:
            print(
                f"mp3play: invalid --download-format '{args.download_format}' "
                f"(available: {', '.join(DOWNLOAD_FORMATS)})",
                file=err,
            )
            return 2
        args.download_format = fmt_clean

    if args.download_quality is not None:
        from .models import DOWNLOAD_QUALITIES

        raw_q = args.download_quality.strip().lower()
        if raw_q in ("best", "vbr", "auto"):
            q_clean = "0"
        elif raw_q.endswith("kbps"):
            q_clean = raw_q[:-4].strip()
        elif raw_q.endswith("k"):
            q_clean = raw_q[:-1].strip()
        else:
            q_clean = raw_q
        if q_clean not in DOWNLOAD_QUALITIES:
            print(
                f"mp3play: invalid --download-quality '{args.download_quality}' "
                f"(available: 128, 192, 256, 320, best)",
                file=err,
            )
            return 2
        args.download_quality = q_clean

    from .config import ConfigManager, SessionStore, XdgPaths

    paths_obj = xdg_paths if xdg_paths is not None else XdgPaths()
    cfg_mgr = ConfigManager(paths_obj)
    config = cfg_mgr.load()

    _supported_browsers = frozenset(
        ("brave", "chrome", "chromium", "edge", "firefox", "opera", "safari", "vivaldi", "whale")
    )
    auth_mutated = False
    if args.auth_clear:
        kind = args.auth_clear
        if kind in ("all", "youtube", "browser"):
            config.ytdlp_cookies_from_browser = ""
        if kind in ("all", "youtube", "cookies"):
            config.ytdlp_cookies_file = ""
        if kind in ("all", "spotify"):
            config.spotify_client_id = ""
            config.spotify_client_secret = ""
        auth_mutated = True

    if args.cookies_from_browser:
        from .downloader import (
            chromium_browser_data_dir,
            list_chromium_profiles,
            resolve_browser_cookie_spec,
        )

        raw_b = args.cookies_from_browser.strip()
        try:
            norm_b, (base_b, prof_b, _kr, _ct), note_b = resolve_browser_cookie_spec(
                raw_b
            )
        except ValueError as exc:
            print(f"mp3play: {exc}", file=err)
            return 2
        if prof_b and not note_b:
            data_dir = chromium_browser_data_dir(base_b)
            if data_dir and os.path.isdir(data_dir):
                expanded = os.path.expanduser(prof_b)
                if not os.path.isdir(expanded) and not os.path.isdir(
                    os.path.join(data_dir, prof_b)
                ):
                    avail = list_chromium_profiles(base_b)
                    if avail:
                        choices = ", ".join(
                            f"{f} ({d})" if d else f for f, d in avail
                        )
                        print(
                            f"mp3play: {base_b} profile '{prof_b}' not found "
                            f"(available: {choices})",
                            file=err,
                        )
                        return 2
        if note_b:
            print(f"mp3play: {note_b}", file=err)
        config.ytdlp_cookies_from_browser = norm_b
        if args.save_auth:
            auth_mutated = True

    if args.cookies_file:
        exp_c = os.path.abspath(os.path.expanduser(args.cookies_file.strip()))
        if not os.path.isfile(exp_c):
            print(f"mp3play: cookie file not found: {exp_c}", file=err)
            return 2
        config.ytdlp_cookies_file = exp_c
        if args.save_auth:
            auth_mutated = True

    if args.spotify_client_id is not None or args.spotify_client_secret is not None:
        cid_in = (args.spotify_client_id or "").strip()
        csec_in = (args.spotify_client_secret or "").strip()
        if not cid_in or not csec_in:
            print(
                "mp3play: provide both --spotify-client-id and --spotify-client-secret",
                file=err,
            )
            return 2
        config.spotify_client_id = cid_in
        config.spotify_client_secret = csec_in
        if args.save_auth:
            auth_mutated = True

    if args.download_format is not None:
        config.download_format = args.download_format
        if args.save_auth:
            auth_mutated = True

    if args.download_quality is not None:
        config.download_quality = args.download_quality
        if args.save_auth:
            auth_mutated = True

    if auth_mutated:
        cfg_mgr.save(config)

    if args.auth_status or ((args.save_auth or args.auth_clear) and not args.paths and not args.resume):
        if auth_mutated:
            print(f"Saved auth settings to {paths_obj.config_file}", file=out)
        _print_auth_status(config, paths_obj, out)
        return 0

    resumed_session: Any = None
    initial_track_index = 0
    initial_position_ns = 0
    initial_spotify_import: list[str] = []

    # Resolve input paths (either from CLI arguments or --resume session)
    collected_paths: list[str]
    if args.resume and not args.paths:
        session_store = SessionStore(paths_obj)
        resumed_session = session_store.load_session()
        if resumed_session is None:
            print("mp3play: no saved session to resume", file=err)
            return 1
        candidates = [p for p in resumed_session.playlist_paths if os.path.isfile(p)]
        if not candidates and resumed_session.track_path and os.path.isfile(resumed_session.track_path):
            candidates = [resumed_session.track_path]
        if not candidates:
            print("mp3play: no existing audio files in saved session", file=err)
            return 1
        collected_paths = candidates
        if resumed_session.track_path:
            target_abs = os.path.abspath(resumed_session.track_path)
            for idx, p in enumerate(collected_paths):
                if os.path.abspath(p) == target_abs:
                    initial_track_index = idx
                    break
        initial_position_ns = max(0, int(resumed_session.position_ns))
    else:
        if not args.paths:
            print("mp3play: error: the following arguments are required: paths (or pass --resume)", file=err)
            return 2
        if args.tui_import and not args.list and not args.export and not args.info:
            from .playlist import collect_paths

            local_args: list[str] = []
            for raw_arg in args.paths:
                if _is_import_source(raw_arg):
                    initial_spotify_import.append(raw_arg)
                else:
                    local_args.append(raw_arg)
            if local_args:
                collected_paths = collect_paths(
                    local_args,
                    recursive=args.recursive,
                    exts=config.supported_exts,
                    warn_cb=lambda m: print(m, file=err),
                )
            else:
                collected_paths = []
            if not collected_paths and not initial_spotify_import:
                print("mp3play: no audio files found", file=err)
                return 1
        else:
            cli_progress_display = _CliDownloadProgressDisplay(
                err,
                is_tty=False if is_tty is False else None,
            )
            interactive_failures = (
                is_tty is not False
                and not args.list
                and not args.export
                and not args.info
                and _stdin_is_tty()
            )
            try:
                collected_paths = _collect_with_spotify(
                    args.paths,
                    recursive=args.recursive,
                    exts=config.supported_exts,
                    config=config,
                    xdg_paths=paths_obj,
                    music_dir=args.music_dir,
                    download_missing=not bool(args.no_download),
                    warn_cb=cli_progress_display.warn,
                    progress_cb=cli_progress_display.on_message,
                    status_cb=cli_progress_display.on_status,
                    interactive_failures=interactive_failures,
                    prompt_stream=err,
                )
            finally:
                cli_progress_display.finish()
            if not collected_paths:
                print("mp3play: no audio files found", file=err)
                return 1

    from .models import RepeatMode, Track

    # Determine shuffle / repeat
    resumed_repeat = RepeatMode(resumed_session.repeat) if resumed_session is not None else RepeatMode.OFF
    repeat_mode = _resolve_repeat(args, fallback=resumed_repeat)
    shuffle_flag = bool(args.shuffle or (resumed_session.shuffle if resumed_session is not None and not args.paths else False))

    # Build lightweight Track objects & Playlist for --list / --export / --info / playback
    tracks = [Track(path=p) for p in collected_paths]

    # When sorting by metadata tag or running --info, populate metadata synchronously
    need_meta_sync = args.info or (
        args.sort in ("title", "artist", "album", "duration", "track", "year")
    )
    if need_meta_sync:
        from .config import MetadataCache
        from .metadata import MetadataManager

        cache = MetadataCache(paths=paths_obj)
        meta_mgr = MetadataManager(cache=cache)
        try:
            meta_mgr.discover_sync(tracks, allow_gstreamer=True)
            if args.info:
                from .ui import TerminalRenderer

                renderer = TerminalRenderer(
                    stream=out,
                    theme_name=args.theme or config.theme,
                    is_tty=is_tty,
                )
                for idx, tr in enumerate(tracks):
                    cover_bytes, _ = meta_mgr.get_cover_art(tr.path, allow_gstreamer=False)
                    block = renderer.render_track_info_block(
                        tr, cover_bytes if cover_bytes and not args.no_art else None
                    )
                    if idx > 0:
                        print("", file=out)
                    print(block, file=out)
                return 0
        finally:
            meta_mgr.close(close_cache=True)

    from .playlist import Playlist

    # Apply sort & filter to Playlist (without starting GStreamer audio!)
    playlist = Playlist(tracks, shuffle=shuffle_flag, repeat=repeat_mode)
    if args.sort is not None:
        playlist.sort(_get_sort_map()[args.sort], reverse=bool(args.desc))
    if args.filter:
        matched = playlist.apply_filter(args.filter)
        if matched == 0:
            print(f"mp3play: no audio files match filter '{args.filter}'", file=err)
            return 1

    # Non-playback --list (NO GStreamer audio pipeline, NO MPRIS!)
    if args.list:
        from .ui import TerminalRenderer

        renderer = TerminalRenderer(
            stream=out,
            theme_name=args.theme or config.theme,
            is_tty=is_tty,
        )
        items = playlist.get_window(0, playlist.total)
        print(renderer.render_playlist_block(items, current_pos=-1), file=out)
        return 0

    # Non-playback --export (NO GStreamer audio pipeline, NO MPRIS!)
    if args.export:
        from .playlist import export_m3u8, export_pls

        ordered_tracks = [tr for _, tr, _ in playlist.get_window(0, playlist.total)]
        export_path = os.path.expanduser(args.export)
        if export_path.lower().endswith(".pls"):
            count = export_pls(export_path, ordered_tracks)
        else:
            count = export_m3u8(export_path, ordered_tracks)
        print(f"Exported {count} track(s) to {export_path}", file=out)
        return 0

    # Prepare ordered tracks & settings for MP3PlayApp (import app lazily so --list stays instant)
    from .app import MP3PlayApp
    from .models import ViewMode, VisualizerStyle

    ordered_tracks = [tr for _, tr, _ in playlist.get_window(0, playlist.total)]

    # Re-resolve initial_track_index if resumed + sorted/filtered
    if resumed_session is not None and resumed_session.track_path:
        target_abs = os.path.abspath(resumed_session.track_path)
        for idx, tr in enumerate(ordered_tracks):
            if os.path.abspath(tr.path) == target_abs:
                initial_track_index = idx
                break

    vol = _normalize_cli_volume(args.volume)
    if vol is None and resumed_session is not None:
        vol = resumed_session.volume

    speed = args.speed
    if speed is None and resumed_session is not None:
        speed = resumed_session.speed

    eq_preset = args.eq
    eq_bands: list[float] | None = None
    if eq_preset is None and resumed_session is not None:
        eq_preset = resumed_session.eq_preset
        eq_bands = list(resumed_session.eq_bands)

    theme = args.theme
    if theme is None and resumed_session is not None:
        theme = resumed_session.theme

    view_mode: ViewMode | None = None
    if args.compact:
        view_mode = ViewMode.COMPACT
    elif args.dashboard or initial_spotify_import:
        view_mode = ViewMode.DASHBOARD

    viz_style: VisualizerStyle | None = None
    if args.no_viz:
        viz_style = VisualizerStyle.OFF
    elif args.viz is not None:
        viz_style = VisualizerStyle(args.viz)

    app = MP3PlayApp(
        ordered_tracks,
        config=config,
        xdg_paths=paths_obj,
        shuffle=False,  # Playlist order already reflects shuffle/sort
        repeat=repeat_mode,
        volume=vol,
        speed=speed,
        replay_gain=False if args.no_rg else None,
        eq_preset=eq_preset,
        eq_bands=eq_bands,
        theme_name=theme,
        view_mode=view_mode,
        visualizer=viz_style,
        show_art=False if args.no_art else None,
        mpris_enabled=False if args.no_mpris else None,
        audio_sink=audio_sink,
        is_tty=is_tty,
        stream=out,
        initial_track_index=initial_track_index,
        initial_position_ns=initial_position_ns,
        music_dir=args.music_dir,
        spotify_download_missing=not bool(args.no_download),
        initial_spotify_import=initial_spotify_import or None,
    )
    # Preserve shuffle flag state when CLI -s / resumed shuffle was enabled
    if shuffle_flag:
        app.playlist.shuffle = True

    if timer_parsed is not None:
        t_mode, t_val, t_act = timer_parsed
        if t_mode == "tracks":
            app.set_sleep_timer_tracks(int(t_val), action=t_act)
        else:
            app.set_sleep_timer_time(float(t_val), action=t_act)

    return app.run()
