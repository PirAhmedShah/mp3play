"""Command-line interface and entry point for mp3play."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
import re
import sys
from typing import Any, TextIO

from . import __version__
from .config import ConfigManager, MetadataCache, SessionData, SessionStore, XdgPaths
from .metadata import MetadataManager
from .models import (
    BUILTIN_EQ_PRESETS,
    RepeatMode,
    SortKey,
    Track,
    ViewMode,
    VisualizerStyle,
)
from .parsers import parse_duration_spec
from .playlist import Playlist, collect_paths, export_m3u8, export_pls
from .spotify import is_spotify_url
from .spotify_import import build_importer
from .themes import THEMES, list_themes
from .ui import TerminalRenderer

__all__ = [
    "build_parser",
    "parse_timer_flag",
    "main",
]

_SORT_MAP: dict[str, SortKey] = {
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

_TIMER_TRACKS_RE = re.compile(r"^(\d+)\s*(?:tracks?|trks?|t)$", re.ASCII)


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
    m_tracks = _TIMER_TRACKS_RE.fullmatch(body)
    if m_tracks:
        count = int(m_tracks.group(1))
        if count <= 0:
            raise ValueError(f"track count must be positive: {spec}")
        return ("tracks", count, action)
    secs = parse_duration_spec(body)
    return ("time", secs, action)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``argparse.ArgumentParser`` preserving 100% classic flags + utilities."""
    ap = argparse.ArgumentParser(
        prog="mp3play",
        description="High-performance modal terminal audio player: a folder is a playlist.",
    )
    ap.add_argument(
        "paths",
        nargs="*",
        help="audio files, directories, .m3u/.m3u8/.pls playlists, or Spotify track/playlist links",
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
        choices=tuple(_SORT_MAP.keys()),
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


def _resolve_repeat(args: argparse.Namespace, fallback: RepeatMode = RepeatMode.OFF) -> RepeatMode:
    if args.repeat_mode is not None:
        return RepeatMode(args.repeat_mode)
    if args.repeat_one:
        return RepeatMode.ONE
    if args.repeat:
        return RepeatMode.ALL
    return fallback


def _print_themes(out: TextIO) -> None:
    for name in list_themes():
        theme = THEMES[name]
        desc = getattr(theme, "description", "")
        line = f"  {name:<16} {desc}" if desc else f"  {name}"
        print(line.rstrip(), file=out)


def _print_presets(out: TextIO) -> None:
    for name, preset in BUILTIN_EQ_PRESETS.items():
        gains = " ".join(f"{g:+4.1f}" for g in preset.bands)
        print(f"  {name:<12} [{gains}] dB", file=out)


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
) -> list[str]:
    """Collect local paths while expanding Spotify links in argument order."""
    if not any(is_spotify_url(os.fspath(p)) for p in raw_paths):
        return collect_paths(
            raw_paths,
            recursive=recursive,
            exts=exts,
            warn_cb=warn_cb,
        )

    importer: Any = None
    collected: list[str] = []
    local_seen: set[str] = set()

    for raw in raw_paths:
        raw_s = os.fspath(raw)
        if is_spotify_url(raw_s):
            if importer is None:
                importer = build_importer(
                    config,
                    xdg_cache_dir=xdg_paths.cache_dir,
                    music_dir=music_dir,
                    download_missing=download_missing,
                    supported_exts=tuple(exts),
                )
            try:
                result = importer.import_url(raw_s, progress_cb=progress_cb)
            except Exception as exc:
                warn_cb(f"mp3play: Spotify import failed: {exc}")
                continue
            for tr in result.missing:
                warn_cb(
                    f"mp3play: not found in {importer.music_dir}: {tr.artist} - {tr.title}"
                )
            for failure in result.failures:
                warn_cb(
                    f"mp3play: failed to download {failure.track.artist} - "
                    f"{failure.track.title}: {failure.reason}"
                )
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

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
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
        t_key = args.theme.strip().lower().replace("_", "-").replace(" ", "-")
        if t_key not in THEMES:
            print(
                f"mp3play: unknown theme '{args.theme}' (available: {', '.join(list_themes())})",
                file=err,
            )
            return 2
        args.theme = t_key

    if args.eq is not None:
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

    paths_obj = xdg_paths if xdg_paths is not None else XdgPaths()
    config = ConfigManager(paths_obj).load()
    session_store = SessionStore(paths_obj)

    resumed_session: SessionData | None = None
    initial_track_index = 0
    initial_position_ns = 0

    # Resolve input paths (either from CLI arguments or --resume session)
    collected_paths: list[str]
    if args.resume and not args.paths:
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
        collected_paths = _collect_with_spotify(
            args.paths,
            recursive=args.recursive,
            exts=config.supported_exts,
            config=config,
            xdg_paths=paths_obj,
            music_dir=args.music_dir,
            download_missing=not bool(args.no_download),
            warn_cb=lambda msg: print(msg, file=err),
            progress_cb=lambda msg: print(f"mp3play: {msg}", file=err, flush=True),
        )
        if not collected_paths:
            print("mp3play: no audio files found", file=err)
            return 1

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
        cache = MetadataCache(paths=paths_obj)
        meta_mgr = MetadataManager(cache=cache)
        try:
            meta_mgr.discover_sync(tracks, allow_gstreamer=True)
            if args.info:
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

    # Apply sort & filter to Playlist (without starting GStreamer audio!)
    playlist = Playlist(tracks, shuffle=shuffle_flag, repeat=repeat_mode)
    if args.sort is not None:
        playlist.sort(_SORT_MAP[args.sort], reverse=bool(args.desc))
    if args.filter:
        matched = playlist.apply_filter(args.filter)
        if matched == 0:
            print(f"mp3play: no audio files match filter '{args.filter}'", file=err)
            return 1

    # Non-playback --list (NO GStreamer audio pipeline, NO MPRIS!)
    if args.list:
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
    elif args.dashboard:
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
