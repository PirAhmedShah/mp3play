"""Main application controller for mp3play.

Integrates audio playback (AudioEngine), playlist management, async metadata
and cover art discovery, sleep timer, optional MPRIS D-Bus & process title
updates, modal input handling, command dispatch, and Rich/ANSI terminal UI
under a single GLib MainLoop.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import os
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, TextIO

import gi

gi.require_version("GLib", "2.0")
from gi.repository import GLib  # noqa: E402

try:
    gi.require_version("GLibUnix", "2.0")
    from gi.repository import GLibUnix as _GLibUnix  # type: ignore[attr-defined]
except (ImportError, ValueError):
    _GLibUnix = None

MprisCallbacks: Any = None
MprisService: Any = None
MprisState: Any = None
ProcessTitleUpdater: Any = None
_MPRIS_LOADED: bool = False
HAS_MPRIS: bool = True

from .audio import AudioEngine
from .commands import CommandRegistry, create_default_registry
from .config import ConfigManager, MetadataCache, SessionData, SessionStore, XdgPaths
from .input_handler import InputHandler, KeyDecoder, TerminalManager, read_keys_from_fd
from .metadata import MetadataManager
from .models import (
    BUILTIN_EQ_PRESETS,
    DEFAULT_DOWNLOAD_FORMAT,
    DEFAULT_DOWNLOAD_QUALITY,
    DEFAULT_DOWNLOAD_WORKERS,
    DOWNLOAD_FORMATS,
    DOWNLOAD_QUALITIES,
    EQ_BAND_COUNT,
    EQ_BAND_LABELS,
    MAX_DOWNLOAD_WORKERS,
    ActiveDownloadItem,
    AppConfig,
    AudioSettings,
    Bookmark,
    ImportProgress,
    LoopPoints,
    PlaybackStatus,
    PlayerMode,
    PlayerSnapshot,
    RepeatMode,
    SleepTimerState,
    SortKey,
    StatusMessage,
    Track,
    ViewMode,
    VisualizerStyle,
)
from .parsers import GST_SECOND, format_time
from .playlist import Playlist
from .spectrum import SpectrumAnalyzer
from .themes import ColorCapability, THEMES, list_themes
from .timer import SleepTimer
from .ui import TerminalRenderer

if TYPE_CHECKING:
    from .spotify_import import ImportResult

__all__ = [
    "HAS_MPRIS",
    "MP3PlayApp",
]

_DEFAULT_MSG_SECS: float = 3.0
_PREV_RESTART_THRESHOLD_NS: int = 3 * GST_SECOND
_SPECTRUM_BAR_COUNT: int = 40
_ZERO_SPECTRUM_BARS: tuple[float, ...] = (0.0,) * _SPECTRUM_BAR_COUNT
_PLAYLIST_WINDOW_RADIUS: int = 80
_PLAYING_NO_VIZ_TICK_MS: int = 200
_IDLE_TICK_MS: int = 1000
_SIZE_FALLBACK_POLL_SECS: float = 1.5
_DURATION_RETRY_COOLDOWN_SECS: float = 0.25
_SPOTIFY_PROGRESS_COALESCE_MS: int = 65
_META_UPDATE_COALESCE_MS: int = 120

_CACHED_HOME_ENV: str | None = None
_CACHED_HOME_ABS: str = ""


def _get_home_abs() -> str:
    global _CACHED_HOME_ENV, _CACHED_HOME_ABS
    env_home = os.environ.get("HOME")
    if env_home != _CACHED_HOME_ENV or not _CACHED_HOME_ABS:
        _CACHED_HOME_ENV = env_home
        _CACHED_HOME_ABS = os.path.abspath(os.path.expanduser("~"))
    return _CACHED_HOME_ABS


def _ensure_mpris_loaded() -> bool:
    global HAS_MPRIS, MprisCallbacks, MprisService, MprisState, ProcessTitleUpdater, _MPRIS_LOADED
    if _MPRIS_LOADED:
        return HAS_MPRIS
    _MPRIS_LOADED = True
    try:
        from .mpris import (  # type: ignore[import-not-found]
            MprisCallbacks as _MC,
            MprisService as _MS,
            MprisState as _MSt,
            ProcessTitleUpdater as _PTU,
        )

        MprisCallbacks = _MC
        MprisService = _MS
        MprisState = _MSt
        ProcessTitleUpdater = _PTU
        HAS_MPRIS = True
    except ImportError:
        MprisCallbacks = None
        MprisService = None
        MprisState = None
        ProcessTitleUpdater = None
        HAS_MPRIS = False
    return HAS_MPRIS


def _is_spotify_url(text: str) -> bool:
    from .spotify import is_spotify_url

    return is_spotify_url(text)


def _parse_spotify_url(text: str) -> tuple[str, str] | None:
    from .spotify import parse_spotify_url

    return parse_spotify_url(text)


def build_importer(*args: Any, **kwargs: Any) -> Any:
    """Lazy module-level wrapper around ``spotify_import.build_importer`` (preserves mock hooks)."""
    from .spotify_import import build_importer as _build_importer

    return _build_importer(*args, **kwargs)


def _format_balance_label(val: float) -> str:
    if abs(val) < 0.005:
        return "center"
    pct = int(round(abs(val) * 100))
    return f"L {pct}%" if val < 0 else f"R {pct}%"


def _normalize_download_format(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"unknown download format: {value!r} (available: {', '.join(DOWNLOAD_FORMATS)})"
        )
    clean = value.strip().lstrip(".").lower()
    if clean not in DOWNLOAD_FORMATS:
        raise ValueError(
            f"unknown download format: {value} (available: {', '.join(DOWNLOAD_FORMATS)})"
        )
    return clean


def _normalize_download_quality(value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError(
            f"unknown download quality: {value!r} (available: 128, 192, 256, 320, best)"
        )
    raw = str(value or "").strip().lower()
    if raw in ("best", "vbr", "auto"):
        return "0"
    if raw.endswith("kbps"):
        clean = raw[:-4].strip()
    elif raw.endswith("k"):
        clean = raw[:-1].strip()
    else:
        clean = raw
    if clean not in DOWNLOAD_QUALITIES:
        raise ValueError(
            f"unknown download quality: {value} (available: 128, 192, 256, 320, best)"
        )
    return clean


def _format_quality_label(quality: str) -> str:
    q = str(quality or DEFAULT_DOWNLOAD_QUALITY).strip()
    if q == "0":
        return "best"
    if q in {"128", "192", "256", "320"}:
        return f"{q}k"
    return q


def _clamp_download_workers(value: Any, fallback: int = DEFAULT_DOWNLOAD_WORKERS) -> int:
    if isinstance(value, bool):
        return max(1, min(MAX_DOWNLOAD_WORKERS, fallback))
    try:
        num = int(value)
    except (TypeError, ValueError):
        return max(1, min(MAX_DOWNLOAD_WORKERS, fallback))
    return max(1, min(MAX_DOWNLOAD_WORKERS, num))


def _resolve_initial_download_workers(explicit: int | None, config: AppConfig) -> int:
    if explicit is not None:
        return _clamp_download_workers(explicit)
    raw_env = os.environ.get("MP3PLAY_DOWNLOAD_WORKERS", "").strip()
    if raw_env:
        try:
            env_val = int(raw_env)
        except ValueError:
            env_val = 0
        if env_val >= 1:
            return min(MAX_DOWNLOAD_WORKERS, env_val)
    return _clamp_download_workers(
        getattr(config, "download_workers", DEFAULT_DOWNLOAD_WORKERS)
    )


def _build_app_importer(
    config: AppConfig,
    *,
    xdg_cache_dir: Any,
    music_dir: str,
    download_missing: bool,
    supported_exts: tuple[str, ...],
    max_workers: int,
) -> Any:
    kwargs: dict[str, Any] = {
        "xdg_cache_dir": xdg_cache_dir,
        "music_dir": music_dir,
        "download_missing": download_missing,
        "supported_exts": supported_exts,
    }
    import inspect

    try:
        sig = inspect.signature(build_importer)
        params = sig.parameters
        accepts_max_workers = "max_workers" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_max_workers = True
    if accepts_max_workers:
        try:
            return build_importer(config, max_workers=max_workers, **kwargs)
        except TypeError as exc:
            if "max_workers" not in str(exc):
                raise
    return build_importer(config, **kwargs)


def _call_with_optional_status_cb(
    fn: Callable[..., Any],
    *args: Any,
    status_cb: Callable[[ImportProgress], None] | None,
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


class MP3PlayApp:
    """Top-level mp3play application controller implementing ``CommandContext``."""

    def __init__(
        self,
        tracks: Sequence[Track | str | os.PathLike[str]],
        *,
        config: AppConfig | None = None,
        xdg_paths: XdgPaths | None = None,
        shuffle: bool = False,
        repeat: RepeatMode = RepeatMode.OFF,
        volume: float | None = None,
        speed: float | None = None,
        replay_gain: bool | None = None,
        eq_preset: str | None = None,
        eq_enabled: bool | None = None,
        eq_bands: Sequence[float] | None = None,
        theme_name: str | None = None,
        view_mode: ViewMode | None = None,
        visualizer: VisualizerStyle | None = None,
        show_art: bool | None = None,
        mpris_enabled: bool | None = None,
        audio_sink: str | Any | None = None,
        is_tty: bool | None = None,
        stream: TextIO | Any | None = None,
        stdin_fd: int | None = None,
        initial_track_index: int = 0,
        initial_position_ns: int = 0,
        start_paused: bool = False,
        discover_async: bool = True,
        save_session_on_exit: bool = True,
        music_dir: str | os.PathLike[str] | None = None,
        spotify_download_missing: bool = True,
        download_workers: int | None = None,
        spotify_import_fn: Callable[..., ImportResult] | None = None,
    ) -> None:
        self.xdg_paths: XdgPaths = xdg_paths if xdg_paths is not None else XdgPaths()
        self.config_manager = ConfigManager(self.xdg_paths)
        self.config: AppConfig = config if config is not None else self.config_manager.load()
        self.session_store = SessionStore(self.xdg_paths)
        has_metadata_db = self.xdg_paths.metadata_db.is_file()
        self.metadata_cache = MetadataCache(paths=self.xdg_paths)
        self.metadata_manager = MetadataManager(cache=self.metadata_cache)

        # Load persisted state (favorites, play counts, bookmarks, history)
        self._favorites: set[str] = self.session_store.load_favorites()
        self._play_counts: dict[str, int] = self.session_store.load_play_counts()
        self._bookmarks: dict[str, Bookmark] = self.session_store.load_bookmarks()
        initial_history = self.session_store.load_history()

        # Build Playlist and hydrate per-track favorites/play_counts without redundant abspath/expanduser
        favs = self._favorites
        counts = self._play_counts
        has_user_state = bool(favs or counts)
        abspath = os.path.abspath
        expanduser = os.path.expanduser
        fspath = os.fspath
        track_objs: list[Track] = []
        any_undiscovered = False
        for item in tracks:
            if isinstance(item, Track):
                tr = item
                if has_user_state:
                    raw_path = tr.path
                    abs_p = abspath(raw_path)
                    if favs and (abs_p in favs or raw_path in favs):
                        tr.favorite = True
                    if counts:
                        pc = counts.get(abs_p)
                        if pc is None:
                            pc = counts.get(raw_path, tr.play_count)
                        tr.play_count = pc
            else:
                raw_path = fspath(item)
                if raw_path.startswith("~"):
                    raw_path = expanduser(raw_path)
                abs_p = abspath(raw_path)
                is_fav = bool(favs and abs_p in favs)
                pc = counts.get(abs_p, 0) if counts else 0
                tr = Track(path=abs_p, favorite=is_fav, play_count=pc)
            if not any_undiscovered and not tr.meta.discovered:
                any_undiscovered = True
            track_objs.append(tr)

        self.playlist = Playlist(track_objs, shuffle=shuffle, repeat=repeat)
        if not self.playlist.is_empty:
            clamped_idx = max(0, min(int(initial_track_index), self.playlist.total - 1))
            if clamped_idx != self.playlist.current_index:
                self.playlist.jump(clamped_idx)
                self.playlist.history_stack.clear()

        # Hydrate cached metadata immediately only if an existing cache DB has potential hits
        if has_metadata_db and any_undiscovered and self.playlist.tracks:
            self.metadata_manager.hydrate_tracks(self.playlist.tracks)

        # Resolve initial appearance & DSP settings
        resolved_theme = (theme_name or self.config.theme or "catppuccin").strip().lower()
        if resolved_theme not in THEMES:
            resolved_theme = "catppuccin"
        self._theme_name: str = resolved_theme

        if view_mode is not None:
            self._view_mode: ViewMode = view_mode
        else:
            try:
                self._view_mode = ViewMode(self.config.view_mode)
            except ValueError:
                self._view_mode = ViewMode.DASHBOARD

        if visualizer is not None:
            self._visualizer: VisualizerStyle = visualizer
        else:
            try:
                self._visualizer = VisualizerStyle(self.config.visualizer)
            except ValueError:
                self._visualizer = VisualizerStyle.BARS

        self._show_art: bool = self.config.show_art if show_art is None else bool(show_art)
        self._mpris_enabled: bool = (
            self.config.mpris_enabled if mpris_enabled is None else bool(mpris_enabled)
        )
        self._save_session_on_exit: bool = bool(save_session_on_exit)
        self._discover_async_enabled: bool = bool(discover_async)
        self._initial_position_ns: int = max(0, int(initial_position_ns))
        self._start_paused: bool = bool(start_paused)
        raw_music_dir = (
            os.fspath(music_dir)
            if music_dir is not None and str(os.fspath(music_dir)).strip()
            else self.config.music_dir
        )
        self._music_dir: str = os.path.abspath(os.path.expanduser(raw_music_dir))
        self._spotify_download_missing: bool = bool(spotify_download_missing)
        self._download_workers: int = _resolve_initial_download_workers(
            download_workers, self.config
        )
        self._spotify_import_fn = spotify_import_fn
        self._spotify_phase: str = "input"
        self._spotify_import_result: ImportResult | None = None
        self._spotify_last_failed_result: ImportResult | None = None
        self._spotify_cancel_event = threading.Event()
        self._spotify_import_thread: threading.Thread | None = None
        self._spotify_progress_text: str = ""
        self._spotify_overall_percent: float | None = None
        self._spotify_active_downloads: tuple[ActiveDownloadItem, ...] = ()
        self._spotify_ui_dirty: bool = False
        self._spotify_error: str = ""
        self._spotify_summary: str = ""
        self._spotify_preview: tuple[tuple[str, str, str], ...] = ()
        self._spotify_pending_action: str = "prompt"
        self._spotify_lock = threading.RLock()
        self._spotify_version: int = 0
        self._spotify_last_progress_phase: str = ""
        self._spotify_last_render_mono: float = 0.0
        self._spotify_progress_timer_id: int | None = None
        self._spotify_music_dir_display: str = self._compute_music_dir_display(self._music_dir)
        self._spotify_mode_cache_key: tuple[bool, str, str] = (
            self._spotify_download_missing,
            str(self.config.download_format or ""),
            str(self.config.download_quality or ""),
        )
        self._spotify_mode_display: str = self._compute_spotify_mode_display()
        self._spotify_ui_state: tuple[
            str,
            str,
            float | None,
            tuple[ActiveDownloadItem, ...],
            str,
            str,
            tuple[tuple[str, str, str], ...],
            str,
            str,
        ] = (
            self._spotify_phase,
            self._spotify_progress_text,
            self._spotify_overall_percent,
            self._spotify_active_downloads,
            self._spotify_error,
            self._spotify_summary,
            self._spotify_preview,
            self._spotify_music_dir_display,
            self._spotify_mode_display,
        )

        # Build AudioSettings
        init_vol = self.config.volume if volume is None else float(volume)
        init_speed = self.config.speed if speed is None else float(speed)
        init_rg = self.config.replay_gain if replay_gain is None else bool(replay_gain)

        init_eq_enabled = True if eq_enabled is None else bool(eq_enabled)
        init_eq_preset = (eq_preset if eq_preset is not None else self.config.eq_preset) or "flat"
        if init_eq_preset.strip().lower() == "off":
            init_eq_enabled = False
            init_eq_preset = "flat"
            init_eq_bands = [0.0] * EQ_BAND_COUNT
        elif eq_bands is not None and len(eq_bands) == EQ_BAND_COUNT:
            init_eq_bands = [float(b) for b in eq_bands]
        elif eq_preset is not None and eq_preset.strip().lower() in BUILTIN_EQ_PRESETS:
            preset_obj = BUILTIN_EQ_PRESETS[eq_preset.strip().lower()]
            init_eq_preset = preset_obj.name
            init_eq_bands = list(preset_obj.bands)
        else:
            init_eq_bands = list(self.config.eq_bands) if len(self.config.eq_bands) == EQ_BAND_COUNT else [0.0] * EQ_BAND_COUNT

        audio_settings = AudioSettings(
            volume=max(0.0, min(2.0, init_vol)),
            pre_mute_volume=max(0.0, min(2.0, init_vol)) if init_vol > 0 else 1.0,
            speed=max(0.25, min(4.0, init_speed)),
            replay_gain=init_rg,
            eq_enabled=init_eq_enabled,
            eq_preset=init_eq_preset,
            eq_bands=init_eq_bands,
        )

        # Terminal & Renderer setup
        self.stream: Any = sys.stdout if stream is None else stream
        self.term = TerminalManager(fd=stdin_fd)
        if is_tty is None:
            out_isatty = False
            isatty_fn = getattr(self.stream, "isatty", None)
            try:
                out_isatty = bool(callable(isatty_fn) and isatty_fn())
            except (OSError, ValueError):
                out_isatty = False
            self.is_tty: bool = bool(self.term.is_tty and out_isatty)
        else:
            self.is_tty = bool(is_tty)

        cap: ColorCapability | None = None if self.is_tty else ColorCapability.NONE
        self.renderer = TerminalRenderer(
            stream=self.stream,
            theme_name=self._theme_name,
            capability=cap,
            is_tty=self.is_tty,
        )

        # Command registry & modal input handler
        self.registry: CommandRegistry = create_default_registry()
        self.input_handler = InputHandler(
            self.registry,
            initial_history=initial_history,
        )
        self.key_decoder = KeyDecoder()

        # Spectrum analyzer & AudioEngine
        self.spectrum_analyzer = SpectrumAnalyzer(num_bars=_SPECTRUM_BAR_COUNT)
        self.audio_engine = AudioEngine(
            audio_sink=audio_sink,
            spectrum_analyzer=self.spectrum_analyzer,
            settings=audio_settings,
            on_about_to_finish=self._on_about_to_finish,
            on_gapless_advance=self._on_gapless_advance,
            on_eos=self._on_eos,
            on_error=self._on_error,
            on_tags=self._on_tags,
            on_state_change=self._on_state_change,
            on_seeked=self._on_seeked,
        )

        # Sleep timer
        self.sleep_timer = SleepTimer()

        # Optional MPRIS D-Bus service & process title updater
        self.mpris: Any = None
        self.title_updater: Any = None
        self._init_mpris_and_title()

        # Transient UI state
        self._message: StatusMessage = StatusMessage()
        self._search_matches: list[int] = []
        self._cover_path: str | None = None
        self._cover_loaded_path: str | None = None
        self._cover_bytes: bytes | None = None
        self._playlist_scroll: int = 0

        # Dirty tracking, version counters, and per-tick caches
        self._state_version: int = 0
        self._last_rendered_version: int = -1
        self._dirty: bool = True
        self._playlist_version: int = 0
        self._search_version: int = 0
        self._completion_version: int = 0
        self._cover_version: int = 0
        self._last_tick_key: tuple[Any, ...] | None = None
        self._last_rendered_pos_key: tuple[int, ...] | None = None
        self._last_rendered_spectrum_silent: bool = False

        self._cached_duration_track_path: str | None = None
        self._cached_duration_ns: int | None = None
        self._last_duration_retry_mono: float = 0.0

        self._cached_playlist_window_key: tuple[Any, ...] | None = None
        self._cached_playlist_window: list[tuple[int, Track, bool]] = []

        self._cached_hint_key: tuple[Any, ...] | None = None
        self._cached_hint_val: str = ""

        self._cached_term_size: tuple[int, int] | None = None
        self._last_size_check_mono: float = 0.0
        self._resize_handler_active: bool = False
        self._resize_idle_scheduled: bool = False

        # Background metadata discovery coalescing state
        self._meta_update_lock = threading.Lock()
        self._meta_has_updates: bool = False
        self._meta_updated_cur_track: bool = False
        self._meta_idle_scheduled: bool = False
        self._meta_timer_source_id: int | None = None
        self._last_meta_flush_mono: float = 0.0

        # MainLoop & lifecycle state
        self.loop: GLib.MainLoop = GLib.MainLoop()
        self._running: bool = False
        self._closed: bool = False
        self._tick_source_id: int | None = None
        self._current_tick_ms: int = 0
        self._stdin_source_id: int | None = None
        self._signal_source_ids: list[int] = []
        self._prev_sig_handlers: dict[int, Any] = {}
        self._pending_resize: bool = False
        self._started_once: bool = False
        self._last_saved_position_ns: int = 0

    # ------------------------------------------------------------------
    # Dirty-state & cache invalidation helpers
    # ------------------------------------------------------------------

    def _mark_dirty(
        self,
        *,
        playlist_changed: bool = False,
        completion_changed: bool = False,
    ) -> None:
        self._state_version += 1
        self._dirty = True
        if playlist_changed:
            self._playlist_version += 1
        if completion_changed:
            self._completion_version += 1

    def _invalidate_duration_cache(self) -> None:
        self._cached_duration_track_path = None
        self._cached_duration_ns = None
        self._last_duration_retry_mono = 0.0

    def _get_duration_ns_cached(self, now: float | None = None) -> int | None:
        cur = self.playlist.current()
        cur_path = cur.path if cur is not None else None
        status = self.audio_engine.status
        if status == PlaybackStatus.STOPPED:
            return cur.meta.duration_ns if cur is not None else None
        if cur_path is not None and self._cached_duration_track_path == cur_path:
            cached = self._cached_duration_ns
            if cached is not None and cached > 0:
                return cached
            now_m = time.monotonic() if now is None else now
            if (now_m - self._last_duration_retry_mono) < _DURATION_RETRY_COOLDOWN_SECS:
                return cur.meta.duration_ns if cur is not None else None
            self._last_duration_retry_mono = now_m
        else:
            self._cached_duration_track_path = cur_path
            self._cached_duration_ns = None
            self._last_duration_retry_mono = time.monotonic() if now is None else now

        dur = self.audio_engine.duration_ns()
        if dur is not None and dur > 0:
            self._cached_duration_ns = dur
            return dur
        return cur.meta.duration_ns if cur is not None else None

    # ------------------------------------------------------------------
    # Optional MPRIS & process title wiring
    # ------------------------------------------------------------------

    def _init_mpris_and_title(self) -> None:
        if not self._mpris_enabled and "setproctitle" not in sys.modules:
            # Avoid importing Gio/MPRIS eagerly when MPRIS is disabled and setproctitle isn't loaded
            try:
                import importlib.util

                if importlib.util.find_spec("setproctitle") is None:
                    return
            except Exception:
                return

        if not _ensure_mpris_loaded():
            return
        if ProcessTitleUpdater is not None:
            try:
                self.title_updater = ProcessTitleUpdater()
            except Exception:
                self.title_updater = None

        if self._mpris_enabled and MprisService is not None and MprisCallbacks is not None:
            try:
                callbacks = MprisCallbacks(
                    play=lambda: self.toggle_pause(False),
                    pause=lambda: self.toggle_pause(True),
                    play_pause=lambda: self.toggle_pause(None),
                    stop=self.audio_engine.stop,
                    next=self.next_track,
                    previous=self.prev_track,
                    seek_relative=lambda offset_ns: self.seek_abs(
                        max(0, self.position_ns + int(offset_ns))
                    ),
                    set_position=lambda pos_ns: self.seek_abs(int(pos_ns)),
                    quit=self.quit,
                    get_state=self._build_mpris_state,
                    set_volume=self.set_volume,
                    set_shuffle=self.set_shuffle,
                    set_loop_status=self.set_repeat,
                    set_rate=self.set_speed,
                )
                self.mpris = MprisService(callbacks, enabled=True)
            except Exception:
                self.mpris = None

    def _build_mpris_state(self) -> Any:
        """Build lightweight ``MprisState`` without sampling spectrum or windowing playlist."""
        with self.playlist._lock:
            cur = self.playlist.current()
            total = len(self.playlist.order)
            repeat = self.playlist.repeat
            shuffle = self.playlist.shuffle
        settings = self.audio_engine.settings
        status = self.audio_engine.status
        pos_ns = self.audio_engine.position_ns()
        dur_ns = self._get_duration_ns_cached()
        has_tracks = total > 0 or cur is not None
        vol = 0.0 if settings.muted else max(0.0, min(2.0, float(settings.volume)))
        rate = max(0.25, min(4.0, float(settings.speed)))
        cover = self._cover_bytes if self._show_art else None
        if MprisState is not None:
            return MprisState(
                status=status,
                track=cur,
                path=cur.path if cur is not None else "",
                title=cur.display_title if cur is not None else "",
                artist=cur.display_artist if cur is not None else "",
                album=cur.meta.album if cur is not None else "",
                album_artist=cur.meta.album_artist if cur is not None else "",
                genre=cur.meta.genre if cur is not None else "",
                track_number=cur.meta.track_number if cur is not None else None,
                disc_number=cur.meta.disc_number if cur is not None else None,
                position_ns=max(0, int(pos_ns)),
                duration_ns=dur_ns,
                volume=vol,
                rate=rate,
                shuffle=bool(shuffle),
                repeat=repeat,
                cover_bytes=cover,
                cover_mime=cur.meta.cover_mime if cur is not None else "",
                can_go_next=has_tracks,
                can_go_previous=has_tracks,
                can_play=has_tracks,
                can_pause=has_tracks,
                can_seek=cur is not None,
            )
        return {
            "status": status,
            "track": cur,
            "position_ns": max(0, int(pos_ns)),
            "duration_ns": dur_ns,
            "volume": vol,
            "rate": rate,
            "shuffle": bool(shuffle),
            "repeat": repeat,
            "cover_bytes": cover,
            "can_go_next": has_tracks,
            "can_go_previous": has_tracks,
            "can_play": has_tracks,
            "can_pause": has_tracks,
            "can_seek": cur is not None,
        }

    def _sync_mpris(self) -> None:
        mpris = self.mpris
        if mpris is None or not getattr(mpris, "available", True):
            return
        try:
            mpris.notify_state_changed()
        except Exception:
            pass

    def _sync_process_title(self) -> None:
        tu = self.title_updater
        if tu is None or not getattr(tu, "available", True):
            return
        cur = self.playlist.current()
        try:
            tu.update(self.audio_engine.status, track=cur)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # CommandContext properties
    # ------------------------------------------------------------------

    @property
    def current_track_index(self) -> int:
        return self.playlist.current_index

    @property
    def total_tracks(self) -> int:
        return self.playlist.total

    @property
    def position_ns(self) -> int:
        return self.audio_engine.position_ns()

    @property
    def duration_ns(self) -> int | None:
        return self._get_duration_ns_cached()

    @property
    def audio(self) -> AudioSettings:
        return self.audio_engine.settings

    @property
    def repeat_mode(self) -> RepeatMode:
        return self.playlist.repeat

    @property
    def shuffle(self) -> bool:
        return self.playlist.shuffle

    @property
    def loop_points(self) -> LoopPoints:
        return self.audio_engine.loop

    @property
    def timer_state(self) -> SleepTimerState:
        return self.sleep_timer.snapshot()

    @property
    def theme_name(self) -> str:
        return self._theme_name

    @property
    def view_mode(self) -> ViewMode:
        return self._view_mode

    @property
    def visualizer_style(self) -> VisualizerStyle:
        return self._visualizer

    @property
    def show_art(self) -> bool:
        return self._show_art

    @property
    def command_history(self) -> Sequence[str]:
        return tuple(self.input_handler.history)

    # ------------------------------------------------------------------
    # Cover art & track-activation helpers
    # ------------------------------------------------------------------

    def _load_cover_for_track(self, track: Track | None) -> None:
        if track is None or not self._show_art:
            self._cover_path = track.path if track is not None else None
            self._cover_loaded_path = None
            if self._cover_bytes is not None:
                self._cover_bytes = None
                self._cover_version += 1
            return
        if self._cover_loaded_path == track.path:
            return
        self._cover_path = track.path
        self._cover_loaded_path = track.path
        try:
            raw, _mime = self.metadata_manager.get_cover_art(
                track.path, allow_gstreamer=False
            )
            new_bytes = raw if raw else None
        except Exception:
            new_bytes = None
        if new_bytes is not self._cover_bytes:
            self._cover_bytes = new_bytes
            self._cover_version += 1

    def _on_track_activated(self, track: Track, *, announce: bool = True) -> None:
        abs_p = os.path.abspath(track.path)
        try:
            track.play_count = self.session_store.increment_play_count(abs_p)
            self._play_counts[abs_p] = track.play_count
        except Exception:
            track.play_count += 1

        self._invalidate_duration_cache()
        self._load_cover_for_track(track)
        self._mark_dirty(playlist_changed=True)
        self._sync_mpris()
        self._sync_process_title()

        if announce and not self.is_tty:
            line = self.renderer.format_noninteractive_track(
                track, self.playlist.current_index, self.playlist.total
            )
            self.stream.write(line + "\n")
            flush = getattr(self.stream, "flush", None)
            if callable(flush):
                flush()

    def _start_current_track(self, *, start_ns: int = 0, paused: bool = False) -> bool:
        cur = self.playlist.current()
        if cur is None:
            self._invalidate_duration_cache()
            self.audio_engine.stop()
            self._mark_dirty(playlist_changed=True)
            return False
        self.audio_engine.loop.clear()
        self._invalidate_duration_cache()
        self.audio_engine.load_and_play(cur.path, start_ns=start_ns, paused=paused)
        self._on_track_activated(cur, announce=True)
        self._sync_tick_rate()
        return True

    # ------------------------------------------------------------------
    # AudioEngine callbacks
    # ------------------------------------------------------------------

    def _on_about_to_finish(self) -> str | None:
        # Respect track-based sleep timer: if 1 track remains, let EOS fire
        # instead of seamlessly preloading another track.
        if (
            self.sleep_timer.active
            and self.sleep_timer.mode == "tracks"
            and self.sleep_timer.state.remaining_tracks <= 1
        ):
            return None
        nxt = self.playlist.peek_next()
        return nxt.path if nxt is not None else None

    def _on_gapless_advance(self) -> None:
        if self._closed:
            return
        if self.sleep_timer.on_track_finished():
            self._trigger_sleep_timer()
            return

        expected = self.audio_engine.current_path
        track = self.playlist.commit_gapless_advance(expected_path=expected)
        self.audio_engine.loop.clear()
        self._invalidate_duration_cache()
        if track is not None:
            self._on_track_activated(track, announce=True)
        else:
            self._mark_dirty(playlist_changed=True)
        self._render_if_tty()
        self._sync_tick_rate()

    def _on_eos(self) -> None:
        if self._closed:
            return
        if self.sleep_timer.on_track_finished():
            self._trigger_sleep_timer()
            return

        nxt = self.playlist.advance()
        if nxt is not None:
            self._start_current_track()
            self._render_if_tty()
        else:
            self.quit()

    def _on_error(self, message: str, path: str) -> None:
        if self._closed:
            return
        self._invalidate_duration_cache()
        fname = os.path.basename(path) if path else ""
        detail = f"{message} ({fname})" if fname else message
        if self.is_tty:
            self.say(f"playback error: {detail}", "err")
        else:
            print(f"mp3play: {detail}", file=sys.stderr, flush=True)

        if self.audio_engine.error_limit_reached:
            self.say("too many consecutive errors — stopping", "err")
            self.quit()
            return

        nxt = self.playlist.advance()
        if nxt is not None:
            GLib.timeout_add(50, self._deferred_play_current)
        else:
            self.quit()

    def _deferred_play_current(self) -> bool:
        if not self._closed and self._running:
            self._start_current_track()
        return False

    def _on_tags(self, tags: dict[str, Any]) -> None:
        cur = self.playlist.current()
        if cur is None:
            return
        changed = self.metadata_manager.apply_live_tags(cur, tags)
        if changed:
            if cur.meta.has_cover and self._show_art and self._cover_bytes is None:
                self._cover_loaded_path = None
                self._load_cover_for_track(cur)
            self._mark_dirty(playlist_changed=True)
            self._sync_mpris()
            self._sync_process_title()

    def _on_state_change(self, status: PlaybackStatus) -> None:
        if status == PlaybackStatus.STOPPED:
            self._invalidate_duration_cache()
        self._mark_dirty()
        self._sync_mpris()
        self._sync_process_title()
        self._sync_tick_rate()

    def _on_seeked(self, position_ns: int) -> None:
        self._mark_dirty()
        if self.mpris is not None and getattr(self.mpris, "available", True):
            try:
                self.mpris.emit_seeked(position_ns)
            except Exception:
                pass
        self._sync_tick_rate()

    # ------------------------------------------------------------------
    # Sleep timer handling
    # ------------------------------------------------------------------

    def _trigger_sleep_timer(self) -> None:
        action = self.sleep_timer.action
        self._mark_dirty()
        if action == "quit":
            self.say("sleep timer expired — quitting", "info")
            self.quit()
        else:
            self.audio_engine.pause()
            # Restore pre-fade volume so resuming later isn't silent
            if self.audio_engine.settings.volume <= 0.01 and self.audio_engine.settings.pre_mute_volume > 0.0:
                self.audio_engine.set_volume(self.audio_engine.settings.pre_mute_volume)
            self.say("sleep timer expired — paused", "info")
            self._sync_tick_rate()

    def _poll_sleep_timer(self, now: float | None = None) -> None:
        if not self.sleep_timer.active:
            return
        event = self.sleep_timer.poll(now)
        if event == "fade":
            dur_ms = self.sleep_timer.fade_duration_ms(now)
            if dur_ms > 0:
                self.audio_engine.fade_to(0.0, duration_ms=dur_ms)
                self._mark_dirty()
                self._sync_tick_rate()
        elif event == "trigger":
            self._trigger_sleep_timer()

    # ------------------------------------------------------------------
    # Feedback & views (CommandContext)
    # ------------------------------------------------------------------

    def say(self, text: str, level: str = "info") -> None:
        self._message = StatusMessage(
            text=str(text),
            level=level,
            until=time.monotonic() + _DEFAULT_MSG_SECS,
        )
        self._mark_dirty()
        self._sync_tick_rate()

    def print_block(self, text: str) -> None:
        self.renderer.print_block(text)

    def _is_dashboard_tty(self) -> bool:
        return self.is_tty and self._view_mode == ViewMode.DASHBOARD

    def show_help(self) -> None:
        if self._is_dashboard_tty():
            self.input_handler.set_mode(PlayerMode.HELP, self)
            return
        self.print_block(self.renderer.render_help_block(self.registry.commands))

    def show_playlist(self) -> None:
        if self._is_dashboard_tty():
            self.input_handler.set_mode(PlayerMode.PLAYLIST, self)
            return
        items = self.playlist.get_window(0, self.playlist.total)
        self.print_block(
            self.renderer.render_playlist_block(items, self.playlist.current_index)
        )

    def show_status(self) -> None:
        snap = self.build_snapshot()
        if self._is_dashboard_tty():
            vol_pct = int(round(snap.audio.volume * 100))
            self.say(
                f"{snap.status.value} · {snap.track_index + 1}/{snap.total_tracks} · "
                f"vol {vol_pct}% · {snap.audio.speed:g}x · repeat {snap.repeat.value}",
                "info",
            )
            return
        self.print_block(self.renderer.render_status_block(snap))

    def show_track_info(self) -> None:
        cur = self.playlist.current()
        if cur is None:
            self.say("no active track", "info")
            return
        if self._is_dashboard_tty():
            m = cur.meta
            bits = [cur.display_label]
            if m.album:
                bits.append(m.album)
            if m.codec:
                bits.append(m.codec)
            if m.bitrate:
                bits.append(f"{m.bitrate}kbps")
            self.say(" · ".join(bits), "info")
            return
        cover = self._cover_bytes if self._cover_path == cur.path else None
        if cover is None and self._show_art:
            raw, _ = self.metadata_manager.get_cover_art(cur.path, allow_gstreamer=False)
            cover = raw if raw else None
        self.print_block(self.renderer.render_track_info_block(cur, cover))

    def show_history(self) -> None:
        hist = self.input_handler.history
        if not hist:
            self.say("command history is empty", "info")
            return
        if self._is_dashboard_tty():
            tail = " | ".join(hist[-5:])
            self.say(f"history ({len(hist)}): {tail}", "info")
            return
        lines = [f"{i + 1:3d}  {cmd}" for i, cmd in enumerate(hist[-30:])]
        self.print_block("Command History:\n" + "\n".join(lines))

    def clear_screen(self) -> None:
        self._message = StatusMessage()
        self._mark_dirty()
        if self.is_tty:
            if self._view_mode == ViewMode.DASHBOARD:
                self._render_if_tty(force=True)
            else:
                self.renderer.clear_inline()
                self.stream.write("\x1b[2J\x1b[H")
                flush = getattr(self.stream, "flush", None)
                if callable(flush):
                    flush()
                self._render_if_tty(force=True)

    # ------------------------------------------------------------------
    # Playback & navigation (CommandContext)
    # ------------------------------------------------------------------

    def next_track(self) -> None:
        nxt = self.playlist.advance()
        if nxt is not None:
            self._start_current_track()
            self.say(
                f"track {self.playlist.current_index + 1}/{self.playlist.total} · {nxt.display_title}",
                "ok",
            )
        else:
            self.say("end of playlist", "info")

    def prev_track(self) -> None:
        if self.position_ns > _PREV_RESTART_THRESHOLD_NS:
            self.seek_abs(0)
            return
        prev_idx = self.playlist.prev_index()
        if prev_idx is not None:
            tr = self.playlist.jump(prev_idx)
            self._start_current_track()
            self.say(
                f"track {self.playlist.current_index + 1}/{self.playlist.total} · {tr.display_title}",
                "ok",
            )
        else:
            self.seek_abs(0)

    def step_track(self, direction: int, count: int = 1) -> None:
        if self.playlist.is_empty:
            self.say("playlist is empty", "err")
            return
        old_pos = self.playlist.current_index
        new_pos, tr = self.playlist.step(direction, count)
        if tr is None:
            return
        if new_pos != old_pos or self.audio_engine.status == PlaybackStatus.STOPPED:
            self._start_current_track()
            self.say(
                f"track {new_pos + 1}/{self.playlist.total} · {tr.display_title}",
                "ok",
            )
        else:
            self.say(f"track {new_pos + 1}/{self.playlist.total}", "info")

    def jump_track(self, index: int) -> None:
        if self.playlist.is_empty:
            raise ValueError("playlist is empty")
        try:
            tr = self.playlist.jump(index)
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
        self._start_current_track()
        self.say(
            f"track {self.playlist.current_index + 1}/{self.playlist.total} · {tr.display_title}",
            "ok",
        )

    def toggle_pause(self, force: bool | None = None) -> None:
        if self.audio_engine.status == PlaybackStatus.STOPPED and not self.playlist.is_empty:
            if force is not True:
                self._start_current_track(paused=False)
                self.say("playing", "ok")
            return
        paused = self.audio_engine.toggle_pause(force)
        self.say("paused" if paused else "playing", "ok")

    def seek_abs(self, position_ns: int) -> None:
        target = self.audio_engine.seek(max(0, int(position_ns)))
        self.say(format_time(target), "ok")

    def seek_relative(self, delta_secs: float) -> None:
        cur = self.position_ns
        target = max(0, cur + round(float(delta_secs) * GST_SECOND))
        self.seek_abs(target)

    def search_track(self, query: str) -> None:
        idx = self.playlist.search_next(query, start_after_current=True)
        if idx is None:
            raise ValueError(f"no match: {query}")
        self.jump_track(idx)

    # ------------------------------------------------------------------
    # Audio DSP (CommandContext)
    # ------------------------------------------------------------------

    def set_volume(self, volume: float) -> None:
        v = self.audio_engine.set_volume(volume)
        self._sync_mpris()
        self.say(f"volume {int(round(v * 100))}%", "ok")

    def set_muted(self, muted: bool | None = None) -> None:
        is_muted = self.audio_engine.set_muted(muted)
        self._sync_mpris()
        if is_muted:
            self.say("muted", "ok")
        else:
            pct = int(round(self.audio_engine.settings.volume * 100))
            self.say(f"unmuted ({pct}%)", "ok")

    def set_speed(self, speed: float) -> None:
        s = self.audio_engine.set_speed(speed)
        self._sync_mpris()
        self.say(f"speed {s:g}x", "ok")

    def set_balance(self, balance: float) -> None:
        b = self.audio_engine.set_balance(balance)
        self.say(f"balance {_format_balance_label(b)}", "ok")

    def set_replay_gain(self, enabled: bool | None = None) -> None:
        want = (not self.audio_engine.settings.replay_gain) if enabled is None else bool(enabled)
        res = self.audio_engine.set_replay_gain(want)
        self.say(f"replaygain {'on' if res else 'off'}", "ok")

    # ------------------------------------------------------------------
    # Equalizer (CommandContext)
    # ------------------------------------------------------------------

    def open_eq(self) -> None:
        if self._is_dashboard_tty():
            self.input_handler.set_mode(PlayerMode.EQ, self)
            return
        self.show_eq()

    def show_eq(self) -> None:
        if self._is_dashboard_tty():
            st = "on" if self.audio_engine.settings.eq_enabled else "off"
            self.say(f"EQ: {self.audio_engine.settings.eq_preset} ({st})", "info")
            return
        self.print_block(self.renderer.render_eq_block(self.audio_engine.settings))

    def set_eq_enabled(self, enabled: bool | None = None) -> None:
        want = (not self.audio_engine.settings.eq_enabled) if enabled is None else bool(enabled)
        res = self.audio_engine.set_eq_enabled(want)
        self.say(f"EQ {'on' if res else 'off'} ({self.audio_engine.settings.eq_preset})", "ok")

    def set_eq_preset(self, preset_name: str) -> None:
        preset = self.audio_engine.apply_eq_preset(preset_name)
        if not self.audio_engine.settings.eq_enabled:
            self.audio_engine.set_eq_enabled(True)
        self.say(f"EQ preset: {preset.name}", "ok")

    def set_eq_band(self, band_index: int, gain_db: float) -> None:
        val = self.audio_engine.set_eq_band(band_index, gain_db)
        lbl = EQ_BAND_LABELS[band_index] if 0 <= band_index < len(EQ_BAND_LABELS) else str(band_index)
        self.say(f"EQ {lbl}: {val:+.1f} dB", "ok")

    def reset_eq(self) -> None:
        self.audio_engine.reset_eq()
        self.say("EQ reset (flat)", "ok")

    def get_eq_preset_names(self) -> Sequence[str]:
        return tuple(BUILTIN_EQ_PRESETS.keys())

    # ------------------------------------------------------------------
    # Repeat, shuffle, A-B loop (CommandContext)
    # ------------------------------------------------------------------

    def set_shuffle(self, value: bool | None = None) -> None:
        res = self.playlist.set_shuffle(value)
        self._mark_dirty(playlist_changed=True)
        self._sync_mpris()
        self.say(f"shuffle {'on' if res else 'off'}", "ok")

    def set_repeat(self, mode: RepeatMode) -> None:
        res = self.playlist.set_repeat(mode)
        self._mark_dirty()
        self._sync_mpris()
        self.say(f"repeat {res.value}", "ok")

    def set_loop_a(self, position_ns: int | None = None) -> None:
        pos = self.position_ns if position_ns is None else max(0, int(position_ns))
        self.audio_engine.loop.set_a(pos)
        self._mark_dirty()
        self._sync_tick_rate()
        self.say(f"A-B loop A = {format_time(self.audio_engine.loop.start_ns)}", "ok")

    def set_loop_b(self, position_ns: int | None = None) -> None:
        pos = self.position_ns if position_ns is None else max(0, int(position_ns))
        self.audio_engine.loop.set_b(pos)
        self._mark_dirty()
        self._sync_tick_rate()
        lp = self.audio_engine.loop
        if lp.active:
            self.say(
                f"A-B loop {format_time(lp.start_ns)} → {format_time(lp.end_ns)}",
                "ok",
            )
        else:
            self.say(f"A-B loop B = {format_time(lp.end_ns)}", "ok")

    def clear_loop(self) -> None:
        self.audio_engine.loop.clear()
        self._mark_dirty()
        self._sync_tick_rate()
        self.say("A-B loop cleared", "ok")

    # ------------------------------------------------------------------
    # Up-next queue (CommandContext)
    # ------------------------------------------------------------------

    def queue_add(self, track_indices: list[int]) -> None:
        added: list[Track] = []
        for idx in track_indices:
            try:
                added.append(self.playlist.enqueue(idx))
            except IndexError as exc:
                raise ValueError(str(exc)) from exc
        if added:
            self._mark_dirty(playlist_changed=True)
        if len(added) == 1:
            self.say(f"queued: {added[0].display_title} (Q:{self.playlist.queue_len})", "ok")
        elif added:
            self.say(f"queued {len(added)} tracks (Q:{self.playlist.queue_len})", "ok")

    def queue_list(self) -> None:
        queued = self.playlist.queued_tracks()
        if not queued:
            self.say("up-next queue is empty", "info")
            return
        if self._is_dashboard_tty():
            preview = ", ".join(t.display_title for t in queued[:3])
            more = f" (+{len(queued) - 3})" if len(queued) > 3 else ""
            self.say(f"queue ({len(queued)}): {preview}{more}", "info")
            return
        lines = [f"  {i + 1}. {tr.display_label}" for i, tr in enumerate(queued)]
        self.print_block("Up-Next Queue:\n" + "\n".join(lines))

    def queue_clear(self) -> None:
        n = self.playlist.clear_queue()
        self._mark_dirty(playlist_changed=True)
        self.say(f"cleared {n} queued track(s)", "ok")

    def queue_remove(self, queue_pos: int) -> None:
        try:
            removed = self.playlist.dequeue(queue_pos)
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
        self._mark_dirty(playlist_changed=True)
        self.say(f"dequeued: {removed.display_title}", "ok")

    # ------------------------------------------------------------------
    # Bookmarks & favorites (CommandContext)
    # ------------------------------------------------------------------

    def bookmark_save(self, name: str, note: str = "") -> None:
        cur = self.playlist.current()
        if cur is None:
            raise ValueError("no active track to bookmark")
        pos = self.position_ns
        bm_name = name.strip() or f"{cur.stem}@{format_time(pos)}"
        bm = Bookmark(
            name=bm_name,
            track_path=os.path.abspath(cur.path),
            position_ns=pos,
            note=note.strip(),
        )
        self._bookmarks[bm_name] = bm
        self.session_store.add_bookmark(bm)
        self._mark_dirty(completion_changed=True)
        self.say(f"bookmark '{bm_name}' @ {format_time(pos)}", "ok")

    def bookmark_load(self, name: str) -> None:
        key = name.strip()
        bm = self._bookmarks.get(key)
        if bm is None:
            # Case-insensitive fallback
            low = key.lower()
            for k, v in self._bookmarks.items():
                if k.lower() == low:
                    bm = v
                    break
        if bm is None:
            raise ValueError(f"unknown bookmark: {name}")

        target_norm = os.path.abspath(bm.track_path)
        found_idx: int | None = None
        for order_i, tr, _ in self.playlist.get_window(0, self.playlist.total):
            if os.path.abspath(tr.path) == target_norm:
                found_idx = order_i
                break

        if found_idx is None:
            if not os.path.isfile(target_norm):
                raise ValueError(f"bookmarked file not found: {bm.track_path}")
            added = self.playlist.add_tracks([Track(path=target_norm)])
            if added:
                found_idx = self.playlist.total - 1
                self._mark_dirty(playlist_changed=True)

        if found_idx is None:
            raise ValueError(f"cannot locate bookmarked track: {bm.track_path}")

        self.playlist.jump(found_idx)
        self._start_current_track(start_ns=bm.position_ns)
        self.say(f"loaded '{bm.name}' @ {format_time(bm.position_ns)}", "ok")

    def bookmark_delete(self, name: str) -> None:
        key = name.strip()
        if key not in self._bookmarks:
            raise ValueError(f"unknown bookmark: {name}")
        del self._bookmarks[key]
        self.session_store.remove_bookmark(key)
        self._mark_dirty(completion_changed=True)
        self.say(f"deleted bookmark '{key}'", "ok")

    def bookmark_list(self) -> None:
        bms = list(self._bookmarks.values())
        if not bms:
            self.say("no bookmarks saved", "info")
            return
        if self._is_dashboard_tty():
            names = ", ".join(b.name for b in bms[:5])
            more = f" (+{len(bms) - 5})" if len(bms) > 5 else ""
            self.say(f"bookmarks ({len(bms)}): {names}{more}", "info")
            return
        self.print_block(self.renderer.render_bookmarks_block(bms))

    def get_bookmark_names(self) -> Sequence[str]:
        return tuple(sorted(self._bookmarks.keys()))

    def toggle_favorite(self, track_index: int | None = None) -> None:
        if self.playlist.is_empty:
            raise ValueError("playlist is empty")
        idx = self.playlist.current_index if track_index is None else int(track_index)
        items = self.playlist.get_window(idx, 1)
        if not items:
            raise ValueError(f"track index out of range: {idx + 1}")
        tr = items[0][1]
        abs_p = os.path.abspath(tr.path)
        is_fav = self.session_store.toggle_favorite(abs_p)
        tr.favorite = is_fav
        if is_fav:
            self._favorites.add(abs_p)
        else:
            self._favorites.discard(abs_p)
        self._mark_dirty(playlist_changed=True)
        self.say(f"{'★ favorited' if is_fav else '☆ unfavorited'}: {tr.display_title}", "ok")

    def list_favorites(self) -> None:
        items = [(i, tr, q) for i, tr, q in self.playlist.get_window(0, self.playlist.total) if tr.favorite]
        if not items:
            self.say("no favorite tracks in playlist", "info")
            return
        if self._is_dashboard_tty():
            self.say(f"{len(items)} favorite track(s)", "info")
            return
        self.print_block(self.renderer.render_playlist_block(items, self.playlist.current_index))

    def filter_favorites(self) -> None:
        count = self.playlist.filter_favorites()
        self._mark_dirty(playlist_changed=True)
        if count == 0:
            self.playlist.clear_filter()
            self.say("no favorite tracks — filter cleared", "warn")
            return
        self.say(f"showing {count} favorite track(s) (filter clear to reset)", "ok")

    # ------------------------------------------------------------------
    # Playlist management (CommandContext)
    # ------------------------------------------------------------------

    def sort_playlist(self, key: SortKey, reverse: bool = False) -> None:
        self.playlist.sort(key, reverse=reverse)
        self._mark_dirty(playlist_changed=True)
        direction = " desc" if reverse else ""
        self.say(f"sorted by {key.value}{direction}", "ok")

    def set_filter(self, query: str) -> None:
        q = query.strip()
        if not q:
            total = self.playlist.clear_filter()
            self._mark_dirty(playlist_changed=True)
            self.say(f"filter cleared ({total} tracks)", "ok")
            return
        count = self.playlist.apply_filter(q)
        self._mark_dirty(playlist_changed=True)
        if count == 0:
            self.playlist.clear_filter()
            raise ValueError(f"no tracks match filter: {q}")
        self.say(f"filtered '{q}': {count} track(s)", "ok")

    def add_paths(self, paths: list[str], recursive: bool = False) -> None:
        local_paths: list[str] = []
        spotify_urls: list[str] = []
        for raw in paths:
            low = raw.strip().lower()
            if low.startswith(("http://", "https://", "spotify:")) and _is_spotify_url(raw):
                spotify_urls.append(raw)
            else:
                local_paths.append(raw)

        added: list[Track] = []
        warns: list[str] = []
        if local_paths:
            added = self.playlist.add_paths(
                local_paths,
                recursive=recursive,
                exts=self.config.supported_exts,
                warn_cb=warns.append,
            )
            favs = self._favorites
            counts = self._play_counts
            if favs or counts:
                for tr in added:
                    abs_p = os.path.abspath(tr.path)
                    if favs:
                        tr.favorite = abs_p in favs
                    if counts:
                        tr.play_count = counts.get(abs_p, 0)
            if added:
                self._mark_dirty(playlist_changed=True)
                self.metadata_manager.hydrate_tracks(added)
                if self._discover_async_enabled:
                    self._discover_tracks_async(added)

        if spotify_urls:
            started = self.start_spotify_import(spotify_urls, action="add")
            if added and not started:
                self.say(f"added {len(added)} local track(s) (Spotify import busy)", "warn")
            elif added:
                self.say(
                    f"added {len(added)} track(s); importing {len(spotify_urls)} Spotify link(s)…",
                    "ok",
                )
            return

        if not added:
            msg = warns[0] if warns else "no audio files found"
            raise ValueError(msg)
        self.say(f"added {len(added)} track(s) (total {self.playlist.total})", "ok")

    def remove_track(self, track_index: int | None = None) -> None:
        if self.playlist.is_empty:
            raise ValueError("playlist is empty")
        idx = self.playlist.current_index if track_index is None else int(track_index)
        removing_current = idx == self.playlist.current_index
        try:
            removed = self.playlist.remove_at(idx)
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
        self._mark_dirty(playlist_changed=True)
        if removing_current:
            self._invalidate_duration_cache()
            if self.playlist.is_empty:
                self.audio_engine.stop()
            else:
                self._start_current_track()
        self.say(f"removed: {removed.display_title}", "ok")

    def dedupe_playlist(self) -> None:
        removed = self.playlist.deduplicate()
        if removed:
            self._mark_dirty(playlist_changed=True)
            self.say(f"removed {removed} duplicate track(s)", "ok")
        else:
            self.say("no duplicates found", "info")

    def export_playlist(self, path: str) -> None:
        from .playlist import export_m3u8, export_pls

        tracks = [tr for _, tr, _ in self.playlist.get_window(0, self.playlist.total)]
        if path.lower().endswith(".pls"):
            n = export_pls(path, tracks)
        else:
            n = export_m3u8(path, tracks)
        self.say(f"exported {n} track(s) -> {path}", "ok")

    # ------------------------------------------------------------------
    # Sleep timer (CommandContext)
    # ------------------------------------------------------------------

    def set_sleep_timer_time(self, seconds: float, action: str = "pause") -> None:
        self.sleep_timer.start_seconds(seconds, action=action)
        self._mark_dirty()
        self._sync_tick_rate()
        self.say(f"sleep timer: {self.sleep_timer.format_remaining()} ({action})", "ok")

    def set_sleep_timer_tracks(self, count: int, action: str = "pause") -> None:
        self.sleep_timer.start_tracks(count, action=action)
        self._mark_dirty()
        self.say(f"sleep timer: {self.sleep_timer.format_remaining()} ({action})", "ok")

    def cancel_sleep_timer(self) -> None:
        self.sleep_timer.cancel()
        self.audio_engine.cancel_fade()
        self._mark_dirty()
        self._sync_tick_rate()
        self.say("sleep timer cancelled", "ok")

    def show_sleep_timer(self) -> None:
        if not self.sleep_timer.active:
            self.say("sleep timer: off", "info")
        else:
            self.say(
                f"sleep timer: {self.sleep_timer.format_remaining()} remaining ({self.sleep_timer.action})",
                "info",
            )

    # ------------------------------------------------------------------
    # UI preferences (CommandContext)
    # ------------------------------------------------------------------

    def set_theme(self, name: str) -> None:
        key = name.strip().lower().replace("_", "-").replace(" ", "-")
        if key not in THEMES:
            raise ValueError(f"unknown theme: {name}")
        self._theme_name = key
        self.renderer.set_theme(key)
        self._mark_dirty()
        self.say(f"theme: {key}", "ok")

    def next_theme(self) -> None:
        names = list_themes()
        idx = names.index(self._theme_name) if self._theme_name in names else -1
        nxt = names[(idx + 1) % len(names)]
        self.set_theme(nxt)

    def set_view_mode(self, mode: ViewMode) -> None:
        self._view_mode = mode
        if mode == ViewMode.COMPACT and self.input_handler.mode in (
            PlayerMode.PLAYLIST,
            PlayerMode.EQ,
            PlayerMode.HELP,
        ):
            self.input_handler.set_mode(PlayerMode.NORMAL, self)
        self._mark_dirty()
        self._sync_tick_rate()
        self.say(f"view: {mode.value}", "ok")

    def set_visualizer(self, style: VisualizerStyle) -> None:
        self._visualizer = style
        self._mark_dirty()
        self._sync_tick_rate()
        self.say(f"visualizer: {style.value}", "ok")

    def set_show_art(self, enabled: bool | None = None) -> None:
        self._show_art = (not self._show_art) if enabled is None else bool(enabled)
        if self._show_art:
            self._cover_loaded_path = None
            self._load_cover_for_track(self.playlist.current())
        else:
            self._cover_loaded_path = None
            if self._cover_bytes is not None:
                self._cover_bytes = None
                self._cover_version += 1
        self._mark_dirty()
        self.say(f"album art {'on' if self._show_art else 'off'}", "ok")

    # ------------------------------------------------------------------
    # Spotify import (NORMAL commands + MENU paste modal)
    # ------------------------------------------------------------------

    @property
    def music_dir(self) -> str:
        with self._spotify_lock:
            return self._music_dir

    @property
    def spotify_download_missing(self) -> bool:
        with self._spotify_lock:
            return self._spotify_download_missing

    @property
    def download_workers(self) -> int:
        with self._spotify_lock:
            return self._download_workers

    @download_workers.setter
    def download_workers(self, value: int) -> None:
        clamped = _clamp_download_workers(value, fallback=self._download_workers)
        with self._spotify_lock:
            self._download_workers = clamped
            self.config.download_workers = clamped
        try:
            self.config_manager.save(self.config)
        except Exception:
            pass

    @property
    def download_format(self) -> str:
        with self._spotify_lock:
            return (
                (self.config.download_format or DEFAULT_DOWNLOAD_FORMAT)
                .strip()
                .lstrip(".")
                .lower()
                or DEFAULT_DOWNLOAD_FORMAT
            )

    @download_format.setter
    def download_format(self, value: str) -> None:
        clean = _normalize_download_format(value)
        with self._spotify_lock:
            self.config.download_format = clean
            self._format_spotify_mode_display()
            self._publish_spotify_state_locked()
        self._save_config_quiet()
        self._mark_dirty()

    @property
    def download_quality(self) -> str:
        with self._spotify_lock:
            return str(self.config.download_quality or DEFAULT_DOWNLOAD_QUALITY).strip() or DEFAULT_DOWNLOAD_QUALITY

    @download_quality.setter
    def download_quality(self, value: str) -> None:
        clean = _normalize_download_quality(value)
        with self._spotify_lock:
            self.config.download_quality = clean
            self._format_spotify_mode_display()
            self._publish_spotify_state_locked()
        self._save_config_quiet()
        self._mark_dirty()

    @property
    def spotify_import_phase(self) -> str:
        with self._spotify_lock:
            return self._spotify_phase

    @property
    def spotify_preview_count(self) -> int:
        with self._spotify_lock:
            return len(self._spotify_preview)

    @property
    def spotify_failed_count(self) -> int:
        with self._spotify_lock:
            res = self._spotify_import_result
            if res is not None and getattr(res, "failures", None):
                return len(res.failures)
            prev = self._spotify_last_failed_result
            if prev is not None and getattr(prev, "failures", None):
                return len(prev.failures)
            return 0

    @staticmethod
    def _compute_music_dir_display(path: str) -> str:
        home = _get_home_abs()
        if path == home:
            return "~"
        if path.startswith(home + os.sep):
            return "~" + path[len(home) :]
        return path

    def _compute_spotify_mode_display(self) -> str:
        if not self._spotify_download_missing:
            return "local-only"
        fmt = (
            (self.config.download_format or DEFAULT_DOWNLOAD_FORMAT).strip().lower()
            or DEFAULT_DOWNLOAD_FORMAT
        )
        qual = str(self.config.download_quality or DEFAULT_DOWNLOAD_QUALITY).strip()
        if fmt == "flac":
            return "flac"
        if qual in {"128", "192", "256", "320"}:
            return f"{fmt} {qual}k"
        if qual == "0":
            return f"{fmt} best"
        return fmt

    def _format_music_dir_display(self) -> str:
        return self._compute_music_dir_display(self._music_dir)

    def _format_spotify_mode_display(self) -> str:
        key = (
            self._spotify_download_missing,
            str(self.config.download_format or ""),
            str(self.config.download_quality or ""),
        )
        if key != self._spotify_mode_cache_key:
            self._spotify_mode_cache_key = key
            self._spotify_mode_display = self._compute_spotify_mode_display()
        return self._spotify_mode_display

    def _publish_spotify_state_locked(self) -> None:
        """Atomically publish an immutable Spotify UI state tuple (caller holds ``_spotify_lock``)."""
        self._spotify_version += 1
        self._spotify_ui_state = (
            self._spotify_phase,
            self._spotify_progress_text,
            self._spotify_overall_percent,
            self._spotify_active_downloads,
            self._spotify_error,
            self._spotify_summary,
            self._spotify_preview,
            self._spotify_music_dir_display,
            self._spotify_mode_display,
        )

    def _cancel_spotify_progress_timer(self) -> None:
        tid = self._spotify_progress_timer_id
        if tid is not None:
            self._spotify_progress_timer_id = None
            self._safe_remove_source(tid)

    @staticmethod
    def _build_spotify_preview(
        result: ImportResult | None,
    ) -> tuple[tuple[str, str, str], ...]:
        if result is None:
            return ()
        if result.items:
            return tuple(
                (entry.status, entry.track.display_label, entry.detail)
                for entry in result.items
            )
        rows: list[tuple[str, str, str]] = []
        for path in result.paths:
            label = os.path.splitext(os.path.basename(path))[0] or path
            rows.append(("existing", label, ""))
        for track in result.missing:
            rows.append(("missing", track.display_label, "not in library"))
        for failure in result.failures:
            detail = getattr(failure, "actionable_summary", None) or failure.reason
            rows.append(("failed", failure.track.display_label, detail))
        return tuple(rows)

    @staticmethod
    def _format_spotify_summary(result: ImportResult) -> str:
        playable = len(result.paths)
        bits: list[str] = []
        if result.downloaded:
            bits.append(f"{result.downloaded} downloaded")
        if result.existing:
            bits.append(f"{result.existing} existing")
        if result.missing:
            bits.append(f"{len(result.missing)} missing")
        if result.failures:
            bits.append(f"{len(result.failures)} failed")
        detail = f" ({', '.join(bits)})" if bits else ""
        return f"{playable} track(s) ready{detail}"

    def _set_spotify_status(self, text: str, level: str = "info") -> None:
        self._message = StatusMessage(
            text=str(text),
            level=level,
            until=time.monotonic() + 3600.0,
        )
        self._mark_dirty()

    def clear_spotify_error(self) -> None:
        with self._spotify_lock:
            if self._spotify_error:
                self._spotify_error = ""
                self._publish_spotify_state_locked()
        self._mark_dirty()

    @staticmethod
    def read_clipboard() -> str | None:
        """Read text from the Linux system clipboard (Wayland/X11) if available."""
        import shutil
        import subprocess

        candidates: tuple[tuple[str, ...], ...] = (
            ("wl-paste", "--no-newline"),
            ("xclip", "-o", "-selection", "clipboard"),
            ("xsel", "-ob"),
        )
        for cmd in candidates:
            if shutil.which(cmd[0]) is None:
                continue
            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        return None

    def open_spotify(self) -> None:
        """Open interactive Spotify import modal (or show status in non-TTY)."""
        if self.is_tty:
            self.input_handler.set_mode(PlayerMode.SPOTIFY, self)
            return
        self.show_spotify_status()

    def spotify_import(self, url: str, mode: str = "prompt") -> None:
        """Import a Spotify URL from NORMAL commands in prompt/add/replace mode."""
        action = mode.strip().lower()
        if action not in ("prompt", "add", "replace"):
            raise ValueError(f"invalid Spotify import mode: {mode}")
        if _parse_spotify_url(url) is None:
            raise ValueError("not a valid Spotify track, album, or playlist link")
        if action == "prompt" and self.is_tty and self.input_handler.mode != PlayerMode.SPOTIFY:
            self.input_handler.set_mode(PlayerMode.SPOTIFY, self)
        self.start_spotify_import(url, action=action)

    def _save_config_quiet(self) -> None:
        try:
            self.config_manager.save(self.config)
        except Exception:
            pass

    @staticmethod
    def _mask_secret(value: str) -> str:
        s = value.strip()
        if not s:
            return ""
        if len(s) <= 6:
            return "*" * len(s)
        return f"{s[:4]}…{s[-2:]}"

    def _auth_status_summary(self) -> dict[str, Any]:
        env_browser = os.environ.get("MP3PLAY_COOKIES_FROM_BROWSER", "").strip()
        cfg_browser = str(getattr(self.config, "ytdlp_cookies_from_browser", "") or "").strip()
        env_cookies = os.environ.get("MP3PLAY_COOKIES", "").strip()
        cfg_cookies = str(getattr(self.config, "ytdlp_cookies_file", "") or "").strip()

        yt_browser = env_browser or cfg_browser
        yt_browser_src = "env" if env_browser else ("config" if cfg_browser else "")
        yt_cookies = env_cookies or cfg_cookies
        yt_cookies_src = "env" if env_cookies else ("config" if cfg_cookies else "")
        yt_cookies_expanded = os.path.expanduser(yt_cookies) if yt_cookies else ""
        yt_cookies_exists = bool(yt_cookies_expanded and os.path.isfile(yt_cookies_expanded))

        env_cid = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
        env_csec = os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()
        cfg_cid = str(getattr(self.config, "spotify_client_id", "") or "").strip()
        cfg_csec = str(getattr(self.config, "spotify_client_secret", "") or "").strip()

        sp_cid = env_cid or cfg_cid
        sp_csec = env_csec or cfg_csec
        sp_src = (
            "env"
            if (env_cid and env_csec)
            else ("config" if (cfg_cid and cfg_csec) else "")
        )
        sp_ok = bool(sp_cid and sp_csec)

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
            flag = "ok" if yt_cookies_exists else "missing!"
            yt_parts.append(f"file:{yt_cookies} ({yt_cookies_src}, {flag})")
        yt_label = ", ".join(yt_parts) if yt_parts else "unauthenticated"

        if sp_ok:
            sp_label = f"Web API ({self._mask_secret(sp_cid)}, {sp_src or 'mixed'})"
        elif sp_cid or sp_csec:
            sp_label = "incomplete (need both client_id and client_secret)"
        else:
            sp_label = "public embed (unauthenticated)"

        return {
            "yt_authenticated": bool(yt_browser or yt_cookies_exists),
            "yt_label": yt_label,
            "yt_browser": yt_browser,
            "yt_cookies": yt_cookies,
            "yt_cookies_exists": yt_cookies_exists,
            "sp_authenticated": sp_ok,
            "sp_label": sp_label,
            "workers": self._download_workers,
            "config_path": str(self.xdg_paths.config_file),
        }

    def show_auth_status(self) -> None:
        """Display YouTube (yt-dlp) and Spotify Web API authentication status."""
        info = self._auth_status_summary()
        workers = info["workers"]
        worker_warn = " ⚠ high" if workers > 8 else ""
        if self._is_dashboard_tty():
            self.say(
                f"Auth · YT: {info['yt_label']} · Spotify: {info['sp_label']} · "
                f"workers: {workers}{worker_warn}",
                "ok" if info["yt_authenticated"] else "info",
            )
            return
        lines = [
            "Authentication Status:",
            f"  youtube    : {info['yt_label']}",
            f"  spotify    : {info['sp_label']}",
            f"  workers    : {workers}{worker_warn}",
            f"  config     : {info['config_path']}",
            "  commands   : auth browser <firefox|chrome|...> | auth cookies <file> | auth spotify <id> <secret> | auth clear [target]",
        ]
        self.print_block("\n".join(lines))

    _SUPPORTED_COOKIE_BROWSERS = frozenset(
        ("brave", "chrome", "chromium", "edge", "firefox", "opera", "safari", "vivaldi", "whale")
    )

    def set_youtube_auth_browser(self, browser: str | None) -> None:
        """Persist yt-dlp browser cookie source (e.g. 'firefox' or 'chrome:Profile 2')."""
        raw = str(browser or "").strip()
        if not raw or raw.lower() in ("off", "none", "clear"):
            with self._spotify_lock:
                self.config.ytdlp_cookies_from_browser = ""
            self._save_config_quiet()
            self.say("YouTube browser cookie auth cleared and saved", "ok")
            return
        from .downloader import (
            chromium_browser_data_dir,
            list_chromium_profiles,
            resolve_browser_cookie_spec,
        )

        normalized, (base_browser, prof, _kr, _ct), note = resolve_browser_cookie_spec(
            raw
        )
        if prof and not note:
            data_dir = chromium_browser_data_dir(base_browser)
            if data_dir and os.path.isdir(data_dir):
                expanded = os.path.expanduser(prof)
                if not os.path.isdir(expanded) and not os.path.isdir(
                    os.path.join(data_dir, prof)
                ):
                    avail = list_chromium_profiles(base_browser)
                    if avail:
                        choices = ", ".join(
                            f"{f} ({d})" if d else f for f, d in avail
                        )
                        raise ValueError(
                            f"{base_browser} profile '{prof}' not found "
                            f"(available: {choices})"
                        )
        with self._spotify_lock:
            self.config.ytdlp_cookies_from_browser = normalized
        self._save_config_quiet()
        suffix = f" — {note}" if note else ""
        self.say(
            f"YouTube auth persisted: browser cookies ({normalized}){suffix}",
            "ok",
        )

    def set_youtube_auth_cookies(self, path: str | None) -> None:
        """Persist yt-dlp Netscape cookies.txt file path."""
        raw = str(path or "").strip()
        if not raw or raw.lower() in ("off", "none", "clear"):
            with self._spotify_lock:
                self.config.ytdlp_cookies_file = ""
            self._save_config_quiet()
            self.say("YouTube cookie file auth cleared and saved", "ok")
            return
        expanded = os.path.abspath(os.path.expanduser(raw))
        if not os.path.isfile(expanded):
            raise ValueError(f"cookie file not found: {expanded}")
        with self._spotify_lock:
            self.config.ytdlp_cookies_file = expanded
        self._save_config_quiet()
        self.say(f"YouTube auth persisted: cookies file ({expanded})", "ok")

    def set_spotify_auth(self, client_id: str, client_secret: str) -> None:
        """Persist Spotify Web API client_id and client_secret to config (0o600)."""
        cid = str(client_id or "").strip()
        csec = str(client_secret or "").strip()
        if not cid or not csec:
            raise ValueError("usage: auth spotify <client_id> <client_secret>")
        with self._spotify_lock:
            self.config.spotify_client_id = cid
            self.config.spotify_client_secret = csec
        self._save_config_quiet()
        self.say(
            f"Spotify Web API auth persisted ({self._mask_secret(cid)})",
            "ok",
        )

    def clear_auth(self, target: str = "all") -> None:
        """Clear and persist YouTube and/or Spotify authentication settings."""
        kind = str(target or "all").strip().lower()
        if kind not in ("all", "youtube", "yt", "browser", "cookies", "spotify", "sp"):
            raise ValueError("usage: auth clear [all|youtube|browser|cookies|spotify]")
        with self._spotify_lock:
            if kind in ("all", "youtube", "yt", "browser"):
                self.config.ytdlp_cookies_from_browser = ""
            if kind in ("all", "youtube", "yt", "cookies"):
                self.config.ytdlp_cookies_file = ""
            if kind in ("all", "spotify", "sp"):
                self.config.spotify_client_id = ""
                self.config.spotify_client_secret = ""
        self._save_config_quiet()
        label = {"yt": "youtube", "sp": "spotify"}.get(kind, kind)
        self.say(f"Cleared and saved {label} auth settings", "ok")

    def show_spotify_status(self) -> None:
        """Display Spotify importer state, library path, auth, and download settings."""
        with self._spotify_lock:
            phase = self._spotify_phase
            progress = self._spotify_progress_text
            summary = self._spotify_summary
            music_disp = self._format_music_dir_display()
            mode_disp = self._format_spotify_mode_display()
            dl_enabled = self._spotify_download_missing
            workers = self._download_workers
        auth_info = self._auth_status_summary()
        resolver_label = "Web API" if auth_info["sp_authenticated"] else "public embed"
        yt_auth_label = auth_info["yt_label"]
        if phase == "working":
            state_label = f"importing ({progress or 'working…'})"
        elif phase == "choice":
            state_label = f"ready ({summary})"
        else:
            state_label = "idle"
        if self._is_dashboard_tty():
            self.say(
                f"Spotify: {state_label} · dir {music_disp} · {mode_disp} · "
                f"workers {workers} · {resolver_label} · YT auth: {yt_auth_label}",
                "info",
            )
            return
        lines = [
            "Spotify Import:",
            f"  state      : {state_label}",
            f"  music_dir  : {music_disp}",
            f"  downloads  : {'enabled (' + mode_disp + ')' if dl_enabled else 'disabled (local-only)'}",
            f"  workers    : {workers}",
            f"  metadata   : {resolver_label}",
            f"  yt auth    : {yt_auth_label}",
        ]
        self.print_block("\n".join(lines))

    def set_spotify_workers(self, workers: int | None = None) -> None:
        """Show or update parallel download worker concurrency (1..MAX_DOWNLOAD_WORKERS)."""
        if workers is None:
            self.say(
                f"Spotify download workers: {self.download_workers} (1-{MAX_DOWNLOAD_WORKERS})",
                "info",
            )
            return
        if isinstance(workers, bool):
            raise ValueError(f"download workers must be an integer (1-{MAX_DOWNLOAD_WORKERS})")
        try:
            raw = int(workers)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"download workers must be an integer (1-{MAX_DOWNLOAD_WORKERS})"
            ) from exc
        if raw < 1:
            raise ValueError(f"download workers must be at least 1 (1-{MAX_DOWNLOAD_WORKERS})")
        self.download_workers = raw
        self.say(f"Spotify download workers: {self.download_workers}", "ok")

    def set_spotify_format(
        self, fmt: str | None = None, quality: str | None = None
    ) -> None:
        """Show or persist Spotify download audio format (and optional quality)."""
        if fmt is None:
            cur_fmt = self.download_format
            cur_qual = _format_quality_label(self.download_quality)
            avail = ", ".join(DOWNLOAD_FORMATS)
            if cur_fmt == "flac":
                self.say(
                    f"Spotify download format: flac (lossless; available: {avail})",
                    "info",
                )
            else:
                self.say(
                    f"Spotify download format: {cur_fmt} ({cur_qual}; available: {avail})",
                    "info",
                )
            return
        clean_fmt = _normalize_download_format(fmt)
        clean_qual = (
            _normalize_download_quality(quality) if quality is not None else None
        )
        with self._spotify_lock:
            self.config.download_format = clean_fmt
            if clean_qual is not None:
                self.config.download_quality = clean_qual
            cur_qual = _format_quality_label(self.config.download_quality)
            self._format_spotify_mode_display()
            self._publish_spotify_state_locked()
        self._save_config_quiet()
        self._mark_dirty()
        if clean_fmt == "flac":
            self.say("Spotify download format: flac (lossless) — saved", "ok")
        else:
            self.say(
                f"Spotify download format: {clean_fmt} ({cur_qual}) — saved",
                "ok",
            )

    def set_spotify_quality(self, quality: str | None = None) -> None:
        """Show or persist Spotify download audio quality/bitrate."""
        if quality is None:
            cur_fmt = self.download_format
            cur_qual = _format_quality_label(self.download_quality)
            self.say(
                f"Spotify download quality: {cur_qual} (format: {cur_fmt}; available: 128, 192, 256, 320, best)",
                "info",
            )
            return
        clean_qual = _normalize_download_quality(quality)
        with self._spotify_lock:
            self.config.download_quality = clean_qual
            cur_fmt = (
                (self.config.download_format or DEFAULT_DOWNLOAD_FORMAT)
                .strip()
                .lstrip(".")
                .lower()
                or DEFAULT_DOWNLOAD_FORMAT
            )
            self._format_spotify_mode_display()
            self._publish_spotify_state_locked()
        self._save_config_quiet()
        self._mark_dirty()
        q_label = _format_quality_label(clean_qual)
        if cur_fmt == "flac":
            self.say(
                f"Spotify download quality: {q_label} (saved; flac is always lossless)",
                "ok",
            )
        else:
            self.say(
                f"Spotify download quality: {q_label} ({cur_fmt}) — saved",
                "ok",
            )

    def set_spotify_music_dir(self, path: str | None = None) -> None:
        """Show or update the local library directory used for Spotify imports."""
        if path is None or not str(path).strip():
            with self._spotify_lock:
                disp = self._spotify_music_dir_display
            self.say(f"Spotify music dir: {disp}", "info")
            return
        resolved = os.path.abspath(os.path.expanduser(str(path).strip()))
        disp = self._compute_music_dir_display(resolved)
        with self._spotify_lock:
            self._music_dir = resolved
            self._spotify_music_dir_display = disp
            self._publish_spotify_state_locked()
        self._mark_dirty()
        self.say(f"Spotify music dir: {disp}", "ok")

    def set_spotify_download_missing(self, enabled: bool | None = None) -> None:
        """Enable, disable, or toggle downloading missing Spotify tracks."""
        with self._spotify_lock:
            want = (
                (not self._spotify_download_missing)
                if enabled is None
                else bool(enabled)
            )
            self._spotify_download_missing = want
            mode_disp = self._format_spotify_mode_display()
            self._publish_spotify_state_locked()
        self._mark_dirty()
        if want:
            self.say(f"Spotify downloads: on ({mode_disp})", "ok")
        else:
            self.say("Spotify downloads: off (local-only)", "ok")

    def open_spotify_import(self) -> None:
        with self._spotify_lock:
            thread_busy = (
                self._spotify_import_thread is not None
                and self._spotify_import_thread.is_alive()
            )
            has_choice = (
                self._spotify_phase == "choice"
                and self._spotify_import_result is not None
            )
            progress = self._spotify_progress_text
            summary = self._spotify_summary
            if not thread_busy and not has_choice:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                self._spotify_cancel_event = threading.Event()
                self._spotify_progress_text = ""
                self._spotify_overall_percent = None
                self._spotify_active_downloads = ()
                self._spotify_ui_dirty = False
                self._spotify_error = ""
                self._spotify_summary = ""
                self._spotify_preview = ()
                self._spotify_pending_action = "prompt"
                self._spotify_last_progress_phase = ""
                self._publish_spotify_state_locked()
        self.input_handler.spotify_cursor = 0
        self._mark_dirty()
        if thread_busy:
            self._set_spotify_status(progress or "Spotify import already in progress…", "info")
        elif has_choice:
            self._set_spotify_status(
                f"Spotify ready: {summary} — [r] replace playlist · [a] add to current · Esc cancel",
                "ok",
            )
        else:
            self._set_spotify_status(
                "Paste a Spotify track, album, or playlist link and press Enter · Esc cancel",
                "info",
            )

    def start_spotify_import(
        self,
        url: str | Sequence[str],
        *,
        action: str = "prompt",
    ) -> bool:
        urls = [url] if isinstance(url, str) else [str(u) for u in url]
        if not urls or any(_parse_spotify_url(u) is None for u in urls):
            err_msg = "not a valid Spotify track, album, or playlist link"
            with self._spotify_lock:
                self._spotify_error = err_msg
                self._publish_spotify_state_locked()
            self.say(err_msg, "err")
            return False
        act = action if action in ("prompt", "add", "replace") else "prompt"
        self._cancel_spotify_progress_timer()
        with self._spotify_lock:
            if (
                self._spotify_import_thread is not None
                and self._spotify_import_thread.is_alive()
            ):
                self.say(
                    "Spotify import already in progress (use 'spotify cancel' to stop)",
                    "warn",
                )
                return False
            cancel_event = threading.Event()
            self._spotify_cancel_event = cancel_event
            self._spotify_phase = "working"
            self._spotify_import_result = None
            self._spotify_progress_text = "Resolving Spotify link…"
            self._spotify_overall_percent = None
            self._spotify_active_downloads = ()
            self._spotify_ui_dirty = False
            self._spotify_error = ""
            self._spotify_summary = ""
            self._spotify_preview = ()
            self._spotify_pending_action = act
            self._spotify_last_progress_phase = ""
            self._spotify_last_render_mono = 0.0
            self._publish_spotify_state_locked()
            music_dir = self._music_dir
            download_missing = self._spotify_download_missing
            download_workers = self._download_workers
            thread = threading.Thread(
                target=self._spotify_import_worker,
                args=(tuple(urls), cancel_event, music_dir, download_missing, download_workers),
                name="mp3play-spotify-import",
                daemon=True,
            )
            self._spotify_import_thread = thread
        self.input_handler.spotify_cursor = 0
        self._set_spotify_status("Resolving Spotify link…", "info")
        thread.start()
        self._render_if_tty(force=True)
        return True

    def _schedule_spotify_ui_refresh_locked(
        self, cancel_event: threading.Event | None
    ) -> bool:
        if self._spotify_ui_dirty:
            return False
        self._spotify_ui_dirty = True
        return True

    def _spotify_worker_progress(
        self, msg: str, cancel_event: threading.Event | None = None
    ) -> None:
        text = str(msg)
        should_schedule = False
        with self._spotify_lock:
            if cancel_event is not None and cancel_event is not self._spotify_cancel_event:
                return
            if text == self._spotify_progress_text:
                return
            self._spotify_progress_text = text
            self._publish_spotify_state_locked()
            should_schedule = self._schedule_spotify_ui_refresh_locked(cancel_event)
        if should_schedule and not self._closed:
            GLib.idle_add(self._on_spotify_import_progress, cancel_event, False)

    def _spotify_worker_status(
        self, progress: ImportProgress, cancel_event: threading.Event | None = None
    ) -> None:
        # Preprocess outside the lock to minimize critical section hold duration
        msg_str = str(progress.message) if progress.message else ""
        phase = progress.phase
        if phase in ("downloading", "done"):
            try:
                raw_pct = float(progress.overall_percent)
            except (TypeError, ValueError):
                raw_pct = 0.0
            if raw_pct != raw_pct or raw_pct in (float("inf"), float("-inf")):
                raw_pct = 0.0
            overall_pct: float | None = max(0.0, min(100.0, raw_pct))
        else:
            overall_pct = None
        active = progress.active if isinstance(progress.active, tuple) else tuple(progress.active)

        should_schedule = False
        phase_changed = False
        with self._spotify_lock:
            if cancel_event is not None and cancel_event is not self._spotify_cancel_event:
                return
            if msg_str:
                self._spotify_progress_text = msg_str
            self._spotify_overall_percent = overall_pct
            self._spotify_active_downloads = active
            phase_changed = (phase != self._spotify_last_progress_phase) or (phase == "done")
            self._spotify_last_progress_phase = phase
            self._publish_spotify_state_locked()
            should_schedule = self._schedule_spotify_ui_refresh_locked(cancel_event)
        if should_schedule and not self._closed:
            GLib.idle_add(self._on_spotify_import_progress, cancel_event, phase_changed)

    def _on_spotify_import_progress(
        self,
        cancel_event: threading.Event | None = None,
        immediate: bool = False,
    ) -> bool:
        if self._closed:
            return False
        with self._spotify_lock:
            if cancel_event is not None and cancel_event is not self._spotify_cancel_event:
                self._spotify_ui_dirty = False
                return False
            if self._spotify_phase != "working":
                self._spotify_ui_dirty = False
                return False
            msg = self._spotify_progress_text
            now = time.monotonic()
            elapsed_ms = (now - self._spotify_last_render_mono) * 1000.0
            if (
                not immediate
                and self.is_tty
                and self._spotify_last_render_mono > 0.0
                and elapsed_ms < _SPOTIFY_PROGRESS_COALESCE_MS
            ):
                if self._spotify_progress_timer_id is None:
                    delay_ms = max(10, int(_SPOTIFY_PROGRESS_COALESCE_MS - elapsed_ms))
                    self._spotify_progress_timer_id = GLib.timeout_add(
                        delay_ms,
                        self._on_spotify_progress_timer,
                        cancel_event,
                    )
                return False
            self._spotify_ui_dirty = False
            self._spotify_last_render_mono = now
        if msg:
            self._set_spotify_status(msg, "info")
        else:
            self._mark_dirty()
        self._render_if_tty()
        return False

    def _on_spotify_progress_timer(
        self, cancel_event: threading.Event | None = None
    ) -> bool:
        self._spotify_progress_timer_id = None
        if self._closed:
            return False
        with self._spotify_lock:
            self._spotify_ui_dirty = False
            if cancel_event is not None and cancel_event is not self._spotify_cancel_event:
                return False
            if self._spotify_phase != "working":
                return False
            msg = self._spotify_progress_text
            self._spotify_last_render_mono = time.monotonic()
        if msg:
            self._set_spotify_status(msg, "info")
        else:
            self._mark_dirty()
        self._render_if_tty()
        return False

    def _spotify_import_worker(
        self,
        urls: tuple[str, ...],
        cancel_event: threading.Event,
        music_dir: str,
        download_missing: bool,
        download_workers: int = DEFAULT_DOWNLOAD_WORKERS,
    ) -> None:
        from .spotify_import import ImportResult, SpotifyImportCancelled

        combined = ImportResult()
        error: str | None = None
        cancelled = False
        importer: Any = None

        def _progress(msg: str) -> None:
            self._spotify_worker_progress(msg, cancel_event)

        def _status(prog: ImportProgress) -> None:
            self._spotify_worker_status(prog, cancel_event)

        def _merge_result(res: ImportResult | None) -> None:
            if res is None:
                return
            combined.paths.extend(res.paths)
            combined.requested += res.requested
            combined.downloaded += res.downloaded
            combined.existing += res.existing
            combined.missing.extend(res.missing)
            combined.failures.extend(res.failures)
            combined.items.extend(res.items)

        try:
            if self._spotify_import_fn is None:
                importer = _build_app_importer(
                    self.config,
                    xdg_cache_dir=self.xdg_paths.cache_dir,
                    music_dir=music_dir,
                    download_missing=download_missing,
                    supported_exts=self.config.supported_exts,
                    max_workers=download_workers,
                )
                import_urls_fn = getattr(importer, "import_urls", None)
                if len(urls) > 1 and callable(import_urls_fn):
                    results = _call_with_optional_status_cb(
                        import_urls_fn,
                        urls,
                        progress_cb=_progress,
                        status_cb=_status,
                        cancel_cb=cancel_event.is_set,
                    )
                    for res in results:
                        _merge_result(res)
                else:
                    for idx, link in enumerate(urls, start=1):
                        if cancel_event.is_set():
                            cancelled = True
                            break
                        if len(urls) > 1:
                            _progress(f"Importing Spotify link {idx}/{len(urls)}…")
                        res = _call_with_optional_status_cb(
                            importer.import_url,
                            link,
                            progress_cb=_progress,
                            status_cb=_status,
                            cancel_cb=cancel_event.is_set,
                        )
                        _merge_result(res)
            else:
                for idx, link in enumerate(urls, start=1):
                    if cancel_event.is_set():
                        cancelled = True
                        break
                    if len(urls) > 1:
                        _progress(f"Importing Spotify link {idx}/{len(urls)}…")
                    res = _call_with_optional_status_cb(
                        self._spotify_import_fn,
                        link,
                        progress_cb=_progress,
                        status_cb=_status,
                        cancel_cb=cancel_event.is_set,
                    )
                    _merge_result(res)
        except SpotifyImportCancelled:
            cancelled = True
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
        finally:
            if importer is not None:
                close_fn = getattr(importer, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
        if cancel_event.is_set():
            cancelled = True
        if not self._closed:
            GLib.idle_add(
                self._on_spotify_import_finished,
                combined if (not error and not cancelled) else None,
                error,
                cancelled,
                cancel_event,
            )

    def _on_spotify_import_finished(
        self,
        result: ImportResult | None,
        error: str | None,
        cancelled: bool,
        cancel_event: threading.Event,
    ) -> bool:
        if self._closed:
            return False
        self._cancel_spotify_progress_timer()
        auto_action: str | None = None
        with self._spotify_lock:
            if cancel_event is not self._spotify_cancel_event:
                return False
            self._spotify_import_thread = None
            pending_action = self._spotify_pending_action
            self._spotify_pending_action = "prompt"
            self._spotify_overall_percent = None
            self._spotify_active_downloads = ()
            self._spotify_ui_dirty = False
            self._spotify_last_progress_phase = ""
            if cancel_event.is_set() or cancelled:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                self._spotify_progress_text = ""
                self._spotify_error = ""
                self._spotify_summary = ""
                self._spotify_preview = ()
                self._publish_spotify_state_locked()
                self.say("Spotify import cancelled", "info")
                self._render_if_tty(force=True)
                return False
            if error:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                self._spotify_progress_text = ""
                self._spotify_error = error
                self._spotify_summary = ""
                self._spotify_preview = ()
                self._publish_spotify_state_locked()
                self.say(f"Spotify import failed: {error}", "err")
                self._render_if_tty(force=True)
                return False
            if result is None or not result.paths:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                self._spotify_last_failed_result = (
                    result if (result is not None and getattr(result, "failures", None)) else None
                )
                self._spotify_progress_text = ""
                skipped = len(result.failures) if result is not None else 0
                missing = len(result.missing) if result is not None else 0
                fmt_fail = getattr(result, "format_failure_summary", None)
                fail_summary = fmt_fail() if (callable(fmt_fail) and skipped) else ""
                if fail_summary:
                    retry_hint = " · Ctrl-R / 'spotify retry' to retry"
                    err_msg = f"no playable tracks resolved ({fail_summary}){retry_hint}"
                else:
                    detail = f" ({skipped} failed, {missing} missing)" if (skipped or missing) else ""
                    err_msg = f"no playable tracks resolved from Spotify{detail}"
                self._spotify_error = err_msg
                self._spotify_summary = ""
                self._spotify_preview = self._build_spotify_preview(result)
                self._publish_spotify_state_locked()
                self.input_handler.spotify_cursor = 0
                self.say(err_msg, "err")
                self._render_if_tty(force=True)
                return False

            self._spotify_import_result = result
            self._spotify_last_failed_result = (
                result if getattr(result, "failures", None) else None
            )
            self._spotify_progress_text = ""
            self._spotify_error = ""
            self._spotify_preview = self._build_spotify_preview(result)
            self._spotify_summary = self._format_spotify_summary(result)
            self.input_handler.spotify_cursor = 0
            if pending_action in ("add", "replace"):
                auto_action = pending_action
            else:
                self._spotify_phase = "choice"
            self._publish_spotify_state_locked()
            summary = self._spotify_summary
            has_failures = bool(getattr(result, "failures", None))

        if auto_action is not None:
            self.apply_spotify_import(auto_action)
            if self.input_handler.mode == PlayerMode.SPOTIFY:
                self.input_handler.set_mode(PlayerMode.NORMAL, self)
            return False

        if has_failures:
            self._set_spotify_status(
                f"Spotify ready: {summary} — "
                "[r] replace · [a] add · [f] retry failed · [i] reasons · Esc cancel",
                "warn",
            )
        else:
            self._set_spotify_status(
                f"Spotify ready: {summary} — "
                "[r] replace playlist · [a] add to current · Esc cancel",
                "ok",
            )
        self._render_if_tty(force=True)
        return False

    def show_spotify_failures(self) -> None:
        """Show structured per-track failure reasons, hints, and retry actions."""
        with self._spotify_lock:
            res = self._spotify_import_result
            if res is None or not getattr(res, "failures", None):
                res = self._spotify_last_failed_result
        if res is None or not getattr(res, "failures", None):
            self.say("no failed Spotify downloads recorded", "info")
            return

        failures = list(res.failures)
        fmt_fail = getattr(res, "format_failure_summary", None)
        headline = fmt_fail() if callable(fmt_fail) else f"{len(failures)} track(s) failed"
        retryable = list(getattr(res, "retryable_failures", ()))
        if self._is_dashboard_tty():
            # Jump preview cursor to the first failed entry when in SPOTIFY modal
            if self.input_handler.mode == PlayerMode.SPOTIFY:
                with self._spotify_lock:
                    preview = self._spotify_preview
                for idx, row in enumerate(preview):
                    if row[0] == "failed":
                        self.input_handler.spotify_cursor = idx
                        break
            action_hint = (
                "press [f] or run 'spotify retry'"
                if retryable
                else "run 'spotify retry' to re-attempt"
            )
            self.say(f"{headline} — {action_hint}", "warn")
            self._render_if_tty()
            return

        lines = [f"Spotify Failed Downloads ({headline}):"]
        for i, fail in enumerate(failures, start=1):
            label = fail.track.display_label
            cat = getattr(fail, "category", "unknown")
            summary = getattr(fail, "actionable_summary", None) or fail.reason
            tag = "retryable" if getattr(fail, "retryable", False) else "permanent"
            lines.append(f"  {i:2d}. [{cat}/{tag}] {label}: {summary}")
        lines.append("  Next: 'spotify retry' (all) or 'spotify retry retryable'")
        self.print_block("\n".join(lines))

    def retry_spotify_failed(
        self,
        *,
        only_retryable: bool = False,
        action: str = "prompt",
    ) -> bool:
        """Retry failed tracks from the most recent Spotify import in a background thread."""
        act = action if action in ("prompt", "add", "replace") else "prompt"
        self._cancel_spotify_progress_timer()
        with self._spotify_lock:
            if (
                self._spotify_import_thread is not None
                and self._spotify_import_thread.is_alive()
            ):
                self.say(
                    "Spotify import already in progress (use 'spotify cancel' to stop)",
                    "warn",
                )
                return False
            prev = self._spotify_import_result
            if prev is None or not getattr(prev, "failures", None):
                prev = self._spotify_last_failed_result
            if prev is None or not getattr(prev, "failures", None):
                self.say("no failed Spotify tracks to retry", "info")
                return False
            targets = (
                list(getattr(prev, "retryable_failures", ()))
                if only_retryable
                else list(prev.failures)
            )
            if not targets:
                self.say(
                    "no retryable failed Spotify tracks (use 'spotify retry all' to force retry)",
                    "info",
                )
                return False
            cancel_event = threading.Event()
            self._spotify_cancel_event = cancel_event
            self._spotify_phase = "working"
            self._spotify_import_result = None
            self._spotify_progress_text = f"Retrying {len(targets)} failed Spotify track(s)…"
            self._spotify_overall_percent = None
            self._spotify_active_downloads = ()
            self._spotify_ui_dirty = False
            self._spotify_error = ""
            self._spotify_summary = ""
            self._spotify_pending_action = act
            self._spotify_last_progress_phase = ""
            self._spotify_last_render_mono = 0.0
            self._publish_spotify_state_locked()
            music_dir = self._music_dir
            download_missing = self._spotify_download_missing
            download_workers = self._download_workers
            thread = threading.Thread(
                target=self._spotify_retry_worker,
                args=(
                    prev,
                    bool(only_retryable),
                    cancel_event,
                    music_dir,
                    download_missing,
                    download_workers,
                ),
                name="mp3play-spotify-retry",
                daemon=True,
            )
            self._spotify_import_thread = thread
        self.input_handler.spotify_cursor = 0
        self._set_spotify_status(f"Retrying {len(targets)} failed Spotify track(s)…", "info")
        thread.start()
        self._render_if_tty(force=True)
        return True

    def _spotify_retry_worker(
        self,
        previous: ImportResult,
        only_retryable: bool,
        cancel_event: threading.Event,
        music_dir: str,
        download_missing: bool,
        download_workers: int = DEFAULT_DOWNLOAD_WORKERS,
    ) -> None:
        from .spotify_import import SpotifyImportCancelled

        result: ImportResult | None = None
        error: str | None = None
        cancelled = False
        importer: Any = None

        def _progress(msg: str) -> None:
            self._spotify_worker_progress(msg, cancel_event)

        def _status(prog: ImportProgress) -> None:
            self._spotify_worker_status(prog, cancel_event)

        try:
            importer = _build_app_importer(
                self.config,
                xdg_cache_dir=self.xdg_paths.cache_dir,
                music_dir=music_dir,
                download_missing=download_missing,
                supported_exts=self.config.supported_exts,
                max_workers=download_workers,
            )
            retry_fn = getattr(importer, "retry_failed", None)
            if not callable(retry_fn):
                raise RuntimeError("Spotify importer does not support retrying failed tracks")
            result = _call_with_optional_status_cb(
                retry_fn,
                previous,
                only_retryable=only_retryable,
                progress_cb=_progress,
                status_cb=_status,
                cancel_cb=cancel_event.is_set,
            )
        except SpotifyImportCancelled:
            cancelled = True
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
        finally:
            if importer is not None:
                close_fn = getattr(importer, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
        if cancel_event.is_set():
            cancelled = True
        if not self._closed:
            GLib.idle_add(
                self._on_spotify_import_finished,
                result if (not error and not cancelled) else None,
                error,
                cancelled,
                cancel_event,
            )

    def cancel_spotify_import(self) -> None:
        self._cancel_spotify_progress_timer()
        with self._spotify_lock:
            was_active = (
                self._spotify_phase in ("working", "choice")
                or (
                    self._spotify_import_thread is not None
                    and self._spotify_import_thread.is_alive()
                )
                or self._spotify_import_result is not None
            )
            self._spotify_cancel_event.set()
            self._spotify_cancel_event = threading.Event()
            self._spotify_import_thread = None
            self._spotify_phase = "input"
            self._spotify_import_result = None
            self._spotify_last_failed_result = None
            self._spotify_progress_text = ""
            self._spotify_overall_percent = None
            self._spotify_active_downloads = ()
            self._spotify_ui_dirty = False
            self._spotify_error = ""
            self._spotify_summary = ""
            self._spotify_preview = ()
            self._spotify_pending_action = "prompt"
            self._spotify_last_progress_phase = ""
            self._publish_spotify_state_locked()
        self.input_handler.spotify_cursor = 0
        if was_active:
            self.say("Spotify import cancelled", "info")
        else:
            self._message = StatusMessage()
            self._mark_dirty()
        self._render_if_tty(force=True)

    def _hydrate_imported_tracks(self, paths: Sequence[str]) -> list[Track]:
        favs = self._favorites
        counts = self._play_counts
        abspath = os.path.abspath
        expanduser = os.path.expanduser
        tracks: list[Track] = []
        for raw_path in paths:
            p = expanduser(raw_path) if raw_path.startswith("~") else raw_path
            abs_path = abspath(p)
            tr = Track(
                path=abs_path,
                favorite=bool(favs and abs_path in favs),
                play_count=counts.get(abs_path, 0) if counts else 0,
            )
            tracks.append(tr)
        if tracks:
            try:
                self.metadata_manager.hydrate_tracks(tracks)
                self.metadata_manager.discover_sync(tracks, allow_gstreamer=False)
                if self._discover_async_enabled:
                    self._discover_tracks_async(tracks)
            except Exception:
                pass
        return tracks

    def apply_spotify_import(self, choice: str) -> None:
        """Apply a resolved Spotify import as ``"replace"`` or ``"add"``."""
        self._cancel_spotify_progress_timer()
        with self._spotify_lock:
            result = self._spotify_import_result
            self._spotify_import_result = None
            self._spotify_phase = "input"
            self._spotify_progress_text = ""
            self._spotify_overall_percent = None
            self._spotify_active_downloads = ()
            self._spotify_ui_dirty = False
            self._spotify_error = ""
            self._spotify_summary = ""
            self._spotify_preview = ()
            self._spotify_pending_action = "prompt"
            self._spotify_last_progress_phase = ""
            self._publish_spotify_state_locked()
        self.input_handler.spotify_cursor = 0
        if result is None or not result.paths:
            self.say("no resolved Spotify tracks to apply", "err")
            return

        tracks = self._hydrate_imported_tracks(result.paths)
        skipped = len(result.failures) + len(result.missing)
        extra = f" · {skipped} skipped" if skipped else ""
        mode = "replace" if str(choice).strip().lower().startswith("r") else "add"
        if mode == "replace":
            self.playlist.replace_tracks(tracks)
            self.input_handler.playlist_cursor = 0
            self._search_matches = []
            self._search_version += 1
            self.audio_engine.loop.clear()
            self._invalidate_duration_cache()
            self._mark_dirty(playlist_changed=True)
            if self._running:
                self._start_current_track()
            self.say(
                f"Replaced playlist with {len(tracks)} Spotify track(s){extra}",
                "ok",
            )
        else:
            was_empty = self.playlist.is_empty
            self.playlist.add_tracks(tracks)
            self._mark_dirty(playlist_changed=True)
            if was_empty and self._running:
                self._start_current_track()
            self.say(
                f"Added {len(tracks)} Spotify track(s) to current playlist{extra}",
                "ok",
            )
        self._sync_mpris()
        self._sync_process_title()
        self._render_if_tty(force=True)

    # ------------------------------------------------------------------
    # Live search & modal sync hooks (CommandContext)
    # ------------------------------------------------------------------

    def update_search(self, query: str) -> list[int]:
        q = query.strip()
        if not q:
            if self._search_matches:
                self._search_matches = []
                self._search_version += 1
                self._mark_dirty()
            return []
        ranked = self.playlist.search_all(q, limit=100)
        self._search_matches = [order_idx for order_idx, _tr, _score in ranked]
        self._search_version += 1
        self._mark_dirty()
        return list(self._search_matches)

    def get_search_matches(self) -> list[int]:
        return list(self._search_matches)

    def on_mode_change(self, mode: PlayerMode) -> None:
        if mode in (
            PlayerMode.PLAYLIST,
            PlayerMode.SEARCH,
            PlayerMode.EQ,
            PlayerMode.HELP,
            PlayerMode.SPOTIFY,
        ):
            if self.is_tty and self._view_mode != ViewMode.DASHBOARD:
                # Modal panels need dashboard view to display cleanly
                self._view_mode = ViewMode.DASHBOARD
        self._mark_dirty()
        self._sync_tick_rate()

    # ------------------------------------------------------------------
    # Background metadata discovery coalescing
    # ------------------------------------------------------------------

    def _discover_tracks_async(self, tracks: Sequence[Track]) -> None:
        if not tracks or self._closed:
            return
        try:
            self.metadata_manager.discover_async(
                tracks,
                on_track_updated=self._on_meta_track_updated,
                on_finished=self._on_meta_batch_finished,
            )
        except TypeError:
            # Fallback if discover_async is monkeypatched with a 1-arg test double
            self.metadata_manager.discover_async(tracks)

    def _on_meta_track_updated(self, track: Track) -> None:
        if self._closed:
            return
        cur = self.playlist.current()
        is_cur = cur is not None and (cur is track or cur.path == track.path)
        should_schedule = False
        with self._meta_update_lock:
            self._meta_has_updates = True
            if is_cur:
                self._meta_updated_cur_track = True
            if not self._meta_idle_scheduled:
                self._meta_idle_scheduled = True
                should_schedule = True
        if should_schedule and not self._closed:
            GLib.idle_add(self._flush_metadata_updates, False)

    def _on_meta_batch_finished(self) -> None:
        if self._closed:
            return
        should_schedule = False
        with self._meta_update_lock:
            self._meta_has_updates = True
            if not self._meta_idle_scheduled:
                self._meta_idle_scheduled = True
                should_schedule = True
        if should_schedule and not self._closed:
            GLib.idle_add(self._flush_metadata_updates, True)

    def _flush_metadata_updates(self, final: bool = False) -> bool:
        if self._closed:
            return False
        with self._meta_update_lock:
            has_updates = self._meta_has_updates
            cur_updated = self._meta_updated_cur_track
            self._meta_has_updates = False
            self._meta_updated_cur_track = False
            self._meta_idle_scheduled = False
        if not has_updates:
            return False

        self._mark_dirty(playlist_changed=True)
        if cur_updated:
            cur = self.playlist.current()
            if cur is not None:
                if cur.meta.has_cover and self._show_art and self._cover_bytes is None:
                    self._cover_loaded_path = None
                    self._load_cover_for_track(cur)
                if cur.meta.duration_ns and self._cached_duration_ns is None:
                    self._invalidate_duration_cache()
            self._sync_mpris()
            self._sync_process_title()

        if self.is_tty and self._running:
            now = time.monotonic()
            elapsed_ms = (now - self._last_meta_flush_mono) * 1000.0
            if (
                not final
                and not cur_updated
                and self._last_meta_flush_mono > 0.0
                and elapsed_ms < _META_UPDATE_COALESCE_MS
            ):
                if self._meta_timer_source_id is None:
                    delay_ms = max(20, int(_META_UPDATE_COALESCE_MS - elapsed_ms))
                    self._meta_timer_source_id = GLib.timeout_add(
                        delay_ms, self._on_meta_coalesce_timer
                    )
                return False
            self._last_meta_flush_mono = now
            self._render_if_tty()
        return False

    def _on_meta_coalesce_timer(self) -> bool:
        self._meta_timer_source_id = None
        if self._closed or not self._running:
            return False
        self._last_meta_flush_mono = time.monotonic()
        self._render_if_tty()
        return False

    # ------------------------------------------------------------------
    # Command execution convenience API (also useful for testing)
    # ------------------------------------------------------------------

    def execute_command(self, raw_text: str) -> None:
        """Execute a command string through the registry (records history & status)."""
        cmd = raw_text.strip()
        if not cmd:
            return
        if not self.input_handler.history or self.input_handler.history[-1] != cmd:
            self.input_handler.history.append(cmd)
        self.input_handler.hist_idx = len(self.input_handler.history)
        try:
            self.registry.execute(self, cmd)
        except ValueError as exc:
            self.say(str(exc), "err")
        self._mark_dirty()

    # ------------------------------------------------------------------
    # Snapshot building, dirty-gating & adaptive tick pacing
    # ------------------------------------------------------------------

    def _get_cached_completion_hint(self, mode: PlayerMode, buf: str, cursor: int) -> str:
        if mode != PlayerMode.NORMAL or not buf or cursor != len(buf):
            return ""
        key = (mode, buf, cursor, self._completion_version)
        if key == self._cached_hint_key:
            return self._cached_hint_val
        hint = self.input_handler.completion_hint(self)
        self._cached_hint_key = key
        self._cached_hint_val = hint
        return hint

    def _build_snapshot_internal(
        self,
        *,
        pos_ns: int | None = None,
        dur_ns: int | None = None,
        now: float | None = None,
    ) -> PlayerSnapshot:
        ih = self.input_handler
        mode = ih.mode
        pl = self.playlist

        # Acquire playlist lock ONCE for a consistent snapshot & cached window lookup
        with pl._lock:
            cur = pl.current()
            nxt = pl.peek_next()
            order = pl.order
            tracks_list = pl.tracks
            total = len(order)
            cur_idx = pl.pos
            queue_len = len(pl.queue)
            repeat = pl.repeat
            shuffle = pl.shuffle

            if mode == PlayerMode.SEARCH and self._search_matches:
                cursor_val = ih.search_cursor
                win_key: tuple[Any, ...] = (
                    "S",
                    self._playlist_version,
                    self._search_version,
                    total,
                    queue_len,
                    cur_idx,
                )
                if win_key == self._cached_playlist_window_key:
                    playlist_items = self._cached_playlist_window
                else:
                    queued_set = set(pl.queue) if queue_len else None
                    if total <= 500:
                        if queued_set:
                            playlist_items = [
                                (i, tracks_list[order[i]], order[i] in queued_set)
                                for i in range(total)
                            ]
                        else:
                            playlist_items = [
                                (i, tracks_list[order[i]], False)
                                for i in range(total)
                            ]
                    else:
                        playlist_items = []
                        for m_idx in self._search_matches:
                            if 0 <= m_idx < total:
                                tidx = order[m_idx]
                                playlist_items.append(
                                    (
                                        m_idx,
                                        tracks_list[tidx],
                                        bool(queued_set and tidx in queued_set),
                                    )
                                )
                    self._cached_playlist_window_key = win_key
                    self._cached_playlist_window = playlist_items
            else:
                cursor_val = ih.playlist_cursor
                focus = cursor_val if mode == PlayerMode.PLAYLIST else cur_idx
                if total <= _PLAYLIST_WINDOW_RADIUS * 2:
                    start = 0
                    end = total
                else:
                    start = max(0, focus - _PLAYLIST_WINDOW_RADIUS)
                    end = min(total, start + _PLAYLIST_WINDOW_RADIUS * 2)
                win_key = (
                    "W",
                    self._playlist_version,
                    start,
                    end,
                    total,
                    queue_len,
                    cur_idx,
                )
                if win_key == self._cached_playlist_window_key:
                    playlist_items = self._cached_playlist_window
                else:
                    if start >= end:
                        playlist_items = []
                    elif queue_len:
                        queued_set = set(pl.queue)
                        playlist_items = [
                            (i, tracks_list[order[i]], order[i] in queued_set)
                            for i in range(start, end)
                        ]
                    else:
                        playlist_items = [
                            (i, tracks_list[order[i]], False)
                            for i in range(start, end)
                        ]
                    self._cached_playlist_window_key = win_key
                    self._cached_playlist_window = playlist_items

        status = self.audio_engine.status
        if self._visualizer != VisualizerStyle.OFF:
            if (
                status != PlaybackStatus.PLAYING
                and self.spectrum_analyzer.num_bars == _SPECTRUM_BAR_COUNT
                and self.spectrum_analyzer.is_silent
            ):
                bars = _ZERO_SPECTRUM_BARS
                peaks = _ZERO_SPECTRUM_BARS
                vu = 0.0
            else:
                bars, peaks, vu = self.audio_engine.sample_spectrum(_SPECTRUM_BAR_COUNT)
        else:
            bars, peaks, vu = (), (), 0.0

        resolved_pos_ns = self.position_ns if pos_ns is None else pos_ns
        if resolved_pos_ns > 0:
            self._last_saved_position_ns = resolved_pos_ns

        resolved_dur_ns = self._get_duration_ns_cached(now) if dur_ns is None else dur_ns

        # Atomic lock-free read of immutable Spotify UI state tuple
        sp = self._spotify_ui_state
        if sp[0] != self._spotify_phase:
            # Fallback if a caller mutated _spotify_phase directly outside lock
            with self._spotify_lock:
                self._publish_spotify_state_locked()
                sp = self._spotify_ui_state
        (
            sp_phase,
            sp_progress,
            sp_overall_pct,
            sp_active,
            sp_error,
            sp_summary,
            sp_preview,
            sp_music_dir,
            sp_format,
        ) = sp
        # Keep format in sync if config.download_format/quality changed directly
        cur_fmt = self._format_spotify_mode_display()
        if cur_fmt != sp_format:
            sp_format = cur_fmt

        sp_cursor = max(
            0, min(ih.spotify_cursor, max(0, len(sp_preview) - 1))
        )

        buf = ih.buf
        cursor = ih.cursor

        return PlayerSnapshot(
            track=cur,
            next_track=nxt,
            track_index=cur_idx,
            total_tracks=total,
            position_ns=resolved_pos_ns,
            duration_ns=resolved_dur_ns,
            status=status,
            mode=mode,
            view_mode=self._view_mode,
            repeat=repeat,
            shuffle=shuffle,
            audio=self.audio_engine.settings.copy(),
            loop=self.audio_engine.loop.copy(),
            timer=self.sleep_timer.snapshot(),
            queue_len=queue_len,
            spectrum_bars=bars,
            spectrum_peaks=peaks,
            vu_level=vu,
            visualizer=self._visualizer,
            input_buffer=buf,
            cursor_pos=cursor,
            completion_hint=self._get_cached_completion_hint(mode, buf, cursor),
            message=self._message.copy(),
            playlist_items=playlist_items,
            playlist_scroll=self._playlist_scroll,
            playlist_cursor=cursor_val,
            search_query=ih.search_query,
            search_matches=list(self._search_matches),
            cover_bytes=self._cover_bytes if self._show_art else None,
            theme_name=self._theme_name,
            show_art=self._show_art,
            eq_selected_band=ih.eq_selected_band,
            spotify_phase=sp_phase,
            spotify_progress=sp_progress,
            spotify_error=sp_error,
            spotify_summary=sp_summary,
            spotify_preview=sp_preview,
            spotify_cursor=sp_cursor,
            spotify_music_dir=sp_music_dir,
            spotify_format=sp_format,
            spotify_overall_percent=sp_overall_pct,
            spotify_active_downloads=sp_active,
        )

    def build_snapshot(self) -> PlayerSnapshot:
        """Construct an immutable ``PlayerSnapshot`` for the current tick."""
        return self._build_snapshot_internal()

    def _get_terminal_size(
        self, now: float | None = None, *, refresh: bool = False
    ) -> tuple[int, int]:
        cached = self._cached_term_size
        if cached is None or refresh:
            sz = self.renderer.get_size()
            self._cached_term_size = sz
            self._last_size_check_mono = time.monotonic() if now is None else now
            return sz
        now_m = time.monotonic() if now is None else now
        if (now_m - self._last_size_check_mono) >= _SIZE_FALLBACK_POLL_SECS:
            sz = self.renderer.get_size()
            self._last_size_check_mono = now_m
            if sz != cached:
                self._cached_term_size = sz
                self._dirty = True
            return sz
        return cached

    def _is_spectrum_visible(self) -> bool:
        if self._visualizer == VisualizerStyle.OFF:
            return False
        if self._view_mode == ViewMode.COMPACT:
            return True
        return self.input_handler.mode in (PlayerMode.NORMAL, PlayerMode.MENU)

    @staticmethod
    def _compute_pos_visual_key(
        pos_ns: int,
        dur_ns: int | None,
        cols: int,
        rows: int,
        view_mode: ViewMode,
    ) -> tuple[int, int, int, int, int]:
        p = max(0, pos_ns)
        pos_sec = p // GST_SECOND
        if dur_ns is None or dur_ns <= 0:
            return (pos_sec, -1, 0, 0, 0)
        rem_sec = max(0, dur_ns - p) // GST_SECOND
        frac = 1.0 if p >= dur_ns else (p / dur_ns)
        pct = int(round(frac * 100.0))
        if view_mode == ViewMode.DASHBOARD and rows >= 16:
            bar_w = max(8, cols - 4)
            knob_pos = min(bar_w - 1, int(frac * (bar_w - 1) + 0.5))
            return (pos_sec, rem_sec, pct, knob_pos, 0)
        # Compact or short dashboard: track fine progress steps too
        bar_w = max(8, cols - 4)
        knob_pos = min(bar_w - 1, int(frac * (bar_w - 1) + 0.5))
        compact_step = int(frac * 24.0)
        return (pos_sec, rem_sec, pct, knob_pos, compact_step)

    def _compute_fast_tick_key(
        self, now: float, term_size: tuple[int, int]
    ) -> tuple[Any, ...]:
        ih = self.input_handler
        audio = self.audio_engine.settings
        lp = self.audio_engine.loop
        msg = self._message
        msg_visible = bool(msg.text) and (now < msg.until)
        tmr = self.sleep_timer
        tmr_active = tmr.active
        if tmr_active:
            if tmr.mode == "time":
                tmr_disp = int(math.ceil(tmr.remaining_seconds(now)))
            else:
                tmr_disp = tmr.state.remaining_tracks
        else:
            tmr_disp = 0
        pl = self.playlist
        order = pl.order
        cur_idx = pl.pos
        cur = pl.tracks[order[cur_idx]] if (order and 0 <= cur_idx < len(order)) else None
        return (
            self._state_version,
            self.audio_engine.status,
            self._visualizer,
            self._view_mode,
            self._theme_name,
            self._show_art,
            self._cover_version,
            ih.mode,
            ih.buf,
            ih.cursor,
            ih.playlist_cursor,
            ih.search_query,
            ih.search_cursor,
            ih.eq_selected_band,
            ih.spotify_cursor,
            self._playlist_scroll,
            msg_visible,
            msg.text if msg_visible else "",
            msg.level if msg_visible else "",
            tmr_active,
            tmr.mode if tmr_active else "",
            tmr_disp,
            int(round(audio.volume * 100.0)),
            audio.muted,
            audio.speed,
            audio.balance,
            audio.replay_gain,
            audio.eq_enabled,
            audio.eq_preset,
            tuple(audio.eq_bands),
            lp.start_ns,
            lp.end_ns,
            cur_idx,
            len(order),
            len(pl.queue),
            pl.shuffle,
            pl.repeat,
            cur.path if cur is not None else "",
            cur.favorite if cur is not None else False,
            cur.meta.title if cur is not None else "",
            cur.meta.artist if cur is not None else "",
            self._spotify_version,
            self._spotify_phase,
            self.config.download_format,
            self.config.download_quality,
            term_size,
        )

    def _desired_tick_ms(self, now: float | None = None) -> int:
        base_ms = max(20, min(1000, int(self.config.tick_ms)))
        status = self.audio_engine.status
        is_playing = status == PlaybackStatus.PLAYING

        # Active A-B loop, volume fade, or settling seek always need responsive ticks
        if is_playing and self.audio_engine.loop.active:
            return base_ms
        if self.audio_engine._fade_source_id is not None:
            return base_ms
        if self.audio_engine._pending_seek_pos_ns is not None:
            return base_ms

        now_m = time.monotonic() if now is None else now
        tmr = self.sleep_timer
        tmr_time_active = tmr.active and tmr.mode == "time"
        if tmr_time_active:
            rem_s = tmr.remaining_seconds(now_m)
            if rem_s <= tmr.state.fade_out_secs + 1.0:
                return base_ms

        if self.is_tty:
            if self._is_spectrum_visible():
                if is_playing or not self.spectrum_analyzer.is_silent or not self._last_rendered_spectrum_silent:
                    return base_ms
            if is_playing:
                return max(base_ms, _PLAYING_NO_VIZ_TICK_MS)

            # Paused/stopped TTY with silent or hidden/off visualizer
            target_ms = max(base_ms, _IDLE_TICK_MS)
            if tmr_time_active:
                rem_s = tmr.remaining_seconds(now_m)
                frac_s = rem_s - math.floor(rem_s)
                if frac_s <= 0.0:
                    frac_s = 1.0
                tmr_ms = max(base_ms, min(500, int(frac_s * 1000.0) + 25))
                if tmr_ms < target_ms:
                    target_ms = tmr_ms

            msg = self._message
            if msg.text and now_m < msg.until:
                rem_msg_ms = max(base_ms, min(_IDLE_TICK_MS, int((msg.until - now_m) * 1000.0) + 25))
                if rem_msg_ms < target_ms:
                    target_ms = rem_msg_ms
            return target_ms

        # Non-TTY: only sleep timer needs periodic polling
        if tmr_time_active:
            return max(base_ms, 250)
        return max(base_ms, _IDLE_TICK_MS)

    def _sync_tick_rate(self, now: float | None = None) -> None:
        """Immediately tighten tick interval when transitioning from idle -> active."""
        if not self._running or self._closed or self._tick_source_id is None:
            return
        desired_ms = self._desired_tick_ms(now)
        if desired_ms < self._current_tick_ms:
            self._safe_remove_source(self._tick_source_id)
            self._current_tick_ms = desired_ms
            self._tick_source_id = GLib.timeout_add(desired_ms, self._on_tick)

    def _render_if_tty(
        self,
        *,
        force: bool = False,
        pos_ns: int | None = None,
        dur_ns: int | None = None,
        now: float | None = None,
        term_size: tuple[int, int] | None = None,
    ) -> None:
        if not self.is_tty or self._closed:
            return
        now_m = time.monotonic() if now is None else now
        sz = (
            term_size
            if term_size is not None
            else self._get_terminal_size(now_m, refresh=force)
        )
        snap = self._build_snapshot_internal(pos_ns=pos_ns, dur_ns=dur_ns, now=now_m)
        self.renderer.render(snap, size=sz, force=force)
        self._dirty = False
        self._last_rendered_version = self._state_version
        self._last_tick_key = self._compute_fast_tick_key(now_m, sz)
        self._last_rendered_pos_key = self._compute_pos_visual_key(
            snap.position_ns, snap.duration_ns, sz[0], sz[1], snap.view_mode
        )
        self._last_rendered_spectrum_silent = (
            snap.visualizer == VisualizerStyle.OFF
            or (
                snap.status != PlaybackStatus.PLAYING
                and self.spectrum_analyzer.is_silent
            )
        )

    # ------------------------------------------------------------------
    # GLib MainLoop callbacks (tick, stdin, signals, resize)
    # ------------------------------------------------------------------

    def _on_tick(self) -> bool:
        if not self._running or self._closed:
            self._tick_source_id = None
            return False

        now = time.monotonic()
        status = self.audio_engine.status
        polled_pos_ns: int | None = None

        # Single position query shared between A-B loop check and UI progress check
        if status == PlaybackStatus.PLAYING:
            lp = self.audio_engine.loop
            if lp.active:
                polled_pos_ns = self.audio_engine.position_ns()
                if lp.start_ns is not None and lp.end_ns is not None and polled_pos_ns >= lp.end_ns:
                    polled_pos_ns = self.audio_engine.seek(lp.start_ns)
                    self._mark_dirty()

        self._poll_sleep_timer(now)
        if not self._running or self._closed:
            self._tick_source_id = None
            return False

        if self.is_tty:
            force = self._pending_resize
            self._pending_resize = False
            sz = (
                self._cached_term_size
                if (force and self._cached_term_size is not None)
                else self._get_terminal_size(now, refresh=force)
            )
            fast_key = self._compute_fast_tick_key(now, sz)

            need_render = (
                force
                or self._dirty
                or self._state_version != self._last_rendered_version
                or fast_key != self._last_tick_key
            )
            polled_dur_ns: int | None = None

            if not need_render:
                spectrum_visible = self._is_spectrum_visible()
                if spectrum_visible and (
                    status == PlaybackStatus.PLAYING
                    or not self.spectrum_analyzer.is_silent
                    or not self._last_rendered_spectrum_silent
                ):
                    need_render = True
                elif status == PlaybackStatus.PLAYING:
                    if polled_pos_ns is None:
                        polled_pos_ns = self.audio_engine.position_ns()
                    polled_dur_ns = self._get_duration_ns_cached(now)
                    pos_key = self._compute_pos_visual_key(
                        polled_pos_ns, polled_dur_ns, sz[0], sz[1], self._view_mode
                    )
                    if pos_key != self._last_rendered_pos_key:
                        need_render = True

            if need_render:
                self._render_if_tty(
                    force=force,
                    pos_ns=polled_pos_ns,
                    dur_ns=polled_dur_ns,
                    now=now,
                    term_size=sz,
                )

        # Adaptive tick interval adjustment (no-op if interval unchanged)
        if self._tick_source_id is not None:
            desired_ms = self._desired_tick_ms(now)
            if desired_ms != self._current_tick_ms:
                self._current_tick_ms = desired_ms
                self._tick_source_id = GLib.timeout_add(desired_ms, self._on_tick)
                return False

        return True

    def _on_stdin(self, fd: int, condition: Any) -> bool:
        if not self._running or self._closed:
            self._stdin_source_id = None
            return False
        if condition & (GLib.IO_HUP | GLib.IO_ERR | GLib.IO_NVAL):
            self._stdin_source_id = None
            return False
        keys = read_keys_from_fd(fd, self.key_decoder)
        if not keys:
            return True
        for key in keys:
            self.input_handler.handle_key(self, key)
            if not self._running or self._closed:
                self._stdin_source_id = None
                return False
        self._mark_dirty()
        self._render_if_tty()
        self._sync_tick_rate()
        return True

    def _on_resize(self, cols: int, rows: int) -> None:
        self._cached_term_size = (max(1, int(cols)), max(1, int(rows)))
        self._last_size_check_mono = time.monotonic()
        self._pending_resize = True
        self._dirty = True
        if self._running and not self._closed and not self._resize_idle_scheduled:
            self._resize_idle_scheduled = True
            GLib.idle_add(self._handle_resize_idle)

    def _handle_resize_idle(self) -> bool:
        self._resize_idle_scheduled = False
        if self._running and not self._closed and self._pending_resize:
            self._pending_resize = False
            self._render_if_tty(force=True, term_size=self._cached_term_size)
        return False

    def _install_signal_handlers(self) -> None:
        if _GLibUnix is not None and hasattr(_GLibUnix, "signal_add"):
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    sid = _GLibUnix.signal_add(
                        GLib.PRIORITY_HIGH,
                        int(sig),
                        self._on_unix_signal,
                    )
                    self._signal_source_ids.append(sid)
                except Exception:
                    pass
            return

        # Fallback to Python signal handlers
        def _py_handler(_signum: int, _frame: Any) -> None:
            GLib.idle_add(self._quit_from_idle)

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev = signal.signal(sig, _py_handler)
                self._prev_sig_handlers[int(sig)] = prev
            except (ValueError, OSError):
                pass

    def _on_unix_signal(self) -> bool:
        self.quit()
        return False

    def _quit_from_idle(self) -> bool:
        self.quit()
        return False

    @staticmethod
    def _safe_remove_source(source_id: int) -> None:
        try:
            ctx = GLib.MainContext.default()
            if ctx is not None and ctx.find_source_by_id(source_id) is None:
                return
            GLib.source_remove(source_id)
        except Exception:
            pass

    def _uninstall_signal_handlers(self) -> None:
        for sid in self._signal_source_ids:
            self._safe_remove_source(sid)
        self._signal_source_ids.clear()

        for sig_num, prev in list(self._prev_sig_handlers.items()):
            try:
                signal.signal(sig_num, prev)
            except (ValueError, OSError):
                pass
        self._prev_sig_handlers.clear()

    # ------------------------------------------------------------------
    # Session persistence & lifecycle
    # ------------------------------------------------------------------

    def save_session(self) -> None:
        """Persist current playback state and command history to ``SessionStore``."""
        cur = self.playlist.current()
        pos = self.position_ns
        if pos <= 0 and self._last_saved_position_ns > 0:
            pos = self._last_saved_position_ns

        ordered_paths = [tr.path for _, tr, _ in self.playlist.get_window(0, self.playlist.total)]
        session = SessionData(
            track_path=cur.path if cur is not None else "",
            position_ns=pos,
            playlist_paths=ordered_paths,
            volume=self.audio_engine.settings.volume,
            speed=self.audio_engine.settings.speed,
            shuffle=self.playlist.shuffle,
            repeat=self.playlist.repeat.value,
            eq_preset=self.audio_engine.settings.eq_preset,
            eq_bands=list(self.audio_engine.settings.eq_bands),
            theme=self._theme_name,
            saved_at=time.time(),
        )
        try:
            self.session_store.save_session(session)
        except Exception:
            pass
        try:
            self.session_store.save_history(self.input_handler.history)
        except Exception:
            pass

    def start_playback(self) -> None:
        """Start playing the initial track and trigger background metadata discovery."""
        if self._started_once or self._closed:
            return
        self._started_once = True
        if self._discover_async_enabled and self.playlist.tracks:
            self._discover_tracks_async(self.playlist.tracks)
        self._start_current_track(
            start_ns=self._initial_position_ns,
            paused=self._start_paused,
        )

    def quit(self) -> None:
        """Request clean shutdown and exit the GLib MainLoop (idempotent)."""
        if not self._running and self._closed:
            return
        self._running = False
        if self._save_session_on_exit:
            self.save_session()
        if self.loop.is_running():
            self.loop.quit()

    def cleanup(self) -> None:
        """Release all audio, MPRIS, metadata, signal, and terminal resources (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._running = False
        self._spotify_cancel_event.set()
        self._cancel_spotify_progress_timer()

        if self._meta_timer_source_id is not None:
            self._safe_remove_source(self._meta_timer_source_id)
            self._meta_timer_source_id = None

        if self._save_session_on_exit:
            self.save_session()

        if self._tick_source_id is not None:
            self._safe_remove_source(self._tick_source_id)
            self._tick_source_id = None
            self._current_tick_ms = 0

        if self._stdin_source_id is not None:
            self._safe_remove_source(self._stdin_source_id)
            self._stdin_source_id = None

        self._uninstall_signal_handlers()

        if self.mpris is not None:
            try:
                self.mpris.close()
            except Exception:
                pass
            self.mpris = None

        if self.title_updater is not None:
            try:
                self.title_updater.close()
            except Exception:
                pass
            self.title_updater = None

        try:
            self.metadata_manager.close(close_cache=True)
        except Exception:
            pass

        try:
            self.audio_engine.close()
        except Exception:
            pass

        try:
            self.renderer.cleanup()
        except Exception:
            pass

        try:
            self.term.restore()
        except Exception:
            pass

    def run(self) -> int:
        """Start playback, enter the GLib MainLoop, and clean up on exit."""
        if self.playlist.is_empty:
            print("mp3play: no audio files found", file=sys.stderr)
            self.cleanup()
            return 1

        self._running = True
        self._install_signal_handlers()

        if self.is_tty:
            self.term.setup()
            self._resize_handler_active = bool(
                self.term.register_resize_handler(self._on_resize)
            )
            self._cached_term_size = self.renderer.get_size()
            self._last_size_check_mono = time.monotonic()
            stdin_fd = self.term.fd
            if stdin_fd is not None and stdin_fd >= 0:
                self._stdin_source_id = GLib.io_add_watch(
                    stdin_fd,
                    GLib.PRIORITY_DEFAULT,
                    GLib.IO_IN | GLib.IO_HUP | GLib.IO_ERR,
                    self._on_stdin,
                )

        try:
            self.start_playback()
            if self.is_tty:
                self._render_if_tty(force=True)
            tick_ms = self._desired_tick_ms()
            self._current_tick_ms = tick_ms
            self._tick_source_id = GLib.timeout_add(tick_ms, self._on_tick)
            if self._running:
                self.loop.run()
        finally:
            self.cleanup()

        return 0
