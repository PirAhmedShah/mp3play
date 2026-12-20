"""Main application controller for mp3play.

Integrates audio playback (AudioEngine), playlist management, async metadata
and cover art discovery, sleep timer, optional MPRIS D-Bus & process title
updates, modal input handling, command dispatch, and Rich/ANSI terminal UI
under a single GLib MainLoop.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os
import signal
import sys
import threading
import time
from typing import Any, TextIO

import gi

gi.require_version("GLib", "2.0")
from gi.repository import GLib  # noqa: E402

try:
    gi.require_version("GLibUnix", "2.0")
    from gi.repository import GLibUnix as _GLibUnix  # type: ignore[attr-defined]
except (ImportError, ValueError):
    _GLibUnix = None

try:
    from .mpris import (  # type: ignore[import-not-found]
        MprisCallbacks,
        MprisService,
        ProcessTitleUpdater,
    )

    HAS_MPRIS: bool = True
except ImportError:
    MprisCallbacks = None  # type: ignore[assignment]
    MprisService = None  # type: ignore[assignment]
    ProcessTitleUpdater = None  # type: ignore[assignment]
    HAS_MPRIS = False

from .audio import AudioEngine
from .commands import CommandRegistry, create_default_registry
from .config import ConfigManager, MetadataCache, SessionData, SessionStore, XdgPaths
from .input_handler import InputHandler, KeyDecoder, TerminalManager, read_keys_from_fd
from .metadata import MetadataManager
from .models import (
    BUILTIN_EQ_PRESETS,
    EQ_BAND_COUNT,
    EQ_BAND_LABELS,
    AppConfig,
    AudioSettings,
    Bookmark,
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
from .playlist import Playlist, export_m3u8, export_pls
from .spectrum import SpectrumAnalyzer
from .spotify import parse_spotify_url
from .spotify_import import (
    ImportResult,
    SpotifyImportCancelled,
    build_importer,
)
from .themes import ColorCapability, THEMES, list_themes
from .timer import SleepTimer
from .ui import TerminalRenderer

__all__ = [
    "HAS_MPRIS",
    "MP3PlayApp",
]

_DEFAULT_MSG_SECS: float = 3.0
_PREV_RESTART_THRESHOLD_NS: int = 3 * GST_SECOND
_SPECTRUM_BAR_COUNT: int = 40
_PLAYLIST_WINDOW_RADIUS: int = 80


def _format_balance_label(val: float) -> str:
    if abs(val) < 0.005:
        return "center"
    pct = int(round(abs(val) * 100))
    return f"L {pct}%" if val < 0 else f"R {pct}%"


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
        spotify_import_fn: Callable[..., ImportResult] | None = None,
    ) -> None:
        self.xdg_paths: XdgPaths = xdg_paths if xdg_paths is not None else XdgPaths()
        self.config_manager = ConfigManager(self.xdg_paths)
        self.config: AppConfig = config if config is not None else self.config_manager.load()
        self.session_store = SessionStore(self.xdg_paths)
        self.metadata_cache = MetadataCache(paths=self.xdg_paths)
        self.metadata_manager = MetadataManager(cache=self.metadata_cache)

        # Load persisted state (favorites, play counts, bookmarks, history)
        self._favorites: set[str] = self.session_store.load_favorites()
        self._play_counts: dict[str, int] = self.session_store.load_play_counts()
        self._bookmarks: dict[str, Bookmark] = self.session_store.load_bookmarks()
        initial_history = self.session_store.load_history()

        # Build Playlist and hydrate per-track favorites/play_counts
        track_objs: list[Track] = []
        for item in tracks:
            tr = item if isinstance(item, Track) else Track(path=os.path.abspath(os.path.expanduser(os.fspath(item))))
            abs_p = os.path.abspath(tr.path)
            if abs_p in self._favorites or tr.path in self._favorites:
                tr.favorite = True
            tr.play_count = self._play_counts.get(abs_p, self._play_counts.get(tr.path, tr.play_count))
            track_objs.append(tr)

        self.playlist = Playlist(track_objs, shuffle=shuffle, repeat=repeat)
        if not self.playlist.is_empty:
            clamped_idx = max(0, min(int(initial_track_index), self.playlist.total - 1))
            if clamped_idx != self.playlist.current_index:
                self.playlist.jump(clamped_idx)
                self.playlist.history_stack.clear()

        # Hydrate cached metadata immediately (fast single SQLite batch query)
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
        self._spotify_import_fn = spotify_import_fn
        self._spotify_phase: str = "input"
        self._spotify_import_result: ImportResult | None = None
        self._spotify_cancel_event = threading.Event()
        self._spotify_import_thread: threading.Thread | None = None
        self._spotify_progress_text: str = ""
        self._spotify_lock = threading.RLock()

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
        self.spectrum_analyzer = SpectrumAnalyzer()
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
        self._cover_bytes: bytes | None = None
        self._playlist_scroll: int = 0

        # MainLoop & lifecycle state
        self.loop: GLib.MainLoop = GLib.MainLoop()
        self._running: bool = False
        self._closed: bool = False
        self._tick_source_id: int | None = None
        self._stdin_source_id: int | None = None
        self._signal_source_ids: list[int] = []
        self._prev_sig_handlers: dict[int, Any] = {}
        self._pending_resize: bool = False
        self._started_once: bool = False
        self._last_saved_position_ns: int = 0

    # ------------------------------------------------------------------
    # Optional MPRIS & process title wiring
    # ------------------------------------------------------------------

    def _init_mpris_and_title(self) -> None:
        if not HAS_MPRIS:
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
                    get_state=self.build_snapshot,
                    set_volume=self.set_volume,
                    set_shuffle=self.set_shuffle,
                    set_loop_status=self.set_repeat,
                    set_rate=self.set_speed,
                )
                self.mpris = MprisService(callbacks, enabled=True)
            except Exception:
                self.mpris = None

    def _sync_mpris(self) -> None:
        if self.mpris is None:
            return
        try:
            self.mpris.notify_state_changed()
        except Exception:
            pass

    def _sync_process_title(self) -> None:
        if self.title_updater is None:
            return
        cur = self.playlist.current()
        try:
            self.title_updater.update(self.audio_engine.status, track=cur)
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
        dur = self.audio_engine.duration_ns()
        if dur is not None and dur > 0:
            return dur
        cur = self.playlist.current()
        return cur.meta.duration_ns if cur is not None else None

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
            self._cover_bytes = None
            return
        if self._cover_path == track.path and self._cover_bytes is not None:
            return
        self._cover_path = track.path
        try:
            raw, _mime = self.metadata_manager.get_cover_art(
                track.path, allow_gstreamer=False
            )
            self._cover_bytes = raw if raw else None
        except Exception:
            self._cover_bytes = None

    def _on_track_activated(self, track: Track, *, announce: bool = True) -> None:
        abs_p = os.path.abspath(track.path)
        try:
            track.play_count = self.session_store.increment_play_count(abs_p)
            self._play_counts[abs_p] = track.play_count
        except Exception:
            track.play_count += 1

        self._load_cover_for_track(track)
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
            self.audio_engine.stop()
            return False
        self.audio_engine.loop.clear()
        self.audio_engine.load_and_play(cur.path, start_ns=start_ns, paused=paused)
        self._on_track_activated(cur, announce=True)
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
        if track is not None:
            self._on_track_activated(track, announce=True)
        self._render_if_tty()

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
            self._sync_mpris()
            self._sync_process_title()

    def _on_state_change(self, _status: PlaybackStatus) -> None:
        self._sync_mpris()
        self._sync_process_title()

    def _on_seeked(self, position_ns: int) -> None:
        if self.mpris is not None:
            try:
                self.mpris.emit_seeked(position_ns)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Sleep timer handling
    # ------------------------------------------------------------------

    def _trigger_sleep_timer(self) -> None:
        action = self.sleep_timer.action
        if action == "quit":
            self.say("sleep timer expired — quitting", "info")
            self.quit()
        else:
            self.audio_engine.pause()
            # Restore pre-fade volume so resuming later isn't silent
            if self.audio_engine.settings.volume <= 0.01 and self.audio_engine.settings.pre_mute_volume > 0.0:
                self.audio_engine.set_volume(self.audio_engine.settings.pre_mute_volume)
            self.say("sleep timer expired — paused", "info")

    def _poll_sleep_timer(self) -> None:
        event = self.sleep_timer.poll()
        if event == "fade":
            dur_ms = self.sleep_timer.fade_duration_ms()
            if dur_ms > 0:
                self.audio_engine.fade_to(0.0, duration_ms=dur_ms)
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
        if self.is_tty:
            if self._view_mode == ViewMode.DASHBOARD:
                self.renderer.render(self.build_snapshot(), force=True)
            else:
                self.renderer.clear_inline()
                self.stream.write("\x1b[2J\x1b[H")
                flush = getattr(self.stream, "flush", None)
                if callable(flush):
                    flush()
                self.renderer.render(self.build_snapshot(), force=True)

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
        self._sync_mpris()
        self.say(f"shuffle {'on' if res else 'off'}", "ok")

    def set_repeat(self, mode: RepeatMode) -> None:
        res = self.playlist.set_repeat(mode)
        self._sync_mpris()
        self.say(f"repeat {res.value}", "ok")

    def set_loop_a(self, position_ns: int | None = None) -> None:
        pos = self.position_ns if position_ns is None else max(0, int(position_ns))
        self.audio_engine.loop.set_a(pos)
        self.say(f"A-B loop A = {format_time(self.audio_engine.loop.start_ns)}", "ok")

    def set_loop_b(self, position_ns: int | None = None) -> None:
        pos = self.position_ns if position_ns is None else max(0, int(position_ns))
        self.audio_engine.loop.set_b(pos)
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
        self.say(f"cleared {n} queued track(s)", "ok")

    def queue_remove(self, queue_pos: int) -> None:
        try:
            removed = self.playlist.dequeue(queue_pos)
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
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
        direction = " desc" if reverse else ""
        self.say(f"sorted by {key.value}{direction}", "ok")

    def set_filter(self, query: str) -> None:
        q = query.strip()
        if not q:
            total = self.playlist.clear_filter()
            self.say(f"filter cleared ({total} tracks)", "ok")
            return
        count = self.playlist.apply_filter(q)
        if count == 0:
            self.playlist.clear_filter()
            raise ValueError(f"no tracks match filter: {q}")
        self.say(f"filtered '{q}': {count} track(s)", "ok")

    def add_paths(self, paths: list[str], recursive: bool = False) -> None:
        warns: list[str] = []
        added = self.playlist.add_paths(
            paths,
            recursive=recursive,
            exts=self.config.supported_exts,
            warn_cb=warns.append,
        )
        if not added:
            msg = warns[0] if warns else "no audio files found"
            raise ValueError(msg)
        for tr in added:
            abs_p = os.path.abspath(tr.path)
            tr.favorite = abs_p in self._favorites
            tr.play_count = self._play_counts.get(abs_p, 0)
        self.metadata_manager.hydrate_tracks(added)
        if self._discover_async_enabled:
            self.metadata_manager.discover_async(added)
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
        if removing_current:
            if self.playlist.is_empty:
                self.audio_engine.stop()
            else:
                self._start_current_track()
        self.say(f"removed: {removed.display_title}", "ok")

    def dedupe_playlist(self) -> None:
        removed = self.playlist.deduplicate()
        if removed:
            self.say(f"removed {removed} duplicate track(s)", "ok")
        else:
            self.say("no duplicates found", "info")

    def export_playlist(self, path: str) -> None:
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
        self.say(f"sleep timer: {self.sleep_timer.format_remaining()} ({action})", "ok")

    def set_sleep_timer_tracks(self, count: int, action: str = "pause") -> None:
        self.sleep_timer.start_tracks(count, action=action)
        self.say(f"sleep timer: {self.sleep_timer.format_remaining()} ({action})", "ok")

    def cancel_sleep_timer(self) -> None:
        self.sleep_timer.cancel()
        self.audio_engine.cancel_fade()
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
        self.say(f"view: {mode.value}", "ok")

    def set_visualizer(self, style: VisualizerStyle) -> None:
        self._visualizer = style
        self.say(f"visualizer: {style.value}", "ok")

    def set_show_art(self, enabled: bool | None = None) -> None:
        self._show_art = (not self._show_art) if enabled is None else bool(enabled)
        if self._show_art:
            self._load_cover_for_track(self.playlist.current())
        else:
            self._cover_bytes = None
        self.say(f"album art {'on' if self._show_art else 'off'}", "ok")

    # ------------------------------------------------------------------
    # Spotify MENU import flow (URL -> background fetch -> add/replace)
    # ------------------------------------------------------------------

    @property
    def spotify_import_phase(self) -> str:
        with self._spotify_lock:
            return self._spotify_phase

    def _set_spotify_status(self, text: str, level: str = "info") -> None:
        self._message = StatusMessage(
            text=str(text),
            level=level,
            until=time.monotonic() + 3600.0,
        )

    def open_spotify_import(self) -> None:
        with self._spotify_lock:
            thread_busy = (
                self._spotify_import_thread is not None
                and self._spotify_import_thread.is_alive()
            )
            if not thread_busy:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                self._spotify_cancel_event = threading.Event()
                self._spotify_progress_text = ""
        if thread_busy:
            self._set_spotify_status("Spotify import already in progress…", "info")
        else:
            self._set_spotify_status(
                "Paste a Spotify track or playlist link, then press Enter · Esc cancel",
                "info",
            )

    def start_spotify_import(self, url: str) -> bool:
        if parse_spotify_url(url) is None:
            self.say("not a valid Spotify track or playlist link", "err")
            return False
        with self._spotify_lock:
            if (
                self._spotify_import_thread is not None
                and self._spotify_import_thread.is_alive()
            ):
                self.say("Spotify import already in progress", "warn")
                return False
            cancel_event = threading.Event()
            self._spotify_cancel_event = cancel_event
            self._spotify_phase = "working"
            self._spotify_import_result = None
            self._spotify_progress_text = "Starting Spotify import…"
            thread = threading.Thread(
                target=self._spotify_import_worker,
                args=(url, cancel_event),
                name="mp3play-spotify-import",
                daemon=True,
            )
            self._spotify_import_thread = thread
        self._set_spotify_status("Starting Spotify import…", "info")
        thread.start()
        self._render_if_tty(force=True)
        return True

    def _spotify_worker_progress(self, msg: str) -> None:
        with self._spotify_lock:
            self._spotify_progress_text = str(msg)
        if not self._closed:
            GLib.idle_add(self._on_spotify_import_progress, str(msg))

    def _on_spotify_import_progress(self, msg: str) -> bool:
        if self._closed:
            return False
        if self.spotify_import_phase != "working":
            return False
        self._set_spotify_status(msg, "info")
        self._render_if_tty()
        return False

    def _spotify_import_worker(self, url: str, cancel_event: threading.Event) -> None:
        result: ImportResult | None = None
        error: str | None = None
        cancelled = False
        try:
            if self._spotify_import_fn is not None:
                result = self._spotify_import_fn(
                    url,
                    progress_cb=self._spotify_worker_progress,
                    cancel_cb=cancel_event.is_set,
                )
            else:
                importer = build_importer(
                    self.config,
                    xdg_cache_dir=self.xdg_paths.cache_dir,
                    download_missing=True,
                    supported_exts=self.config.supported_exts,
                )
                result = importer.import_url(
                    url,
                    progress_cb=self._spotify_worker_progress,
                    cancel_cb=cancel_event.is_set,
                )
        except SpotifyImportCancelled:
            cancelled = True
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
        if cancel_event.is_set():
            cancelled = True
        if not self._closed:
            GLib.idle_add(
                self._on_spotify_import_finished,
                result,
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
        with self._spotify_lock:
            self._spotify_import_thread = None
            if cancel_event.is_set() or cancelled:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                self.say("Spotify import cancelled", "info")
                self._render_if_tty(force=True)
                return False
            if error:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                self.say(f"Spotify import failed: {error}", "err")
                self._render_if_tty(force=True)
                return False
            if result is None or not result.paths:
                self._spotify_phase = "input"
                self._spotify_import_result = None
                skipped = len(result.failures) if result is not None else 0
                missing = len(result.missing) if result is not None else 0
                detail = f" ({skipped} failed, {missing} missing)" if (skipped or missing) else ""
                self.say(f"no playable tracks resolved from Spotify{detail}", "err")
                self._render_if_tty(force=True)
                return False
            self._spotify_import_result = result
            self._spotify_phase = "choice"

        skipped = len(result.failures) + len(result.missing)
        extra = f" · {skipped} skipped" if skipped else ""
        self._set_spotify_status(
            f"Spotify ready: {len(result.paths)} track(s) "
            f"({result.downloaded} downloaded, {result.existing} existing){extra} — "
            "[r] replace playlist · [a] add to current · Esc cancel",
            "ok",
        )
        self._render_if_tty(force=True)
        return False

    def cancel_spotify_import(self) -> None:
        with self._spotify_lock:
            self._spotify_cancel_event.set()
            self._spotify_phase = "input"
            self._spotify_import_result = None
        self._message = StatusMessage()
        self._render_if_tty(force=True)

    def _hydrate_imported_tracks(self, paths: Sequence[str]) -> list[Track]:
        tracks: list[Track] = []
        for raw_path in paths:
            abs_path = os.path.abspath(os.path.expanduser(raw_path))
            tr = Track(path=abs_path)
            if abs_path in self._favorites or tr.path in self._favorites:
                tr.favorite = True
            tr.play_count = self._play_counts.get(
                abs_path, self._play_counts.get(tr.path, tr.play_count)
            )
            tracks.append(tr)
        if tracks:
            try:
                self.metadata_manager.discover_sync(tracks, allow_gstreamer=True)
            except Exception:
                pass
        return tracks

    def apply_spotify_import(self, choice: str) -> None:
        """Apply a resolved Spotify import as ``"replace"`` or ``"add"``."""
        with self._spotify_lock:
            result = self._spotify_import_result
            self._spotify_import_result = None
            self._spotify_phase = "input"
        if result is None or not result.paths:
            self.say("no resolved Spotify tracks to apply", "err")
            return

        tracks = self._hydrate_imported_tracks(result.paths)
        mode = "replace" if str(choice).strip().lower().startswith("r") else "add"
        if mode == "replace":
            self.playlist.replace_tracks(tracks)
            self.input_handler.playlist_cursor = 0
            self._search_matches = []
            self.audio_engine.loop.clear()
            if self._running:
                self._start_current_track()
            self.say(
                f"Replaced playlist with {len(tracks)} Spotify track(s)",
                "ok",
            )
        else:
            was_empty = self.playlist.is_empty
            self.playlist.add_tracks(tracks)
            if was_empty and self._running:
                self._start_current_track()
            self.say(
                f"Added {len(tracks)} Spotify track(s) to current playlist",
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
            self._search_matches = []
            return []
        ranked = self.playlist.search_all(q, limit=100)
        self._search_matches = [order_idx for order_idx, _tr, _score in ranked]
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

    # ------------------------------------------------------------------
    # Snapshot building & rendering
    # ------------------------------------------------------------------

    def build_snapshot(self) -> PlayerSnapshot:
        """Construct an immutable ``PlayerSnapshot`` for the current tick."""
        cur = self.playlist.current()
        nxt = self.playlist.peek_next()
        mode = self.input_handler.mode
        total = self.playlist.total
        cur_idx = self.playlist.current_index

        if self._visualizer != VisualizerStyle.OFF:
            bars, peaks, vu = self.audio_engine.sample_spectrum(_SPECTRUM_BAR_COUNT)
        else:
            bars, peaks, vu = (), (), 0.0

        # Build playlist items efficiently for renderer
        if mode == PlayerMode.SEARCH and self._search_matches:
            # Ensure every search match index is present for _dash_search_panel
            playlist_items = self.playlist.get_window(0, total) if total <= 500 else [
                item
                for m_idx in self._search_matches
                for item in self.playlist.get_window(m_idx, 1)
            ]
            cursor_val = self.input_handler.search_cursor
        else:
            focus = self.input_handler.playlist_cursor if mode == PlayerMode.PLAYLIST else cur_idx
            if total <= _PLAYLIST_WINDOW_RADIUS * 2:
                start = 0
                count = total
            else:
                start = max(0, focus - _PLAYLIST_WINDOW_RADIUS)
                count = _PLAYLIST_WINDOW_RADIUS * 2
            playlist_items = self.playlist.get_window(start, count)
            cursor_val = self.input_handler.playlist_cursor

        pos_ns = self.position_ns
        if pos_ns > 0:
            self._last_saved_position_ns = pos_ns

        return PlayerSnapshot(
            track=cur,
            next_track=nxt,
            track_index=cur_idx,
            total_tracks=total,
            position_ns=pos_ns,
            duration_ns=self.duration_ns,
            status=self.audio_engine.status,
            mode=mode,
            view_mode=self._view_mode,
            repeat=self.playlist.repeat,
            shuffle=self.playlist.shuffle,
            audio=self.audio_engine.settings.copy(),
            loop=self.audio_engine.loop.copy(),
            timer=self.sleep_timer.snapshot(),
            queue_len=self.playlist.queue_len,
            spectrum_bars=bars,
            spectrum_peaks=peaks,
            vu_level=vu,
            visualizer=self._visualizer,
            input_buffer=self.input_handler.buf,
            cursor_pos=self.input_handler.cursor,
            completion_hint=self.input_handler.completion_hint(self),
            message=self._message.copy(),
            playlist_items=playlist_items,
            playlist_scroll=self._playlist_scroll,
            playlist_cursor=cursor_val,
            search_query=self.input_handler.search_query,
            search_matches=list(self._search_matches),
            cover_bytes=self._cover_bytes if self._show_art else None,
            theme_name=self._theme_name,
            show_art=self._show_art,
            eq_selected_band=self.input_handler.eq_selected_band,
            spotify_phase=self._spotify_phase,
        )

    def _render_if_tty(self, *, force: bool = False) -> None:
        if not self.is_tty or self._closed:
            return
        snap = self.build_snapshot()
        self.renderer.render(snap, force=force)

    # ------------------------------------------------------------------
    # GLib MainLoop callbacks (tick, stdin, signals, resize)
    # ------------------------------------------------------------------

    def _on_tick(self) -> bool:
        if not self._running or self._closed:
            return False
        self.audio_engine.check_ab_loop()
        self._poll_sleep_timer()
        if not self._running or self._closed:
            return False
        force = self._pending_resize
        self._pending_resize = False
        self._render_if_tty(force=force)
        return True

    def _on_stdin(self, fd: int, condition: Any) -> bool:
        if not self._running or self._closed:
            return False
        if condition & (GLib.IO_HUP | GLib.IO_ERR | GLib.IO_NVAL):
            return False
        keys = read_keys_from_fd(fd, self.key_decoder)
        for key in keys:
            self.input_handler.handle_key(self, key)
            if not self._running or self._closed:
                return False
        self._render_if_tty()
        return True

    def _on_resize(self, _cols: int, _rows: int) -> None:
        self._pending_resize = True
        if self._running and not self._closed:
            GLib.idle_add(self._handle_resize_idle)

    def _handle_resize_idle(self) -> bool:
        if self._running and not self._closed and self._pending_resize:
            self._pending_resize = False
            self._render_if_tty(force=True)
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

    def _uninstall_signal_handlers(self) -> None:
        for sid in self._signal_source_ids:
            try:
                GLib.source_remove(sid)
            except Exception:
                pass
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
            self.metadata_manager.discover_async(self.playlist.tracks)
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

        if self._save_session_on_exit:
            self.save_session()

        if self._tick_source_id is not None:
            try:
                GLib.source_remove(self._tick_source_id)
            except Exception:
                pass
            self._tick_source_id = None

        if self._stdin_source_id is not None:
            try:
                GLib.source_remove(self._stdin_source_id)
            except Exception:
                pass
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
            self.term.register_resize_handler(self._on_resize)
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
            tick_ms = max(20, min(1000, int(self.config.tick_ms)))
            self._tick_source_id = GLib.timeout_add(tick_ms, self._on_tick)
            if self.is_tty:
                self._render_if_tty(force=True)
            if self._running:
                self.loop.run()
        finally:
            self.cleanup()

        return 0
