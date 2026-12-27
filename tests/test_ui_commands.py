"""Comprehensive unit tests for mp3play.ui, mp3play.commands, and mp3play.input_handler."""

from __future__ import annotations

import io
import os
import pty
import signal
import tempfile
import time
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mp3play.commands import (
    CommandContext,
    CommandRegistry,
    CommandSpec,
    create_default_registry,
)
from mp3play.input_handler import (
    InputHandler,
    KeyDecoder,
    TerminalManager,
    read_keys_from_fd,
)
from mp3play.models import (
    BUILTIN_EQ_PRESETS,
    EQ_BAND_COUNT,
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
    SortKey,
    StatusMessage,
    Track,
    TrackMetadata,
    ViewMode,
    VisualizerStyle,
)
from mp3play.parsers import GST_SECOND
from mp3play.themes import ColorCapability, cell_width, list_themes, strip_ansi
from mp3play.ui import TerminalRenderer
from tests.conftest_helpers import make_cover_png


# ---------------------------------------------------------------------------
# Shared test fixtures & full CommandContext mock
# ---------------------------------------------------------------------------


def _make_sample_tracks(count: int = 8) -> list[Track]:
    tracks: list[Track] = []
    for i in range(count):
        tracks.append(
            Track(
                path=f"/music/Artist_{i}/0{i + 1}_Track_{i + 1}.mp3",
                meta=TrackMetadata(
                    title=f"Track Title {i + 1}",
                    artist=f"Artist {i + 1}",
                    album=f"Album {(i // 3) + 1}",
                    genre="Synthwave" if i % 2 == 0 else "Jazz",
                    year=str(2020 + (i % 5)),
                    track_number=i + 1,
                    disc_number=1,
                    duration_ns=(180 + i * 25) * GST_SECOND,
                    bitrate=320,
                    sample_rate=44100,
                    channels=2,
                    codec="mp3",
                    file_size=7_500_000 + i * 250_000,
                    has_cover=(i % 2 == 0),
                ),
                favorite=(i % 3 == 0),
                play_count=i,
            )
        )
    return tracks


class MockCommandContext:
    """Complete, stateful mock implementing the ``CommandContext`` protocol."""

    def __init__(self, total_tracks: int = 10) -> None:
        self._current_track_index: int = 2
        self._total_tracks: int = total_tracks
        self._position_ns: int = 60 * GST_SECOND
        self._duration_ns: int | None = 200 * GST_SECOND
        self._audio: AudioSettings = AudioSettings()
        self._repeat_mode: RepeatMode = RepeatMode.OFF
        self._shuffle: bool = False
        self._loop_points: LoopPoints = LoopPoints()
        self._timer_state: SleepTimerState = SleepTimerState()
        self._theme_name: str = "catppuccin"
        self._view_mode: ViewMode = ViewMode.DASHBOARD
        self._visualizer_style: VisualizerStyle = VisualizerStyle.BARS
        self._show_art: bool = True
        self._command_history: list[str] = ["status", "vol 80"]
        self._bookmarks: list[str] = ["intro", "chorus", "solo"]
        self._search_matches: list[int] = [0, 2, 5]
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.messages: list[tuple[str, str]] = []
        self.mode_history: list[PlayerMode] = []

    def _rec(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))

    # Properties required by CommandContext
    @property
    def current_track_index(self) -> int:
        return self._current_track_index

    @property
    def total_tracks(self) -> int:
        return self._total_tracks

    @property
    def position_ns(self) -> int:
        return self._position_ns

    @property
    def duration_ns(self) -> int | None:
        return self._duration_ns

    @property
    def audio(self) -> AudioSettings:
        return self._audio

    @property
    def repeat_mode(self) -> RepeatMode:
        return self._repeat_mode

    @property
    def shuffle(self) -> bool:
        return self._shuffle

    @property
    def loop_points(self) -> LoopPoints:
        return self._loop_points

    @property
    def timer_state(self) -> SleepTimerState:
        return self._timer_state

    @property
    def theme_name(self) -> str:
        return self._theme_name

    @property
    def view_mode(self) -> ViewMode:
        return self._view_mode

    @property
    def visualizer_style(self) -> VisualizerStyle:
        return self._visualizer_style

    @property
    def show_art(self) -> bool:
        return self._show_art

    @property
    def command_history(self) -> Sequence[str]:
        return tuple(self._command_history)

    # Feedback & views
    def say(self, text: str, level: str = "info") -> None:
        self._rec("say", text, level)
        self.messages.append((text, level))

    def print_block(self, text: str) -> None:
        self._rec("print_block", text)

    def quit(self) -> None:
        self._rec("quit")

    def show_help(self) -> None:
        self._rec("show_help")

    def show_playlist(self) -> None:
        self._rec("show_playlist")

    def show_status(self) -> None:
        self._rec("show_status")

    def show_track_info(self) -> None:
        self._rec("show_track_info")

    def show_history(self) -> None:
        self._rec("show_history")

    def clear_screen(self) -> None:
        self._rec("clear_screen")

    # Playback & navigation
    def next_track(self) -> None:
        self._rec("next_track")

    def prev_track(self) -> None:
        self._rec("prev_track")

    def step_track(self, direction: int, count: int = 1) -> None:
        self._rec("step_track", direction, count)

    def jump_track(self, index: int) -> None:
        self._rec("jump_track", index)
        self._current_track_index = index

    def toggle_pause(self, force: bool | None = None) -> None:
        self._rec("toggle_pause", force)

    def seek_abs(self, position_ns: int) -> None:
        self._rec("seek_abs", position_ns)
        self._position_ns = position_ns

    def seek_relative(self, delta_secs: float) -> None:
        self._rec("seek_relative", delta_secs)

    def search_track(self, query: str) -> None:
        self._rec("search_track", query)

    # Audio DSP
    def set_volume(self, volume: float) -> None:
        self._rec("set_volume", volume)
        self._audio.volume = volume

    def set_muted(self, muted: bool | None = None) -> None:
        self._rec("set_muted", muted)
        self._audio.muted = (not self._audio.muted) if muted is None else muted

    def set_speed(self, speed: float) -> None:
        self._rec("set_speed", speed)
        self._audio.speed = speed

    def set_balance(self, balance: float) -> None:
        self._rec("set_balance", balance)
        self._audio.balance = balance

    def set_replay_gain(self, enabled: bool | None = None) -> None:
        self._rec("set_replay_gain", enabled)
        self._audio.replay_gain = (not self._audio.replay_gain) if enabled is None else enabled

    # Equalizer
    def open_eq(self) -> None:
        self._rec("open_eq")

    def show_eq(self) -> None:
        self._rec("show_eq")

    def set_eq_enabled(self, enabled: bool | None = None) -> None:
        self._rec("set_eq_enabled", enabled)
        self._audio.eq_enabled = (not self._audio.eq_enabled) if enabled is None else enabled

    def set_eq_preset(self, preset_name: str) -> None:
        self._rec("set_eq_preset", preset_name)
        self._audio.eq_preset = preset_name
        preset = BUILTIN_EQ_PRESETS.get(preset_name.lower())
        if preset is not None:
            self._audio.eq_bands = list(preset.bands)

    def set_eq_band(self, band_index: int, gain_db: float) -> None:
        self._rec("set_eq_band", band_index, gain_db)
        self._audio.eq_bands[band_index] = gain_db

    def reset_eq(self) -> None:
        self._rec("reset_eq")
        self._audio.eq_preset = "flat"
        self._audio.eq_bands = [0.0] * EQ_BAND_COUNT

    def get_eq_preset_names(self) -> Sequence[str]:
        return list(BUILTIN_EQ_PRESETS.keys())

    # Repeat, shuffle, A-B loop
    def set_shuffle(self, value: bool | None = None) -> None:
        self._rec("set_shuffle", value)
        self._shuffle = (not self._shuffle) if value is None else value

    def set_repeat(self, mode: RepeatMode) -> None:
        self._rec("set_repeat", mode)
        self._repeat_mode = mode

    def set_loop_a(self, position_ns: int | None = None) -> None:
        self._rec("set_loop_a", position_ns)
        self._loop_points.set_a(self._position_ns if position_ns is None else position_ns)

    def set_loop_b(self, position_ns: int | None = None) -> None:
        self._rec("set_loop_b", position_ns)
        self._loop_points.set_b(self._position_ns if position_ns is None else position_ns)

    def clear_loop(self) -> None:
        self._rec("clear_loop")
        self._loop_points.clear()

    # Up-next queue
    def queue_add(self, track_indices: list[int]) -> None:
        self._rec("queue_add", track_indices)

    def queue_list(self) -> None:
        self._rec("queue_list")

    def queue_clear(self) -> None:
        self._rec("queue_clear")

    def queue_remove(self, queue_pos: int) -> None:
        self._rec("queue_remove", queue_pos)

    # Bookmarks & favorites
    def bookmark_save(self, name: str, note: str = "") -> None:
        self._rec("bookmark_save", name, note)

    def bookmark_load(self, name: str) -> None:
        self._rec("bookmark_load", name)

    def bookmark_delete(self, name: str) -> None:
        self._rec("bookmark_delete", name)

    def bookmark_list(self) -> None:
        self._rec("bookmark_list")

    def get_bookmark_names(self) -> Sequence[str]:
        return list(self._bookmarks)

    def toggle_favorite(self, track_index: int | None = None) -> None:
        self._rec("toggle_favorite", track_index)

    def list_favorites(self) -> None:
        self._rec("list_favorites")

    def filter_favorites(self) -> None:
        self._rec("filter_favorites")

    # Playlist management
    def sort_playlist(self, key: SortKey, reverse: bool = False) -> None:
        self._rec("sort_playlist", key, reverse=reverse)

    def set_filter(self, query: str) -> None:
        self._rec("set_filter", query)

    def add_paths(self, paths: list[str], recursive: bool = False) -> None:
        self._rec("add_paths", paths, recursive=recursive)

    def remove_track(self, track_index: int | None = None) -> None:
        self._rec("remove_track", track_index)
        if self._total_tracks > 0:
            self._total_tracks -= 1

    def dedupe_playlist(self) -> None:
        self._rec("dedupe_playlist")

    def export_playlist(self, path: str) -> None:
        self._rec("export_playlist", path)

    # Sleep timer
    def set_sleep_timer_time(self, seconds: float, action: str = "pause") -> None:
        self._rec("set_sleep_timer_time", seconds, action=action)

    def set_sleep_timer_tracks(self, count: int, action: str = "pause") -> None:
        self._rec("set_sleep_timer_tracks", count, action=action)

    def cancel_sleep_timer(self) -> None:
        self._rec("cancel_sleep_timer")

    def show_sleep_timer(self) -> None:
        self._rec("show_sleep_timer")

    # UI preferences
    def set_theme(self, name: str) -> None:
        self._rec("set_theme", name)
        self._theme_name = name

    def next_theme(self) -> None:
        self._rec("next_theme")

    def set_view_mode(self, mode: ViewMode) -> None:
        self._rec("set_view_mode", mode)
        self._view_mode = mode

    def set_visualizer(self, style: VisualizerStyle) -> None:
        self._rec("set_visualizer", style)
        self._visualizer_style = style

    def set_show_art(self, enabled: bool | None = None) -> None:
        self._rec("set_show_art", enabled)
        self._show_art = (not self._show_art) if enabled is None else enabled

    # Spotify import
    def open_spotify(self) -> None:
        self._rec("open_spotify")

    def spotify_import(self, url: str, mode: str = "prompt") -> None:
        self._rec("spotify_import", url, mode=mode)

    def cancel_spotify_import(self) -> None:
        self._rec("cancel_spotify_import")

    def show_spotify_status(self) -> None:
        self._rec("show_spotify_status")

    def set_spotify_music_dir(self, path: str | None = None) -> None:
        self._rec("set_spotify_music_dir", path)

    def set_spotify_download_missing(self, enabled: bool | None = None) -> None:
        self._rec("set_spotify_download_missing", enabled)

    def set_spotify_format(
        self, fmt: str | None = None, quality: str | None = None
    ) -> None:
        self._rec("set_spotify_format", fmt, quality)

    def set_spotify_quality(self, quality: str | None = None) -> None:
        self._rec("set_spotify_quality", quality)

    # Live search & modal hooks
    def update_search(self, query: str) -> list[int]:
        self._rec("update_search", query)
        if query == "nomatch":
            self._search_matches = []
        elif query:
            self._search_matches = [0, 3, 7]
        else:
            self._search_matches = list(range(self._total_tracks))
        return list(self._search_matches)

    def get_search_matches(self) -> list[int]:
        return list(self._search_matches)

    def on_mode_change(self, mode: PlayerMode) -> None:
        self._rec("on_mode_change", mode)
        self.mode_history.append(mode)


# ===========================================================================
# 1. TerminalRenderer Tests
# ===========================================================================


class TestTerminalRenderer(unittest.TestCase):
    """Tests for COMPACT & DASHBOARD views, themes, visualizers, art, and blocks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cover_png = make_cover_png((137, 180, 250), (64, 64))
        cls.tracks = _make_sample_tracks(10)
        cls.registry = create_default_registry()

    def _make_snapshot(self, **overrides: Any) -> PlayerSnapshot:
        base: dict[str, Any] = {
            "track": self.tracks[0],
            "next_track": self.tracks[1],
            "track_index": 0,
            "total_tracks": len(self.tracks),
            "position_ns": 75 * GST_SECOND,
            "duration_ns": 180 * GST_SECOND,
            "status": PlaybackStatus.PLAYING,
            "mode": PlayerMode.NORMAL,
            "view_mode": ViewMode.DASHBOARD,
            "repeat": RepeatMode.ALL,
            "shuffle": True,
            "audio": AudioSettings(
                volume=0.85,
                speed=1.25,
                balance=-0.2,
                replay_gain=True,
                eq_enabled=True,
                eq_preset="rock",
                eq_bands=list(BUILTIN_EQ_PRESETS["rock"].bands),
            ),
            "loop": LoopPoints(start_ns=30 * GST_SECOND, end_ns=120 * GST_SECOND),
            "timer": SleepTimerState(active=True, mode="tracks", remaining_tracks=2),
            "queue_len": 2,
            "spectrum_bars": tuple(0.15 + 0.75 * ((i * 5 % 11) / 10.0) for i in range(32)),
            "spectrum_peaks": tuple(min(1.0, 0.3 + 0.7 * ((i * 5 % 11) / 10.0)) for i in range(32)),
            "vu_level": 0.72,
            "visualizer": VisualizerStyle.BARS,
            "input_buffer": "",
            "cursor_pos": 0,
            "completion_hint": "",
            "message": StatusMessage(text="Loaded", level="ok", until=time.monotonic() + 60.0),
            "playlist_items": [(i, t, i in (2, 4)) for i, t in enumerate(self.tracks)],
            "playlist_scroll": 0,
            "playlist_cursor": 1,
            "search_query": "Track",
            "search_matches": [0, 1, 2, 3],
            "cover_bytes": self.cover_png,
            "theme_name": "catppuccin",
            "show_art": True,
            "eq_selected_band": 2,
        }
        base.update(overrides)
        return PlayerSnapshot(**base)

    def test_full_matrix_all_themes_visualizers_modes_art_and_sizes(self) -> None:
        """Every line across 7 themes x 5 viz x 6 modes x 2 views x art/no-art x 3 sizes <= cols."""
        themes = list_themes()
        self.assertEqual(len(themes), 7)
        sizes = ((40, 12), (80, 24), (160, 48))

        for theme in themes:
            r = TerminalRenderer(
                stream=io.StringIO(),
                theme_name=theme,
                capability=ColorCapability.TRUECOLOR,
                is_tty=True,
            )
            for mode in PlayerMode:
                for viz in VisualizerStyle:
                    for cover in (self.cover_png, None):
                        snap = self._make_snapshot(
                            theme_name=theme,
                            mode=mode,
                            visualizer=viz,
                            cover_bytes=cover,
                            input_buffer="theme dr" if mode == PlayerMode.NORMAL else "",
                            cursor_pos=8 if mode == PlayerMode.NORMAL else 0,
                            completion_hint="acula" if mode == PlayerMode.NORMAL else "",
                        )
                        for cols, rows in sizes:
                            c_lines = r.render_compact_lines(snap, cols, rows)
                            self.assertGreaterEqual(len(c_lines), 1)
                            self.assertLessEqual(len(c_lines), rows)
                            for idx, ln in enumerate(c_lines):
                                self.assertLessEqual(
                                    cell_width(ln),
                                    cols,
                                    f"COMPACT overflow {theme}/{mode}/{viz}/{cols}x{rows} L{idx}",
                                )

                            d_lines = r.render_dashboard_lines(snap, cols, rows)
                            self.assertEqual(len(d_lines), rows)
                            for idx, ln in enumerate(d_lines):
                                self.assertLessEqual(
                                    cell_width(ln),
                                    cols,
                                    f"DASHBOARD overflow {theme}/{mode}/{viz}/{cols}x{rows} L{idx}",
                                )

    def test_no_color_emits_zero_ansi_everywhere(self) -> None:
        """ColorCapability.NONE must emit zero ANSI escapes in views and all static blocks."""
        r = TerminalRenderer(
            stream=io.StringIO(),
            theme_name="dracula",
            capability=ColorCapability.NONE,
            is_tty=True,
        )
        for mode in PlayerMode:
            for viz in VisualizerStyle:
                for cover in (self.cover_png, None):
                    snap = self._make_snapshot(
                        mode=mode,
                        visualizer=viz,
                        cover_bytes=cover,
                        input_buffer="vol 50" if mode == PlayerMode.NORMAL else "",
                        cursor_pos=3 if mode == PlayerMode.NORMAL else 0,
                    )
                    for cols, rows in ((40, 12), (80, 24), (160, 48)):
                        for ln in r.render_compact_lines(snap, cols, rows):
                            self.assertNotIn("\x1b", ln)
                            self.assertLessEqual(cell_width(ln), cols)
                        for ln in r.render_dashboard_lines(snap, cols, rows):
                            self.assertNotIn("\x1b", ln)
                            self.assertLessEqual(cell_width(ln), cols)

        # Static block renderers
        bms = [Bookmark("chorus", self.tracks[0].path, 45 * GST_SECOND, note="great hook")]
        blocks = [
            r.render_playlist_block([(i, t, i == 1) for i, t in enumerate(self.tracks)], 0),
            r.render_playlist_block([], 0),
            r.render_status_block(self._make_snapshot()),
            r.render_track_info_block(self.tracks[0], cover_bytes=self.cover_png),
            r.render_track_info_block(self.tracks[0], cover_bytes=None),
            r.render_help_block(self.registry.commands),
            r.render_eq_block(self._make_snapshot().audio),
            r.render_bookmarks_block(bms),
            r.render_bookmarks_block([]),
        ]
        for blk in blocks:
            self.assertNotIn("\x1b", blk)

    def test_cjk_emoji_and_extreme_narrow_clamping(self) -> None:
        """Wide Unicode characters and tiny terminal sizes never overflow cols."""
        cjk_track = Track(
            path="/music/日本語の曲_🎵_超長いファイル名テスト.mp3",
            meta=TrackMetadata(
                title="夜に駆ける — とても長い日本語タイトル 🎵✨",
                artist="アーティスト名 日本語",
                album="アルバム名・特別版",
                duration_ns=260 * GST_SECOND,
                bitrate=320,
                sample_rate=48000,
                channels=2,
                codec="flac",
            ),
            favorite=True,
        )
        r = TerminalRenderer(
            stream=io.StringIO(),
            capability=ColorCapability.TRUECOLOR,
            is_tty=True,
        )
        for mode in PlayerMode:
            snap = self._make_snapshot(
                track=cjk_track,
                next_track=cjk_track,
                mode=mode,
                input_buffer="filter 日本語テスト文字列あいうえお" if mode == PlayerMode.NORMAL else "",
                cursor_pos=12 if mode == PlayerMode.NORMAL else 0,
                completion_hint="候補テキスト",
                playlist_items=[(0, cjk_track, True)],
                search_query="日本語🎵",
                search_matches=[0],
            )
            for cols, rows in ((1, 1), (8, 4), (20, 6), (40, 12)):
                for ln in r.render_compact_lines(snap, cols, rows):
                    self.assertLessEqual(cell_width(ln), cols)
                d_lines = r.render_dashboard_lines(snap, cols, rows)
                self.assertEqual(len(d_lines), rows)
                for ln in d_lines:
                    self.assertLessEqual(cell_width(ln), cols)

    def test_alt_screen_sync_output_diff_skip_and_view_switch(self) -> None:
        """DASHBOARD uses alt-screen + DEC 2026 sync output; identical frames skip; COMPACT switches cleanly."""
        buf = io.StringIO()
        r = TerminalRenderer(stream=buf, capability=ColorCapability.TRUECOLOR, is_tty=True)
        snap_dash = self._make_snapshot(view_mode=ViewMode.DASHBOARD)

        # First DASHBOARD render enters alt screen and emits synchronized output
        drawn = r.render(snap_dash, size=(80, 24))
        self.assertTrue(drawn)
        self.assertTrue(r.in_alt_screen)
        out1 = buf.getvalue()
        self.assertIn("\x1b[?1049h", out1)
        self.assertIn("\x1b[?25l", out1)
        self.assertIn("\x1b[?2026h", out1)
        self.assertIn("\x1b[?2026l", out1)

        # Identical second frame is skipped (0 bytes written)
        pos_before = buf.tell()
        self.assertFalse(r.render(snap_dash, size=(80, 24)))
        self.assertEqual(buf.tell(), pos_before)

        # force=True redraws
        self.assertTrue(r.render(snap_dash, size=(80, 24), force=True))
        self.assertGreater(buf.tell(), pos_before)

        # Resize invalidates frame cache
        self.assertTrue(r.render(snap_dash, size=(100, 30)))

        # Theme switch via snapshot invalidates cache and updates active theme
        snap_nord = self._make_snapshot(view_mode=ViewMode.DASHBOARD, theme_name="nord")
        self.assertTrue(r.render(snap_nord, size=(100, 30)))
        self.assertEqual(r.theme_name, "nord")

        # Switching to COMPACT leaves alt screen and draws inline 3-line HUD
        pos_before_compact = buf.tell()
        snap_compact = self._make_snapshot(view_mode=ViewMode.COMPACT, visualizer=VisualizerStyle.BARS)
        self.assertTrue(r.render(snap_compact, size=(80, 24)))
        self.assertFalse(r.in_alt_screen)
        compact_out = buf.getvalue()[pos_before_compact:]
        self.assertIn("\x1b[?1049l", compact_out)
        self.assertIn("\x1b[?25h", compact_out)
        self.assertIn("\x1b[?2026h", compact_out)
        self.assertIn("\x1b[?2026l", compact_out)

        # Identical compact frame skipped
        pos_c2 = buf.tell()
        self.assertFalse(r.render(snap_compact, size=(80, 24)))
        self.assertEqual(buf.tell(), pos_c2)

        # Turning off visualizer shrinks inline HUD from 3 lines -> 2 lines cleanly
        snap_compact_noviz = self._make_snapshot(view_mode=ViewMode.COMPACT, visualizer=VisualizerStyle.OFF)
        self.assertTrue(r.render(snap_compact_noviz, size=(80, 24)))
        self.assertEqual(r._inline_lines, 2)

        # print_block clears inline HUD before writing text
        r.print_block("Hello Block")
        self.assertEqual(r._inline_lines, 0)
        self.assertTrue(buf.getvalue().endswith("Hello Block\n"))

    def test_cleanup_is_strictly_idempotent(self) -> None:
        """cleanup() restores terminal once; repeated calls write zero bytes."""
        # Case 1: from DASHBOARD
        buf1 = io.StringIO()
        r1 = TerminalRenderer(stream=buf1, capability=ColorCapability.TRUECOLOR, is_tty=True)
        r1.render(self._make_snapshot(view_mode=ViewMode.DASHBOARD), size=(80, 24))
        self.assertTrue(r1.in_alt_screen)
        r1.cleanup()
        self.assertFalse(r1.in_alt_screen)
        self.assertIn("\x1b[?1049l", buf1.getvalue())
        self.assertIn("\x1b[?25h", buf1.getvalue())
        self.assertTrue(buf1.getvalue().endswith("\x1b[0m"))
        pos_after_first = buf1.tell()
        r1.cleanup()
        self.assertEqual(buf1.tell(), pos_after_first)

        # Case 2: from COMPACT
        buf2 = io.StringIO()
        r2 = TerminalRenderer(stream=buf2, capability=ColorCapability.ANSI256, is_tty=True)
        r2.render(self._make_snapshot(view_mode=ViewMode.COMPACT), size=(80, 24))
        r2.cleanup()
        self.assertEqual(r2._inline_lines, 0)
        pos2 = buf2.tell()
        r2.cleanup()
        self.assertEqual(buf2.tell(), pos2)

        # Case 3: non-TTY
        buf3 = io.StringIO()
        r3 = TerminalRenderer(stream=buf3, is_tty=False)
        self.assertFalse(r3.render(self._make_snapshot(), size=(80, 24)))
        r3.cleanup()
        self.assertEqual(buf3.getvalue(), "")

    def test_noninteractive_track_format_backward_compat(self) -> None:
        """Non-TTY track announcement matches classic mp3play exact string."""
        trk = Track("/home/user/Music/03_groove.mp3")
        self.assertEqual(
            TerminalRenderer.format_noninteractive_track(trk, 2, 12),
            "▶ 03_groove.mp3  (3/12)",
        )

    def test_progress_bar_ab_loop_markers_and_windowed_playlist(self) -> None:
        """Progress bar renders A-B loop markers and windowed playlist highlights correctly."""
        r = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.NONE, is_tty=True)
        snap = self._make_snapshot(
            loop=LoopPoints(start_ns=20 * GST_SECOND, end_ns=140 * GST_SECOND),
            position_ns=80 * GST_SECOND,
            duration_ns=180 * GST_SECOND,
            mode=PlayerMode.PLAYLIST,
            # Simulate a pre-windowed slice from Playlist.get_window(5, 5)
            playlist_items=[(i, self.tracks[i], i == 7) for i in range(5, 10)],
            playlist_scroll=5,
            playlist_cursor=7,
            total_tracks=10,
        )
        lines = r.render_dashboard_lines(snap, 80, 24)
        joined = "\n".join(lines)
        self.assertIn("[", joined)
        self.assertIn("]", joined)
        self.assertIn("A-B 0:20–2:20", joined)
        self.assertIn("8/10", joined)
        self.assertIn("▸   8.", joined)

    def test_nan_inf_corrupt_cover_and_empty_snapshot_resilience(self) -> None:
        """NaN/Inf spectrum/VU, corrupt cover bytes, and default empty snapshot render safely."""
        r = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.NONE, is_tty=True)
        empty = PlayerSnapshot()
        for cols, rows in ((40, 12), (80, 24)):
            self.assertEqual(len(r.render_dashboard_lines(empty, cols, rows)), rows)
            self.assertGreaterEqual(len(r.render_compact_lines(empty, cols, rows)), 1)

        # NaN VU should clamp to 0.0 (all empty ▱, not filled ▰)
        vu = r._render_vu_meter(float("nan"), width=6)
        self.assertNotIn("▰", vu)
        self.assertIn("▱" * 6, vu)

        # Corrupt cover bytes + NaN/Inf spectrum values must fall back cleanly
        bad = self._make_snapshot(
            cover_bytes=b"definitely-not-a-png",
            spectrum_bars=(float("nan"), float("inf"), float("-inf"), 0.5),
            spectrum_peaks=(float("nan"), 1.5, -0.5, 0.8),
            vu_level=float("nan"),
        )
        lines = r.render_dashboard_lines(bad, 80, 24)
        self.assertEqual(len(lines), 24)
        for ln in lines:
            self.assertLessEqual(cell_width(ln), 80)

    def test_color_capabilities_and_static_blocks_rich(self) -> None:
        """TRUECOLOR/ANSI256/ANSI16 produce expected SGR codes and all 6 block renderers work."""
        r_tc = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.TRUECOLOR, is_tty=True)
        r_256 = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.ANSI256, is_tty=True)
        r_16 = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.ANSI16, is_tty=True)

        snap = self._make_snapshot(cover_bytes=self.cover_png)
        tc_dash = "\n".join(r_tc.render_dashboard_lines(snap, 80, 24))
        self.assertIn("\x1b[38;2;", tc_dash)
        self.assertIn("▀", tc_dash)  # Half-block TrueColor album art

        c256_dash = "\n".join(r_256.render_dashboard_lines(snap, 80, 24))
        self.assertIn("\x1b[38;5;", c256_dash)

        c16_dash = "\n".join(r_16.render_dashboard_lines(snap, 80, 24))
        self.assertNotIn("\x1b[38;2;", c16_dash)
        self.assertIn("\x1b[", c16_dash)

        # All 6 colored block renderers contain expected content
        pl_plain = r_tc.render_playlist_block(self.tracks[:3], 1, queued_indices={2}, use_color=False)
        self.assertNotIn("\x1b", pl_plain)
        self.assertIn("=   2.", pl_plain)
        self.assertIn("[+]", pl_plain)

        pl_rich = r_tc.render_playlist_block([(0, self.tracks[0]), (1, self.tracks[1])], 0, queued_indices={1})
        self.assertIn("\x1b[", pl_rich)
        self.assertIn("Track Title 1", strip_ansi(pl_rich))

        st_rich = r_tc.render_status_block(snap)
        self.assertIn("Player Status", strip_ansi(st_rich))
        self.assertIn("1.25x", strip_ansi(st_rich))

        ti_rich = r_tc.render_track_info_block(self.tracks[0], cover_bytes=self.cover_png)
        self.assertIn("320 kbps", strip_ansi(ti_rich))
        self.assertIn("44.1 kHz", strip_ansi(ti_rich))

        help_rich = r_tc.render_help_block(self.registry.commands)
        self.assertIn("MENU Mode Keys", strip_ansi(help_rich))
        self.assertIn("volume", strip_ansi(help_rich))

        eq_rich = r_tc.render_eq_block(snap.audio)
        self.assertIn("10-Band EQ", strip_ansi(eq_rich))
        self.assertIn("29Hz", strip_ansi(eq_rich))

        bms = [Bookmark("drop", self.tracks[0].path, 65 * GST_SECOND, note="heavy bass")]
        bm_rich = r_tc.render_bookmarks_block(bms)
        self.assertIn("drop", strip_ansi(bm_rich))
        self.assertIn("heavy bass", strip_ansi(bm_rich))

    def test_rich_blocks_escape_bracket_markup_and_nan_safety(self) -> None:
        """Square brackets in titles/filenames/notes/usages never break Rich markup."""
        r_tc = TerminalRenderer(
            stream=io.StringIO(), capability=ColorCapability.TRUECOLOR, is_tty=True
        )
        tr = Track(
            path="/music/Band - Song [Live] [bold] [2024].mp3",
            meta=TrackMetadata(title="Song [/b] [2024]", artist="Act [feat. X]"),
        )
        audio = AudioSettings(
            eq_preset="custom[/title]",
            eq_bands=[float("nan"), float("inf"), float("-inf"), 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        )
        snap = self._make_snapshot(track=tr, audio=audio)

        st_plain = strip_ansi(r_tc.render_status_block(snap))
        self.assertIn("Song [/b] [2024]", st_plain)
        self.assertIn("custom[/title]", st_plain)

        ti_plain = strip_ansi(r_tc.render_track_info_block(tr))
        self.assertIn("Band - Song [Live] [bold] [2024].mp3", ti_plain)
        self.assertIn("Song [/b] [2024]", ti_plain)

        help_plain = strip_ansi(r_tc.render_help_block(self.registry.commands))
        self.assertIn("play [track]", help_plain)
        self.assertIn("pause [on|off]", help_plain)
        self.assertIn("next [count]", help_plain)
        self.assertIn("[ / ] / \\", help_plain)

        eq_plain = strip_ansi(r_tc.render_eq_block(audio))
        self.assertIn("custom[/title]", eq_plain)

        bm = Bookmark("bm[/a]", "/music/a[bold].mp3", 10 * GST_SECOND, note="[solo] [/end]")
        bm_plain = strip_ansi(r_tc.render_bookmarks_block([bm]))
        self.assertIn("bm[/a]", bm_plain)
        self.assertIn("a[bold].mp3", bm_plain)
        self.assertIn("[solo] [/end]", bm_plain)

        # Direct _render_progress_bar with NaN/Inf must not raise
        for bad_frac in (float("nan"), float("inf"), float("-inf")):
            bar = r_tc._render_progress_bar(bad_frac, 12)
            self.assertEqual(cell_width(bar), 12)

    def test_spotify_modal_rendering_all_phases_and_help_docs(self) -> None:
        """Spotify modal renders live validation, progress, scrollable preview, and help/MENU hints."""
        preview = (
            ("existing", "Artist One - Existing Song", ""),
            ("downloaded", "Artist Two - Fresh Track", ""),
            ("missing", "Artist Three - Local Missing", "not in library"),
            ("failed", "夜に駆ける 🎵 - 日本語トラック", "検索に失敗しました"),
        )
        for cap in (ColorCapability.TRUECOLOR, ColorCapability.NONE):
            r = TerminalRenderer(stream=io.StringIO(), capability=cap, is_tty=True)
            cases = [
                self._make_snapshot(
                    mode=PlayerMode.SPOTIFY,
                    spotify_phase="input",
                    input_buffer="https://open.spotify.com/album/4aawyAB9vmqN3uQ7FjRGTy",
                    cursor_pos=54,
                    spotify_music_dir="~/Music",
                    spotify_format="mp3 320k",
                ),
                self._make_snapshot(
                    mode=PlayerMode.SPOTIFY,
                    spotify_phase="input",
                    input_buffer="not-a-spotify-link",
                    cursor_pos=18,
                    spotify_music_dir="~/Music",
                    spotify_format="local-only",
                ),
                self._make_snapshot(
                    mode=PlayerMode.SPOTIFY,
                    spotify_phase="input",
                    spotify_error="Spotify import failed: network error",
                    spotify_preview=preview[2:],
                    spotify_cursor=0,
                    spotify_music_dir="~/Music",
                    spotify_format="mp3 320k",
                ),
                self._make_snapshot(
                    mode=PlayerMode.SPOTIFY,
                    spotify_phase="working",
                    spotify_progress="[2/4] Artist Two - Fresh Track",
                    spotify_music_dir="~/Music",
                    spotify_format="flac",
                ),
                self._make_snapshot(
                    mode=PlayerMode.SPOTIFY,
                    spotify_phase="choice",
                    spotify_summary="2 track(s) ready (1 downloaded, 1 existing, 1 missing, 1 failed)",
                    spotify_preview=preview,
                    spotify_cursor=1,
                    spotify_music_dir="~/Music",
                    spotify_format="mp3 320k",
                ),
            ]
            for snap in cases:
                for cols, rows in ((1, 1), (8, 4), (40, 12), (80, 24), (120, 32)):
                    d_lines = r.render_dashboard_lines(snap, cols, rows)
                    self.assertEqual(len(d_lines), rows)
                    for ln in d_lines:
                        self.assertLessEqual(cell_width(ln), cols)
                        if cap == ColorCapability.NONE:
                            self.assertNotIn("\x1b", ln)
                    c_lines = r.render_compact_lines(snap, cols, rows)
                    for ln in c_lines:
                        self.assertLessEqual(cell_width(ln), cols)
                        if cap == ColorCapability.NONE:
                            self.assertNotIn("\x1b", ln)

            # Live validation badge in input phase
            valid_dash = strip_ansi("\n".join(r.render_dashboard_lines(cases[0], 90, 24)))
            self.assertIn("Valid Spotify album", valid_dash)
            self.assertIn("mp3 320k", valid_dash)

            # Working phase progress
            working_dash = strip_ansi("\n".join(r.render_dashboard_lines(cases[3], 90, 24)))
            self.assertIn("[2/4] Artist Two - Fresh Track", working_dash)

            # Choice phase summary + status badges
            choice_dash = strip_ansi("\n".join(r.render_dashboard_lines(cases[4], 100, 28)))
            self.assertIn("2 track(s) ready", choice_dash)
            self.assertIn("[LOCAL]", choice_dash)
            self.assertIn("[NEW]", choice_dash)
            self.assertIn("[MISS]", choice_dash)
            self.assertIn("[FAIL]", choice_dash)

            # MENU hints and Help views include Spotify
            menu_dash = strip_ansi(
                "\n".join(r.render_dashboard_lines(self._make_snapshot(mode=PlayerMode.MENU), 120, 24))
            )
            self.assertIn("S:spotify", menu_dash)
            menu_compact = strip_ansi(
                "\n".join(
                    r.render_compact_lines(
                        self._make_snapshot(mode=PlayerMode.MENU, message=StatusMessage()), 120, 10
                    )
                )
            )
            self.assertIn("S:spotify", menu_compact)
            help_dash = strip_ansi(
                "\n".join(r.render_dashboard_lines(self._make_snapshot(mode=PlayerMode.HELP), 120, 32))
            )
            self.assertIn("spotify", help_dash)
            help_block = strip_ansi(r.render_help_block(self.registry.commands))
            self.assertIn("spotify", help_block)
            self.assertIn("Spotify", help_block)


# ===========================================================================
# 2. CommandRegistry Tests
# ===========================================================================


class TestCommandRegistry(unittest.TestCase):
    """Tests for all legacy & new commands, aliases, bare seeks, fuzzy hints, and completion."""

    def setUp(self) -> None:
        self.reg = create_default_registry()
        self.ctx = MockCommandContext(total_tracks=10)

    def test_mock_satisfies_command_context_protocol(self) -> None:
        self.assertIsInstance(self.ctx, CommandContext)

    def test_empty_and_colon_whitespace_input(self) -> None:
        self.reg.execute(self.ctx, "")
        self.reg.execute(self.ctx, "   \t  ")
        self.reg.execute(self.ctx, " ::: ")
        self.assertEqual(self.ctx.calls, [])

    def test_legacy_quit_help_list_status_aliases(self) -> None:
        for cmd in ("quit", "q", "x", "wq", "exit", ":q", "::wq"):
            self.ctx.calls.clear()
            self.reg.execute(self.ctx, cmd)
            self.assertEqual(self.ctx.calls[-1][0], "quit", f"failed for {cmd}")

        for cmd in ("help", "h", "?", ":?"):
            self.ctx.calls.clear()
            self.reg.execute(self.ctx, cmd)
            self.assertEqual(self.ctx.calls[-1][0], "show_help", f"failed for {cmd}")

        for cmd in ("list", "ls", "playlist"):
            self.ctx.calls.clear()
            self.reg.execute(self.ctx, cmd)
            self.assertEqual(self.ctx.calls[-1][0], "show_playlist", f"failed for {cmd}")

        for cmd in ("status", "info"):
            self.ctx.calls.clear()
            self.reg.execute(self.ctx, cmd)
            self.assertEqual(self.ctx.calls[-1][0], "show_status", f"failed for {cmd}")

    def test_legacy_navigation_and_transport(self) -> None:
        self.reg.execute(self.ctx, "next")
        self.assertEqual(self.ctx.calls[-1], ("step_track", (1, 1), {}))
        self.reg.execute(self.ctx, "n 3")
        self.assertEqual(self.ctx.calls[-1], ("step_track", (1, 3), {}))

        self.reg.execute(self.ctx, "prev")
        self.assertEqual(self.ctx.calls[-1], ("step_track", (-1, 1), {}))
        self.reg.execute(self.ctx, "previous 2")
        self.assertEqual(self.ctx.calls[-1], ("step_track", (-1, 2), {}))
        self.reg.execute(self.ctx, "p 4")
        self.assertEqual(self.ctx.calls[-1], ("step_track", (-1, 4), {}))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "next abc")

        self.reg.execute(self.ctx, "pause")
        self.assertEqual(self.ctx.calls[-1], ("toggle_pause", (None,), {}))
        self.reg.execute(self.ctx, "toggle")
        self.assertEqual(self.ctx.calls[-1], ("toggle_pause", (None,), {}))
        self.reg.execute(self.ctx, "pause on")
        self.assertEqual(self.ctx.calls[-1], ("toggle_pause", (True,), {}))
        self.reg.execute(self.ctx, "play")
        self.assertEqual(self.ctx.calls[-1], ("toggle_pause", (False,), {}))
        self.reg.execute(self.ctx, "resume")
        self.assertEqual(self.ctx.calls[-1], ("toggle_pause", (False,), {}))
        self.reg.execute(self.ctx, "play 5")
        self.assertEqual(self.ctx.calls[-2], ("jump_track", (4,), {}))
        self.assertEqual(self.ctx.calls[-1], ("toggle_pause", (False,), {}))

    def test_legacy_volume_shuffle_repeat_track(self) -> None:
        # Volume
        self.reg.execute(self.ctx, "vol")
        self.assertEqual(self.ctx.calls[-1][0], "say")
        self.assertIn("100%", self.ctx.calls[-1][1][0])

        self.reg.execute(self.ctx, "volume 40")
        self.assertEqual(self.ctx.calls[-1], ("set_volume", (0.4,), {}))
        self.reg.execute(self.ctx, "vol +10")
        self.assertEqual(self.ctx.calls[-1], ("set_volume", (0.5,), {}))
        self.reg.execute(self.ctx, "vol mute")
        self.assertEqual(self.ctx.calls[-1], ("set_muted", (True,), {}))
        self.reg.execute(self.ctx, "vol unmute")
        self.assertEqual(self.ctx.calls[-1], ("set_muted", (False,), {}))
        self.reg.execute(self.ctx, "vol max")
        self.assertEqual(self.ctx.calls[-1], ("set_volume", (2.0,), {}))

        # Shuffle
        self.reg.execute(self.ctx, "shuffle")
        self.assertEqual(self.ctx.calls[-1], ("set_shuffle", (None,), {}))
        self.reg.execute(self.ctx, "shuf off")
        self.assertEqual(self.ctx.calls[-1], ("set_shuffle", (False,), {}))
        self.reg.execute(self.ctx, "shuffle on")
        self.assertEqual(self.ctx.calls[-1], ("set_shuffle", (True,), {}))

        # Repeat
        self.reg.execute(self.ctx, "repeat")
        self.assertEqual(self.ctx.calls[-1], ("set_repeat", (RepeatMode.ALL,), {}))
        self.reg.execute(self.ctx, "loop one")
        self.assertEqual(self.ctx.calls[-1], ("set_repeat", (RepeatMode.ONE,), {}))
        self.reg.execute(self.ctx, "repeat off")
        self.assertEqual(self.ctx.calls[-1], ("set_repeat", (RepeatMode.OFF,), {}))

        # Track
        self.reg.execute(self.ctx, "track 1")
        self.assertEqual(self.ctx.calls[-1], ("jump_track", (0,), {}))
        self.reg.execute(self.ctx, "t +3")
        self.assertEqual(self.ctx.calls[-1], ("jump_track", (3,), {}))
        self.reg.execute(self.ctx, "t -1")
        self.assertEqual(self.ctx.calls[-1], ("jump_track", (2,), {}))
        self.reg.execute(self.ctx, "t last")
        self.assertEqual(self.ctx.calls[-1], ("jump_track", (9,), {}))
        self.reg.execute(self.ctx, "t first")
        self.assertEqual(self.ctx.calls[-1], ("jump_track", (0,), {}))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "t")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "t 99")

    def test_goto_search_and_bare_seek_shortcuts(self) -> None:
        # goto / g / seek / jump
        for alias in ("goto", "g", "seek", "jump"):
            self.reg.execute(self.ctx, f"{alias} 1:30")
            self.assertEqual(self.ctx.calls[-1], ("seek_abs", (90 * GST_SECOND,), {}))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "goto")

        # /search
        self.reg.execute(self.ctx, "/midnight drive")
        self.assertEqual(self.ctx.calls[-1], ("search_track", ("midnight drive",), {}))
        self.reg.execute(self.ctx, ":/jazz")
        self.assertEqual(self.ctx.calls[-1], ("search_track", ("jazz",), {}))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "/")

        # Bare seek shortcuts
        self.ctx._position_ns = 60 * GST_SECOND
        self.ctx._duration_ns = 200 * GST_SECOND

        self.reg.execute(self.ctx, "+30")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (90 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "-15")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (75 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "50%")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (100 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "+10%")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (120 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "2:05")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (125 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "90")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (90 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "1m30s")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (90 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, ":1:00")
        self.assertEqual(self.ctx.calls[-1], ("seek_abs", (60 * GST_SECOND,), {}))

    def test_new_dsp_commands_mute_speed_balance_eq_rg_ab(self) -> None:
        # mute
        self.reg.execute(self.ctx, "mute")
        self.assertEqual(self.ctx.calls[-1], ("set_muted", (None,), {}))
        self.reg.execute(self.ctx, "mute on")
        self.assertEqual(self.ctx.calls[-1], ("set_muted", (True,), {}))
        self.reg.execute(self.ctx, "mute off")
        self.assertEqual(self.ctx.calls[-1], ("set_muted", (False,), {}))

        # speed / rate / tempo
        self.reg.execute(self.ctx, "speed")
        self.assertEqual(self.ctx.calls[-1][0], "say")
        self.reg.execute(self.ctx, "speed 1.5x")
        self.assertEqual(self.ctx.calls[-1], ("set_speed", (1.5,), {}))
        self.reg.execute(self.ctx, "rate +0.25")
        self.assertEqual(self.ctx.calls[-1], ("set_speed", (1.75,), {}))
        self.reg.execute(self.ctx, "tempo normal")
        self.assertEqual(self.ctx.calls[-1], ("set_speed", (1.0,), {}))

        # balance / pan
        self.reg.execute(self.ctx, "balance")
        self.assertEqual(self.ctx.calls[-1][0], "say")
        self.reg.execute(self.ctx, "balance left")
        self.assertEqual(self.ctx.calls[-1], ("set_balance", (-1.0,), {}))
        self.reg.execute(self.ctx, "pan +=0.5")
        self.assertEqual(self.ctx.calls[-1], ("set_balance", (-0.5,), {}))
        self.reg.execute(self.ctx, "balance center")
        self.assertEqual(self.ctx.calls[-1], ("set_balance", (0.0,), {}))

        # eq
        self.reg.execute(self.ctx, "eq")
        self.assertEqual(self.ctx.calls[-1][0], "open_eq")
        self.reg.execute(self.ctx, "eq show")
        self.assertEqual(self.ctx.calls[-1][0], "show_eq")
        self.reg.execute(self.ctx, "eq presets")
        self.assertIn("rock", self.ctx.calls[-1][1][0])
        self.reg.execute(self.ctx, "eq off")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_enabled", (False,), {}))
        self.reg.execute(self.ctx, "eq on")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_enabled", (True,), {}))
        self.reg.execute(self.ctx, "eq toggle")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_enabled", (None,), {}))
        self.reg.execute(self.ctx, "eq rock")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_preset", ("rock",), {}))
        self.reg.execute(self.ctx, "eq set 0 +6dB")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_band", (0, 6.0), {}))
        self.reg.execute(self.ctx, "eq band 1k -3")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_band", (5, -3.0), {}))
        self.reg.execute(self.ctx, "eq 2 +4.5")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_band", (2, 4.5), {}))
        self.reg.execute(self.ctx, "eq reset")
        self.assertEqual(self.ctx.calls[-1][0], "reset_eq")
        with self.assertRaises(ValueError) as cm:
            self.reg.execute(self.ctx, "eq rokc")
        self.assertIn("rock", str(cm.exception))

        # rg / replaygain
        self.reg.execute(self.ctx, "rg")
        self.assertEqual(self.ctx.calls[-1], ("set_replay_gain", (None,), {}))
        self.reg.execute(self.ctx, "replaygain off")
        self.assertEqual(self.ctx.calls[-1], ("set_replay_gain", (False,), {}))

        # ab / loop-ab
        self.reg.execute(self.ctx, "ab")
        self.assertEqual(self.ctx.calls[-1], ("set_loop_a", (None,), {}))
        self.ctx._position_ns = 120 * GST_SECOND
        self.reg.execute(self.ctx, "ab")
        self.assertEqual(self.ctx.calls[-1], ("set_loop_b", (None,), {}))
        self.reg.execute(self.ctx, "ab")
        self.assertEqual(self.ctx.calls[-1][0], "clear_loop")
        self.reg.execute(self.ctx, "loop-ab a 0:15")
        self.assertEqual(self.ctx.calls[-1], ("set_loop_a", (15 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "ab b 1:15")
        self.assertEqual(self.ctx.calls[-1], ("set_loop_b", (75 * GST_SECOND,), {}))
        self.reg.execute(self.ctx, "ab clear")
        self.assertEqual(self.ctx.calls[-1][0], "clear_loop")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "ab bogus")

    def test_new_playlist_queue_bookmark_fav_timer_ui_commands(self) -> None:
        # queue / qadd / qlist / qclear / qrm
        self.reg.execute(self.ctx, "queue")
        self.assertEqual(self.ctx.calls[-1][0], "queue_list")
        self.reg.execute(self.ctx, "queue add 1 3-5")
        self.assertEqual(self.ctx.calls[-1], ("queue_add", ([0, 2, 3, 4],), {}))
        self.reg.execute(self.ctx, "upnext 5-3")
        self.assertEqual(self.ctx.calls[-1], ("queue_add", ([4, 3, 2],), {}))
        self.reg.execute(self.ctx, "qadd 2 8")
        self.assertEqual(self.ctx.calls[-1], ("queue_add", ([1, 7],), {}))
        self.reg.execute(self.ctx, "qlist")
        self.assertEqual(self.ctx.calls[-1][0], "queue_list")
        self.reg.execute(self.ctx, "qrm 2")
        self.assertEqual(self.ctx.calls[-1], ("queue_remove", (1,), {}))
        self.reg.execute(self.ctx, "queue rm 1")
        self.assertEqual(self.ctx.calls[-1], ("queue_remove", (0,), {}))
        self.reg.execute(self.ctx, "qclear")
        self.assertEqual(self.ctx.calls[-1][0], "queue_clear")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "qrm 0")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "qadd 1-99")

        # bookmark / bm
        self.reg.execute(self.ctx, "bookmark")
        self.assertEqual(self.ctx.calls[-1], ("bookmark_save", ("", ""), {}))
        self.reg.execute(self.ctx, "bm chorus guitar solo")
        self.assertEqual(self.ctx.calls[-1], ("bookmark_save", ("chorus", "guitar solo"), {}))
        self.reg.execute(self.ctx, "bm save outro fade")
        self.assertEqual(self.ctx.calls[-1], ("bookmark_save", ("outro", "fade"), {}))
        self.reg.execute(self.ctx, "bm list")
        self.assertEqual(self.ctx.calls[-1][0], "bookmark_list")
        self.reg.execute(self.ctx, "bm load chorus")
        self.assertEqual(self.ctx.calls[-1], ("bookmark_load", ("chorus",), {}))
        self.reg.execute(self.ctx, "bm del chorus")
        self.assertEqual(self.ctx.calls[-1], ("bookmark_delete", ("chorus",), {}))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "bm load")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "bm del")

        # fav / favs
        self.reg.execute(self.ctx, "fav")
        self.assertEqual(self.ctx.calls[-1], ("toggle_favorite", (None,), {}))
        self.reg.execute(self.ctx, "star 4")
        self.assertEqual(self.ctx.calls[-1], ("toggle_favorite", (3,), {}))
        self.reg.execute(self.ctx, "fav list")
        self.assertEqual(self.ctx.calls[-1][0], "list_favorites")
        self.reg.execute(self.ctx, "fav filter")
        self.assertEqual(self.ctx.calls[-1][0], "filter_favorites")
        self.reg.execute(self.ctx, "favs")
        self.assertEqual(self.ctx.calls[-1][0], "list_favorites")
        self.reg.execute(self.ctx, "favs filter")
        self.assertEqual(self.ctx.calls[-1][0], "filter_favorites")

        # sort
        self.reg.execute(self.ctx, "sort artist")
        self.assertEqual(self.ctx.calls[-1], ("sort_playlist", (SortKey.ARTIST,), {"reverse": False}))
        self.reg.execute(self.ctx, "sort duration desc")
        self.assertEqual(self.ctx.calls[-1], ("sort_playlist", (SortKey.DURATION,), {"reverse": True}))
        self.reg.execute(self.ctx, "sort track asc")
        self.assertEqual(self.ctx.calls[-1], ("sort_playlist", (SortKey.TRACK_NUM,), {"reverse": False}))
        with self.assertRaises(ValueError) as cm:
            self.reg.execute(self.ctx, "sort artst")
        self.assertIn("artist", str(cm.exception))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "sort artist sideways")

        # filter / grep
        self.reg.execute(self.ctx, "filter jazz")
        self.assertEqual(self.ctx.calls[-1], ("set_filter", ("jazz",), {}))
        self.reg.execute(self.ctx, "grep clear")
        self.assertEqual(self.ctx.calls[-1], ("set_filter", ("",), {}))
        self.reg.execute(self.ctx, "filter")
        self.assertEqual(self.ctx.calls[-1], ("set_filter", ("",), {}))

        # add / remove / dedupe / export
        self.reg.execute(self.ctx, 'add -r "/tmp/my music" /tmp/a.mp3')
        self.assertEqual(
            self.ctx.calls[-1],
            ("add_paths", (["/tmp/my music", "/tmp/a.mp3"],), {"recursive": True}),
        )
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "add -r")
        self.reg.execute(self.ctx, "remove")
        self.assertEqual(self.ctx.calls[-1], ("remove_track", (None,), {}))
        self.reg.execute(self.ctx, "rm 2")
        self.assertEqual(self.ctx.calls[-1], ("remove_track", (1,), {}))
        self.reg.execute(self.ctx, "dedupe")
        self.assertEqual(self.ctx.calls[-1][0], "dedupe_playlist")
        self.reg.execute(self.ctx, 'export "/tmp/my list.m3u8"')
        self.assertEqual(self.ctx.calls[-1], ("export_playlist", ("/tmp/my list.m3u8",), {}))
        self.reg.execute(self.ctx, "export /tmp/unquoted playlist.m3u8")
        self.assertEqual(
            self.ctx.calls[-1], ("export_playlist", ("/tmp/unquoted playlist.m3u8",), {})
        )
        self.reg.execute(self.ctx, "pause toggle")
        self.assertEqual(self.ctx.calls[-1], ("toggle_pause", (None,), {}))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "save")

        # timer / sleep
        self.reg.execute(self.ctx, "timer")
        self.assertEqual(self.ctx.calls[-1][0], "show_sleep_timer")
        self.reg.execute(self.ctx, "timer 30m")
        self.assertEqual(self.ctx.calls[-1], ("set_sleep_timer_time", (1800.0,), {"action": "pause"}))
        self.reg.execute(self.ctx, "sleep 15 quit")
        self.assertEqual(self.ctx.calls[-1], ("set_sleep_timer_time", (900.0,), {"action": "quit"}))
        self.reg.execute(self.ctx, "timer 3t")
        self.assertEqual(self.ctx.calls[-1], ("set_sleep_timer_tracks", (3,), {"action": "pause"}))
        self.reg.execute(self.ctx, "timer 2 tracks quit")
        self.assertEqual(self.ctx.calls[-1], ("set_sleep_timer_tracks", (2,), {"action": "quit"}))
        self.reg.execute(self.ctx, "timer off")
        self.assertEqual(self.ctx.calls[-1][0], "cancel_sleep_timer")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "timer 0t")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "timer quit")

        # theme / view / viz / art / meta / history / clear
        self.reg.execute(self.ctx, "theme")
        self.assertEqual(self.ctx.calls[-1][0], "say")
        self.reg.execute(self.ctx, "theme list")
        self.assertIn("catppuccin", self.ctx.calls[-1][1][0])
        self.reg.execute(self.ctx, "theme next")
        self.assertEqual(self.ctx.calls[-1][0], "next_theme")
        self.reg.execute(self.ctx, "theme tokyo_night")
        self.assertEqual(self.ctx.calls[-1], ("set_theme", ("tokyo-night",), {}))
        with self.assertRaises(ValueError) as cm:
            self.reg.execute(self.ctx, "theme dracla")
        self.assertIn("dracula", str(cm.exception))

        self.reg.execute(self.ctx, "view compact")
        self.assertEqual(self.ctx.calls[-1], ("set_view_mode", (ViewMode.COMPACT,), {}))
        self.reg.execute(self.ctx, "view")
        self.assertEqual(self.ctx.calls[-1], ("set_view_mode", (ViewMode.DASHBOARD,), {}))

        self.reg.execute(self.ctx, "viz wave")
        self.assertEqual(self.ctx.calls[-1], ("set_visualizer", (VisualizerStyle.WAVE,), {}))
        self.reg.execute(self.ctx, "visualizer next")
        self.assertEqual(self.ctx.calls[-1], ("set_visualizer", (VisualizerStyle.OFF,), {}))
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "viz rainbow")

        self.reg.execute(self.ctx, "art off")
        self.assertEqual(self.ctx.calls[-1], ("set_show_art", (False,), {}))
        self.reg.execute(self.ctx, "art")
        self.assertEqual(self.ctx.calls[-1], ("set_show_art", (None,), {}))

        for cmd, expected in (
            ("meta", "show_track_info"),
            ("tags", "show_track_info"),
            ("inspect", "show_track_info"),
            ("history", "show_history"),
            ("hist", "show_history"),
            ("clear", "clear_screen"),
            ("cls", "clear_screen"),
        ):
            self.reg.execute(self.ctx, cmd)
            self.assertEqual(self.ctx.calls[-1][0], expected)

    def test_fuzzy_suggestions_tab_completion_and_inline_hints(self) -> None:
        # Fuzzy typo suggestions
        with self.assertRaises(ValueError) as cm:
            self.reg.execute(self.ctx, "volum 50")
        self.assertIn("Did you mean", str(cm.exception))
        self.assertIn("volume", str(cm.exception))

        with self.assertRaises(ValueError) as cm2:
            self.reg.execute(self.ctx, "zzzzzz")
        self.assertIn("unknown command", str(cm2.exception))

        # Unique command completion & inline hint
        completed, matches = self.reg.complete(self.ctx, "th")
        self.assertEqual(completed, "theme ")
        self.assertEqual(matches, ["theme"])
        self.assertEqual(self.reg.inline_hint(self.ctx, "th"), "eme")

        # Preserves leading colon
        completed_c, _ = self.reg.complete(self.ctx, ":th")
        self.assertEqual(completed_c, ":theme ")

        # Ambiguous prefix returns all matches and extends to LCP
        completed_s, matches_s = self.reg.complete(self.ctx, "s")
        self.assertEqual(completed_s, "s")
        self.assertEqual(matches_s, ["shuffle", "sort", "speed", "spotify", "status"])

        # Spotify command & subcommand completion
        self.assertEqual(self.reg.complete(self.ctx, "spot"), ("spotify ", ["spotify"]))
        self.assertEqual(self.reg.complete(self.ctx, "spotify a"), ("spotify add", ["add"]))
        self.assertEqual(self.reg.complete(self.ctx, "spotify dl o"), ("spotify dl o", ["on", "off"]))
        self.assertEqual(self.reg.complete(self.ctx, "spotify dir ~"), ("spotify dir ~/", ["~/"]))
        self.assertEqual(self.reg.complete(self.ctx, "spotify fo"), ("spotify format", ["format"]))
        self.assertEqual(
            self.reg.complete(self.ctx, "spotify format "),
            ("spotify format ", ["opus", "m4a", "mp3", "flac"]),
        )
        self.assertEqual(
            self.reg.complete(self.ctx, "spotify format mp3 b"),
            ("spotify format mp3 best", ["best"]),
        )
        self.assertEqual(self.reg.complete(self.ctx, "spotify qual"), ("spotify quality", ["quality"]))
        self.assertEqual(
            self.reg.complete(self.ctx, "format m"),
            ("format m", ["m4a", "mp3"]),
        )
        self.assertEqual(
            self.reg.complete(self.ctx, "quality 1"),
            ("quality 1", ["192", "128"]),
        )

        # Argument completion: theme, eq presets/bands, sort + dir, bookmarks, tilde/paths
        self.assertEqual(self.reg.complete(self.ctx, "theme dr"), ("theme dracula", ["dracula"]))
        self.assertEqual(self.reg.inline_hint(self.ctx, "theme dr"), "acula")

        self.assertEqual(self.reg.complete(self.ctx, "eq cla"), ("eq classical", ["classical"]))
        _, band_matches = self.reg.complete(self.ctx, "eq set 1")
        self.assertIn("1", band_matches)
        self.assertIn("15k", band_matches)

        self.assertEqual(self.reg.complete(self.ctx, "sort artist d"), ("sort artist desc", ["desc"]))
        self.assertEqual(self.reg.complete(self.ctx, "bm load ch"), ("bm load chorus", ["chorus"]))
        self.assertEqual(self.reg.complete(self.ctx, "viz mi"), ("viz mirror", ["mirror"]))
        self.assertEqual(self.reg.complete(self.ctx, "timer 30m q"), ("timer 30m quit", ["quit"]))

        # No hint for /search or empty buffer
        self.assertEqual(self.reg.inline_hint(self.ctx, ""), "")
        self.assertEqual(self.reg.inline_hint(self.ctx, "/rock"), "")
        self.assertEqual(self.reg.complete(self.ctx, "/rock"), ("/rock", []))

        # Filesystem path completion + tilde edge case
        self.assertEqual(self.reg.complete(self.ctx, "add ~"), ("add ~/", ["~/"]))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "alpha.mp3").write_bytes(b"")
            (Path(tmp) / "albums").mkdir()
            comp, pmatches = self.reg.complete(self.ctx, f"add {tmp}/al")
            self.assertEqual(pmatches, [f"{tmp}/albums/", f"{tmp}/alpha.mp3"])
            self.assertEqual(comp, f"add {tmp}/al")
            comp2, pmatches2 = self.reg.complete(self.ctx, f"add {tmp}/alb")
            self.assertEqual(comp2, f"add {tmp}/albums/")
            self.assertEqual(pmatches2, [f"{tmp}/albums/"])

    def test_registry_register_and_replace(self) -> None:
        reg = CommandRegistry()
        with self.assertRaises(ValueError):
            reg.register(CommandSpec("", (), "Test", "", "", lambda c, a: None))
        reg.register(CommandSpec("foo", ("f1",), "Test", "foo", "first", lambda c, a: c.say("v1")))
        self.assertIsNotNone(reg.get("f1"))
        reg.register(CommandSpec("foo", ("f2",), "Test", "foo", "second", lambda c, a: c.say("v2")))
        self.assertIsNone(reg.get("f1"))
        self.assertIsNotNone(reg.get("f2"))
        reg.execute(self.ctx, "f2")
        self.assertEqual(self.ctx.messages[-1][0], "v2")
        self.assertEqual(reg.all_names(), ["foo"])
        self.assertEqual(reg.all_triggers(), ["f2", "foo"])

    def test_spotify_commands_and_bare_url_paste(self) -> None:
        track_url = "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"
        album_url = "https://open.spotify.com/album/4aawyAB9vmqN3uQ7FjRGTy"
        pl_uri = "spotify:user:alice:playlist:37i9dQZF1DXcBWIGoYBM5M"

        # Open modal via primary and aliases
        for cmd in ("spotify", "sp", "spot"):
            self.ctx.calls.clear()
            self.reg.execute(self.ctx, cmd)
            self.assertEqual(self.ctx.calls[-1][0], "open_spotify")

        # Direct URL via spotify command -> prompt mode
        self.reg.execute(self.ctx, f"spotify {track_url}")
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (track_url,), {"mode": "prompt"}))
        self.reg.execute(self.ctx, f"sp {pl_uri}")
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (pl_uri,), {"mode": "prompt"}))

        # add / replace subcommands and aliases
        self.reg.execute(self.ctx, f"spotify add {album_url}")
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (album_url,), {"mode": "add"}))
        self.reg.execute(self.ctx, f"sp append {track_url}")
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (track_url,), {"mode": "add"}))
        self.reg.execute(self.ctx, f"spotify replace {pl_uri}")
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (pl_uri,), {"mode": "replace"}))
        self.reg.execute(self.ctx, f"spot play {album_url}")
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (album_url,), {"mode": "replace"}))

        # status / cancel / dir / download
        self.reg.execute(self.ctx, "spotify status")
        self.assertEqual(self.ctx.calls[-1][0], "show_spotify_status")
        self.reg.execute(self.ctx, "spotify cancel")
        self.assertEqual(self.ctx.calls[-1][0], "cancel_spotify_import")
        self.reg.execute(self.ctx, "spotify dir")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_music_dir", (None,), {}))
        self.reg.execute(self.ctx, 'spotify dir "/tmp/my music"')
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_music_dir", ("/tmp/my music",), {}))
        self.reg.execute(self.ctx, "spotify download")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_download_missing", (None,), {}))
        self.reg.execute(self.ctx, "spotify dl off")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_download_missing", (False,), {}))
        self.reg.execute(self.ctx, "spotify download on")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_download_missing", (True,), {}))
        self.reg.execute(self.ctx, "spotify format")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_format", (None, None), {}))
        self.reg.execute(self.ctx, "spotify format m4a")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_format", ("m4a", None), {}))
        self.reg.execute(self.ctx, "spotify format mp3 192")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_format", ("mp3", "192"), {}))
        self.reg.execute(self.ctx, "spotify fmt opus best")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_format", ("opus", "0"), {}))
        self.reg.execute(self.ctx, "spotify quality")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_quality", (None,), {}))
        self.reg.execute(self.ctx, "spotify quality best")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_quality", ("0",), {}))
        self.reg.execute(self.ctx, "format flac")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_format", ("flac", None), {}))
        self.reg.execute(self.ctx, "fmt m4a 256k")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_format", ("m4a", "256"), {}))
        self.reg.execute(self.ctx, "quality 256")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_quality", ("256",), {}))
        self.reg.execute(self.ctx, "qual best")
        self.assertEqual(self.ctx.calls[-1], ("set_spotify_quality", ("0",), {}))
        for bad_fmt in ("spotify format wav", "format ogg", "spotify format mp3 999", "spotify quality 999", "quality nope"):
            with self.assertRaises(ValueError):
                self.reg.execute(self.ctx, bad_fmt)

        # Bare Spotify URL/URI paste at NORMAL prompt
        self.reg.execute(self.ctx, album_url)
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (album_url,), {"mode": "prompt"}))
        self.reg.execute(self.ctx, f'"{pl_uri}"')
        self.assertEqual(self.ctx.calls[-1], ("spotify_import", (pl_uri,), {"mode": "prompt"}))

        # Applying ready choice without URL works when phase == "choice", else errors
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "spotify add")
        with self.assertRaises(ValueError):
            self.reg.execute(self.ctx, "spotify replace")
        applied: list[str] = []
        self.ctx.spotify_import_phase = "choice"  # type: ignore[attr-defined]
        self.ctx.apply_spotify_import = applied.append  # type: ignore[attr-defined]
        self.reg.execute(self.ctx, "spotify add")
        self.reg.execute(self.ctx, "spotify replace")
        self.assertEqual(applied, ["add", "replace"])

        # Typo command with URL still produces fuzzy suggestion instead of silently importing
        with self.assertRaises(ValueError) as typo_cm:
            self.reg.execute(self.ctx, f"spotfy {track_url}")
        self.assertIn("spotify", str(typo_cm.exception))

        # Invalid arguments error cleanly
        for bad in ("spotify not-a-link", "spotify add https://example.com", "spotify replace foo"):
            with self.assertRaises(ValueError):
                self.reg.execute(self.ctx, bad)


# ===========================================================================
# 3. KeyDecoder & TerminalManager Tests
# ===========================================================================


class TestKeyDecoderAndTerminalManager(unittest.TestCase):
    """Tests for incremental UTF-8, ANSI escape sequences, mouse wheel, and TTY lifecycle."""

    def test_ascii_control_and_crlf(self) -> None:
        dec = KeyDecoder()
        self.assertEqual(dec.feed(b"abc"), ["a", "b", "c"])
        self.assertEqual(dec.feed(b"\r\n\r\n"), ["enter", "enter"])
        self.assertEqual(dec.feed(b"\n"), ["enter"])
        self.assertEqual(dec.feed(b"\x7f\x08\x09"), ["backspace", "backspace", "tab"])
        self.assertEqual(dec.feed(b"\x01\x03\x15\x17"), ["ctrl-a", "ctrl-c", "ctrl-u", "ctrl-w"])

    def test_multibyte_utf8_and_split_chunk_boundaries(self) -> None:
        dec = KeyDecoder()
        samples = ["é", "ñ", "♪", "中", "🎵", "🚀"]
        for ch in samples:
            raw = ch.encode("utf-8")
            # Feed 1 byte at a time across chunk boundaries
            out: list[str] = []
            for idx, byte in enumerate(raw):
                part = dec.feed(bytes([byte]))
                if idx < len(raw) - 1:
                    self.assertEqual(part, [])
                    self.assertTrue(dec.has_pending)
                else:
                    out.extend(part)
                    self.assertFalse(dec.has_pending)
            self.assertEqual(out, [ch])

        # Mixed ASCII + split UTF-8 + recovery from corrupted byte
        self.assertEqual(dec.feed(b"a\xe2\x99"), ["a"])
        self.assertTrue(dec.has_pending)
        self.assertEqual(dec.feed(b"\xaab"), ["♪", "b"])
        self.assertFalse(dec.has_pending)

        # Invalid stray continuation, truncated seq followed by ASCII, overlong seq
        self.assertEqual(dec.feed(b"\x80x"), ["x"])
        self.assertEqual(dec.feed(b"\xe4\xb8y"), ["y"])
        self.assertEqual(dec.feed(b"\xe0\x80\xafz"), ["z"])

    def test_csi_ss3_modifiers_esc_and_mouse(self) -> None:
        dec = KeyDecoder()
        seq_map = [
            (b"\x1b[A", "up"),
            (b"\x1b[B", "down"),
            (b"\x1b[C", "right"),
            (b"\x1b[D", "left"),
            (b"\x1b[H", "home"),
            (b"\x1b[F", "end"),
            (b"\x1b[Z", "shift-tab"),
            (b"\x1b[1~", "home"),
            (b"\x1b[3~", "delete"),
            (b"\x1b[4~", "end"),
            (b"\x1b[5~", "pgup"),
            (b"\x1b[6~", "pgdn"),
            (b"\x1b[7~", "home"),
            (b"\x1b[8~", "end"),
            (b"\x1bOA", "up"),
            (b"\x1bOB", "down"),
            (b"\x1bOC", "right"),
            (b"\x1bOD", "left"),
            (b"\x1bOH", "home"),
            (b"\x1bOF", "end"),
            (b"\x1bOP", "f1"),
            (b"\x1b[1;5C", "ctrl-right"),
            (b"\x1b[1;5D", "ctrl-left"),
            (b"\x1b[1;3C", "alt+right"),
            (b"\x1b[1;2A", "shift-up"),
            (b"\x1b\x7f", "alt+backspace"),
            (b"\x1bb", "alt+b"),
            (b"\x1b[<64;12;4M", "wheel-up"),
            (b"\x1b[<65;12;4M", "wheel-down"),
            (b"\x1b[M\x60\x21\x21", "wheel-up"),
            (b"\x1b[M\x61\x21\x21", "wheel-down"),
        ]
        for raw, expected in seq_map:
            self.assertEqual(dec.feed(raw), [expected], f"failed for {raw!r}")

        # Split CSI sequence across chunk boundary
        self.assertEqual(dec.feed(b"\x1b[1;"), [])
        self.assertTrue(dec.has_pending)
        self.assertEqual(dec.feed(b"5D"), ["ctrl-left"])
        self.assertFalse(dec.has_pending)

        # Bare Esc (immediate mode) vs deferred Esc mode
        self.assertEqual(dec.feed(b"\x1b"), ["esc"])
        self.assertEqual(dec.feed(b"\x1b\x1b"), ["esc", "esc"])

        dec_defer = KeyDecoder(defer_bare_esc=True)
        self.assertEqual(dec_defer.feed(b"\x1b"), [])
        self.assertTrue(dec_defer.has_pending)
        self.assertEqual(dec_defer.feed(b"[A"), ["up"])
        self.assertEqual(dec_defer.feed(b"\x1b"), [])
        self.assertEqual(dec_defer.flush_pending(), ["esc"])
        self.assertFalse(dec_defer.has_pending)

        # Bracketed paste / unknown CSI silently ignored
        self.assertEqual(dec.feed(b"\x1b[200~hi\x1b[201~"), ["h", "i"])

    def test_read_keys_from_pipe_fd(self) -> None:
        r_fd, w_fd = os.pipe()
        try:
            dec = KeyDecoder()
            os.write(w_fd, b"hi\x1b[A" + "♪".encode("utf-8"))
            self.assertEqual(read_keys_from_fd(r_fd, dec), ["h", "i", "up", "♪"])
            # Second read when empty returns []
            self.assertEqual(read_keys_from_fd(r_fd, dec), [])
        finally:
            os.close(r_fd)
            os.close(w_fd)

    def test_terminal_manager_pipe_and_pty(self) -> None:
        # Non-TTY pipe
        r_fd, w_fd = os.pipe()
        try:
            tm = TerminalManager(fd=r_fd)
            self.assertFalse(tm.is_tty)
            self.assertFalse(tm.setup())
            self.assertFalse(tm.is_setup)
            tm.restore()  # safe no-op
        finally:
            os.close(r_fd)
            os.close(w_fd)

        # Real PTY lifecycle + SIGWINCH + Ctrl-S / Ctrl-V delivery (no XON/XOFF freeze)
        import select
        import termios

        master_fd, slave_fd = pty.openpty()
        orig_winch = signal.getsignal(signal.SIGWINCH)
        try:
            orig_attrs = termios.tcgetattr(slave_fd)
            tm = TerminalManager(fd=slave_fd)
            self.assertTrue(tm.is_tty)
            self.assertTrue(tm.setup())
            self.assertTrue(tm.is_setup)
            self.assertTrue(tm.setup())  # idempotent

            # IXON and IEXTEN must be cleared so Ctrl-S doesn't freeze stdout and Ctrl-V arrives
            cur_attrs = termios.tcgetattr(slave_fd)
            self.assertFalse(cur_attrs[0] & termios.IXON)
            self.assertFalse(cur_attrs[3] & termios.IEXTEN)

            dec = KeyDecoder()
            os.write(master_fd, b"\x13\x16")  # Ctrl-S, Ctrl-V
            r_in, _, _ = select.select([slave_fd], [], [], 0.5)
            self.assertTrue(r_in)
            self.assertEqual(read_keys_from_fd(slave_fd, dec), ["ctrl-s", "ctrl-v"])

            # Writing output after Ctrl-S must NOT freeze/block
            os.write(slave_fd, b"FRAME_OK")
            r_out, _, _ = select.select([master_fd], [], [], 0.5)
            self.assertTrue(r_out)
            self.assertEqual(os.read(master_fd, 64), b"FRAME_OK")

            resized: list[tuple[int, int]] = []
            self.assertTrue(tm.register_resize_handler(lambda c, r: resized.append((c, r))))
            os.kill(os.getpid(), signal.SIGWINCH)
            self.assertGreaterEqual(len(resized), 1)

            tm.restore()
            self.assertFalse(tm.is_setup)
            self.assertEqual(termios.tcgetattr(slave_fd), orig_attrs)
            self.assertEqual(signal.getsignal(signal.SIGWINCH), orig_winch)
            tm.restore()  # idempotent
        finally:
            os.close(master_fd)
            os.close(slave_fd)


# ===========================================================================
# 4. InputHandler Tests
# ===========================================================================


class TestInputHandler(unittest.TestCase):
    """Tests for line editing, history, Tab completion, and all 6 modal keymaps."""

    def setUp(self) -> None:
        self.reg = create_default_registry()
        self.ctx = MockCommandContext(total_tracks=15)
        self.ih = InputHandler(self.reg, max_input=64, max_history=50)

    def _type(self, text: str) -> None:
        for ch in text:
            self.ih.handle_key(self.ctx, ch)

    def test_normal_cursor_editing_and_word_ops(self) -> None:
        self._type("vol 50")
        self.assertEqual(self.ih.buf, "vol 50")
        self.assertEqual(self.ih.cursor, 6)

        # Home / End / Left / Right / mid-line insert
        self.ih.handle_key(self.ctx, "home")
        self.assertEqual(self.ih.cursor, 0)
        self.ih.handle_key(self.ctx, "end")
        self.assertEqual(self.ih.cursor, 6)
        self.ih.handle_key(self.ctx, "left")
        self.ih.handle_key(self.ctx, "left")
        self.ih.handle_key(self.ctx, "+")
        self.assertEqual(self.ih.buf, "vol +50")
        self.assertEqual(self.ih.cursor, 5)

        # Delete forward & Backspace
        self.ih.handle_key(self.ctx, "delete")
        self.assertEqual(self.ih.buf, "vol +0")
        self.ih.handle_key(self.ctx, "backspace")
        self.assertEqual(self.ih.buf, "vol 0")

        # Word jumps (ctrl-left / ctrl-right / alt+b / alt+f)
        self.ih.handle_key(self.ctx, "end")
        self.ih.handle_key(self.ctx, "ctrl-left")
        self.assertEqual(self.ih.cursor, 4)
        self.ih.handle_key(self.ctx, "alt+b")
        self.assertEqual(self.ih.cursor, 0)
        self.ih.handle_key(self.ctx, "alt+f")
        self.assertEqual(self.ih.cursor, 4)

        # Ctrl-K kills to end of line
        self.ih.handle_key(self.ctx, "ctrl-k")
        self.assertEqual(self.ih.buf, "vol ")

        # Ctrl-W deletes previous word
        self._type("extra word")
        self.ih.handle_key(self.ctx, "ctrl-w")
        self.assertEqual(self.ih.buf, "vol extra ")

        # Ctrl-C clears non-empty buffer; second Ctrl-C quits
        self.ih.handle_key(self.ctx, "ctrl-c")
        self.assertEqual(self.ih.buf, "")
        self.assertEqual([c for c in self.ctx.calls if c[0] == "quit"], [])
        self.ih.handle_key(self.ctx, "ctrl-c")
        self.assertEqual(self.ctx.calls[-1][0], "quit")

    def test_normal_history_prefix_filter_and_escape_reset(self) -> None:
        for cmd in ("vol 50", "next", "vol 80", "status"):
            self._type(cmd)
            self.ih.handle_key(self.ctx, "enter")

        self.assertEqual(self.ih.history, ["vol 50", "next", "vol 80", "status"])

        # Pressing down when NOT browsing must NOT wipe typed text
        self._type("hello")
        self.ih.handle_key(self.ctx, "down")
        self.assertEqual(self.ih.buf, "hello")

        # Esc clears buffer and resets hist_idx to end
        self.ih.handle_key(self.ctx, "esc")
        self.assertEqual(self.ih.buf, "")

        # Up walks newest -> oldest
        self.ih.handle_key(self.ctx, "up")
        self.assertEqual(self.ih.buf, "status")
        self.ih.handle_key(self.ctx, "up")
        self.assertEqual(self.ih.buf, "vol 80")

        # Esc mid-history resets index so next Up gets newest ("status") again
        self.ih.handle_key(self.ctx, "esc")
        self.ih.handle_key(self.ctx, "up")
        self.assertEqual(self.ih.buf, "status")
        self.ih.handle_key(self.ctx, "esc")

        # Prefix-filtered history search
        self._type("vol")
        self.ih.handle_key(self.ctx, "up")
        self.assertEqual(self.ih.buf, "vol 80")
        self.ih.handle_key(self.ctx, "up")
        self.assertEqual(self.ih.buf, "vol 50")
        self.ih.handle_key(self.ctx, "down")
        self.assertEqual(self.ih.buf, "vol 80")
        self.ih.handle_key(self.ctx, "down")
        self.assertEqual(self.ih.buf, "vol")

    def test_normal_tab_completion_inline_hint_and_error_catch(self) -> None:
        self._type("th")
        self.assertEqual(self.ih.completion_hint(self.ctx), "eme")
        # Moving cursor away from end hides inline hint
        self.ih.handle_key(self.ctx, "left")
        self.assertEqual(self.ih.completion_hint(self.ctx), "")
        self.ih.handle_key(self.ctx, "right")
        self.ih.handle_key(self.ctx, "tab")
        self.assertEqual(self.ih.buf, "theme ")
        self.assertEqual(self.ih.cursor, 6)

        # Ambiguous tab emits info toast preview
        self.ih.handle_key(self.ctx, "esc")
        self._type("s")
        self.ih.handle_key(self.ctx, "tab")
        self.assertEqual(self.ctx.messages[-1][1], "info")
        self.assertIn("shuffle", self.ctx.messages[-1][0])

        # Invalid command is caught and reported via say(..., "err")
        self.ih.handle_key(self.ctx, "esc")
        self._type("volum 40")
        self.ih.handle_key(self.ctx, "enter")
        self.assertEqual(self.ctx.messages[-1][1], "err")
        self.assertIn("volume", self.ctx.messages[-1][0])

    def test_menu_mode_all_keys(self) -> None:
        # Typing 'm' when buffer is non-empty stays in NORMAL and appends 'm'
        self._type("b")
        self._type("m")
        self.assertEqual(self.ih.mode, PlayerMode.NORMAL)
        self.assertEqual(self.ih.buf, "bm")
        self.ih.handle_key(self.ctx, "esc")

        # 'm' on empty buffer enters MENU
        self.ih.handle_key(self.ctx, "m")
        self.assertEqual(self.ih.mode, PlayerMode.MENU)

        expected_actions = [
            (" ", "toggle_pause"),
            ("k", "toggle_pause"),
            ("n", "next_track"),
            ("right", "next_track"),
            ("p", "prev_track"),
            ("left", "prev_track"),
            ("s", "set_shuffle"),
            ("l", "set_repeat"),
            ("+", "set_volume"),
            ("-", "set_volume"),
            ("M", "set_muted"),
            (",", "seek_relative"),
            (".", "seek_relative"),
            ("<", "seek_relative"),
            (">", "seek_relative"),
            ("[", "set_speed"),
            ("]", "set_speed"),
            ("\\", "set_speed"),
            ("a", "set_loop_a"),
            ("a", "set_loop_b"),
            ("a", "clear_loop"),
            ("f", "toggle_favorite"),
            ("v", "set_view_mode"),
            ("z", "set_visualizer"),
            ("t", "next_theme"),
            ("i", "show_track_info"),
            ("r", "set_replay_gain"),
        ]
        for key, method in expected_actions:
            self.ctx.calls.clear()
            self.ih.handle_key(self.ctx, key)
            self.assertTrue(
                any(c[0] == method for c in self.ctx.calls),
                f"MENU key {key!r} did not invoke {method} (got {self.ctx.calls})",
            )

        # Exit MENU back to NORMAL
        self.ih.handle_key(self.ctx, "esc")
        self.assertEqual(self.ih.mode, PlayerMode.NORMAL)

    def test_search_mode_transitions_navigation_and_cancel(self) -> None:
        # Enter SEARCH via Ctrl-S from NORMAL
        self.ih.handle_key(self.ctx, "ctrl-s")
        self.assertEqual(self.ih.mode, PlayerMode.SEARCH)
        self._type("rock")
        self.assertEqual(self.ih.search_query, "rock")
        # Matches from mock for non-empty query are [0, 3, 7]
        self.ih.handle_key(self.ctx, "down")
        self.assertEqual(self.ih.search_cursor, 1)
        self.ih.handle_key(self.ctx, "up")
        self.assertEqual(self.ih.search_cursor, 0)
        self.ih.handle_key(self.ctx, "up")  # wraps to last match (index 2)
        self.assertEqual(self.ih.search_cursor, 2)
        self.ctx.calls.clear()
        self.ih.handle_key(self.ctx, "enter")
        self.assertEqual(self.ih.mode, PlayerMode.NORMAL)
        self.assertIn(("update_search", ("",), {}), self.ctx.calls)
        self.assertIn(("jump_track", (7,), {}), self.ctx.calls)

        # Cancel search with Esc restores previous mode (MENU)
        self.ih.handle_key(self.ctx, "m")
        self.ih.handle_key(self.ctx, "/")
        self.assertEqual(self.ih.mode, PlayerMode.SEARCH)
        self._type("abc")
        self.ih.handle_key(self.ctx, "backspace")
        self.assertEqual(self.ih.search_query, "ab")
        self.ih.handle_key(self.ctx, "ctrl-u")
        self.assertEqual(self.ih.search_query, "")
        self.ih.handle_key(self.ctx, "esc")
        self.assertEqual(self.ih.mode, PlayerMode.MENU)

    def test_playlist_mode_navigation_actions_and_nested_search(self) -> None:
        self.ih.handle_key(self.ctx, "m")
        self.ih.handle_key(self.ctx, "b")
        self.assertEqual(self.ih.mode, PlayerMode.PLAYLIST)
        self.assertEqual(self.ih.playlist_cursor, self.ctx.current_track_index)

        self.ih.handle_key(self.ctx, "g")
        self.assertEqual(self.ih.playlist_cursor, 0)
        self.ih.handle_key(self.ctx, "j")
        self.assertEqual(self.ih.playlist_cursor, 1)
        self.ih.handle_key(self.ctx, "pgdn")
        self.assertEqual(self.ih.playlist_cursor, 11)
        self.ih.handle_key(self.ctx, "G")
        self.assertEqual(self.ih.playlist_cursor, 14)
        self.ih.handle_key(self.ctx, "pgup")
        self.assertEqual(self.ih.playlist_cursor, 4)
        self.ih.handle_key(self.ctx, "k")
        self.assertEqual(self.ih.playlist_cursor, 3)

        self.ih.handle_key(self.ctx, "q")
        self.assertEqual(self.ctx.calls[-1], ("queue_add", ([3],), {}))
        self.ih.handle_key(self.ctx, "f")
        self.assertEqual(self.ctx.calls[-1], ("toggle_favorite", (3,), {}))
        self.ih.handle_key(self.ctx, "enter")
        self.assertEqual(self.ctx.calls[-1], ("jump_track", (3,), {}))

        # Deleting last track clamps playlist_cursor cleanly
        self.ih.handle_key(self.ctx, "G")
        self.assertEqual(self.ih.playlist_cursor, 14)
        self.ih.handle_key(self.ctx, "d")
        self.assertEqual(self.ih.playlist_cursor, 13)

        # Nested PLAYLIST -> SEARCH -> Esc returns to PLAYLIST, then Esc exits to NORMAL cleanly
        self.ih.handle_key(self.ctx, "/")
        self.assertEqual(self.ih.mode, PlayerMode.SEARCH)
        self.ih.handle_key(self.ctx, "esc")
        self.assertEqual(self.ih.mode, PlayerMode.PLAYLIST)
        self.ih.handle_key(self.ctx, "esc")
        self.assertEqual(self.ih.mode, PlayerMode.NORMAL)

    def test_eq_and_help_modal_keymaps(self) -> None:
        # EQ mode
        self.ih.handle_key(self.ctx, "m")
        self.ih.handle_key(self.ctx, "e")
        self.assertEqual(self.ih.mode, PlayerMode.EQ)
        self.assertEqual(self.ih.eq_selected_band, 0)

        self.ih.handle_key(self.ctx, "left")  # wraps to band 9
        self.assertEqual(self.ih.eq_selected_band, 9)
        self.ih.handle_key(self.ctx, "right")  # wraps to band 0
        self.assertEqual(self.ih.eq_selected_band, 0)
        self.ih.handle_key(self.ctx, "4")
        self.assertEqual(self.ih.eq_selected_band, 4)

        self.ih.handle_key(self.ctx, "up")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_band", (4, 1.0), {}))
        self.ih.handle_key(self.ctx, "down")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_band", (4, 0.0), {}))
        # Clamp at EQ_MAX_DB / EQ_MIN_DB
        self.ctx.audio.eq_bands[4] = EQ_MAX_DB
        self.ih.handle_key(self.ctx, "+")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_band", (4, EQ_MAX_DB), {}))
        self.ctx.audio.eq_bands[4] = EQ_MIN_DB
        self.ih.handle_key(self.ctx, "-")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_band", (4, EQ_MIN_DB), {}))

        self.ih.handle_key(self.ctx, "p")
        self.assertEqual(self.ctx.calls[-1][0], "set_eq_preset")
        self.ih.handle_key(self.ctx, "r")
        self.assertEqual(self.ctx.calls[-1][0], "reset_eq")
        self.ih.handle_key(self.ctx, " ")
        self.assertEqual(self.ctx.calls[-1], ("set_eq_enabled", (None,), {}))
        self.ih.handle_key(self.ctx, "esc")
        self.assertEqual(self.ih.mode, PlayerMode.MENU)

        # HELP mode in DASHBOARD vs COMPACT
        self.ctx.set_view_mode(ViewMode.DASHBOARD)
        self.ih.handle_key(self.ctx, "?")
        self.assertEqual(self.ih.mode, PlayerMode.HELP)
        self.ih.handle_key(self.ctx, "q")
        self.assertEqual(self.ih.mode, PlayerMode.MENU)

        self.ctx.set_view_mode(ViewMode.COMPACT)
        self.ctx.calls.clear()
        self.ih.handle_key(self.ctx, "?")
        self.assertEqual(self.ih.mode, PlayerMode.MENU)
        self.assertEqual(self.ctx.calls[-1][0], "show_help")

    def test_modal_edge_cases_unicode_digit_ctrl_c_and_value_error_recovery(self) -> None:
        # Non-ASCII Unicode superscript digit in EQ mode must not crash int()
        self.ih.set_mode(PlayerMode.EQ, self.ctx)
        self.ih.eq_selected_band = 3
        self.ih.handle_key(self.ctx, "²")
        self.assertEqual(self.ih.eq_selected_band, 3)

        # Ctrl-C closes EQ, PLAYLIST, and HELP overlays cleanly
        self.ih.handle_key(self.ctx, "ctrl-c")
        self.assertEqual(self.ih.mode, PlayerMode.NORMAL)

        self.ih.set_mode(PlayerMode.PLAYLIST, self.ctx)
        self.ih.handle_key(self.ctx, "ctrl-c")
        self.assertEqual(self.ih.mode, PlayerMode.NORMAL)

        self.ih.set_mode(PlayerMode.HELP, self.ctx)
        self.ih.handle_key(self.ctx, "ctrl-c")
        self.assertEqual(self.ih.mode, PlayerMode.NORMAL)

        # ValueError raised by ctx in modal handlers is caught and reported via say()
        orig_toggle_fav = self.ctx.toggle_favorite

        def _boom(_idx: int | None = None) -> None:
            raise ValueError("playlist is empty")

        self.ctx.toggle_favorite = _boom  # type: ignore[method-assign]
        try:
            self.ih.set_mode(PlayerMode.MENU, self.ctx)
            self.ctx.messages.clear()
            self.ih.handle_key(self.ctx, "f")
            self.assertEqual(self.ctx.messages[-1], ("playlist is empty", "err"))
        finally:
            self.ctx.toggle_favorite = orig_toggle_fav  # type: ignore[method-assign]


if __name__ == "__main__":
    unittest.main()
