"""Regression, cache-invalidation, viewport-slicing, and performance tests for ui.py & themes.py."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import unittest
from typing import Any

from mp3play.commands import create_default_registry
from mp3play.models import (
    ActiveDownloadItem,
    AudioSettings,
    BUILTIN_EQ_PRESETS,
    Bookmark,
    LoopPoints,
    PlaybackStatus,
    PlayerMode,
    PlayerSnapshot,
    RepeatMode,
    SleepTimerState,
    StatusMessage,
    Track,
    TrackMetadata,
    ViewMode,
    VisualizerStyle,
)
from mp3play.parsers import GST_SECOND, format_time
from mp3play.themes import (
    ANSI_RESET,
    ColorCapability,
    StyleEngine,
    THEMES,
    cell_width,
    get_theme,
    gradient_color,
    hex_to_rgb,
    list_themes,
    rgb_to_ansi16,
    rgb_to_hex,
    rgb_to_xterm256,
    strip_ansi,
    truncate_cells,
)
from mp3play.ui import TerminalRenderer, _format_time_cached, _resample_values
from tests.conftest_helpers import make_cover_png


class _SentinelTrack(Track):
    """Track subclass that records if its display properties are accessed."""

    __slots__ = ("_access_count",)

    def __init__(self, path: str, meta: TrackMetadata) -> None:
        super().__init__(path=path, meta=meta)
        self._access_count = 0

    @property
    def display_label(self) -> str:
        self._access_count += 1
        return super().display_label


def _make_tracks(count: int) -> list[Track]:
    return [
        Track(
            path=f"/music/Artist_{i % 100}/Track_{i + 1:04d}.mp3",
            meta=TrackMetadata(
                title=f"Track Title {i + 1}",
                artist=f"Artist {(i % 100) + 1}",
                album=f"Album {(i % 25) + 1}",
                genre="Synthwave" if i % 2 == 0 else "Jazz",
                year=str(2018 + (i % 7)),
                duration_ns=(180 + (i % 90)) * GST_SECOND,
                bitrate=320,
                sample_rate=44100,
                channels=2,
                codec="mp3",
                file_size=6_500_000,
            ),
            favorite=(i % 5 == 0),
            play_count=i % 10,
        )
        for i in range(count)
    ]


class TestLazyImports(unittest.TestCase):
    """Verify heavy optional modules stay unloaded on import of themes & ui."""

    def test_themes_and_ui_defer_heavy_imports(self) -> None:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.path.join(os.path.dirname(__file__), "..", "lib")

        forbidden = {
            "rich",
            "rich.console",
            "rich.table",
            "rich.panel",
            "rich.theme",
            "rich.cells",
            "numpy",
            "PIL",
            "requests",
            "mp3play.art",
            "mp3play.spectrum",
            "mp3play.spotify",
        }
        for mod in ("mp3play.themes", "mp3play.ui"):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"import sys, {mod}; print('\\n'.join(sorted(sys.modules)))",
                ],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            loaded = set(proc.stdout.splitlines())
            leaked = sorted(loaded & forbidden)
            self.assertEqual(leaked, [], f"{mod} eagerly imported: {leaked}")


class TestViewportSlicing(unittest.TestCase):
    """Verify off-screen tracks in 5,000-track playlists are never formatted."""

    def test_playlist_and_search_never_format_offscreen_tracks(self) -> None:
        n = 5000
        tracks = [
            _SentinelTrack(
                path=f"/music/song_{i:04d}.mp3",
                meta=TrackMetadata(
                    title=f"Song {i + 1}",
                    artist=f"Artist {i % 50}",
                    duration_ns=200 * GST_SECOND,
                ),
            )
            for i in range(n)
        ]
        items = [(i, t, i == 2500) for i, t in enumerate(tracks)]
        matches = list(range(0, n, 2))  # 2,500 matches

        r = TerminalRenderer(
            stream=io.StringIO(),
            theme_name="catppuccin",
            capability=ColorCapability.TRUECOLOR,
            is_tty=True,
        )

        # 1. Interactive playlist browser centered at index 2500
        snap_pl = PlayerSnapshot(
            track=tracks[2500],
            track_index=2500,
            total_tracks=n,
            status=PlaybackStatus.PLAYING,
            mode=PlayerMode.PLAYLIST,
            view_mode=ViewMode.DASHBOARD,
            playlist_items=items,
            playlist_cursor=2500,
        )
        lines_pl = r.render_dashboard_lines(snap_pl, 120, 32, now=100.0)
        self.assertEqual(len(lines_pl), 32)
        joined_pl = strip_ansi("\n".join(lines_pl))
        self.assertIn("2501.", joined_pl)
        self.assertIn("Song 2501", joined_pl)

        # Tracks far from viewport [2480..2520] must have 0 display_label accesses
        for idx in (0, 100, 1000, 2400, 2600, 4000, 4999):
            self.assertEqual(
                tracks[idx]._access_count,
                0,
                f"Off-screen track {idx} was formatted during playlist render!",
            )

        # 2. Live search panel with 2,500 matches centered at cursor 600 (track index 1200)
        snap_srch = PlayerSnapshot(
            track=tracks[2500],
            track_index=2500,
            total_tracks=n,
            status=PlaybackStatus.PLAYING,
            mode=PlayerMode.SEARCH,
            view_mode=ViewMode.DASHBOARD,
            playlist_items=items,
            playlist_cursor=600,
            search_query="Song",
            search_matches=matches,
        )
        lines_srch = r.render_dashboard_lines(snap_srch, 120, 32, now=100.0)
        self.assertEqual(len(lines_srch), 32)
        joined_srch = strip_ansi("\n".join(lines_srch))
        self.assertIn("2500 matches", joined_srch)
        self.assertIn("1201.", joined_srch)

        for idx in (0, 100, 1000, 2400, 2600, 4000, 4999):
            self.assertEqual(
                tracks[idx]._access_count,
                0,
                f"Off-screen track {idx} was formatted during search render!",
            )

    def test_search_panel_fallback_for_noncontiguous_unsorted_items(self) -> None:
        tracks = _make_tracks(10)
        # Reversed sparse items to exercise lazy fallback dict lookup
        sparse_items = [(7, tracks[7], False), (2, tracks[2], True), (9, tracks[9], False)]
        r = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.NONE, is_tty=True)
        snap = PlayerSnapshot(
            mode=PlayerMode.SEARCH,
            view_mode=ViewMode.DASHBOARD,
            playlist_items=sparse_items,
            search_query="Track",
            search_matches=[2, 7, 9, 99],
            playlist_cursor=1,
        )
        out = "\n".join(r.render_dashboard_lines(snap, 80, 20, now=100.0))
        self.assertIn("Track Title 3", out)
        self.assertIn("Track Title 8", out)
        self.assertIn("Track Title 10", out)
        self.assertIn("Track #100", out)


class TestCacheInvalidation(unittest.TestCase):
    """Exhaustive anti-stale-cache tests for every mutable model & UI transition."""

    def _base_snapshot(self, tracks: list[Track], **overrides: Any) -> PlayerSnapshot:
        base: dict[str, Any] = dict(
            track=tracks[0],
            next_track=tracks[1],
            track_index=0,
            total_tracks=len(tracks),
            position_ns=30 * GST_SECOND,
            duration_ns=180 * GST_SECOND,
            status=PlaybackStatus.PLAYING,
            mode=PlayerMode.NORMAL,
            view_mode=ViewMode.DASHBOARD,
            repeat=RepeatMode.OFF,
            shuffle=False,
            audio=AudioSettings(volume=0.8, speed=1.0, balance=0.0, eq_enabled=True, eq_preset="flat"),
            loop=LoopPoints(),
            timer=SleepTimerState(),
            queue_len=0,
            spectrum_bars=(0.2, 0.5, 0.8, 0.3),
            spectrum_peaks=(0.3, 0.6, 0.9, 0.4),
            vu_level=0.5,
            visualizer=VisualizerStyle.BARS,
            message=StatusMessage(text="Hello", level="ok", until=200.0),
            playlist_items=[(i, t, False) for i, t in enumerate(tracks)],
            playlist_cursor=0,
            cover_bytes=make_cover_png((100, 150, 200), (32, 32)),
            theme_name="catppuccin",
            show_art=True,
        )
        base.update(overrides)
        return PlayerSnapshot(**base)

    def test_in_place_track_and_meta_mutation_invalidates_hero_and_playlist(self) -> None:
        tracks = _make_tracks(5)
        r = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.TRUECOLOR, is_tty=True)
        snap = self._base_snapshot(tracks)

        out1 = strip_ansi("\n".join(r.render_dashboard_lines(snap, 100, 32, now=100.0)))
        self.assertIn("Track Title 1", out1)
        self.assertIn("Artist 1", out1)

        # Mutate Track.meta and Track.favorite IN PLACE (simulating MetadataManager.apply_live_tags)
        tracks[0].meta.title = "Updated Live Title"
        tracks[0].meta.artist = "Live Artist"
        tracks[0].favorite = not tracks[0].favorite
        tracks[0].meta.bitrate = 1411

        out2 = strip_ansi("\n".join(r.render_dashboard_lines(snap, 100, 32, now=100.0)))
        self.assertIn("Updated Live Title", out2)
        self.assertIn("Live Artist", out2)
        self.assertIn("1411 kbps", out2)
        self.assertNotEqual(out1, out2)

        # Also test COMPACT view reflects in-place track title mutation
        snap_c = self._base_snapshot(tracks, view_mode=ViewMode.COMPACT)
        c1 = strip_ansi("\n".join(r.render_compact_lines(snap_c, 100, 12, now=100.0)))
        self.assertIn("Updated Live Title", c1)
        tracks[0].meta.title = "Compact Live Title"
        c2 = strip_ansi("\n".join(r.render_compact_lines(snap_c, 100, 12, now=100.0)))
        self.assertIn("Compact Live Title", c2)

    def test_in_place_audio_loop_timer_toast_and_eq_mutations(self) -> None:
        tracks = _make_tracks(5)
        r = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.TRUECOLOR, is_tty=True)
        audio = AudioSettings(volume=0.8, speed=1.0, balance=0.0, eq_enabled=True, eq_preset="flat")
        loop = LoopPoints()
        timer = SleepTimerState(active=True, mode="time", end_monotonic=220.0)
        msg = StatusMessage(text="Saved!", level="ok", until=150.0)

        snap = self._base_snapshot(tracks, audio=audio, loop=loop, timer=timer, message=msg)

        out1 = strip_ansi("\n".join(r.render_dashboard_lines(snap, 100, 32, now=100.0)))
        self.assertIn("Saved!", out1)
        self.assertIn("◷2:00", out1)
        self.assertIn("80%", out1)

        # Toast expires & timer ticks forward
        out2 = strip_ansi("\n".join(r.render_dashboard_lines(snap, 100, 32, now=160.0)))
        self.assertNotIn("Saved!", out2)
        self.assertIn("◷1:00", out2)

        # In-place audio & loop mutations
        audio.volume = 1.25
        audio.speed = 1.5
        audio.balance = -0.5
        loop.set_a(10 * GST_SECOND)
        loop.set_b(90 * GST_SECOND)
        out3 = strip_ansi("\n".join(r.render_dashboard_lines(snap, 100, 32, now=160.0)))
        self.assertIn("125%", out3)
        self.assertIn("1.5x", out3)
        self.assertIn("L50%", out3)
        self.assertIn("A-B 0:10–1:30", out3)

        # In-place EQ band mutation in EQ modal
        snap_eq = self._base_snapshot(tracks, mode=PlayerMode.EQ, audio=audio)
        eq1 = strip_ansi("\n".join(r.render_dashboard_lines(snap_eq, 100, 28, now=160.0)))
        audio.eq_bands[0] = 9.0
        eq2 = strip_ansi("\n".join(r.render_dashboard_lines(snap_eq, 100, 28, now=160.0)))
        self.assertIn("+9", eq2)
        self.assertNotEqual(eq1, eq2)

    def test_theme_capability_cover_download_and_return_list_mutation_safety(self) -> None:
        tracks = _make_tracks(5)
        r = TerminalRenderer(stream=io.StringIO(), capability=ColorCapability.TRUECOLOR, is_tty=True)
        snap = self._base_snapshot(tracks)

        lines1 = r.render_dashboard_lines(snap, 100, 28, now=100.0)
        # Mutating returned list must NOT corrupt internal caches
        lines1[0] = "CORRUPTED"
        lines1.clear()
        lines2 = r.render_dashboard_lines(snap, 100, 28, now=100.0)
        self.assertEqual(len(lines2), 28)
        self.assertNotIn("CORRUPTED", lines2[0])

        # Direct style theme mutation must still invalidate caches
        r.style.set_theme("dracula")
        lines_dracula = r.render_dashboard_lines(snap, 100, 28, now=100.0)
        self.assertIn("dracula", strip_ansi(lines_dracula[0]))
        self.assertNotEqual(lines2[0], lines_dracula[0])

        # Cover bytes change must invalidate hero panel
        cover2 = make_cover_png((250, 20, 20), (32, 32))
        snap_cov2 = self._base_snapshot(tracks, cover_bytes=cover2)
        lines_cov2 = r.render_dashboard_lines(snap_cov2, 100, 28, now=100.0)
        self.assertNotEqual("\n".join(lines_dracula), "\n".join(lines_cov2))

        # Spotify download progress & active item updates
        snap_dl1 = self._base_snapshot(
            tracks,
            mode=PlayerMode.SPOTIFY,
            spotify_phase="working",
            spotify_progress="Downloading 20%",
            spotify_overall_percent=20.0,
            spotify_active_downloads=(ActiveDownloadItem("Track A", 25.0, "downloading"),),
        )
        dl1 = strip_ansi("\n".join(r.render_dashboard_lines(snap_dl1, 100, 28, now=100.0)))
        self.assertIn("20% est.", dl1)
        self.assertIn("25%", dl1)

        snap_dl2 = self._base_snapshot(
            tracks,
            mode=PlayerMode.SPOTIFY,
            spotify_phase="working",
            spotify_progress="Downloading 80%",
            spotify_overall_percent=80.0,
            spotify_active_downloads=(
                ActiveDownloadItem("Track A", 95.0, "converting"),
                ActiveDownloadItem("Track B", 40.0, "downloading"),
            ),
        )
        dl2 = strip_ansi("\n".join(r.render_dashboard_lines(snap_dl2, 100, 28, now=100.0)))
        self.assertIn("80% est.", dl2)
        self.assertIn("95%", dl2)
        self.assertIn("Track B", dl2)
        self.assertIn("40%", dl2)

    def test_render_diff_skip_respects_manual_last_frame_reset(self) -> None:
        buf = io.StringIO()
        tracks = _make_tracks(3)
        r = TerminalRenderer(stream=buf, capability=ColorCapability.TRUECOLOR, is_tty=True)
        snap = self._base_snapshot(tracks)

        self.assertTrue(r.render(snap, size=(80, 24), now=100.0))
        self.assertFalse(r.render(snap, size=(80, 24), now=100.0))
        # Resetting _last_frame must force next render to write
        r._last_frame = None
        self.assertTrue(r.render(snap, size=(80, 24), now=100.0))

    def test_narrow_width_never_overflows_across_all_modes_and_views(self) -> None:
        """Exhaustively verify widths 1..25 across all modes, Spotify phases, toast & input."""
        tracks = _make_tracks(4)
        active = (ActiveDownloadItem("Artist - Song", 55.0, "downloading"),)
        preview = (("downloaded", "Artist - Song", "ok"), ("failed", "Bad Track", "timeout"))

        cases: list[PlayerSnapshot] = []
        for mode in PlayerMode:
            cases.append(
                self._base_snapshot(
                    tracks,
                    mode=mode,
                    input_buffer="vol 5" if mode == PlayerMode.NORMAL else "",
                    cursor_pos=5 if mode == PlayerMode.NORMAL else 0,
                    search_query="Tr",
                    search_matches=[0, 1],
                )
            )
            cases.append(
                self._base_snapshot(
                    tracks,
                    mode=mode,
                    input_buffer="",
                    message=StatusMessage(text="Saved toast", level="ok", until=500.0),
                )
            )
        for sp_kw in (
            dict(spotify_phase="input", input_buffer="https://open.spotify.com/track/1234567890123456789012", cursor_pos=30),
            dict(spotify_phase="input", spotify_error="Failed"),
            dict(spotify_phase="input", message=StatusMessage(text="Ready", level="info", until=500.0)),
            dict(spotify_phase="working", spotify_progress="Downloading 50%", spotify_overall_percent=50.0, spotify_active_downloads=active),
            dict(spotify_phase="choice", spotify_summary="2 ready", spotify_preview=preview),
        ):
            cases.append(self._base_snapshot(tracks, mode=PlayerMode.SPOTIFY, **sp_kw))

        for cap in (ColorCapability.TRUECOLOR, ColorCapability.NONE):
            r = TerminalRenderer(stream=io.StringIO(), capability=cap, is_tty=True)
            for snap in cases:
                for w in range(1, 26):
                    for h in (2, 6, 12):
                        c_lines = r.render_compact_lines(snap, w, h, now=100.0)
                        self.assertLessEqual(len(c_lines), h)
                        for ln in c_lines:
                            self.assertLessEqual(
                                cell_width(ln),
                                w,
                                f"COMPACT overflow cap={cap} mode={snap.mode} sp={snap.spotify_phase} w={w} h={h}: {ln!r}",
                            )
                        d_lines = r.render_dashboard_lines(snap, w, h, now=100.0)
                        self.assertEqual(len(d_lines), h)
                        for ln in d_lines:
                            self.assertLessEqual(
                                cell_width(ln),
                                w,
                                f"DASHBOARD overflow cap={cap} mode={snap.mode} sp={snap.spotify_phase} w={w} h={h}: {ln!r}",
                            )


class TestThemesParityAndEdgeCases(unittest.TestCase):
    """Verify exact color, gradient, RichTheme, and text-utility parity in themes.py."""

    def test_hex_rgb_gradient_and_resolve_color(self) -> None:
        self.assertEqual(hex_to_rgb("#89b4fa"), (137, 180, 250))
        self.assertEqual(hex_to_rgb(" #abc "), (170, 187, 204))
        self.assertEqual(hex_to_rgb("ff0088"), (255, 0, 136))
        for bad in ("", "#12345", "+12345", "12_345", "#gggggg", "xyz"):
            with self.assertRaises(ValueError):
                hex_to_rgb(bad)

        self.assertEqual(rgb_to_hex(-5, 128, 300), "#0080ff")
        self.assertEqual(gradient_color(0.0, "#000000", "#ffffff"), "#000000")
        self.assertEqual(gradient_color(1.0, "#000000", "#ffffff"), "#ffffff")
        self.assertEqual(gradient_color(float("nan"), "#112233", "#ffffff"), "#112233")
        self.assertEqual(gradient_color(0.5, "#000000", "#808080", "#ffffff"), "#808080")

        se = StyleEngine("catppuccin", ColorCapability.TRUECOLOR)
        self.assertEqual(se.resolve_color("primary"), THEMES["catppuccin"].primary)
        self.assertEqual(se.resolve_color("  primary  "), THEMES["catppuccin"].primary)
        self.assertEqual(se.resolve_color("#abc"), "#abc")
        self.assertEqual(se.resolve_color("abcdef"), "#abcdef")
        self.assertIsNone(se.resolve_color("#12345"))
        self.assertIsNone(se.resolve_color("not-a-color"))
        self.assertIsNone(se.resolve_color(""))
        self.assertIsNone(se.resolve_color(None))

        # viz_color matches gradient_color bit-for-bit across all themes & sample levels
        for name in list_themes():
            se.set_theme(name)
            t = se.theme
            for lv in (-0.5, 0.0, 0.13, 0.25, 0.5, 0.73, 1.0, 1.5, float("nan")):
                self.assertEqual(
                    se.viz_color(lv),
                    gradient_color(lv, t.viz_low, t.viz_mid, t.viz_high),
                    f"viz_color mismatch for {name} @ {lv}",
                )

    def test_paint_capabilities_and_theme_switching(self) -> None:
        se = StyleEngine("catppuccin", ColorCapability.TRUECOLOR)
        # fg-only fast path vs bold/bg path
        s_fg = se.paint("hi", fg="primary")
        self.assertTrue(s_fg.startswith("\x1b[38;2;"))
        self.assertTrue(s_fg.endswith(ANSI_RESET))
        self.assertEqual(strip_ansi(s_fg), "hi")
        self.assertEqual(se.paint("hi", fg="invalid-token"), "hi")
        self.assertEqual(se.paint("", fg="primary"), "")

        se.set_capability(ColorCapability.ANSI256)
        self.assertIn("\x1b[38;5;", se.paint("hi", fg="primary"))

        se.set_capability(ColorCapability.ANSI16)
        s16 = se.paint("hi", fg="primary", bold=True)
        self.assertIn("\x1b[1;", s16)
        self.assertNotIn("38;2;", s16)

        se.set_capability(ColorCapability.NONE)
        self.assertEqual(se.paint("hi", fg="primary", bold=True), "hi")

        # Switching themes updates to_rich_theme() and fg_seq()
        se.set_capability(ColorCapability.TRUECOLOR)
        seen_primary: set[str] = set()
        for name in list_themes():
            se.set_theme(name)
            rt = se.to_rich_theme()
            self.assertIn("primary", rt.styles)
            seen_primary.add(se.fg_seq("primary"))
        self.assertGreaterEqual(len(seen_primary), 6)

    def test_text_utilities_short_and_long_strings(self) -> None:
        samples = [
            "Simple ASCII text",
            "The Midnight — Sunset (2016 Remaster)",
            "\x1b[1;38;2;137;180;250m▶ Playing:\x1b[0m \x1b[38;2;205;214;244mSunrise\x1b[0m",
            "坂本龍一 — Merry Christmas Mr. Lawrence 🎵✨",
            "A" * 600,  # >512 chars uncached path
            ("\x1b[38;2;255;0;0m" + "日本語テスト" * 100 + "\x1b[0m"),  # >512 chars ANSI + CJK
        ]
        for s in samples:
            plain = strip_ansi(s)
            self.assertNotIn("\x1b", plain)
            self.assertEqual(cell_width(s), cell_width(plain))
            for max_w in (0, 1, 2, 10, 25):
                tr = truncate_cells(s, max_w)
                self.assertLessEqual(cell_width(tr), max_w)
                if max_w == 0:
                    self.assertEqual(tr, "")
            # Empty ellipsis
            tr_no_ell = truncate_cells(s, 8, ellipsis="")
            self.assertLessEqual(cell_width(tr_no_ell), 8)


class TestHelpersAndPerformance(unittest.TestCase):
    """Verify helper parity and real-world 5,000-track performance budgets."""

    def test_format_time_cached_and_resample_parity(self) -> None:
        for ns in (None, -100, 0, 500_000_000, GST_SECOND, 65 * GST_SECOND, 3661 * GST_SECOND):
            self.assertEqual(_format_time_cached(ns), format_time(ns))

        self.assertEqual(_resample_values((), 5), (0.0,) * 5)
        self.assertEqual(_resample_values((0.5,), 4), (0.5,) * 4)
        self.assertEqual(_resample_values((float("nan"), 2.0, -1.0), 3), (0.0, 1.0, 0.0))
        up = _resample_values((0.0, 1.0), 5)
        self.assertEqual(len(up), 5)
        self.assertAlmostEqual(up[0], 0.0)
        self.assertAlmostEqual(up[2], 0.5)
        self.assertAlmostEqual(up[4], 1.0)

    def test_5000_track_rendering_and_static_block_budget(self) -> None:
        tracks = _make_tracks(5000)
        items = [(i, t, i in (5, 2500)) for i, t in enumerate(tracks)]
        r = TerminalRenderer(
            stream=io.StringIO(),
            theme_name="catppuccin",
            capability=ColorCapability.TRUECOLOR,
            is_tty=True,
        )
        # 5,000-track colored playlist block should be fast (<1s even under heavy load; ~15ms solo)
        t0 = time.process_time()
        blk = r.render_playlist_block(items, 2500, use_color=True)
        cpu_ms = (time.process_time() - t0) * 1000.0
        self.assertIn("Track Title 2501", strip_ansi(blk))
        self.assertLess(cpu_ms, 500.0, f"5k playlist block too slow: {cpu_ms:.1f}ms cpu")

        # 200 dashboard frames in playlist mode with 5,000 tracks
        t1 = time.process_time()
        for f in range(200):
            snap = PlayerSnapshot(
                track=tracks[2500],
                next_track=tracks[2501],
                track_index=2500,
                total_tracks=5000,
                position_ns=(30 * GST_SECOND) + f * 33_333_333,
                duration_ns=200 * GST_SECOND,
                status=PlaybackStatus.PLAYING,
                mode=PlayerMode.PLAYLIST,
                view_mode=ViewMode.DASHBOARD,
                playlist_items=items,
                playlist_cursor=2500 + (f // 10),
                theme_name="catppuccin",
            )
            r.render(snap, size=(120, 36), now=100.0)
        cpu_frames_ms = (time.process_time() - t1) * 1000.0
        self.assertLess(cpu_frames_ms, 500.0, f"200 5k-playlist frames too slow: {cpu_frames_ms:.1f}ms cpu")


if __name__ == "__main__":
    unittest.main()
