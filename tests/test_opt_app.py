"""Regression and performance tests for app.py, commands.py, and input_handler.py optimizations."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import gi

gi.require_version("GLib", "2.0")
from gi.repository import GLib  # noqa: E402

from mp3play.app import MP3PlayApp
from mp3play.commands import CommandSpec, create_default_registry
from mp3play.config import XdgPaths
from mp3play.input_handler import InputHandler, KeyDecoder
from mp3play.models import (
    ActiveDownloadItem,
    AppConfig,
    ImportProgress,
    PlaybackStatus,
    PlayerMode,
    StatusMessage,
    Track,
    TrackMetadata,
    ViewMode,
    VisualizerStyle,
)
from mp3play.parsers import GST_SECOND
from tests.conftest_helpers import create_test_audio


def _make_tracks(count: int = 200) -> list[Track]:
    return [
        Track(
            path=f"/tmp/mp3play_opt_test/artist_{i % 10}/track_{i:04d}.mp3",
            meta=TrackMetadata(
                title=f"Title {i}",
                artist=f"Artist {i % 10}",
                album=f"Album {i % 5}",
                duration_ns=180 * GST_SECOND,
                bitrate=320,
                sample_rate=44100,
                channels=2,
                codec="mp3",
                discovered=True,
            ),
        )
        for i in range(count)
    ]


class TestAppOptimizationInvariants(unittest.TestCase):
    """Verify dirty-flag gating, adaptive pacing, caching, MPRIS isolation, and coalescing."""

    def _make_app(self, td: str, tracks: list[Track] | None = None, **kwargs) -> MP3PlayApp:
        return MP3PlayApp(
            tracks if tracks is not None else _make_tracks(200),
            xdg_paths=XdgPaths(base_dir=Path(td) / "xdg"),
            audio_sink="fakesink",
            is_tty=True,
            mpris_enabled=False,
            stream=io.StringIO(),
            discover_async=False,
            save_session_on_exit=False,
            **kwargs,
        )

    def _pump(self, predicate, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        ctx = GLib.MainContext.default()
        while time.monotonic() < deadline:
            while ctx.pending():
                ctx.iteration(False)
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_dirty_flag_skips_idle_paused_and_unchanged_playing_renders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(td)
            try:
                app._running = True
                app.renderer.get_size = lambda: (100, 30)
                renders: list[object] = []
                orig_render = app.renderer.render

                def _spy(snap, **kw):
                    renders.append(snap)
                    return orig_render(snap, **kw)

                app.renderer.render = _spy  # type: ignore[method-assign]

                # 1. PAUSED + viz=OFF: 100 ticks produce 0 redundant renders
                app.audio_engine._status = PlaybackStatus.PAUSED
                app._visualizer = VisualizerStyle.OFF
                app._render_if_tty(force=True)
                renders.clear()

                pos_calls = [0]
                orig_pos = app.audio_engine.position_ns
                app.audio_engine.position_ns = lambda: (pos_calls.__setitem__(0, pos_calls[0] + 1), orig_pos())[1]  # type: ignore[method-assign]

                for _ in range(100):
                    app._on_tick()
                self.assertEqual(len(renders), 0)
                self.assertEqual(pos_calls[0], 0)

                # 2. PAUSED + viz=BARS: decays while non-silent, stops rendering once silent
                app._visualizer = VisualizerStyle.BARS
                app.spectrum_analyzer.process([-20.0] * 128, 40)
                self.assertFalse(app.spectrum_analyzer.is_silent)
                app._render_if_tty(force=True)
                renders.clear()
                decay_renders = 0
                for _ in range(80):
                    app._on_tick()
                decay_renders = len(renders)
                self.assertGreater(decay_renders, 0)
                self.assertTrue(app.spectrum_analyzer.is_silent)
                # Next 50 ticks after silence produce 0 renders
                renders.clear()
                for _ in range(50):
                    app._on_tick()
                self.assertEqual(len(renders), 0)

                # 3. Toast expiration triggers an automatic redraw even while PAUSED
                app._message = StatusMessage(
                    text="temporary toast",
                    level="info",
                    until=time.monotonic() + 0.05,
                )
                app._on_tick()
                self.assertEqual(len(renders), 1)
                renders.clear()
                time.sleep(0.06)
                app._on_tick()
                self.assertEqual(len(renders), 1)
                renders.clear()
                app._on_tick()
                self.assertEqual(len(renders), 0)

                # 4. PLAYING + viz=OFF: skips ticks within same visual second/knob step,
                #    renders immediately when second boundary is crossed
                app._visualizer = VisualizerStyle.OFF
                app.audio_engine._status = PlaybackStatus.PLAYING
                fake_pos = [10 * GST_SECOND]
                app.audio_engine.position_ns = lambda: fake_pos[0]  # type: ignore[method-assign]
                app._render_if_tty(force=True)
                renders.clear()
                for _ in range(20):
                    app._on_tick()
                self.assertEqual(len(renders), 0)
                # Cross next second boundary -> triggers 1 render
                fake_pos[0] = 11 * GST_SECOND
                app._on_tick()
                self.assertEqual(len(renders), 1)
                renders.clear()
                # Staying at 11s -> 0 renders
                app._on_tick()
                self.assertEqual(len(renders), 0)

                # 5. Direct volume / fade mutation triggers redraw immediately even while paused
                app.audio_engine._status = PlaybackStatus.PAUSED
                app._render_if_tty(force=True)
                renders.clear()
                app.audio_engine.settings.volume = 0.42
                app._on_tick()
                self.assertEqual(len(renders), 1)
            finally:
                app.cleanup()

    def test_adaptive_tick_pacing_tiers_and_wakeup_tightening(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(td, config=AppConfig(tick_ms=80))
            try:
                app.renderer.get_size = lambda: (100, 30)
                app._running = True

                # Active playing + visible visualizer -> base 80ms
                app.audio_engine._status = PlaybackStatus.PLAYING
                app._visualizer = VisualizerStyle.BARS
                app.input_handler.mode = PlayerMode.NORMAL
                self.assertEqual(app._desired_tick_ms(), 80)

                # Playing + visualizer OFF -> medium 200ms
                app._visualizer = VisualizerStyle.OFF
                self.assertEqual(app._desired_tick_ms(), 200)

                # Playing + visualizer ON but hidden behind HELP modal -> medium 200ms
                app._visualizer = VisualizerStyle.BARS
                app.input_handler.mode = PlayerMode.HELP
                self.assertEqual(app._desired_tick_ms(), 200)

                # Playing + A-B loop active (even with viz OFF) -> fast 80ms
                app._visualizer = VisualizerStyle.OFF
                app.input_handler.mode = PlayerMode.NORMAL
                app.audio_engine.loop.set_a(1 * GST_SECOND)
                app.audio_engine.loop.set_b(5 * GST_SECOND)
                self.assertEqual(app._desired_tick_ms(), 80)
                app.audio_engine.loop.clear()

                # Paused + silent + no toast + no timer -> deep idle 1000ms
                app.audio_engine._status = PlaybackStatus.PAUSED
                app.spectrum_analyzer.reset()
                app._message = StatusMessage()
                app._render_if_tty(force=True)
                self.assertEqual(app._desired_tick_ms(), 1000)

                # Sleep timer near fade window -> tightens back to 80ms
                app.sleep_timer.start_seconds(3.0, action="pause", fade_secs=5.0)
                self.assertEqual(app._desired_tick_ms(), 80)
                app.sleep_timer.cancel()
            finally:
                app.cleanup()

    def test_cached_duration_size_playlist_window_and_single_ab_position_poll(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(td)
            try:
                app._running = True
                size_calls = [0]
                app.renderer.get_size = lambda: (size_calls.__setitem__(0, size_calls[0] + 1), (100, 30))[1]
                dur_calls = [0]
                app.audio_engine.duration_ns = lambda: (dur_calls.__setitem__(0, dur_calls[0] + 1), 180 * GST_SECOND)[1]  # type: ignore[method-assign]
                pos_calls = [0]
                app.audio_engine.position_ns = lambda: (pos_calls.__setitem__(0, pos_calls[0] + 1), 5 * GST_SECOND)[1]  # type: ignore[method-assign]

                app.audio_engine._status = PlaybackStatus.PLAYING
                app._visualizer = VisualizerStyle.BARS
                app.audio_engine.loop.set_a(1 * GST_SECOND)
                app.audio_engine.loop.set_b(20 * GST_SECOND)

                app._render_if_tty(force=True)
                size_calls[0] = 0
                dur_calls[0] = 0
                pos_calls[0] = 0

                for _ in range(10):
                    app._on_tick()

                # Terminal size cached across ticks (0 ioctls)
                self.assertEqual(size_calls[0], 0)
                # Duration cached for current track (0 extra queries)
                self.assertEqual(dur_calls[0], 0)
                # Single position_ns poll per tick shared with A-B loop (10, not 20!)
                self.assertEqual(pos_calls[0], 10)

                # Playlist window cache hits across ticks and invalidates on mutation
                snap1 = app.build_snapshot()
                snap2 = app.build_snapshot()
                self.assertIs(snap1.playlist_items, snap2.playlist_items)

                app.queue_add([5])
                snap3 = app.build_snapshot()
                self.assertIsNot(snap2.playlist_items, snap3.playlist_items)
                self.assertTrue(any(idx == 5 and qd for idx, _tr, qd in snap3.playlist_items))

                # SIGWINCH resize updates cached size & forces render
                renders = [0]
                orig_render = app.renderer.render
                app.renderer.render = lambda s, **kw: (renders.__setitem__(0, renders[0] + 1), orig_render(s, **kw))[1]  # type: ignore[method-assign]
                app._on_resize(140, 42)
                app._on_resize(142, 44)  # coalesced into a single idle callback
                self.assertTrue(self._pump(lambda: renders[0] >= 1))
                self.assertEqual(renders[0], 1)
                self.assertEqual(app._cached_term_size, (142, 44))
            finally:
                app.cleanup()

    def test_mpris_state_builder_never_drains_spectrum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(td)
            try:
                app.audio_engine._status = PlaybackStatus.PLAYING
                app._visualizer = VisualizerStyle.BARS
                sample_calls = [0]
                orig_sample = app.audio_engine.sample_spectrum
                app.audio_engine.sample_spectrum = lambda n=32: (sample_calls.__setitem__(0, sample_calls[0] + 1), orig_sample(n))[1]  # type: ignore[method-assign]

                st = app._build_mpris_state()
                self.assertEqual(sample_calls[0], 0)
                self.assertEqual(st.status, PlaybackStatus.PLAYING)
                self.assertEqual(st.title, "Title 0")
                self.assertEqual(st.artist, "Artist 0")
            finally:
                app.cleanup()

    def test_async_metadata_discovery_coalesces_and_refreshes_paused_ui(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = create_test_audio(root / "one.mp3", duration_secs=0.6, tags={"title": "Async Hit", "artist": "Async Act"})
            f2 = create_test_audio(root / "two.mp3", duration_secs=0.6, tags={"title": "Async Two", "artist": "Async Act"})
            app = self._make_app(td, tracks=[Track(path=str(f1)), Track(path=str(f2))])
            try:
                app._running = True
                app.renderer.get_size = lambda: (100, 30)
                app.audio_engine._status = PlaybackStatus.PAUSED
                app._visualizer = VisualizerStyle.OFF
                app._render_if_tty(force=True)

                renders: list[str] = []
                orig_render = app.renderer.render

                def _spy(snap, **kw):
                    renders.append(snap.track.display_title if snap.track else "")
                    return orig_render(snap, **kw)

                app.renderer.render = _spy  # type: ignore[method-assign]
                app._discover_tracks_async(app.playlist.tracks)

                self.assertTrue(
                    self._pump(lambda: "Async Hit" in renders, timeout=3.0),
                    msg=f"paused UI never refreshed after async metadata discovery: {renders}",
                )
            finally:
                app.cleanup()

    def test_spotify_progress_coalescing_reduces_renders_without_dropping_latest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(td)
            try:
                app._running = True
                app.renderer.get_size = lambda: (100, 30)
                app._visualizer = VisualizerStyle.OFF
                app.audio_engine._status = PlaybackStatus.PAUSED
                app._render_if_tty(force=True)

                renders: list[float | None] = []
                orig_render = app.renderer.render

                def _spy(snap, **kw):
                    renders.append(snap.spotify_overall_percent)
                    return orig_render(snap, **kw)

                app.renderer.render = _spy  # type: ignore[method-assign]

                with app._spotify_lock:
                    app._spotify_phase = "working"
                    app._publish_spotify_state_locked()
                ce = app._spotify_cancel_event

                # Blast 100 rapid updates from a worker thread
                for pct in range(1, 101):
                    app._spotify_worker_status(
                        ImportProgress(
                            phase="downloading",
                            message=f"Downloading {pct}%",
                            overall_percent=float(pct),
                            active=(ActiveDownloadItem("Artist - Song", float(pct), "downloading"),),
                        ),
                        ce,
                    )

                self.assertTrue(
                    self._pump(lambda: len(renders) > 0 and renders[-1] == 100.0, timeout=2.0),
                    msg=f"latest progress never rendered: {renders}",
                )
                # Coalesced far below 100 individual renders
                self.assertLessEqual(len(renders), 5)
                self.assertEqual(app.build_snapshot().spotify_overall_percent, 100.0)
            finally:
                app.cleanup()

    def test_build_importer_mock_hook_preserved(self) -> None:
        called: list[dict] = []

        def _fake_builder(config, **kwargs):
            called.append(kwargs)
            return "FAKE_IMPORTER"

        with mock.patch("mp3play.app.build_importer", side_effect=_fake_builder):
            from mp3play.app import _build_app_importer

            res = _build_app_importer(
                AppConfig(),
                xdg_cache_dir="/tmp",
                music_dir="/tmp",
                download_missing=True,
                supported_exts=(".mp3",),
                max_workers=6,
            )
            self.assertEqual(res, "FAKE_IMPORTER")
            self.assertEqual(called[0]["max_workers"], 6)

    def test_spotify_failed_songs_reasons_and_retry_decision_flow(self) -> None:
        from mp3play.spotify import SpotifyTrack
        from mp3play.spotify_import import ImportEntry, ImportFailure, ImportResult

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = create_test_audio(root / "init.mp3", duration_secs=0.5)
            t2 = create_test_audio(root / "ok.mp3", duration_secs=0.5)
            t3 = create_test_audio(root / "recovered.mp3", duration_secs=0.5)

            tr_ok = SpotifyTrack("id1", "Good Song", ("Band",))
            tr_fail = SpotifyTrack("id2", "Flaky Song", ("Band",))
            fail_obj = ImportFailure(
                track=tr_fail,
                reason="Rate limited by source",
                category="rate_limited",
                hint="Retry shortly or lower workers",
                attempts=2,
                retryable=True,
            )
            partial_res = ImportResult(
                paths=[str(t2)],
                requested=2,
                downloaded=1,
                failures=[fail_obj],
                items=[
                    ImportEntry(tr_ok, "downloaded", str(t2)),
                    ImportEntry(tr_fail, "failed", None, fail_obj.actionable_summary),
                ],
            )
            recovered_res = ImportResult(
                paths=[str(t2), str(t3)],
                requested=2,
                downloaded=2,
                failures=[],
                items=[
                    ImportEntry(tr_ok, "downloaded", str(t2)),
                    ImportEntry(tr_fail, "downloaded", str(t3)),
                ],
            )

            out_buf = io.StringIO()
            app = MP3PlayApp(
                [str(t1)],
                xdg_paths=XdgPaths(base_dir=root / "xdg"),
                audio_sink="fakesink",
                is_tty=False,
                stream=out_buf,
                discover_async=False,
                mpris_enabled=False,
                save_session_on_exit=False,
                music_dir=root,
                spotify_import_fn=lambda url, **kw: partial_res,
            )
            try:
                self.assertTrue(app.start_spotify_import("https://open.spotify.com/playlist/PFAIL"))
                self.assertTrue(self._pump(lambda: app.spotify_import_phase == "choice"))
                self.assertEqual(app.spotify_failed_count, 1)

                # Actionable failure details appear in preview and `spotify failed`
                snap = app.build_snapshot()
                self.assertEqual(snap.spotify_preview[1][0], "failed")
                self.assertIn("Rate limited", snap.spotify_preview[1][2])
                self.assertIn("Retry shortly", snap.spotify_preview[1][2])

                app.execute_command("spotify failed")
                block = out_buf.getvalue()
                self.assertIn("rate_limited/retryable", block)
                self.assertIn("Band - Flaky Song", block)
                self.assertIn("spotify retry", block)

                # `spotify retry retryable` invokes importer.retry_failed and recovers track
                retry_calls: list[bool] = []

                class _RetryImporter:
                    def retry_failed(self, prev, *, only_retryable=False, progress_cb=None, status_cb=None, cancel_cb=None):
                        retry_calls.append(only_retryable)
                        return recovered_res

                    def close(self) -> None:
                        return

                with mock.patch("mp3play.app.build_importer", return_value=_RetryImporter()):
                    app.execute_command("spotify retry retryable")
                    self.assertTrue(self._pump(lambda: app.spotify_import_phase == "choice" and app.spotify_failed_count == 0))
                self.assertEqual(retry_calls, [True])
                self.assertEqual(len(app.build_snapshot().spotify_preview), 2)
                self.assertEqual(app.build_snapshot().spotify_preview[1][0], "downloaded")

                # InputHandler choice-phase `f` & `i` + input-phase `ctrl-r` bindings
                ih = InputHandler(create_default_registry())
                events: list[str] = []

                class _FakeCtx:
                    spotify_import_phase = "choice"
                    spotify_preview_count = 2
                    spotify_failed_count = 1
                    def retry_spotify_failed(self, *, only_retryable=False):
                        events.append(f"retry:{only_retryable}")
                    def show_spotify_failures(self):
                        events.append("show_failures")
                    def on_mode_change(self, _m): pass
                    def open_spotify_import(self): pass

                fctx = _FakeCtx()
                ih.set_mode(PlayerMode.SPOTIFY, fctx)
                ih.handle_key(fctx, "i")
                ih.handle_key(fctx, "f")
                fctx.spotify_import_phase = "input"
                ih.handle_key(fctx, "ctrl-r")
                self.assertEqual(events, ["show_failures", "retry:False", "retry:False"])
            finally:
                app.cleanup()


class TestCommandsAndInputOptimizations(unittest.TestCase):
    """Verify bisect completion, registry isolation, scandir path completion, and KeyDecoder parity."""

    def test_create_default_registry_returns_isolated_instances_and_bisect_completion(self) -> None:
        r1 = create_default_registry()
        r2 = create_default_registry()
        self.assertIsNot(r1, r2)
        r1.register(CommandSpec("zzzcustom", (), "Test", "zzzcustom", "custom", lambda c, a: None))
        self.assertIsNotNone(r1.get("zzzcustom"))
        self.assertIsNone(r2.get("zzzcustom"))
        self.assertIn("zzzcustom", r1.all_names())
        self.assertNotIn("zzzcustom", r2.all_names())

        # Prefix completion & inline hints stay exact
        self.assertEqual(r2.inline_hint(None, "th"), "eme")
        self.assertEqual(r2.inline_hint(None, ":th"), "eme")
        self.assertEqual(r2.inline_hint(None, "spot"), "ify")
        self.assertEqual(r2.complete(None, "s"), ("s", ["shuffle", "sort", "speed", "spotify", "status"]))

        # scandir path completion sorts and appends trailing / to directories
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / ".hidden").write_bytes(b"")
            (p / "beta.mp3").write_bytes(b"")
            (p / "alpha_dir").mkdir()
            (p / "alpha.mp3").write_bytes(b"")
            _, matches = r2.complete(None, f"add {td}/")
            self.assertEqual(matches, [f"{td}/alpha.mp3", f"{td}/alpha_dir/", f"{td}/beta.mp3"])

    def test_keydecoder_zero_copy_and_csi_fast_paths(self) -> None:
        dec = KeyDecoder()
        self.assertEqual(dec.feed(b""), [])
        self.assertEqual(dec.feed(memoryview(b"hello\r\n\x1b[A\x1b[1;5C\x1b[5~\x1bOP\x1bb")), [
            "h", "e", "l", "l", "o", "enter", "up", "ctrl-right", "pgup", "f1", "alt+b"
        ])
        self.assertFalse(dec.has_pending)
        # Split UTF-8 across zero-copy -> internal buffer transition
        self.assertEqual(dec.feed(b"x\xf0\x9f"), ["x"])
        self.assertTrue(dec.has_pending)
        self.assertEqual(dec.feed(b"\x8e\xb5y"), ["🎵", "y"])
        self.assertFalse(dec.has_pending)

    def test_input_handler_normal_and_menu_dispatch(self) -> None:
        reg = create_default_registry()
        ih = InputHandler(reg)
        calls: list[str] = []

        class _Ctx:
            view_mode = ViewMode.DASHBOARD
            visualizer_style = VisualizerStyle.BARS
            repeat_mode = mock.Mock(next_mode=lambda: "all")
            audio = mock.Mock(volume=0.5, speed=1.0)
            loop_points = mock.Mock(has_a=False, has_b=False)
            def on_mode_change(self, m): calls.append(f"mode:{m.value}")
            def toggle_pause(self, f=None): calls.append("pause")
            def say(self, t, l="info"): calls.append(f"say:{t}")
            def next_track(self): calls.append("next")

        ctx = _Ctx()
        for ch in "vol 50":
            ih.handle_key(ctx, ch)
        self.assertEqual(ih.buf, "vol 50")
        ih.handle_key(ctx, "backspace")
        self.assertEqual(ih.buf, "vol 5")
        ih.handle_key(ctx, "esc")
        self.assertEqual(ih.buf, "")
        ih.handle_key(ctx, "m")
        self.assertEqual(ih.mode, PlayerMode.MENU)
        ih.handle_key(ctx, " ")
        ih.handle_key(ctx, "n")
        ih.handle_key(ctx, "esc")
        self.assertEqual(ih.mode, PlayerMode.NORMAL)
        self.assertIn("pause", calls)
        self.assertIn("next", calls)

    def test_auth_commands_persist_redact_and_cli_flags(self) -> None:
        from mp3play.cli import main as cli_main
        from mp3play.config import ConfigManager

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            xdg = XdgPaths(root / "xdg")
            cookie_file = root / "youtube-cookies.txt"
            cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
            track_path = root / "song.mp3"
            track_path.write_bytes(b"")

            stream = io.StringIO()
            app = MP3PlayApp(
                [Track(path=str(track_path))],
                xdg_paths=xdg,
                audio_sink="fakesink",
                is_tty=False,
                stream=stream,
                discover_async=False,
                save_session_on_exit=False,
            )
            try:
                reg = app.registry
                # Tab completions for auth and spotify auth
                _, auth_subs = reg.complete(app, "auth ")
                self.assertIn("status", auth_subs)
                self.assertIn("browser", auth_subs)
                self.assertIn("cookies", auth_subs)
                self.assertIn("spotify", auth_subs)
                self.assertIn("clear", auth_subs)
                _, browsers = reg.complete(app, "auth browser f")
                self.assertEqual(browsers, ["firefox"])
                _, sp_auth_subs = reg.complete(app, "spotify auth b")
                self.assertEqual(sp_auth_subs, ["browser"])

                # Status before auth
                reg.execute(app, "auth status")
                self.assertIn("unauthenticated", stream.getvalue())

                # Persist YouTube browser cookies & cookie file
                reg.execute(app, "auth browser firefox:work")
                reg.execute(app, f"auth cookies {cookie_file}")
                # Unquoted space in profile name works
                reg.execute(app, "auth browser firefox:My Work Profile")
                self.assertEqual(
                    ConfigManager(xdg).load().ytdlp_cookies_from_browser,
                    "firefox:My Work Profile",
                )
                reg.execute(app, "auth browser firefox:work")
                # Invalid browser rejected
                with self.assertRaises(ValueError):
                    reg.execute(app, "auth browser notabrowser")
                # Missing cookie file rejected
                with self.assertRaises(ValueError):
                    reg.execute(app, f"auth cookies {root / 'nope.txt'}")

                # Persist Spotify credentials via InputHandler and verify secret redaction in history
                for ch in "auth spotify myclientid1234 supersecret99":
                    app.input_handler.handle_key(app, ch)
                app.input_handler.handle_key(app, "enter")
                self.assertTrue(app.input_handler.history)
                self.assertNotIn("supersecret99", app.input_handler.history[-1])
                self.assertIn("***", app.input_handler.history[-1])

                # Reload from disk to verify persistence
                reloaded = ConfigManager(xdg).load()
                self.assertEqual(reloaded.ytdlp_cookies_from_browser, "firefox:work")
                self.assertEqual(reloaded.ytdlp_cookies_file, str(cookie_file))
                self.assertEqual(reloaded.spotify_client_id, "myclientid1234")
                self.assertEqual(reloaded.spotify_client_secret, "supersecret99")

                # Status displays configured auth (masked)
                stream.truncate(0)
                stream.seek(0)
                reg.execute(app, "spotify auth")
                out_txt = stream.getvalue()
                self.assertIn("browser:firefox:work (config)", out_txt)
                self.assertIn("Web API (mycl…34, config)", out_txt)
                self.assertNotIn("supersecret99", out_txt)

                # Clear youtube only, verify spotify stays
                reg.execute(app, "auth clear youtube")
                reloaded2 = ConfigManager(xdg).load()
                self.assertEqual(reloaded2.ytdlp_cookies_from_browser, "")
                self.assertEqual(reloaded2.ytdlp_cookies_file, "")
                self.assertEqual(reloaded2.spotify_client_id, "myclientid1234")

                # Clear all
                reg.execute(app, "auth clear")
                reloaded3 = ConfigManager(xdg).load()
                self.assertEqual(reloaded3.spotify_client_id, "")
                self.assertEqual(reloaded3.spotify_client_secret, "")
            finally:
                app.cleanup()

            # CLI --save-auth, --auth-status, and --auth-clear
            cli_out = io.StringIO()
            cli_err = io.StringIO()
            rc = cli_main(
                [
                    "--cookies-from-browser",
                    "firefox",
                    "--cookies",
                    str(cookie_file),
                    "--spotify-client-id",
                    "cli_id_9876",
                    "--spotify-client-secret",
                    "cli_sec_5432",
                    "-j",
                    "3",
                    "--save-auth",
                ],
                xdg_paths=xdg,
                stream=cli_out,
                stderr=cli_err,
            )
            self.assertEqual(rc, 0, msg=cli_err.getvalue())
            self.assertIn("browser:firefox (config)", cli_out.getvalue())
            self.assertIn("workers    : 3", cli_out.getvalue())
            self.assertNotIn("cli_sec_5432", cli_out.getvalue())

            cfg_cli = ConfigManager(xdg).load()
            self.assertEqual(cfg_cli.ytdlp_cookies_from_browser, "firefox")
            self.assertEqual(cfg_cli.ytdlp_cookies_file, str(cookie_file))
            self.assertEqual(cfg_cli.spotify_client_id, "cli_id_9876")
            self.assertEqual(cfg_cli.download_workers, 3)

            cli_out2 = io.StringIO()
            rc2 = cli_main(["--auth-clear", "all"], xdg_paths=xdg, stream=cli_out2, stderr=cli_err)
            self.assertEqual(rc2, 0)
            self.assertIn("youtube    : unauthenticated", cli_out2.getvalue())
            cfg_cleared = ConfigManager(xdg).load()
            self.assertEqual(cfg_cleared.ytdlp_cookies_from_browser, "")
            self.assertEqual(cfg_cleared.spotify_client_id, "")

            # Download format & quality commands (in-app persistence + snapshot update)
            app2 = MP3PlayApp(
                [Track(path=str(track_path))],
                config=ConfigManager(xdg).load(),
                xdg_paths=xdg,
                audio_sink="fakesink",
                mpris_enabled=False,
                is_tty=False,
                stream=stream,
                discover_async=False,
                save_session_on_exit=False,
            )
            try:
                reg2 = app2.registry
                self.assertEqual(app2.download_format, "opus")
                self.assertEqual(app2.build_snapshot().spotify_format, "opus 320k")

                reg2.execute(app2, "spotify format m4a")
                self.assertEqual(app2.download_format, "m4a")
                self.assertEqual(ConfigManager(xdg).load().download_format, "m4a")
                self.assertEqual(app2.build_snapshot().spotify_format, "m4a 320k")

                reg2.execute(app2, "spotify format mp3 192")
                self.assertEqual(app2.download_format, "mp3")
                self.assertEqual(app2.download_quality, "192")
                cfg_re = ConfigManager(xdg).load()
                self.assertEqual(cfg_re.download_format, "mp3")
                self.assertEqual(cfg_re.download_quality, "192")
                self.assertEqual(app2.build_snapshot().spotify_format, "mp3 192k")

                reg2.execute(app2, "spotify quality best")
                self.assertEqual(app2.download_quality, "0")
                self.assertEqual(ConfigManager(xdg).load().download_quality, "0")
                self.assertEqual(app2.build_snapshot().spotify_format, "mp3 best")

                reg2.execute(app2, "format opus")
                self.assertEqual(app2.download_format, "opus")
                self.assertEqual(ConfigManager(xdg).load().download_format, "opus")
                self.assertEqual(app2.build_snapshot().spotify_format, "opus best")

                with self.assertRaises(ValueError):
                    reg2.execute(app2, "spotify format wav")
                with self.assertRaises(ValueError):
                    reg2.execute(app2, "quality 999")
            finally:
                app2.cleanup()

            # CLI --download-format / --download-quality + --save-config / --save-auth
            cli_fmt_out = io.StringIO()
            cli_fmt_err = io.StringIO()
            rc_fmt = cli_main(
                ["--download-format", "m4a", "--download-quality", "256", "--save-config"],
                xdg_paths=xdg,
                stream=cli_fmt_out,
                stderr=cli_fmt_err,
            )
            self.assertEqual(rc_fmt, 0, msg=cli_fmt_err.getvalue())
            self.assertIn("format     : m4a (256k)", cli_fmt_out.getvalue())
            cfg_fmt = ConfigManager(xdg).load()
            self.assertEqual(cfg_fmt.download_format, "m4a")
            self.assertEqual(cfg_fmt.download_quality, "256")

            cli_fmt_out2 = io.StringIO()
            rc_fmt2 = cli_main(
                ["--format", "opus", "--quality", "best", "--save-auth"],
                xdg_paths=xdg,
                stream=cli_fmt_out2,
                stderr=cli_fmt_err,
            )
            self.assertEqual(rc_fmt2, 0, msg=cli_fmt_err.getvalue())
            self.assertIn("format     : opus (best)", cli_fmt_out2.getvalue())
            cfg_fmt2 = ConfigManager(xdg).load()
            self.assertEqual(cfg_fmt2.download_format, "opus")
            self.assertEqual(cfg_fmt2.download_quality, "0")

            # Invalid CLI format / quality return exit code 2
            self.assertEqual(
                cli_main(["--download-format", "wav"], xdg_paths=xdg, stream=io.StringIO(), stderr=io.StringIO()),
                2,
            )
            self.assertEqual(
                cli_main(["--download-quality", "999"], xdg_paths=xdg, stream=io.StringIO(), stderr=io.StringIO()),
                2,
            )


if __name__ == "__main__":
    unittest.main()
