"""End-to-end tests for mp3play CLI, launcher script, MP3PlayApp controller, and rendering performance."""

from __future__ import annotations

import fcntl
import io
import os
from pathlib import Path
import pty
import struct
import subprocess
import sys
import tempfile
import termios
import time
import unittest

import gi

gi.require_version("GLib", "2.0")
from gi.repository import GLib  # noqa: E402

from mp3play import __version__
from mp3play.app import MP3PlayApp
from mp3play.cli import main as cli_main
from mp3play.commands import CommandContext
from mp3play.config import SessionStore, XdgPaths
from mp3play.models import (
    BUILTIN_EQ_PRESETS,
    PlaybackStatus,
    PlayerMode,
    RepeatMode,
    ViewMode,
    VisualizerStyle,
)
from mp3play.themes import ColorCapability, list_themes, strip_ansi
from mp3play.ui import TerminalRenderer
from tests.conftest_helpers import create_test_audio, create_test_library

STAGING_ROOT = Path(__file__).resolve().parent.parent
BIN_MP3PLAY = STAGING_ROOT / "bin" / "mp3play"


class TestCLIUtilitiesAndFlags(unittest.TestCase):
    """CLI utility actions, flags, error handling, and direct launcher subprocess tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="mp3play_e2e_cli_")
        cls.tmp_path = Path(cls._tmp.name)
        cls.lib_dir = cls.tmp_path / "library"
        cls.tracks = create_test_library(cls.lib_dir, count=5)
        cls.xdg_dir = cls.tmp_path / "xdg"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        code = cli_main(
            argv,
            xdg_paths=XdgPaths(base_dir=self.xdg_dir),
            audio_sink="fakesink",
            is_tty=False,
            stream=out,
            stderr=err,
        )
        return code, out.getvalue(), err.getvalue()

    def test_version_themes_presets(self) -> None:
        code, out, err = self._run_cli(["--version"])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), f"mp3play {__version__}")
        self.assertEqual(err, "")

        code, out, _ = self._run_cli(["--themes"])
        self.assertEqual(code, 0)
        for name in list_themes():
            self.assertIn(name, out)

        code, out, _ = self._run_cli(["--presets"])
        self.assertEqual(code, 0)
        for name in BUILTIN_EQ_PRESETS:
            self.assertIn(name, out)

    def test_list_recursive_shuffle_sort_filter(self) -> None:
        # Recursive listing discovers all 5 tracks
        code, out, err = self._run_cli(["-n", "-r", str(self.lib_dir)])
        self.assertEqual(code, 0, msg=err)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5)

        # Shuffled listing still lists all 5 tracks
        code, out_s, _ = self._run_cli(["--list", "-r", "-s", str(self.lib_dir)])
        self.assertEqual(code, 0)
        self.assertEqual(len([ln for ln in out_s.splitlines() if ln.strip()]), 5)

        # Sort by title descending
        code, out_sort, _ = self._run_cli(
            ["--list", "-r", "--sort", "title", "--desc", str(self.lib_dir)]
        )
        self.assertEqual(code, 0)
        sort_lines = [ln for ln in out_sort.splitlines() if ln.strip()]
        self.assertEqual(len(sort_lines), 5)
        self.assertIn("Velvet Jazz", sort_lines[0])

        # Filter by query
        code, out_filt, _ = self._run_cli(
            ["--list", "-r", "--filter", "sunrise", str(self.lib_dir)]
        )
        self.assertEqual(code, 0)
        filt_lines = [ln for ln in out_filt.splitlines() if ln.strip()]
        self.assertEqual(len(filt_lines), 1)
        self.assertIn("sunrise", filt_lines[0].lower())

    def test_export_m3u8_and_pls(self) -> None:
        m3u_out = self.tmp_path / "exported.m3u8"
        pls_out = self.tmp_path / "exported.pls"

        code, out, err = self._run_cli(
            ["-r", "--export", str(m3u_out), str(self.lib_dir)]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertTrue(m3u_out.is_file())
        m3u_text = m3u_out.read_text(encoding="utf-8")
        self.assertTrue(m3u_text.startswith("#EXTM3U"))
        self.assertEqual(m3u_text.count("#EXTINF:"), 5)

        code, out, err = self._run_cli(
            ["-r", "--export", str(pls_out), str(self.lib_dir)]
        )
        self.assertEqual(code, 0, msg=err)
        self.assertTrue(pls_out.is_file())
        pls_text = pls_out.read_text(encoding="utf-8")
        self.assertIn("[playlist]", pls_text)
        self.assertIn("NumberOfEntries=5", pls_text)

    def test_info_inspects_metadata(self) -> None:
        code, out, err = self._run_cli(["--info", str(self.tracks[0])])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("Sunrise Overture", out)
        self.assertIn("Artist Alpha", out)
        self.assertIn("Neon Horizons", out)

    def test_missing_path_and_invalid_flags(self) -> None:
        code, _out, err = self._run_cli(["/nonexistent/mp3play_missing_dir_xyz"])
        self.assertNotEqual(code, 0)
        self.assertIn("no audio files found", err)

        code, _out, err = self._run_cli([])
        self.assertNotEqual(code, 0)
        self.assertIn("paths", err)

        code, _out, err = self._run_cli(["--theme", "not-a-theme", str(self.lib_dir)])
        self.assertEqual(code, 2)
        self.assertIn("unknown theme", err)

    def test_launcher_subprocess(self) -> None:
        self.assertTrue(BIN_MP3PLAY.is_file())
        self.assertTrue(os.access(BIN_MP3PLAY, os.X_OK))

        res_ver = subprocess.run(
            [str(BIN_MP3PLAY), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(res_ver.returncode, 0, msg=res_ver.stderr)
        self.assertEqual(res_ver.stdout.strip(), f"mp3play {__version__}")

        res_list = subprocess.run(
            [str(BIN_MP3PLAY), "--list", "-r", str(self.lib_dir)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(res_list.returncode, 0, msg=res_list.stderr)
        lines = [ln for ln in res_list.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5)


class TestMP3PlayAppE2E(unittest.TestCase):
    """Headless MP3PlayApp E2E playback, command suite, session persistence, and rendering perf."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="mp3play_e2e_app_")
        cls.tmp_path = Path(cls._tmp.name)
        cls.lib_dir = cls.tmp_path / "music"
        cls.tracks = create_test_library(cls.lib_dir, count=5)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_command_context_protocol_and_full_command_suite(self) -> None:
        xdg = XdgPaths(base_dir=self.tmp_path / "xdg_cmds")
        stream = io.StringIO()
        app = MP3PlayApp(
            [str(p) for p in self.tracks],
            xdg_paths=xdg,
            audio_sink="fakesink",
            is_tty=False,
            mpris_enabled=False,
            stream=stream,
            discover_async=False,
        )
        self.assertIsInstance(app, CommandContext)

        def _drive_commands() -> bool:
            commands = [
                "status",
                "vol 50",
                "mute",
                "mute off",
                "speed 1.5",
                "eq rock",
                "balance -0.2",
                "rg off",
                "ab a 0:00",
                "ab b 0:00.2",
                "ab clear",
                "queue 3",
                "bm spot1",
                "bm list",
                "fav",
                "theme nord",
                "viz mirror",
                "view compact",
                "view dashboard",
                "timer 5m",
                "timer off",
                "next",
                "prev",
                "t 2",
                "/aurora",
                "quit",
            ]
            for cmd in commands:
                app.execute_command(cmd)
                if not app._running:
                    break
            return False

        GLib.timeout_add(120, _drive_commands)
        rc = app.run()
        self.assertEqual(rc, 0)

        # Verify state mutations & outputs
        out_text = stream.getvalue()
        self.assertIn("▶ ", out_text)
        self.assertIn("spot1", out_text)
        self.assertAlmostEqual(app.audio.volume, 0.5, places=2)
        self.assertFalse(app.audio.muted)
        self.assertAlmostEqual(app.audio.speed, 1.5, places=2)
        self.assertEqual(app.audio.eq_preset, "rock")
        self.assertAlmostEqual(app.audio.balance, -0.2, places=2)
        self.assertFalse(app.audio.replay_gain)
        self.assertFalse(app.loop_points.active)
        self.assertEqual(app.theme_name, "nord")
        self.assertEqual(app.visualizer_style, VisualizerStyle.MIRROR)
        self.assertEqual(app.view_mode, ViewMode.DASHBOARD)
        self.assertFalse(app.timer_state.active)
        # /aurora jumped to 05_aurora_drift.ogg (index 4)
        self.assertEqual(app.current_track_index, 4)

        # Verify session persistence written on quit
        store = SessionStore(xdg)
        saved = store.load_session()
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertEqual(os.path.abspath(saved.track_path), os.path.abspath(str(self.tracks[4])))
        self.assertAlmostEqual(saved.volume, 0.5, places=2)
        self.assertAlmostEqual(saved.speed, 1.5, places=2)
        self.assertEqual(saved.eq_preset, "rock")
        self.assertEqual(saved.theme, "nord")
        self.assertGreater(len(store.load_history()), 5)
        self.assertIn("spot1", store.load_bookmarks())

        # Verify --resume restores saved track, theme, eq, volume, speed!
        out_resume = io.StringIO()
        err_resume = io.StringIO()
        code = cli_main(
            ["--resume", "--list"],
            xdg_paths=xdg,
            audio_sink="fakesink",
            is_tty=False,
            stream=out_resume,
            stderr=err_resume,
        )
        self.assertEqual(code, 0, msg=err_resume.getvalue())
        self.assertEqual(len([ln for ln in out_resume.getvalue().splitlines() if ln.strip()]), 5)

        # Full --resume playback run verifying track index & restored audio settings
        resumed_app_state: dict[str, object] = {}
        orig_run = MP3PlayApp.run

        def _intercept_run(self_app: MP3PlayApp) -> int:
            resumed_app_state["track_index"] = self_app.current_track_index
            resumed_app_state["volume"] = self_app.audio.volume
            resumed_app_state["speed"] = self_app.audio.speed
            resumed_app_state["eq_preset"] = self_app.audio.eq_preset
            resumed_app_state["theme"] = self_app.theme_name
            GLib.timeout_add(80, lambda: (self_app.quit(), False)[1])
            return orig_run(self_app)

        MP3PlayApp.run = _intercept_run  # type: ignore[method-assign]
        try:
            code2 = cli_main(
                ["--resume", "--no-mpris"],
                xdg_paths=xdg,
                audio_sink="fakesink",
                is_tty=False,
                stream=io.StringIO(),
                stderr=io.StringIO(),
            )
        finally:
            MP3PlayApp.run = orig_run  # type: ignore[method-assign]

        self.assertEqual(code2, 0)
        self.assertEqual(resumed_app_state["track_index"], 4)
        self.assertAlmostEqual(float(resumed_app_state["volume"]), 0.5, places=2)
        self.assertAlmostEqual(float(resumed_app_state["speed"]), 1.5, places=2)
        self.assertEqual(resumed_app_state["eq_preset"], "rock")
        self.assertEqual(resumed_app_state["theme"], "nord")

    def test_snapshot_and_render_performance_benchmark(self) -> None:
        xdg = XdgPaths(base_dir=self.tmp_path / "xdg_bench")
        app = MP3PlayApp(
            [str(p) for p in self.tracks],
            xdg_paths=xdg,
            audio_sink="fakesink",
            is_tty=False,
            mpris_enabled=False,
            stream=io.StringIO(),
            discover_async=False,
            save_session_on_exit=False,
        )
        try:
            render_buf = io.StringIO()
            renderer = TerminalRenderer(
                stream=render_buf,
                theme_name="catppuccin",
                capability=ColorCapability.TRUECOLOR,
                is_tty=True,
            )
            # Warmup
            snap = app.build_snapshot()
            renderer.render(snap, size=(120, 36), force=True)

            frames = 50
            t0 = time.perf_counter()
            for _ in range(frames):
                snap = app.build_snapshot()
                renderer.render(snap, size=(120, 36), force=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            avg_ms = elapsed_ms / frames
            self.assertLess(
                avg_ms,
                10.0,
                msg=f"Snapshot + render took {avg_ms:.2f}ms/frame (limit <10ms/frame)",
            )
        finally:
            app.cleanup()

    def test_interactive_pty_seek_no_flicker_and_modal_flows(self) -> None:
        """Real PTY E2E: rapid ','/'.' seeks, paused seeks, speed, views, and modals."""
        mp3 = create_test_audio(
            self.tmp_path / "pty_long.mp3",
            duration_secs=20.0,
            freq=440.0,
            fmt="mp3",
            tags={"title": "PTY Song", "artist": "Tester"},
        )
        flac = create_test_audio(
            self.tmp_path / "pty_second.flac",
            duration_secs=10.0,
            freq=660.0,
            fmt="flac",
            tags={"title": "Second PTY Track", "artist": "Tester"},
        )

        master_fd, slave_fd = pty.openpty()
        fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        os.set_blocking(master_fd, False)
        slave_out = os.fdopen(os.dup(slave_fd), "w", buffering=1, encoding="utf-8", errors="replace")

        def _drain() -> None:
            while True:
                try:
                    if not os.read(master_fd, 65536):
                        break
                except BlockingIOError:
                    break

        try:
            app = MP3PlayApp(
                [str(mp3), str(flac)],
                xdg_paths=XdgPaths(base_dir=self.tmp_path / "xdg_pty"),
                audio_sink="fakesink",
                is_tty=True,
                mpris_enabled=False,
                stream=slave_out,
                stdin_fd=slave_fd,
                discover_async=False,
                save_session_on_exit=False,
            )

            seek_positions: list[int] = []
            knob_cols: list[int] = []
            recording = [False]
            orig_render = app.renderer.render

            def _spy_render(snap, **kw):
                if recording[0]:
                    seek_positions.append(snap.position_ns)
                    if snap.duration_ns and snap.duration_ns > 0:
                        lines = app.renderer.render_dashboard_lines(snap, 100, 30)
                        for ln in lines:
                            plain = strip_ansi(ln)
                            if "●" in plain:
                                knob_cols.append(plain.find("●"))
                                break
                res = orig_render(snap, **kw)
                _drain()
                return res

            app.renderer.render = _spy_render  # type: ignore[method-assign]

            events = [
                (120, b"m"),        # MENU mode
                (220, b"."),        # +5s
                (270, b"."),        # +5s
                (340, b","),        # -5s
                (420, b" "),        # pause
                (490, b"."),        # seek while paused
                (560, b" "),        # resume
                (630, b"]"),        # speed 1.1x
                (700, b"\\"),       # speed 1.0x
                (770, b"v"),        # compact view
                (840, b"v"),        # dashboard view
                (910, b"b"),        # playlist browser
                (960, b"j"),        # move cursor
                (1010, b"\x1b"),    # exit playlist
                (1060, b"e"),       # EQ modal
                (1110, b"\x1b"),    # exit EQ
                (1160, b"\x1b"),    # back to NORMAL mode
                (1200, b"\x13"),    # Ctrl-S live search from NORMAL (must NOT freeze stdout via XOFF)
                (1250, b"second"),  # filter for second track
                (1310, b"\r"),      # jump to track 2
                (1400, b"m"),       # menu mode
                (1460, b"q"),       # quit cleanly
            ]
            for ms, payload in events:
                def _send(data: bytes = payload, t: int = ms) -> bool:
                    if t == 220:
                        recording[0] = True
                    elif t == 770:
                        recording[0] = False
                    os.write(master_fd, data)
                    _drain()
                    return False

                GLib.timeout_add(ms, _send)

            GLib.timeout_add(5000, lambda: (app.quit(), False)[1])
            rc = app.run()
            _drain()

            self.assertEqual(rc, 0)
            self.assertEqual(app.current_track_index, 1)
            self.assertGreaterEqual(len(seek_positions), 5)
            # Seeking forward/backward must never dip near 0 during GStreamer FLUSH
            self.assertTrue(
                all(p >= 2_000_000_000 for p in seek_positions),
                msg=f"position dipped toward 0 during seeks: {seek_positions}",
            )
            self.assertTrue(
                all(c > 10 for c in knob_cols),
                msg=f"progress knob flickered toward start: {knob_cols}",
            )
        finally:
            slave_out.close()
            os.close(slave_fd)
            os.close(master_fd)


if __name__ == "__main__":
    unittest.main()
