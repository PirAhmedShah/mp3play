"""Regression & performance tests for media optimizations:
mpris.py, audio.py, spectrum.py, art.py, and timer.py.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402
import numpy as np
from PIL import Image

from mp3play import art as art_mod
from mp3play import mpris as mpris_mod
from mp3play.art import AlbumArtRenderer
from mp3play.audio import AudioEngine
from mp3play.models import (
    AudioSettings,
    PlaybackStatus,
    PlayerSnapshot,
    RepeatMode,
    Track,
    TrackMetadata,
)
from mp3play.mpris import (
    MPRIS_IFACE,
    MPRIS_MAX_RATE,
    MPRIS_MIN_RATE,
    MPRIS_NO_TRACK_ID,
    MPRIS_PLAYER_IFACE,
    ArtCache,
    MprisCallbacks,
    MprisService,
    MprisState,
    ProcessTitleUpdater,
    track_id_for_path,
)
from mp3play.spectrum import SpectrumAnalyzer, render_multi_row, render_single_row
from mp3play.themes import ColorCapability, StyleEngine, cell_width, strip_ansi
from mp3play.timer import SleepTimer
from tests.conftest_helpers import create_test_audio, make_cover_png


class _FakeDBusConnection:
    """Hermetic mock Gio.DBusConnection capturing emitted signals and registrations."""

    def __init__(self, *, fail_second_reg: bool = False) -> None:
        self.signals: list[tuple[str, str, GLib.Variant]] = []
        self.registered: list[int] = []
        self.unregistered: list[int] = []
        self._closed = False
        self._next_id = 1
        self._fail_second_reg = fail_second_reg

    def is_closed(self) -> bool:
        return self._closed

    def register_object_with_closures2(self, *args):
        if self._fail_second_reg and len(self.registered) == 1:
            raise GLib.Error("second registration failed")
        rid = self._next_id
        self._next_id += 1
        self.registered.append(rid)
        return rid

    def unregister_object(self, reg_id: int) -> bool:
        self.unregistered.append(reg_id)
        return True

    def emit_signal(self, _dest, _path, iface, name, params) -> None:
        self.signals.append((iface, name, params))


def _pump_glib(duration_ms: int) -> None:
    loop = GLib.MainLoop()
    GLib.timeout_add(max(1, int(duration_ms)), lambda: (loop.quit(), False)[1])
    loop.run()


class TestMprisOptimizations(unittest.TestCase):
    """Tests for MPRIS2 caching, diffing, throttling, lazy GI, and zero-leak shutdown."""

    def test_lazy_import_does_not_load_gi_or_setproctitle(self) -> None:
        code = (
            "import sys; import mp3play.mpris; "
            "assert 'gi' not in sys.modules, 'gi eagerly imported'; "
            "assert 'setproctitle' not in sys.modules, 'setproctitle eagerly imported'; "
            "svc = mp3play.mpris.MprisService(enabled=False); "
            "assert not svc.available; svc.close(); "
            "assert 'gi' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "lib")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_missing_glib_gio_graceful_fallback(self) -> None:
        png = make_cover_png((200, 100, 50))
        with mock.patch.object(mpris_mod, "Gio", None), mock.patch.object(mpris_mod, "GLib", None):
            with tempfile.TemporaryDirectory(prefix="mp3play-noglib-") as tmp:
                cache = ArtCache(base_dir=tmp)
                uri = cache.put(png, "image/png")
                self.assertIsNotNone(uri)
                assert uri is not None
                self.assertTrue(uri.startswith("file://"))
                self.assertTrue(uri.endswith(".png"))
                cache.close()

            with MprisService(enabled=True) as svc:
                self.assertFalse(svc.available)
                self.assertIsNone(svc.bus_name)
                self.assertFalse(svc.notify_state_changed())
                self.assertFalse(svc.emit_seeked(1_000_000_000))
                self.assertFalse(svc.flush())
                self.assertEqual(svc.build_metadata_dict(MprisState()), {})

    def test_partial_registration_failure_unregisters_first_object(self) -> None:
        conn = _FakeDBusConnection(fail_second_reg=True)
        svc = MprisService(MprisCallbacks(), connection=conn)
        self.assertFalse(svc.available)
        self.assertEqual(conn.registered, [1])
        self.assertEqual(conn.unregistered, [1])
        svc.close()

    def test_diff_suppresses_unchanged_and_throttles_volume_and_seek_bursts(self) -> None:
        clock_val = [100.0]
        conn = _FakeDBusConnection()
        cover = make_cover_png((10, 20, 30))
        track = Track(
            path="/tmp/opt_test_song.flac",
            meta=TrackMetadata(title="Pulse", artist="Artist", duration_ns=180_000_000_000),
        )

        def _snap(vol: float, status: PlaybackStatus = PlaybackStatus.PLAYING, rate: float = 1.0) -> PlayerSnapshot:
            return PlayerSnapshot(
                track=track,
                total_tracks=2,
                position_ns=5_000_000_000,
                duration_ns=180_000_000_000,
                status=status,
                repeat=RepeatMode.OFF,
                shuffle=False,
                audio=AudioSettings(volume=vol, speed=rate),
                cover_bytes=cover,
            )

        with tempfile.TemporaryDirectory(prefix="mp3play-mpris-opt-") as tmp, \
             mock.patch.object(Gio, "bus_own_name_on_connection", return_value=7), \
             mock.patch.object(Gio, "bus_unown_name") as mock_unown:
            svc = MprisService(
                MprisCallbacks(get_state=lambda: _snap(0.5)),
                connection=conn,
                art_cache=ArtCache(base_dir=tmp),
                notify_throttle_ms=50.0,
                seek_throttle_ms=50.0,
                clock=lambda: clock_val[0],
            )
            try:
                # Initial broadcast emits once
                self.assertTrue(svc.notify_state_changed(_snap(0.5)))
                self.assertEqual(len(conn.signals), 1)

                # Repeated identical state emits ZERO signals
                for _ in range(10):
                    self.assertFalse(svc.notify_state_changed(_snap(0.5)))
                self.assertEqual(len(conn.signals), 1)

                # Advance clock past throttle window, then send 20 rapid volume changes
                clock_val[0] += 0.1
                conn.signals.clear()
                self.assertTrue(svc.notify_state_changed(_snap(0.55)))  # leading edge
                for i in range(1, 20):
                    clock_val[0] += 0.001
                    self.assertFalse(svc.notify_state_changed(_snap(0.55 + i * 0.02)))
                self.assertEqual(len(conn.signals), 1)

                # Trailing flush delivers final value
                self.assertTrue(svc.flush())
                self.assertEqual(len(conn.signals), 2)
                last_changed = conn.signals[-1][2].unpack()[1]
                self.assertAlmostEqual(last_changed["Volume"], 0.55 + 19 * 0.02, places=6)

                # Reverted volume within throttle window cancels pending flush -> 0 extra signals
                clock_val[0] += 0.1
                conn.signals.clear()
                self.assertTrue(svc.notify_state_changed(_snap(0.6)))
                clock_val[0] += 0.005
                self.assertFalse(svc.notify_state_changed(_snap(0.7)))
                clock_val[0] += 0.005
                self.assertFalse(svc.notify_state_changed(_snap(0.6)))  # reverted
                self.assertFalse(svc.flush())
                self.assertEqual(len(conn.signals), 1)

                # Discrete change (status) immediately flushes pending volume in ONE signal
                clock_val[0] += 0.1
                conn.signals.clear()
                self.assertTrue(svc.notify_state_changed(_snap(0.8)))  # leading
                clock_val[0] += 0.005
                self.assertFalse(svc.notify_state_changed(_snap(0.9)))  # pending
                clock_val[0] += 0.005
                self.assertTrue(svc.notify_state_changed(_snap(0.9, status=PlaybackStatus.PAUSED)))
                self.assertEqual(len(conn.signals), 2)
                merged = conn.signals[-1][2].unpack()[1]
                self.assertEqual(merged["PlaybackStatus"], "Paused")
                self.assertAlmostEqual(merged["Volume"], 0.9)

                # Rapid seek burst throttles to leading + trailing
                conn.signals.clear()
                self.assertTrue(svc.emit_seeked(1_000_000_000))  # leading
                for i in range(2, 15):
                    clock_val[0] += 0.002
                    self.assertFalse(svc.emit_seeked(i * 1_000_000_000))
                self.assertEqual(len(conn.signals), 1)
                self.assertTrue(svc.flush())
                self.assertEqual(len(conn.signals), 2)
                self.assertEqual(conn.signals[-1][2].unpack(), (14_000_000,))

                # Live GLib timer flush + clean zero-leak close cancels pending timers
                conn.signals.clear()
                clock_val[0] += 0.1
                svc.emit_seeked(20_000_000_000)
                clock_val[0] += 0.005
                svc.emit_seeked(25_000_000_000)
                self.assertEqual(len(conn.signals), 1)
                _pump_glib(80)
                self.assertEqual(len(conn.signals), 2)
                self.assertEqual(conn.signals[-1][2].unpack(), (25_000_000,))

                # Schedule pending timers and immediately close -> zero signals after close
                conn.signals.clear()
                clock_val[0] += 0.1
                svc.emit_seeked(30_000_000_000)
                clock_val[0] += 0.002
                svc.emit_seeked(35_000_000_000)
                svc.close()
                _pump_glib(80)
                self.assertEqual(len(conn.signals), 1)
                mock_unown.assert_called_once_with(7)
                self.assertEqual(conn.unregistered, [1, 2])
            finally:
                svc.close()

    def test_constant_props_skip_get_state_and_set_prop_avoids_double_notify(self) -> None:
        conn = _FakeDBusConnection()
        get_state_calls = [0]
        vol_box = [0.5]

        def _get_state() -> MprisState:
            get_state_calls[0] += 1
            return MprisState(volume=vol_box[0], status=PlaybackStatus.PLAYING)

        with mock.patch.object(Gio, "bus_own_name_on_connection", return_value=1), \
             mock.patch.object(Gio, "bus_unown_name"):
            svc = MprisService(
                MprisCallbacks(get_state=_get_state),
                connection=conn,
                notify_throttle_ms=0.0,
            )
            try:
                # Constant properties must NEVER invoke get_state()
                self.assertEqual(svc._on_get_prop(conn, "", "", MPRIS_PLAYER_IFACE, "MinimumRate").unpack(), MPRIS_MIN_RATE)
                self.assertEqual(svc._on_get_prop(conn, "", "", MPRIS_PLAYER_IFACE, "MaximumRate").unpack(), MPRIS_MAX_RATE)
                self.assertTrue(svc._on_get_prop(conn, "", "", MPRIS_PLAYER_IFACE, "CanControl").unpack())
                self.assertIsNone(svc._on_get_prop(conn, "", "", MPRIS_PLAYER_IFACE, "NoSuchProp"))
                self.assertEqual(svc._on_get_prop(conn, "", "", MPRIS_IFACE, "Identity").unpack(), "mp3play")
                self.assertEqual(get_state_calls[0], 0)

                # When set_volume callback already calls notify_state_changed(), _on_set_prop must not call it twice
                def _set_vol_and_sync(v: float) -> None:
                    vol_box[0] = v
                    svc.notify_state_changed()

                svc._callbacks.set_volume = _set_vol_and_sync
                get_state_calls[0] = 0
                self.assertTrue(
                    svc._on_set_prop(conn, "", "", MPRIS_PLAYER_IFACE, "Volume", GLib.Variant("d", 0.75))
                )
                self.assertEqual(get_state_calls[0], 1)
            finally:
                svc.close()

    def test_art_cache_mutable_bytearray_and_external_delete_recovery(self) -> None:
        png1 = bytearray(make_cover_png((255, 0, 0)))
        png2 = make_cover_png((0, 255, 0))
        with tempfile.TemporaryDirectory(prefix="mp3play-art-mut-") as tmp:
            cache = ArtCache(base_dir=tmp)
            u1 = cache.put(png1, "image/png")
            assert u1 is not None
            # Mutating bytearray in-place must NOT hit stale identity cache
            png1[:] = png2
            u2 = cache.put(png1, "image/png")
            assert u2 is not None
            self.assertNotEqual(u1, u2)

            # Deleting cached file on disk triggers transparent recreation
            p2 = Path(GLib.filename_from_uri(u2)[0])
            p2.unlink()
            self.assertFalse(p2.exists())
            u2_again = cache.put(png2, "image/png")
            self.assertEqual(u2_again, u2)
            self.assertTrue(p2.is_file())
            cache.close()

    def test_track_id_for_path_respects_relative_cwd_changes(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            old_cwd = os.getcwd()
            try:
                os.chdir(d1)
                id1 = track_id_for_path("same.mp3")
                os.chdir(d2)
                id2 = track_id_for_path("same.mp3")
                self.assertNotEqual(id1, id2)
                self.assertEqual(track_id_for_path(None), MPRIS_NO_TRACK_ID)
            finally:
                os.chdir(old_cwd)


class TestSpectrumOptimizations(unittest.TestCase):
    """Tests for SpectrumAnalyzer in-place DSP, silent decay fast-path, and run-coalesced rendering."""

    def test_silent_decay_fast_path_and_resize(self) -> None:
        an = SpectrumAnalyzer(num_bars=32)
        self.assertTrue(an.is_silent)
        bars, peaks, vu = an.decay(32)
        self.assertEqual(bars, (0.0,) * 32)
        self.assertEqual(peaks, (0.0,) * 32)
        self.assertEqual(vu, 0.0)

        # Resize while silent
        bars2, peaks2, vu2 = an.decay(16)
        self.assertEqual(len(bars2), 16)
        self.assertEqual(len(peaks2), 16)
        self.assertEqual(vu2, 0.0)
        self.assertTrue(an.is_silent)

        # Feed signal, then decay back to silent
        an.process([-20.0] * 128, num_bars=16)
        self.assertFalse(an.is_silent)
        for _ in range(120):
            an.decay(16)
        self.assertTrue(an.is_silent)

        # NaN / Inf / empty / 0-bar edge cases
        b_nan, p_nan, vu_nan = an.process([float("nan"), float("inf"), float("-inf"), -30.0], num_bars=8)
        self.assertEqual(len(b_nan), 8)
        self.assertTrue(all(0.0 <= x <= 1.0 for x in b_nan))
        self.assertTrue(all(0.0 <= x <= 1.0 for x in p_nan))
        self.assertTrue(0.0 <= vu_nan <= 1.0)
        b0, p0, vu0 = an.process([-20.0] * 16, num_bars=0)
        self.assertEqual((b0, p0), ((), ()))
        self.assertLessEqual(vu0, vu_nan)
        an.reset()
        self.assertEqual(an.process([-20.0] * 16, num_bars=0), ((), (), 0.0))

    def test_render_multi_row_coalesced_runs_preserve_visual_and_text_parity(self) -> None:
        bars = [0.0, 0.15, 0.45, 0.85, 1.0, 0.7, 0.3, 0.0, 0.6, 0.9, 0.2, 0.0]
        peaks = [0.0, 0.40, 0.80, 0.95, 1.0, 0.9, 0.5, 0.2, 0.8, 0.95, 0.4, 0.0]
        se = StyleEngine("catppuccin", ColorCapability.TRUECOLOR)
        peak_hex = se.theme.viz_peak

        calls: list[tuple[str, float, bool]] = []

        def color_fn(glyph: str, level: float, is_peak: bool) -> str:
            calls.append((glyph, level, is_peak))
            return se.paint(glyph, fg=peak_hex, bold=True) if is_peak else se.paint(glyph, fg=se.viz_color(level))

        for style in ("bars", "peaks", "mirror", "wave"):
            calls.clear()
            plain_rows = render_multi_row(bars, peaks, height=6, style=style, color_fn=None)
            colored_rows = render_multi_row(bars, peaks, height=6, style=style, color_fn=color_fn)
            self.assertEqual(len(plain_rows), 6)
            self.assertEqual(len(colored_rows), 6)
            # Stripped text and visible width must be 100% identical to uncolored rows
            for pr, cr in zip(plain_rows, colored_rows):
                self.assertEqual(strip_ansi(cr), pr, f"mismatch in style={style}")
                self.assertEqual(cell_width(cr), len(bars))
            # Coalescing must emit far fewer color_fn calls than total non-space cells
            non_space = sum(sum(1 for ch in pr if ch != " ") for pr in plain_rows)
            self.assertLess(len(calls), non_space)

        # Silent frame fast-path returns blank rows with 0 color_fn calls
        calls.clear()
        silent_rows = render_multi_row([0.0] * 12, [0.0] * 12, height=4, style="bars", color_fn=color_fn)
        self.assertEqual(silent_rows, [" " * 12] * 4)
        self.assertEqual(calls, [])

        # Non-empty gap keeps gap unstyled
        gap_rows = render_multi_row([0.8, 0.9], [0.9, 0.9], height=2, style="bars", color_fn=color_fn, gap="|")
        self.assertTrue(all("|" in r for r in gap_rows))
        self.assertEqual(render_single_row(bars, peaks, style="off"), "")


class TestArtOptimizations(unittest.TestCase):
    """Tests for lazy Pillow/zero-NumPy art.py import, edge-case modes, and placeholder parity."""

    def test_lazy_import_skips_numpy_and_pil(self) -> None:
        code = (
            "import sys; from mp3play.art import AlbumArtRenderer; "
            "from mp3play.themes import ColorCapability; "
            "r = AlbumArtRenderer('catppuccin', ColorCapability.TRUECOLOR); "
            "lines = r.render_placeholder(16, 8); "
            "assert len(lines) == 8; "
            "assert 'numpy' not in sys.modules, 'numpy eagerly imported'; "
            "assert 'PIL' not in sys.modules, 'PIL eagerly imported'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "lib")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_all_image_modes_and_capabilities_without_numpy(self) -> None:
        ren = AlbumArtRenderer("catppuccin", ColorCapability.TRUECOLOR)
        ren.clear_cache()

        # RGB, RGBA, L (grayscale), P (palette), I;16 (16-bit grayscale), and corrupt bytes
        samples: list[bytes] = []
        for mode, color in (("RGB", (180, 90, 220)), ("RGBA", (180, 90, 220, 128)), ("L", 140)):
            buf = io.BytesIO()
            Image.new(mode, (32, 32), color).save(buf, format="PNG")
            samples.append(buf.getvalue())

        # Palette mode
        buf_p = io.BytesIO()
        Image.new("RGB", (32, 32), (60, 200, 120)).convert("P").save(buf_p, format="PNG")
        samples.append(buf_p.getvalue())

        # 16-bit grayscale PNG
        arr16 = np.linspace(0, 65535, 32 * 32, dtype=np.uint16).reshape(32, 32)
        buf_16 = io.BytesIO()
        Image.fromarray(arr16).save(buf_16, format="PNG")
        samples.append(buf_16.getvalue())

        for cap in (
            ColorCapability.TRUECOLOR,
            ColorCapability.ANSI256,
            ColorCapability.ANSI16,
            ColorCapability.NONE,
        ):
            for raw in samples:
                lines = ren.render_cover(raw, width=12, height=6, capability=cap)
                self.assertEqual(len(lines), 6)
                for ln in lines:
                    self.assertEqual(cell_width(ln), 12)

        # Corrupt bytes & missing Pillow fallback cleanly to placeholder
        corrupt = ren.render_cover(b"not an image", width=10, height=5)
        self.assertEqual(len(corrupt), 5)
        self.assertEqual(ren.render_cover(samples[0], width=0, height=5), [])
        self.assertEqual(ren.render_placeholder(4, 3), ren.render_placeholder(4, 3))

        with mock.patch.object(art_mod, "_load_pil", return_value=(None, None)):
            ren.clear_cache()
            fallback = ren.render_cover(samples[0], width=10, height=5)
            self.assertEqual(fallback, ren.render_placeholder(10, 5))


class TestTimerAndAudioOptimizations(unittest.TestCase):
    """Tests for SleepTimer formatting cache / edge cases and AudioEngine duration caching."""

    def test_timer_format_cache_and_validation(self) -> None:
        timer = SleepTimer()
        timer.start_seconds(65.0, action="pause", fade_secs=5.0, now_monotonic=100.0)
        self.assertEqual(timer.format_remaining(100.0), "1:05")
        self.assertEqual(timer.format_remaining(100.4), "1:05")
        self.assertEqual(timer.format_remaining(101.0), "1:04")
        self.assertEqual(timer.format_remaining(float("nan")), "0:00")
        with self.assertRaises(ValueError):
            timer.poll(float("nan"))
        with self.assertRaises(ValueError):
            timer.poll(float("inf"))

        timer.start_tracks(2, action="quit")
        self.assertEqual(timer.format_remaining(), "2 tracks")
        self.assertFalse(timer.on_track_finished())
        self.assertEqual(timer.format_remaining(), "1 track")
        self.assertTrue(timer.on_track_finished())
        self.assertEqual(timer.format_remaining(), "")

    def test_audio_duration_cached_until_stop_or_duration_changed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mp3play-aud-opt-") as tmp:
            track_path = create_test_audio(Path(tmp) / "tone.flac", duration_secs=2.0, fmt="flac")
            with AudioEngine(audio_sink="fakesink") as eng:
                eng.load_and_play(str(track_path), paused=True)
                eng._playbin.get_state(2 * 1_000_000_000)

                first_dur = eng.duration_ns()
                self.assertIsNotNone(first_dur)
                assert first_dur is not None
                self.assertGreater(first_dur, 1_500_000_000)

                # Subsequent duration_ns() calls use cached value without querying playbin
                with mock.patch.object(
                    eng._playbin, "query_duration", side_effect=AssertionError("should use cache")
                ):
                    self.assertEqual(eng.duration_ns(), first_dur)

                # Stop clears duration cache and returns None
                eng.stop()
                self.assertIsNone(eng.duration_ns())

                # Paused/stopped sample_spectrum hits silent fast-path cleanly
                eng.spectrum.reset()
                bars, peaks, vu = eng.sample_spectrum(20)
                self.assertEqual(bars, (0.0,) * 20)
                self.assertEqual(peaks, (0.0,) * 20)
                self.assertEqual(vu, 0.0)


if __name__ == "__main__":
    unittest.main()
