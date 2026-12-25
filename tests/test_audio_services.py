"""Comprehensive unittest suite for AudioEngine, SleepTimer, MprisService, and ProcessTitleUpdater."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst  # noqa: E402

from mp3play.audio import AudioEngine
from mp3play.models import (
    BUILTIN_EQ_PRESETS,
    EQ_BAND_COUNT,
    AudioSettings,
    EqPreset,
    PlaybackStatus,
    PlayerSnapshot,
    RepeatMode,
    Track,
    TrackMetadata,
)
from mp3play.mpris import (
    MPRIS_IFACE,
    MPRIS_NO_TRACK_ID,
    MPRIS_OBJECT_PATH,
    MPRIS_PLAYER_IFACE,
    PROPERTIES_IFACE,
    ArtCache,
    MprisCallbacks,
    MprisService,
    MprisState,
    ProcessTitleUpdater,
    loop_status_to_repeat,
    playback_status_to_mpris,
    repeat_to_loop_status,
    track_id_for_path,
)
from mp3play.timer import SleepTimer
from tests.conftest_helpers import create_test_audio, make_cover_png

Gst.init(None)


def _run_loop_until(predicate, timeout_ms: int = 4000, poll_ms: int = 25) -> bool:
    """Pump a GLib.MainLoop until ``predicate()`` returns truthy or timeout expires."""
    if predicate():
        return True
    loop = GLib.MainLoop()
    result = [False]

    def _poll() -> bool:
        if predicate():
            result[0] = True
            loop.quit()
            return False
        return True

    def _on_timeout() -> bool:
        loop.quit()
        return False

    poll_id = GLib.timeout_add(poll_ms, _poll)
    timeout_id = GLib.timeout_add(timeout_ms, _on_timeout)
    try:
        loop.run()
    finally:
        if not result[0]:
            try:
                GLib.source_remove(poll_id)
            except Exception:
                pass
        try:
            GLib.source_remove(timeout_id)
        except Exception:
            pass
    return result[0]


def _pump_loop(duration_ms: int) -> None:
    """Run GLib.MainLoop for ``duration_ms`` milliseconds."""
    loop = GLib.MainLoop()
    GLib.timeout_add(max(1, int(duration_ms)), lambda: (loop.quit(), False)[1])
    loop.run()


def _create_rg_flac(
    path: Path,
    duration_secs: float,
    *,
    freq: float = 440.0,
    track_gain: float | None = None,
    album_gain: float | None = None,
    track_peak: float | None = None,
) -> Path:
    """Create a FLAC test file with optional ReplayGain Vorbis tags."""
    pipeline = Gst.Pipeline.new("mp3play-test-rg-flac")
    src = Gst.ElementFactory.make("audiotestsrc", "src")
    caps = Gst.ElementFactory.make("capsfilter", "caps")
    conv = Gst.ElementFactory.make("audioconvert", "conv")
    enc = Gst.ElementFactory.make("flacenc", "enc")
    tag = Gst.ElementFactory.make("flactag", "tag")
    sink = Gst.ElementFactory.make("filesink", "sink")
    assert all((pipeline, src, caps, conv, enc, tag, sink))

    src.set_property("wave", 0)
    src.set_property("freq", float(freq))
    src.set_property("volume", 0.5)
    src.set_property("samplesperbuffer", 1024)
    src.set_property("num-buffers", max(1, int(duration_secs * 44100 / 1024)))
    caps.set_property("caps", Gst.Caps.from_string("audio/x-raw,rate=44100,channels=2"))
    enc.set_property("quality", 0)
    sink.set_property("location", str(path))

    chain = (src, caps, conv, enc, tag, sink)
    for el in chain:
        pipeline.add(el)
    for a, b in zip(chain, chain[1:]):
        assert a.link(b)

    tl = Gst.TagList.new_empty()
    if track_gain is not None:
        tl.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_TRACK_GAIN, float(track_gain))
    if album_gain is not None:
        tl.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_ALBUM_GAIN, float(album_gain))
    if track_peak is not None:
        tl.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_TRACK_PEAK, float(track_peak))
    tag.merge_tags(tl, Gst.TagMergeMode.REPLACE)

    bus = pipeline.get_bus()
    try:
        pipeline.set_state(Gst.State.PLAYING)
        msg = bus.timed_pop_filtered(10 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        assert msg is not None and msg.type == Gst.MessageType.EOS
    finally:
        pipeline.set_state(Gst.State.NULL)
    return path


# ======================================================================
# AudioEngine tests
# ======================================================================


class TestAudioEngine(unittest.TestCase):
    """Real GStreamer fakesink integration tests for AudioEngine."""

    _tmp: tempfile.TemporaryDirectory[str]
    _dir: Path
    _track_long: Path
    _track_a: Path
    _track_b: Path
    _track_mp3: Path
    _track_rg: Path
    _track_rg_pos: Path
    _track_untagged_long: Path
    _track_broken: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="mp3play-audio-test-")
        cls._dir = Path(cls._tmp.name)
        cls._track_long = create_test_audio(
            cls._dir / "long.flac",
            duration_secs=4.0,
            freq=440.0,
            fmt="flac",
            tags={"title": "Long Tone", "artist": "Synth Tester", "album": "Test Suite"},
        )
        cls._track_a = create_test_audio(
            cls._dir / "gap_a.flac",
            duration_secs=1.0,
            freq=440.0,
            fmt="flac",
            tags={"title": "Track A", "artist": "Artist A"},
        )
        cls._track_b = create_test_audio(
            cls._dir / "gap_b.flac",
            duration_secs=2.5,
            freq=880.0,
            fmt="flac",
            tags={"title": "Track B", "artist": "Artist B"},
        )
        cls._track_mp3 = create_test_audio(
            cls._dir / "sample.mp3",
            duration_secs=2.0,
            freq=523.25,
            fmt="mp3",
            tags={"title": "MP3 Song", "artist": "MP3 Artist"},
        )
        cls._track_rg = _create_rg_flac(
            cls._dir / "rg_neg.flac",
            duration_secs=1.0,
            freq=440.0,
            track_gain=-7.5,
            album_gain=-7.5,
            track_peak=0.5,
        )
        cls._track_rg_pos = _create_rg_flac(
            cls._dir / "rg_pos.flac",
            duration_secs=2.0,
            freq=440.0,
            track_gain=4.5,
            track_peak=0.25,
        )
        cls._track_untagged_long = create_test_audio(
            cls._dir / "untagged_long.flac",
            duration_secs=2.5,
            freq=660.0,
            fmt="flac",
        )
        cls._track_broken = cls._dir / "broken.mp3"
        cls._track_broken.write_bytes(b"not valid audio bytes at all" * 30)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_play_pause_resume_stop_and_tags(self) -> None:
        states: list[PlaybackStatus] = []
        tags_seen: list[dict] = []
        with AudioEngine(
            audio_sink="fakesink",
            on_state_change=states.append,
            on_tags=tags_seen.append,
        ) as eng:
            self.assertEqual(eng.status, PlaybackStatus.STOPPED)
            eng.load_and_play(str(self._track_long))
            self.assertEqual(eng.status, PlaybackStatus.PLAYING)
            self.assertTrue(_run_loop_until(lambda: eng.position_ns() > 120_000_000, timeout_ms=3000))
            self.assertIsNotNone(eng.duration_ns())
            self.assertGreater(eng.duration_ns() or 0, 3_500_000_000)

            self.assertTrue(eng.toggle_pause())
            self.assertEqual(eng.status, PlaybackStatus.PAUSED)
            _pump_loop(80)
            paused_pos = eng.position_ns()
            _pump_loop(150)
            self.assertLess(abs(eng.position_ns() - paused_pos), 80_000_000)

            self.assertFalse(eng.toggle_pause(False))
            self.assertEqual(eng.status, PlaybackStatus.PLAYING)
            self.assertTrue(_run_loop_until(lambda: eng.position_ns() > paused_pos + 80_000_000))

            eng.stop()
            self.assertEqual(eng.status, PlaybackStatus.STOPPED)
            self.assertEqual(eng.position_ns(), 0)
            self.assertIsNone(eng.duration_ns())

        self.assertTrue(eng.closed)
        self.assertIn(PlaybackStatus.PLAYING, states)
        self.assertIn(PlaybackStatus.PAUSED, states)
        self.assertIn(PlaybackStatus.STOPPED, states)
        self.assertTrue(any(t.get("title") == "Long Tone" for t in tags_seen))

    def test_accurate_seek_and_clamping(self) -> None:
        seeked_targets: list[int] = []
        with AudioEngine(audio_sink="fakesink", on_seeked=seeked_targets.append) as eng:
            eng.load_and_play(str(self._track_long))
            self.assertTrue(_run_loop_until(lambda: eng.position_ns() > 80_000_000))

            target = 2_000_000_000  # 2.0s in a 4.0s file
            actual = eng.seek(target)
            self.assertEqual(actual, target)
            # Must hold target immediately (never flicker to 0 during flush)
            self.assertEqual(eng.position_ns(), target)
            self.assertTrue(
                _run_loop_until(
                    lambda: eng.position_ns() >= 1_850_000_000 and eng._pending_seek_pos_ns is None,
                    timeout_ms=500,
                )
            )

            # Seeking past end clamps to dur - 1s
            far = eng.seek(99_000_000_000)
            dur = eng.duration_ns()
            assert dur is not None
            self.assertEqual(far, max(0, dur - Gst.SECOND))
            self.assertEqual(seeked_targets, [target, far])

    def test_seek_no_flicker_to_zero_and_rapid_relative_seeks(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            eng.load_and_play(str(self._track_long))
            self.assertTrue(_run_loop_until(lambda: eng.position_ns() > 120_000_000))

            # Rapid consecutive relative seeks (simulating repeated '.' / ',' presses)
            # must never drop to 0 during the GStreamer FLUSH window and must accumulate.
            pos1 = eng.seek(eng.position_ns() + 600_000_000)
            self.assertGreaterEqual(eng.position_ns(), 600_000_000)

            pos2 = eng.seek(eng.position_ns() + 600_000_000)
            self.assertGreaterEqual(pos2, pos1 + 500_000_000)
            self.assertEqual(eng.position_ns(), pos2)

            pos3 = eng.seek(max(0, eng.position_ns() - 400_000_000))
            self.assertEqual(eng.position_ns(), pos3)

            # Even while pumping ticks during flush/preroll, position never flickers to 0
            samples: list[int] = []

            def _sample_until_settled() -> bool:
                samples.append(eng.position_ns())
                return eng._pending_seek_pos_ns is None and len(samples) >= 3

            self.assertTrue(_run_loop_until(_sample_until_settled, timeout_ms=3000, poll_ms=10))
            self.assertTrue(all(s >= 500_000_000 for s in samples), f"unexpected dip in {samples}")

            # Speed change also performs a flushing seek and must not flicker to 0
            before_speed = eng.position_ns()
            eng.set_speed(1.25)
            self.assertGreaterEqual(eng.position_ns(), before_speed - 100_000_000)

            # Transient query_position failure or 0 while pending never flickers to 0
            eng._mark_seek_pending(1_500_000_000)
            with mock.patch.object(eng._playbin, "query_position", return_value=(False, -1)):
                self.assertEqual(eng.position_ns(), 1_500_000_000)
            with mock.patch.object(eng._playbin, "query_position", return_value=(True, 0)):
                self.assertEqual(eng.position_ns(), 1_500_000_000)

            # Once ASYNC_DONE arrives and query_position reports near target, hand off cleanly
            eng._pending_seek_async_done = True
            with mock.patch.object(
                eng._playbin, "query_position", return_value=(True, 1_520_000_000)
            ):
                self.assertEqual(eng.position_ns(), 1_520_000_000)
            self.assertIsNone(eng._pending_seek_pos_ns)

            # Transient query_position failure during steady playback holds last known pos
            with mock.patch.object(eng._playbin, "query_position", return_value=(False, -1)):
                self.assertEqual(eng.position_ns(), 1_520_000_000)

    def test_volume_mute_memory_and_smooth_fade(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            self.assertAlmostEqual(eng.set_volume(0.75), 0.75)
            self.assertEqual(eng.settings.pre_mute_volume, 0.75)

            # Mute preserves pre_mute_volume; unmute restores it even if volume hit 0
            self.assertTrue(eng.set_muted(True))
            self.assertTrue(eng.settings.muted)
            eng.settings.volume = 0.0
            self.assertFalse(eng.set_muted(False))
            self.assertAlmostEqual(eng.settings.volume, 0.75)

            # Clamping to [0.0, 2.0]
            self.assertEqual(eng.set_volume(5.0), 2.0)
            self.assertEqual(eng.set_volume(-1.0), 0.0)
            with self.assertRaises(ValueError):
                eng.set_volume(float("nan"))

            # Smooth fade to 0.2 over 120ms
            eng.set_volume(1.0)
            done = [False]
            eng.fade_to(0.2, duration_ms=120, on_done=lambda: done.__setitem__(0, True))
            self.assertTrue(_run_loop_until(lambda: done[0], timeout_ms=1500))
            self.assertAlmostEqual(eng.settings.volume, 0.2, places=3)

            # Cancel fade mid-flight
            cancelled_done = [False]
            eng.fade_to(1.8, duration_ms=500, on_done=lambda: cancelled_done.__setitem__(0, True))
            _pump_loop(50)
            eng.cancel_fade()
            _pump_loop(120)
            self.assertFalse(cancelled_done[0])
            self.assertLess(eng.settings.volume, 1.7)

    def test_speed_rate_seek_and_preservation(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            eng.load_and_play(str(self._track_long))
            self.assertTrue(_run_loop_until(lambda: eng.position_ns() > 80_000_000))

            for rate in (0.5, 1.5, 2.0):
                self.assertAlmostEqual(eng.set_speed(rate), rate)
                self.assertTrue(
                    _run_loop_until(lambda r=rate: abs(eng.scaletempo_rate - r) < 0.05, timeout_ms=2000),
                    f"scaletempo_rate did not reach {rate} (got {eng.scaletempo_rate})",
                )
                # Subsequent seek must preserve the non-1.0 playback speed
                eng.seek(1_000_000_000)
                _pump_loop(100)
                self.assertAlmostEqual(eng.scaletempo_rate, rate, delta=0.05)

    def test_equalizer_and_stereo_balance(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            # Live single-band updates & clamping
            self.assertEqual(eng.set_eq_band(0, 6.5), 6.5)
            self.assertEqual(eng.get_eq_band_hardware(0), 6.5)
            self.assertEqual(eng.set_eq_band(9, -30.0), -24.0)
            self.assertEqual(eng.get_eq_band_hardware(9), -24.0)
            self.assertEqual(eng.settings.eq_preset, "custom")

            # Preset application (built-in and custom extra preset)
            preset = eng.apply_eq_preset("rock")
            self.assertEqual(preset.name, "rock")
            for idx, expected in enumerate(BUILTIN_EQ_PRESETS["rock"].bands):
                self.assertAlmostEqual(eng.get_eq_band_hardware(idx), expected, places=2)

            custom = EqPreset("warm", (3.0, 2.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.5, -2.0, -2.5))
            eng.apply_eq_preset("warm", extra_presets={"warm": custom})
            self.assertEqual(eng.get_eq_band_hardware(0), 3.0)

            # Bypass zeroes hardware without erasing saved band values
            eng.set_eq_enabled(False)
            for idx in range(EQ_BAND_COUNT):
                self.assertEqual(eng.get_eq_band_hardware(idx), 0.0)
            self.assertEqual(eng.settings.eq_bands[0], 3.0)

            # Re-enabling restores saved bands
            eng.set_eq_enabled(True)
            self.assertEqual(eng.get_eq_band_hardware(0), 3.0)

            # Reset returns to flat
            eng.reset_eq()
            self.assertEqual(eng.settings.eq_preset, "flat")
            for idx in range(EQ_BAND_COUNT):
                self.assertEqual(eng.get_eq_band_hardware(idx), 0.0)

            # Validation
            with self.assertRaises(ValueError):
                eng.set_eq_bands("0123456789")
            with self.assertRaises(ValueError):
                eng.set_eq_band(10, 1.0)

            # Stereo balance
            self.assertEqual(eng.set_balance(-0.75), -0.75)
            self.assertEqual(eng.set_balance(2.0), 1.0)
            self.assertEqual(eng.set_balance(0.0), 0.0)

    def test_replay_gain_toggle_headroom_and_gapless_untagged_reset(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            # Positive gain (+4.5 dB) works because headroom=6.0, and live bypass cancels it to 0.0
            eng.load_and_play(str(self._track_rg_pos), paused=True)
            eng._playbin.get_state(2 * Gst.SECOND)
            self.assertAlmostEqual(eng.rg_target_gain, 4.5, places=2)
            self.assertAlmostEqual(eng.rg_result_gain, 4.5, places=2)

            eng.set_replay_gain(False)
            self.assertAlmostEqual(eng.rg_target_gain, 0.0, places=2)
            self.assertAlmostEqual(eng.rg_result_gain, 0.0, places=2)

            eng.set_replay_gain(True)
            self.assertAlmostEqual(eng.rg_target_gain, 4.5, places=2)
            self.assertAlmostEqual(eng.rg_result_gain, 4.5, places=2)

            # Gapless transition from RG-tagged (-7.5 dB) into untagged track must reset to 0.0
            queued = [False]
            gapless_gains: list[tuple[float, float]] = []
            atf_gains: list[tuple[float, float]] = []

            def _atf() -> str | None:
                if not queued[0]:
                    queued[0] = True
                    atf_gains.append((eng.rg_target_gain, eng.rg_result_gain))
                    return str(self._track_untagged_long)
                return None

            def _gapless() -> None:
                gapless_gains.append((eng.rg_target_gain, eng.rg_result_gain))

            eng.set_callbacks(on_about_to_finish=_atf, on_gapless_advance=_gapless)
            eng.load_and_play(str(self._track_rg))
            self.assertTrue(_run_loop_until(lambda: len(gapless_gains) >= 1, timeout_ms=4000))
            self.assertAlmostEqual(atf_gains[0][0], -7.5, places=2)
            self.assertAlmostEqual(gapless_gains[0][0], 0.0, places=2)
            self.assertAlmostEqual(gapless_gains[0][1], 0.0, places=2)

    def test_ab_loop_wraparound(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            eng.load_and_play(str(self._track_long))
            self.assertTrue(_run_loop_until(lambda: eng.position_ns() > 50_000_000))
            eng.loop.set_a(100_000_000)  # 0.10s
            eng.loop.set_b(400_000_000)  # 0.40s

            wraps = [0]

            def _check_wrap() -> bool:
                if eng.check_ab_loop():
                    wraps[0] += 1
                return wraps[0] >= 1

            self.assertTrue(_run_loop_until(_check_wrap, timeout_ms=3000, poll_ms=30))
            _pump_loop(80)
            self.assertLess(eng.position_ns(), 380_000_000)

    def test_gapless_advance_with_speed_and_spectrum_recovery(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            eng.set_speed(1.5)
            queued = [False]
            gapless_paths: list[str | None] = []

            def _atf() -> str | None:
                if not queued[0]:
                    queued[0] = True
                    return str(self._track_b)
                return None

            eng.set_callbacks(
                on_about_to_finish=_atf,
                on_gapless_advance=lambda: gapless_paths.append(eng.current_path),
            )
            eng.load_and_play(str(self._track_a))
            self.assertTrue(_run_loop_until(lambda: len(gapless_paths) == 1, timeout_ms=4000))
            self.assertEqual(Path(gapless_paths[0] or "").name, "gap_b.flac")

            # Speed must be re-applied to 1.5x on track 2 AND spectrum must recover cleanly
            self.assertTrue(
                _run_loop_until(lambda: abs(eng.scaletempo_rate - 1.5) < 0.05, timeout_ms=2000)
            )
            peak_bar = [0.0]

            def _got_spectrum() -> bool:
                bars, _peaks, _vu = eng.sample_spectrum(16)
                peak_bar[0] = max(peak_bar[0], max(bars) if bars else 0.0)
                return peak_bar[0] > 0.2

            self.assertTrue(_run_loop_until(_got_spectrum, timeout_ms=1500, poll_ms=40))

    def test_seek_after_next_queued_reloads_current_track(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            queued = [False]
            gapless_hits: list[bool] = []

            def _atf() -> str | None:
                if not queued[0]:
                    queued[0] = True
                    return str(self._track_b)
                return None

            eng.set_callbacks(
                on_about_to_finish=_atf,
                on_gapless_advance=lambda: gapless_hits.append(True),
            )
            # 1.0s track triggers about-to-finish quickly while still playing track A
            eng.load_and_play(str(self._track_a))
            self.assertTrue(_run_loop_until(lambda: eng.is_next_queued, timeout_ms=2000))
            self.assertEqual(Path(eng.current_path or "").name, "gap_a.flac")

            # Seeking after _next_queued must reload track A instead of advancing into track B
            eng.seek(0)
            self.assertFalse(eng.is_next_queued)
            self.assertEqual(Path(eng.current_path or "").name, "gap_a.flac")
            self.assertEqual(len(gapless_hits), 0)

    def test_realtime_spectrum_extraction_and_pause_decay(self) -> None:
        with AudioEngine(audio_sink="fakesink") as eng:
            eng.load_and_play(str(self._track_mp3))
            live_peak = [0.0]
            live_vu = [0.0]

            def _has_signal() -> bool:
                bars, _peaks, vu = eng.sample_spectrum(24)
                if bars:
                    live_peak[0] = max(live_peak[0], max(bars))
                    live_vu[0] = max(live_vu[0], vu)
                return live_peak[0] > 0.25 and live_vu[0] > 0.05

            self.assertTrue(_run_loop_until(_has_signal, timeout_ms=2500, poll_ms=40))

            # Pausing must smoothly decay bars and VU toward zero
            eng.pause()
            decayed_bars = ()
            decayed_vu = 1.0
            for _ in range(30):
                decayed_bars, _peaks, decayed_vu = eng.sample_spectrum(24)
            self.assertLess(max(decayed_bars), live_peak[0] * 0.1)
            self.assertLess(decayed_vu, live_vu * 0.1 if isinstance(live_vu, float) else live_vu[0] * 0.1)

    def test_consecutive_error_circuit_breaker(self) -> None:
        errors: list[tuple[str, str]] = []
        with AudioEngine(
            audio_sink="fakesink",
            max_consecutive_errors=3,
            on_error=lambda msg, path: errors.append((msg, path)),
        ) as eng:
            for expected_count in (1, 2, 3):
                before = len(errors)
                eng.load_and_play(str(self._track_broken))
                self.assertTrue(_run_loop_until(lambda b=before: len(errors) > b, timeout_ms=2500))
                self.assertEqual(eng.consecutive_errors, expected_count)
                self.assertEqual(eng.status, PlaybackStatus.STOPPED)
                self.assertEqual(eng.error_limit_reached, expected_count >= 3)

            # A clean play resets the circuit breaker
            eng.load_and_play(str(self._track_long))
            self.assertTrue(_run_loop_until(lambda: eng.consecutive_errors == 0, timeout_ms=2500))
            self.assertFalse(eng.error_limit_reached)


# ======================================================================
# SleepTimer tests
# ======================================================================


class TestSleepTimer(unittest.TestCase):
    """Unit tests for SleepTimer time countdown, fade window, tracks, cancel, formatting."""

    def test_time_countdown_and_fade_window(self) -> None:
        timer = SleepTimer()
        self.assertFalse(timer.active)
        self.assertEqual(timer.format_remaining(), "")
        self.assertIsNone(timer.poll(100.0))

        snap = timer.start_seconds(30.0, action="quit", fade_secs=5.0, now_monotonic=100.0)
        self.assertTrue(timer.active)
        self.assertEqual(timer.mode, "time")
        self.assertEqual(timer.action, "quit")
        self.assertEqual(snap.fade_out_secs, 5.0)
        self.assertEqual(timer.format_remaining(100.0), "0:30")
        self.assertEqual(timer.fade_duration_ms(110.0), 5000)

        # Before fade window -> None
        self.assertIsNone(timer.poll(124.0))
        self.assertFalse(timer.fade_triggered)

        # Entering fade window -> "fade" emitted exactly once
        self.assertEqual(timer.poll(125.0), "fade")
        self.assertTrue(timer.fade_triggered)
        self.assertIsNone(timer.poll(127.0))
        self.assertAlmostEqual(timer.remaining_seconds(127.0), 3.0)
        self.assertEqual(timer.fade_duration_ms(127.0), 3000)

        # Expiry -> "trigger" emitted once and timer deactivated
        self.assertEqual(timer.poll(130.0), "trigger")
        self.assertFalse(timer.active)
        self.assertIsNone(timer.poll(131.0))

    def test_track_countdown_and_cancel(self) -> None:
        timer = SleepTimer()
        timer.start_tracks(3, action="pause", fade_secs=2.0)
        self.assertTrue(timer.active)
        self.assertEqual(timer.mode, "tracks")
        self.assertEqual(timer.format_remaining(), "3 tracks")
        self.assertIsNone(timer.poll())  # poll is no-op for track timers

        self.assertFalse(timer.on_track_finished())
        self.assertEqual(timer.format_remaining(), "2 tracks")
        self.assertFalse(timer.on_track_finished())
        self.assertEqual(timer.format_remaining(), "1 track")
        self.assertTrue(timer.on_track_finished())
        self.assertFalse(timer.active)
        self.assertFalse(timer.on_track_finished())

        # Cancel mid-countdown
        timer.start_seconds(3665.0, now_monotonic=0.0)
        self.assertEqual(timer.format_remaining(0.0), "1:01:05")
        timer.cancel()
        self.assertFalse(timer.active)
        self.assertEqual(timer.remaining_seconds(0.0), 0.0)
        self.assertEqual(timer.format_remaining(0.0), "")

    def test_validation_errors(self) -> None:
        timer = SleepTimer()
        with self.assertRaises(ValueError):
            timer.start_seconds(0.0)
        with self.assertRaises(ValueError):
            timer.start_seconds(10.0, action="explode")
        with self.assertRaises(ValueError):
            timer.start_seconds(10.0, fade_secs=-1.0)
        with self.assertRaises(ValueError):
            timer.start_seconds(10.0, now_monotonic=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            timer.start_tracks(0)
        with self.assertRaises(ValueError):
            timer.start_tracks(True)  # type: ignore[arg-type]


# ======================================================================
# MprisService & ProcessTitleUpdater tests
# ======================================================================


class TestMprisAndProcessTitle(unittest.TestCase):
    """Tests for MprisService (offline, art cache, live D-Bus) and ProcessTitleUpdater."""

    def test_helpers_and_disabled_or_headless_noop(self) -> None:
        self.assertEqual(repeat_to_loop_status(RepeatMode.OFF), "None")
        self.assertEqual(repeat_to_loop_status(RepeatMode.ONE), "Track")
        self.assertEqual(repeat_to_loop_status(RepeatMode.ALL), "Playlist")
        self.assertEqual(loop_status_to_repeat("Track"), RepeatMode.ONE)
        self.assertEqual(playback_status_to_mpris(PlaybackStatus.PLAYING), "Playing")
        self.assertEqual(track_id_for_path(None), MPRIS_NO_TRACK_ID)
        self.assertTrue(track_id_for_path("/tmp/song.mp3").startswith("/org/mpris/MediaPlayer2/"))

        # Explicitly disabled
        with MprisService(enabled=False) as svc:
            self.assertFalse(svc.available)
            self.assertIsNone(svc.bus_name)
            self.assertFalse(svc.notify_state_changed())
            self.assertFalse(svc.emit_seeked(1_000_000_000))

        # Headless / no session bus reachable (Gio.bus_get_sync raises GLib.Error)
        with mock.patch.object(
            Gio, "bus_get_sync", side_effect=GLib.Error("Cannot autolaunch D-Bus")
        ):
            with MprisService(enabled=True) as svc:
                self.assertFalse(svc.available)
                self.assertFalse(svc.notify_state_changed())
                self.assertFalse(svc.emit_seeked(500_000_000))

    def test_art_cache_write_dedup_eviction_and_cleanup(self) -> None:
        png1 = make_cover_png((240, 80, 120))
        png2 = make_cover_png((80, 180, 240))
        png3 = make_cover_png((120, 230, 140))

        with tempfile.TemporaryDirectory(prefix="mp3play-artcache-base-") as base:
            cache = ArtCache(max_files=2, base_dir=base)
            uri1 = cache.put(png1, "image/png")
            assert uri1 is not None
            self.assertTrue(uri1.startswith("file://"))
            self.assertTrue(uri1.endswith(".png"))
            path1 = Path(GLib.filename_from_uri(uri1)[0])
            self.assertTrue(path1.is_file())
            self.assertEqual(path1.read_bytes(), png1)

            # Identical bytes deduplicate to the same path
            self.assertEqual(cache.put(png1), uri1)
            self.assertEqual(cache.count, 1)

            # Adding a 2nd and 3rd image enforces max_files=2 LRU eviction
            uri2 = cache.put(png2)
            uri3 = cache.put(png3)
            assert uri2 is not None and uri3 is not None
            self.assertEqual(cache.count, 2)
            self.assertFalse(path1.exists())

            cache_dir = cache.directory
            assert cache_dir is not None
            self.assertTrue(cache_dir.is_dir())
            cache.close()
            self.assertFalse(cache_dir.exists())
            self.assertIsNone(cache.put(png2))

    def test_live_dbus_roundtrip_and_instance_fallback(self) -> None:
        dbus_daemon = shutil.which("dbus-daemon")
        if dbus_daemon is None:
            self.skipTest("dbus-daemon not installed")

        # Start an isolated private session bus for hermetic D-Bus round-trip testing
        proc = subprocess.Popen(
            [dbus_daemon, "--session", "--nofork", "--print-address"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert proc.stdout is not None
            bus_addr = proc.stdout.readline().strip()
            self.assertTrue(bus_addr, "dbus-daemon did not print an address")

            def _new_conn() -> Gio.DBusConnection:
                return Gio.DBusConnection.new_for_address_sync(
                    bus_addr,
                    Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT
                    | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
                    None,
                    None,
                )

            server_conn = _new_conn()
            client_conn = _new_conn()
            cover = make_cover_png((137, 180, 250))

            events: list[tuple] = []
            track = Track(
                path="/tmp/test_artist_song.flac",
                meta=TrackMetadata(
                    title="Neon Pulse",
                    artist="Wave Runner",
                    album="Night Drive",
                    genre="Synthwave",
                    track_number=3,
                    duration_ns=120_000_000_000,
                    cover_mime="image/png",
                ),
            )
            state_box = {
                "status": PlaybackStatus.PLAYING,
                "volume": 0.85,
                "rate": 1.0,
                "shuffle": False,
                "repeat": RepeatMode.OFF,
                "pos_ns": 15_000_000_000,
            }

            def _get_snapshot() -> PlayerSnapshot:
                return PlayerSnapshot(
                    track=track,
                    total_tracks=5,
                    position_ns=state_box["pos_ns"],
                    duration_ns=120_000_000_000,
                    status=state_box["status"],
                    repeat=state_box["repeat"],
                    shuffle=state_box["shuffle"],
                    audio=AudioSettings(volume=state_box["volume"], speed=state_box["rate"]),
                    cover_bytes=cover,
                )

            def _set_vol(v: float) -> None:
                state_box["volume"] = v
                events.append(("set_volume", v))

            def _set_shuf(s: bool) -> None:
                state_box["shuffle"] = s
                events.append(("set_shuffle", s))

            def _set_loop(m: RepeatMode) -> None:
                state_box["repeat"] = m
                events.append(("set_loop_status", m))

            def _set_rate(r: float) -> None:
                state_box["rate"] = r
                events.append(("set_rate", r))

            callbacks = MprisCallbacks(
                play=lambda: events.append(("play",)),
                pause=lambda: events.append(("pause",)),
                play_pause=lambda: events.append(("play_pause",)),
                stop=lambda: events.append(("stop",)),
                next=lambda: events.append(("next",)),
                previous=lambda: events.append(("previous",)),
                seek_relative=lambda ns: events.append(("seek_relative", ns)),
                set_position=lambda ns: events.append(("set_position", ns)),
                quit=lambda: events.append(("quit",)),
                get_state=_get_snapshot,
                set_volume=_set_vol,
                set_shuffle=_set_shuf,
                set_loop_status=_set_loop,
                set_rate=_set_rate,
            )

            received_signals: list[tuple[str, tuple]] = []

            def _on_signal(_conn, _sender, _path, _iface, signal_name, params) -> None:
                received_signals.append((signal_name, params.unpack()))

            sig_sub_id = client_conn.signal_subscribe(
                None, None, None, MPRIS_OBJECT_PATH, None, Gio.DBusSignalFlags.NONE, _on_signal
            )

            svc = MprisService(callbacks, connection=server_conn)
            second_conn: Gio.DBusConnection | None = None
            svc2: MprisService | None = None
            try:
                self.assertTrue(svc.available)
                self.assertTrue(_run_loop_until(lambda: svc.name_acquired, timeout_ms=2000))
                self.assertEqual(svc.bus_name, "org.mpris.MediaPlayer2.mp3play")

                # Second instance on a separate connection must fall back to .instance<pid>
                second_conn = _new_conn()
                svc2 = MprisService(MprisCallbacks(), connection=second_conn)
                self.assertTrue(_run_loop_until(lambda: svc2.name_acquired, timeout_ms=2000))
                self.assertEqual(
                    svc2.bus_name,
                    f"org.mpris.MediaPlayer2.mp3play.instance{os.getpid()}",
                )

                # Run blocking client D-Bus calls from a worker thread while GLib serves requests
                client_results: dict[str, object] = {}
                client_errors: list[BaseException] = []
                done = threading.Event()

                def _client_worker() -> None:
                    try:
                        target = "org.mpris.MediaPlayer2.mp3play"
                        # Root interface properties
                        ident = client_conn.call_sync(
                            target,
                            MPRIS_OBJECT_PATH,
                            PROPERTIES_IFACE,
                            "Get",
                            GLib.Variant("(ss)", (MPRIS_IFACE, "Identity")),
                            None,
                            Gio.DBusCallFlags.NONE,
                            2000,
                            None,
                        )
                        client_results["Identity"] = ident.unpack()[0]

                        # Player GetAll + strict GLib.Variant type inspection
                        meta_v = client_conn.call_sync(
                            target,
                            MPRIS_OBJECT_PATH,
                            PROPERTIES_IFACE,
                            "Get",
                            GLib.Variant("(ss)", (MPRIS_PLAYER_IFACE, "Metadata")),
                            None,
                            Gio.DBusCallFlags.NONE,
                            2000,
                            None,
                        )
                        inner_meta = meta_v.get_child_value(0).get_variant()
                        meta_types: dict[str, str] = {}
                        for i in range(inner_meta.n_children()):
                            entry = inner_meta.get_child_value(i)
                            k = entry.get_child_value(0).get_string()
                            v = entry.get_child_value(1).get_variant()
                            meta_types[k] = v.get_type_string()
                        client_results["meta_types"] = meta_types
                        client_results["meta"] = inner_meta.unpack()

                        pos_v = client_conn.call_sync(
                            target,
                            MPRIS_OBJECT_PATH,
                            PROPERTIES_IFACE,
                            "Get",
                            GLib.Variant("(ss)", (MPRIS_PLAYER_IFACE, "Position")),
                            None,
                            Gio.DBusCallFlags.NONE,
                            2000,
                            None,
                        )
                        client_results["pos_type"] = (
                            pos_v.get_child_value(0).get_variant().get_type_string()
                        )
                        client_results["pos_us"] = pos_v.unpack()[0]

                        # Method calls
                        for m in ("Play", "Pause", "PlayPause", "Stop", "Next", "Previous"):
                            client_conn.call_sync(
                                target,
                                MPRIS_OBJECT_PATH,
                                MPRIS_PLAYER_IFACE,
                                m,
                                None,
                                None,
                                Gio.DBusCallFlags.NONE,
                                2000,
                                None,
                            )
                        client_conn.call_sync(
                            target,
                            MPRIS_OBJECT_PATH,
                            MPRIS_PLAYER_IFACE,
                            "Seek",
                            GLib.Variant("(x)", (5_000_000,)),
                            None,
                            Gio.DBusCallFlags.NONE,
                            2000,
                            None,
                        )
                        cur_tid = client_results["meta"]["mpris:trackid"]
                        # Valid SetPosition
                        client_conn.call_sync(
                            target,
                            MPRIS_OBJECT_PATH,
                            MPRIS_PLAYER_IFACE,
                            "SetPosition",
                            GLib.Variant("(ox)", (cur_tid, 30_000_000)),
                            None,
                            Gio.DBusCallFlags.NONE,
                            2000,
                            None,
                        )
                        # Mismatched TrackId SetPosition must be ignored
                        client_conn.call_sync(
                            target,
                            MPRIS_OBJECT_PATH,
                            MPRIS_PLAYER_IFACE,
                            "SetPosition",
                            GLib.Variant("(ox)", ("/org/mpris/MediaPlayer2/wrong", 10_000_000)),
                            None,
                            Gio.DBusCallFlags.NONE,
                            2000,
                            None,
                        )
                        client_conn.call_sync(
                            target,
                            MPRIS_OBJECT_PATH,
                            MPRIS_IFACE,
                            "Quit",
                            None,
                            None,
                            Gio.DBusCallFlags.NONE,
                            2000,
                            None,
                        )

                        # Writable properties via Properties.Set
                        for prop_name, variant in (
                            ("Volume", GLib.Variant("d", 0.55)),
                            ("Shuffle", GLib.Variant("b", True)),
                            ("LoopStatus", GLib.Variant("s", "Playlist")),
                            ("Rate", GLib.Variant("d", 1.25)),
                        ):
                            client_conn.call_sync(
                                target,
                                MPRIS_OBJECT_PATH,
                                PROPERTIES_IFACE,
                                "Set",
                                GLib.Variant("(ssv)", (MPRIS_PLAYER_IFACE, prop_name, variant)),
                                None,
                                Gio.DBusCallFlags.NONE,
                                2000,
                                None,
                            )
                    except BaseException as exc:
                        client_errors.append(exc)
                    finally:
                        done.set()

                t = threading.Thread(target=_client_worker, daemon=True)
                t.start()
                self.assertTrue(_run_loop_until(done.is_set, timeout_ms=4000))
                t.join(timeout=1.0)
                self.assertEqual(client_errors, [])

                # Verify returned types & values
                self.assertEqual(client_results["Identity"], "mp3play")
                meta_types = client_results["meta_types"]
                assert isinstance(meta_types, dict)
                self.assertEqual(meta_types["mpris:trackid"], "o")
                self.assertEqual(meta_types["mpris:length"], "x")
                self.assertEqual(meta_types["xesam:artist"], "as")
                self.assertEqual(meta_types["mpris:artUrl"], "s")
                self.assertEqual(client_results["pos_type"], "x")
                self.assertEqual(client_results["pos_us"], 15_000_000)

                meta_dict = client_results["meta"]
                assert isinstance(meta_dict, dict)
                self.assertEqual(meta_dict["xesam:title"], "Neon Pulse")
                self.assertEqual(meta_dict["xesam:artist"], ["Wave Runner"])
                self.assertEqual(meta_dict["mpris:length"], 120_000_000)
                art_url = meta_dict["mpris:artUrl"]
                self.assertTrue(art_url.startswith("file://"))
                art_file = Path(GLib.filename_from_uri(art_url)[0])
                self.assertTrue(art_file.is_file())
                self.assertEqual(art_file.read_bytes(), cover)

                # Verify all callbacks fired with expected arguments
                self.assertIn(("play",), events)
                self.assertIn(("pause",), events)
                self.assertIn(("play_pause",), events)
                self.assertIn(("stop",), events)
                self.assertIn(("next",), events)
                self.assertIn(("previous",), events)
                self.assertIn(("seek_relative", 5_000_000_000), events)
                self.assertEqual(
                    [e for e in events if e[0] == "set_position"],
                    [("set_position", 30_000_000_000)],
                )
                self.assertIn(("quit",), events)
                self.assertIn(("set_volume", 0.55), events)
                self.assertIn(("set_shuffle", True), events)
                self.assertIn(("set_loop_status", RepeatMode.ALL), events)
                self.assertIn(("set_rate", 1.25), events)

                # Emit Seeked + PropertiesChanged and verify client receives them
                state_box["status"] = PlaybackStatus.PAUSED
                self.assertTrue(svc.notify_state_changed())
                self.assertTrue(svc.emit_seeked(42_000_000_000))
                self.assertTrue(
                    _run_loop_until(
                        lambda: any(s[0] == "Seeked" for s in received_signals)
                        and any(s[0] == "PropertiesChanged" for s in received_signals),
                        timeout_ms=2000,
                    )
                )
                seeked_sigs = [s[1] for s in received_signals if s[0] == "Seeked"]
                self.assertIn((42_000_000,), seeked_sigs)

                # Closing service removes cached art files & directory
                art_dir = svc.art_cache.directory
                assert art_dir is not None
                svc.close()
                self.assertFalse(svc.available)
                self.assertFalse(art_dir.exists())
            finally:
                if svc2 is not None:
                    svc2.close()
                svc.close()
                client_conn.signal_unsubscribe(sig_sub_id)
                for c in (client_conn, server_conn, second_conn):
                    if c is not None and not c.is_closed():
                        c.close_sync(None)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def test_process_title_updater_live_and_noop(self) -> None:
        # Live setproctitle update & exact restore on close
        import setproctitle

        orig = setproctitle.getproctitle()
        with ProcessTitleUpdater() as updater:
            self.assertTrue(updater.available)
            self.assertEqual(updater.original_title, orig)

            title = updater.update(PlaybackStatus.PLAYING, artist="Daft Punk", title="Voyager")
            self.assertEqual(title, "mp3play: ▶ Daft Punk - Voyager")
            self.assertEqual(setproctitle.getproctitle(), title)

            # Snapshot integration + newline sanitization
            snap = PlayerSnapshot(
                status=PlaybackStatus.PAUSED,
                track=Track(
                    path="/tmp/x.mp3",
                    meta=TrackMetadata(title="Line1\nLine2", artist="Bad\tArtist"),
                ),
            )
            title2 = updater.update_from_snapshot(snap)
            self.assertEqual(title2, "mp3play: ⏸ Bad Artist - Line1 Line2")
            self.assertEqual(setproctitle.getproctitle(), title2)

        self.assertEqual(setproctitle.getproctitle(), orig)

        # Graceful no-op when setproctitle backend is unavailable or disabled
        noop = ProcessTitleUpdater(backend=None)
        self.assertFalse(noop.available)
        self.assertEqual(
            noop.update(PlaybackStatus.STOPPED, title="Idle"),
            "mp3play: ■ Idle",
        )
        noop.close()


if __name__ == "__main__":
    unittest.main()
