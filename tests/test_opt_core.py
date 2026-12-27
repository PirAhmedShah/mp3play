"""Comprehensive correctness, cache-coherence, lazy-import, and perf tests for core modules.

Covers:
  - mp3play.config (XdgPaths, ConfigManager, SessionData, SessionStore, MetadataCache)
  - mp3play.cli (lazy imports, fast flags, parse_timer_flag, build_importer mock hook)
  - mp3play.models (Track path cache, mutable meta safety, TrackMetadata.copy, enums)
  - mp3play.parsers (format_time, parse_*, EQ midpoints, formatters)
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from mp3play import __version__
from mp3play.cli import (
    _collect_with_spotify,
    build_parser,
    main as cli_main,
    parse_timer_flag,
)
from mp3play.config import (
    AppConfig,
    ConfigManager,
    MetadataCache,
    SessionData,
    SessionStore,
    XdgPaths,
    _atomic_write_json,
)
from mp3play.models import (
    BUILTIN_EQ_PRESETS,
    DEFAULT_DOWNLOAD_WORKERS,
    DEFAULT_SUPPORTED_EXTS,
    EQ_BAND_COUNT,
    EQ_BAND_FREQS,
    MAX_DOWNLOAD_WORKERS,
    AudioSettings,
    Bookmark,
    LoopPoints,
    RepeatMode,
    SleepTimerState,
    StatusMessage,
    Track,
    TrackMetadata,
    VisualizerStyle,
)
from mp3play.parsers import (
    GST_SECOND,
    format_bitrate,
    format_filesize,
    format_sample_rate,
    format_time,
    parse_balance,
    parse_bool,
    parse_count,
    parse_duration_spec,
    parse_eq_band_spec,
    parse_repeat,
    parse_seek,
    parse_speed,
    parse_time,
    parse_track_target,
    parse_volume,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = str(REPO_ROOT / "lib")


def _run_py_isolated(code: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": LIB_DIR,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


class TestConfigOptimization(unittest.TestCase):
    """Tests for config.py lazy imports, write elimination, caching, and compatibility."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mp3play_opt_cfg_")
        self.root = Path(self._tmp.name)
        self.xdg = XdgPaths(base_dir=self.root / "xdg")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_config_lazy_imports_and_appconfig_reexport(self) -> None:
        res = _run_py_isolated(
            "import sys\n"
            "from mp3play.config import AppConfig, ConfigManager, SessionStore, XdgPaths, MetadataCache\n"
            "forbidden = ['tempfile', 'sqlite3', 'tomllib', 'json', 'random', 'pathlib']\n"
            "loaded = [m for m in forbidden if m in sys.modules]\n"
            "assert not loaded, f'eagerly imported: {loaded}'\n"
            "assert AppConfig().theme == 'catppuccin'\n"
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_xdg_paths_caching_and_mutation_reactivity(self) -> None:
        p = XdgPaths(base_dir=self.root / "xdg_mut")
        cfg1 = p.config_file
        self.assertIs(cfg1, p.config_file)
        self.assertEqual(cfg1, p.config_dir / "config.json")

        new_cfg_dir = self.root / "alt_cfg"
        p.config_dir = new_cfg_dir
        self.assertEqual(p.config_file, new_cfg_dir / "config.json")
        self.assertEqual(p.config_toml_file, new_cfg_dir / "config.toml")

        new_state_dir = self.root / "alt_state"
        p.state_dir = new_state_dir
        self.assertEqual(p.session_file, new_state_dir / "session.json")
        self.assertEqual(p.favorites_file, new_state_dir / "favorites.json")
        self.assertEqual(p.play_counts_file, new_state_dir / "play_counts.json")
        self.assertEqual(p.bookmarks_file, new_state_dir / "bookmarks.json")
        self.assertEqual(p.history_file, new_state_dir / "history.json")

        new_cache_dir = self.root / "alt_cache"
        p.cache_dir = new_cache_dir
        self.assertEqual(p.metadata_db, new_cache_dir / "metadata.sqlite3")

    def test_validate_and_to_dict_edge_cases_and_parity(self) -> None:
        self.assertEqual(ConfigManager.validate(None), AppConfig())
        self.assertEqual(ConfigManager.validate({}), AppConfig())
        self.assertEqual(AppConfig().download_format, "opus")
        self.assertEqual(ConfigManager.validate({"download_quality": "best"}).download_quality, "0")
        self.assertEqual(ConfigManager.validate({"download_quality": "192kbps"}).download_quality, "192")

        raw = {
            "theme": "  nord  ",
            "view_mode": "COMPACT",
            "visualizer": "MIRROR",
            "volume": 5.0,
            "speed": 0.1,
            "replay_gain": "not-a-bool",
            "eq_preset": "ROCK",
            "show_art": False,
            "tick_ms": True,  # bool must be rejected for int
            "seek_step_secs": float("nan"),
            "big_seek_secs": float("inf"),
            "supported_exts": ["MP3", ".flac", "mp3", "", 123],
            "download_format": ".OPUS ",
            "download_quality": "256k",
            "download_workers": 999,
            "spotify_client_id": "  cid  ",
            "spotify_client_secret": "   ",
        }
        cfg = ConfigManager.validate(raw)
        self.assertEqual(cfg.theme, "nord")
        self.assertEqual(cfg.view_mode, "compact")
        self.assertEqual(cfg.visualizer, "mirror")
        self.assertEqual(cfg.volume, 2.0)
        self.assertEqual(cfg.speed, 0.25)
        self.assertTrue(cfg.replay_gain)
        self.assertEqual(cfg.eq_preset, "rock")
        self.assertEqual(cfg.eq_bands, list(BUILTIN_EQ_PRESETS["rock"].bands))
        self.assertFalse(cfg.show_art)
        self.assertEqual(cfg.tick_ms, 80)
        self.assertEqual(cfg.seek_step_secs, 5.0)
        self.assertEqual(cfg.big_seek_secs, 30.0)
        self.assertEqual(cfg.supported_exts, (".mp3", ".flac"))
        self.assertEqual(cfg.download_format, "opus")
        self.assertEqual(cfg.download_quality, "256")
        self.assertEqual(cfg.download_workers, MAX_DOWNLOAD_WORKERS)
        self.assertEqual(cfg.spotify_client_id, "cid")
        self.assertEqual(cfg.spotify_client_secret, "")

        # to_dict validates & isolates mutable lists
        d = ConfigManager.to_dict(cfg)
        self.assertEqual(d["supported_exts"], [".mp3", ".flac"])
        d["eq_bands"][0] = -99.0
        self.assertNotEqual(cfg.eq_bands[0], -99.0)

        # bool / invalid eq_bands fallback to flat zeros
        bad_eq = ConfigManager.validate({"eq_bands": [True] + [0.0] * 9})
        self.assertEqual(bad_eq.eq_bands, [0.0] * EQ_BAND_COUNT)
        nan_eq = ConfigManager.validate({"eq_bands": [float("nan")] + [0.0] * 9})
        self.assertEqual(nan_eq.eq_bands, [0.0] * EQ_BAND_COUNT)

    def test_config_save_skips_redundant_writes_and_detects_external_changes(self) -> None:
        cm = ConfigManager(self.xdg)
        cfg = AppConfig(theme="dracula", volume=0.65, download_workers=6)

        # First save creates file with 0o600 permissions
        out_path = cm.save(cfg)
        self.assertEqual(out_path, self.xdg.config_file)
        self.assertTrue(out_path.is_file())
        mode = stat.S_IMODE(out_path.stat().st_mode)
        self.assertEqual(mode, 0o600)
        st1 = out_path.stat()

        # Second identical save MUST skip os.replace / temp file / fsync
        with mock.patch("mp3play.config.os.replace", side_effect=AssertionError("redundant write")):
            cm.save(cfg)
        st2 = out_path.stat()
        self.assertEqual(st1.st_ino, st2.st_ino)
        self.assertEqual(st1.st_mtime_ns, st2.st_mtime_ns)

        # Modifying a field MUST write atomically and leave zero .tmp leftovers
        cfg.volume = 0.85
        cm.save(cfg)
        self.assertEqual(cm.load().volume, 0.85)
        tmp_leftovers = [p for p in self.xdg.config_dir.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(tmp_leftovers, [])

        # External in-place overwrite with exact same byte length must be detected by both load() and save()
        raw_text = out_path.read_text(encoding="utf-8")
        edited = raw_text.replace("0.85", "0.42", 1)
        self.assertEqual(len(edited), len(raw_text))
        out_path.write_text(edited, encoding="utf-8")
        self.assertEqual(cm.load().volume, 0.42)

        # Saving cfg (volume=0.85) must overwrite the externally modified file
        cm.save(cfg)
        self.assertEqual(cm.load().volume, 0.85)

        # Deleting the file externally must cause next save() to recreate it
        out_path.unlink()
        self.assertFalse(out_path.exists())
        cm.save(cfg)
        self.assertTrue(out_path.is_file())
        self.assertEqual(cm.load().volume, 0.85)

    def test_config_toml_json_overlay_and_cache_isolation(self) -> None:
        self.xdg.ensure_dirs()
        self.xdg.config_toml_file.write_text(
            'theme = "tokyo-night"\nvolume = 0.7\n[mp3play]\nspeed = 1.25\nvolume = 0.9\n',
            encoding="utf-8",
        )
        cm = ConfigManager(self.xdg)
        c1 = cm.load()
        self.assertEqual(c1.theme, "tokyo-night")
        self.assertEqual(c1.volume, 0.9)  # [mp3play] overrides top-level TOML
        self.assertEqual(c1.speed, 1.25)

        # Mutating returned AppConfig must not poison cache
        c1.theme = "mutated"
        c1.eq_bands[0] = 9.0
        c2 = cm.load()
        self.assertEqual(c2.theme, "tokyo-night")
        self.assertEqual(c2.eq_bands[0], 0.0)

        # Overlay config.json on top of config.toml
        self.xdg.config_file.write_text(json.dumps({"theme": "gruvbox"}), encoding="utf-8")
        c3 = cm.load()
        self.assertEqual(c3.theme, "gruvbox")
        self.assertEqual(c3.volume, 0.9)
        self.assertEqual(c3.speed, 1.25)

        # Corrupt JSON falls back cleanly to TOML
        self.xdg.config_file.write_text("{corrupt", encoding="utf-8")
        c4 = cm.load()
        self.assertEqual(c4.theme, "tokyo-night")

    def test_atomic_write_json_rejects_nan_before_creating_file(self) -> None:
        target = self.root / "bad" / "nan.json"
        with self.assertRaises(ValueError):
            _atomic_write_json(target, {"x": float("nan")})
        self.assertFalse(target.exists())

    def test_session_store_write_elimination_and_cache_isolation(self) -> None:
        store = SessionStore(self.xdg, max_history=5)

        # 1. Session with auto-timestamp (saved_at=0.0): repeated identical saves skip disk write
        s_auto = SessionData(
            track_path="/music/a.mp3",
            position_ns=5_000_000_000,
            playlist_paths=["/music/a.mp3", "/music/b.mp3"],
            volume=0.8,
            speed=1.1,
            shuffle=True,
            repeat="all",
            eq_preset="rock",
            theme="nord",
        )
        store.save_session(s_auto)
        loaded1 = store.load_session()
        assert loaded1 is not None
        self.assertGreater(loaded1.saved_at, 0.0)
        st1 = self.xdg.session_file.stat()

        with mock.patch("mp3play.config.os.replace", side_effect=AssertionError("redundant session write")):
            store.save_session(s_auto)
        self.assertEqual(self.xdg.session_file.stat().st_ino, st1.st_ino)

        # Changing a field writes updated session
        s_auto.position_ns = 9_000_000_000
        store.save_session(s_auto)
        loaded2 = store.load_session()
        assert loaded2 is not None
        self.assertEqual(loaded2.position_ns, 9_000_000_000)

        # Explicit saved_at updates are preserved; repeated same explicit saved_at skips write
        s_exp = SessionData(track_path="/music/a.mp3", saved_at=1700000100.0)
        store.save_session(s_exp)
        with mock.patch("mp3play.config.os.replace", side_effect=AssertionError("redundant explicit session write")):
            store.save_session(s_exp)
        s_exp2 = SessionData(track_path="/music/a.mp3", saved_at=1700000200.0)
        store.save_session(s_exp2)
        loaded_exp = store.load_session()
        assert loaded_exp is not None
        self.assertEqual(loaded_exp.saved_at, 1700000200.0)

        # Mutation isolation on loaded SessionData
        loaded_exp.playlist_paths.append("/evil.mp3")
        loaded_exp.eq_bands[0] = 11.0
        reloaded = store.load_session()
        assert reloaded is not None
        self.assertEqual(reloaded.playlist_paths, [])
        self.assertEqual(reloaded.eq_bands[0], 0.0)

        # 2. Favorites write elimination & toggle
        store.save_favorites(["/b.mp3", "/a.mp3", "/a.mp3"])
        with mock.patch("mp3play.config.os.replace", side_effect=AssertionError("redundant fav write")):
            store.save_favorites({"/a.mp3", "/b.mp3"})
        favs = store.load_favorites()
        favs.add("/mutated.mp3")
        self.assertEqual(store.load_favorites(), {"/a.mp3", "/b.mp3"})
        self.assertFalse(store.toggle_favorite("/a.mp3"))
        self.assertTrue(store.toggle_favorite("/c.mp3"))
        self.assertEqual(store.load_favorites(), {"/b.mp3", "/c.mp3"})

        # 3. Play counts write elimination & increment
        store.save_play_counts({"/a.mp3": 2, "/neg.mp3": -1})
        with mock.patch("mp3play.config.os.replace", side_effect=AssertionError("redundant counts write")):
            store.save_play_counts({"/a.mp3": 2})
        counts = store.load_play_counts()
        counts["/a.mp3"] = 999
        self.assertEqual(store.load_play_counts(), {"/a.mp3": 2})
        self.assertEqual(store.increment_play_count("/a.mp3"), 3)
        self.assertEqual(store.load_play_counts()["/a.mp3"], 3)

        # 4. Bookmarks write elimination & mutation isolation
        bm = Bookmark(name="intro", track_path="/a.mp3", position_ns=1000, created_at=1700000000.0, note="cool")
        store.add_bookmark(bm)
        with mock.patch("mp3play.config.os.replace", side_effect=AssertionError("redundant bm write")):
            store.save_bookmarks({"intro": bm})
        bms = store.load_bookmarks()
        bms["intro"].note = "hacked"
        self.assertEqual(store.load_bookmarks()["intro"].note, "cool")
        self.assertTrue(store.remove_bookmark("intro"))
        self.assertFalse(store.remove_bookmark("intro"))

        # 5. History write elimination, duplicate append, and max_history mutation
        store.save_history(["cmd1", "cmd2", "cmd3"])
        with mock.patch("mp3play.config.os.replace", side_effect=AssertionError("redundant hist write")):
            store.save_history(["cmd1", "cmd2", "cmd3"])
            h = store.append_history("cmd3")
            self.assertEqual(h, ["cmd1", "cmd2", "cmd3"])
        store.max_history = 2
        self.assertEqual(store.load_history(), ["cmd2", "cmd3"])

    def test_session_store_thread_safety(self) -> None:
        store = SessionStore(self.xdg)
        errors: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                for i in range(15):
                    store.increment_play_count(f"/track_{tid}_{i % 3}.mp3")
                    store.append_history(f"cmd_{tid}_{i}")
                    _ = store.load_play_counts()
                    _ = store.load_history()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        counts = store.load_play_counts()
        self.assertEqual(sum(counts.values()), 60)

    def test_metadata_cache_chunked_get_many_and_corrupt_recovery(self) -> None:
        db = self.root / "meta.sqlite3"
        # Corrupt file is automatically recovered
        db.write_bytes(b"not a valid sqlite database file at all")
        with MetadataCache(db) as mc:
            self.assertEqual(mc.journal_mode, "wal")
            items = [
                (
                    f"/music/t_{i}.mp3",
                    TrackMetadata(
                        title=f"Title {i}",
                        artist="Art",
                        mtime=1700000000.0 + i,
                        file_size=1000 + i,
                        has_cover=(i == 0),
                        cover_mime="image/png" if i == 0 else "",
                        discovered=True,
                    ),
                    b"\x89PNG" if i == 0 else None,
                )
                for i in range(520)  # > _SQLITE_CHUNK_SIZE (500)
            ]
            self.assertEqual(mc.put_many(items), 520)
            self.assertEqual(mc.count(), 520)

            # Single-key get_many fast path
            one = mc.get_many([(items[0][0], items[0][1].mtime, items[0][1].file_size)])
            self.assertEqual(len(one), 1)
            self.assertEqual(one[items[0][0]].title, "Title 0")

            # Multi-chunk get_many
            all_keys = [(p, m.mtime, m.file_size) for p, m, _ in items]
            got = mc.get_many(all_keys)
            self.assertEqual(len(got), 520)

            # Cover retrieval & mtime mismatch
            self.assertEqual(mc.get_cover("/music/t_0.mp3", items[0][1].mtime, items[0][1].file_size), b"\x89PNG")
            self.assertIsNone(mc.get("/music/t_0.mp3", items[0][1].mtime + 5.0, items[0][1].file_size))


class TestCLIOptimization(unittest.TestCase):
    """Tests for cli.py lazy imports, fast paths, timer parser, and mock hooks."""

    def test_cli_import_is_lightweight(self) -> None:
        res = _run_py_isolated(
            "import sys\n"
            "import mp3play.cli\n"
            "forbidden = [\n"
            "    'mp3play.ui', 'mp3play.metadata', 'mp3play.spotify',\n"
            "    'mp3play.spotify_import', 'mp3play.themes', 'mp3play.playlist',\n"
            "    'mp3play.art', 'mp3play.config', 'mp3play.models', 'mp3play.parsers',\n"
            "    'argparse', 'shutil', 'inspect', 'numpy', 'rich', 'gi',\n"
            "]\n"
            "loaded = [m for m in forbidden if m in sys.modules]\n"
            "assert not loaded, f'eagerly imported by cli: {loaded}'\n"
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_cli_fast_paths_and_fallthrough(self) -> None:
        # --version fast path skips argparse & models
        res = _run_py_isolated(
            "import io, sys\n"
            "from mp3play.cli import main\n"
            "out = io.StringIO()\n"
            "rc = main(['--version'], stream=out, stderr=io.StringIO())\n"
            "assert rc == 0\n"
            "assert out.getvalue().strip().startswith('mp3play ')\n"
            "assert 'argparse' not in sys.modules\n"
            "assert 'mp3play.ui' not in sys.modules\n"
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

        out = io.StringIO()
        err = io.StringIO()
        self.assertEqual(cli_main(["--version"], stream=out, stderr=err), 0)
        self.assertEqual(out.getvalue().strip(), f"mp3play {__version__}")

        out_t = io.StringIO()
        self.assertEqual(cli_main(["--themes"], stream=out_t, stderr=io.StringIO()), 0)
        self.assertIn("catppuccin", out_t.getvalue())

        out_p = io.StringIO()
        self.assertEqual(cli_main(["--presets"], stream=out_p, stderr=io.StringIO()), 0)
        self.assertIn("rock", out_p.getvalue())

        # Extra/invalid flags MUST NOT hit single-flag fast path
        err_bad = io.StringIO()
        with mock.patch("sys.stderr", err_bad):
            rc_bad = cli_main(["--version", "--nonexistent-flag"], stream=io.StringIO(), stderr=err_bad)
        self.assertEqual(rc_bad, 2)

        # build_parser() still works directly
        ap = build_parser()
        ns = ap.parse_args(["--version"])
        self.assertTrue(ns.version)

    def test_parse_timer_flag_parity(self) -> None:
        self.assertEqual(parse_timer_flag("30m"), ("time", 1800.0, "pause"))
        self.assertEqual(parse_timer_flag("15m quit"), ("time", 900.0, "quit"))
        self.assertEqual(parse_timer_flag("3t"), ("tracks", 3, "pause"))
        self.assertEqual(parse_timer_flag("5 tracks exit"), ("tracks", 5, "quit"))
        self.assertEqual(parse_timer_flag("2 trk pause"), ("tracks", 2, "pause"))
        self.assertEqual(parse_timer_flag("1track"), ("tracks", 1, "pause"))
        for bad in ("", "   ", "0t", "quit", "0m", "abc"):
            with self.assertRaises(ValueError, msg=f"should fail for {bad!r}"):
                parse_timer_flag(bad)

    def test_cli_build_importer_mock_hook_and_local_skips_spotify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = root / "song.mp3"
            f1.write_bytes(b"fake")
            xdg = XdgPaths(base_dir=root / "xdg")

            # Local-only collection must not import mp3play.spotify
            res = _run_py_isolated(
                f"import sys\n"
                f"from mp3play.cli import _collect_with_spotify\n"
                f"from mp3play.config import XdgPaths, AppConfig\n"
                f"paths = _collect_with_spotify([{str(f1)!r}], recursive=False, exts=('.mp3',), "
                f"config=AppConfig(), xdg_paths=XdgPaths(base_dir={str(root / 'xdg')!r}), "
                f"music_dir=None, download_missing=False, warn_cb=lambda m: None, progress_cb=lambda m: None)\n"
                f"assert len(paths) == 1\n"
                f"assert 'mp3play.spotify' not in sys.modules\n"
                f"assert 'mp3play.spotify_import' not in sys.modules\n"
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            # Mocking mp3play.cli.build_importer (both with and without max_workers) works identically
            seen_calls: list[dict[str, object]] = []

            class _FakeRes:
                paths = [str(f1)]
                missing: list[object] = []
                failures: list[object] = []

            class _FakeImp:
                music_dir = str(root)

                def import_url(self, url: str, *, progress_cb=None):
                    return _FakeRes()

                def close(self) -> None:
                    pass

            def fake_no_workers(config, *, xdg_cache_dir, music_dir, download_missing, supported_exts):
                seen_calls.append({"workers": None})
                return _FakeImp()

            with mock.patch("mp3play.cli.build_importer", side_effect=fake_no_workers):
                out = _collect_with_spotify(
                    ["https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT"],
                    recursive=False,
                    exts=(".mp3",),
                    config=AppConfig(),
                    xdg_paths=xdg,
                    music_dir=str(root),
                    download_missing=False,
                    download_workers=6,
                    warn_cb=lambda _m: None,
                    progress_cb=lambda _m: None,
                )
            self.assertEqual(out, [str(f1)])
            self.assertEqual(len(seen_calls), 1)

    def test_cli_spotify_actionable_failures_and_interactive_retry_decision(self) -> None:
        from mp3play.spotify import SpotifyTrack
        from mp3play.spotify_import import ImportFailure, ImportResult

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f_ok = root / "ok.mp3"
            f_ok.write_bytes(b"fake")
            f_retry = root / "retried.mp3"
            f_retry.write_bytes(b"fake")
            xdg = XdgPaths(base_dir=root / "xdg")

            t_fail_retryable = SpotifyTrack(
                spotify_id="id1", title="Flaky Song", artists=("Band",), duration_ms=180000
            )
            t_fail_perm = SpotifyTrack(
                spotify_id="id2", title="Geo Song", artists=("Band",), duration_ms=180000
            )
            initial_res = ImportResult(
                paths=[str(f_ok)],
                requested=3,
                downloaded=1,
                failures=[
                    ImportFailure(
                        track=t_fail_retryable,
                        reason="Rate limited (HTTP 429)",
                        category="rate_limited",
                        hint="wait a moment and retry",
                        attempts=3,
                        retryable=True,
                    ),
                    ImportFailure(
                        track=t_fail_perm,
                        reason="Region-blocked source",
                        category="geo_blocked",
                        hint="track unavailable in this region",
                        attempts=1,
                        retryable=False,
                    ),
                ],
            )
            retried_res = ImportResult(
                paths=[str(f_ok), str(f_retry)],
                requested=3,
                downloaded=2,
                failures=[initial_res.failures[1]],
            )

            retry_calls: list[bool] = []

            class _FakeImp:
                music_dir = str(root)

                def import_url(self, url: str, *, progress_cb=None, status_cb=None):
                    return initial_res

                def retry_failed(
                    self, previous, *, only_retryable=False, progress_cb=None, status_cb=None
                ):
                    retry_calls.append(only_retryable)
                    return retried_res

                def close(self) -> None:
                    pass

            warnings: list[str] = []
            prompts = io.StringIO()
            answers = iter(["r", "c"])

            with mock.patch("mp3play.cli.build_importer", return_value=_FakeImp()):
                paths = _collect_with_spotify(
                    ["https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"],
                    recursive=False,
                    exts=(".mp3",),
                    config=AppConfig(),
                    xdg_paths=xdg,
                    music_dir=str(root),
                    download_missing=True,
                    warn_cb=warnings.append,
                    progress_cb=lambda _m: None,
                    interactive_failures=True,
                    prompt_stream=prompts,
                    input_fn=lambda _p="": next(answers),
                )

            self.assertEqual(paths, [str(f_ok), str(f_retry)])
            self.assertEqual(retry_calls, [True])
            joined_warn = "\n".join(warnings)
            self.assertIn("Rate limited (HTTP 429) — wait a moment and retry [retryable]", joined_warn)
            self.assertIn("Region-blocked source — track unavailable in this region", joined_warn)
            self.assertIn("2 failed", joined_warn)
            self.assertIn("[r]etry retryable (1)", prompts.getvalue())

            # Quit choice aborts cleanly without returning paths
            with mock.patch("mp3play.cli.build_importer", return_value=_FakeImp()):
                aborted_paths = _collect_with_spotify(
                    ["https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"],
                    recursive=False,
                    exts=(".mp3",),
                    config=AppConfig(),
                    xdg_paths=xdg,
                    music_dir=str(root),
                    download_missing=True,
                    warn_cb=lambda _m: None,
                    progress_cb=lambda _m: None,
                    interactive_failures=True,
                    prompt_stream=io.StringIO(),
                    input_fn=lambda _p="": "q",
                )
            self.assertEqual(aborted_paths, [])


class TestModelsOptimization(unittest.TestCase):
    """Tests for models.py caching safety, Track.meta mutation trap, and copy helpers."""

    def test_track_path_cache_and_invalidation(self) -> None:
        tr = Track(path="/music/Album/01 - Track One.FLAC")
        self.assertEqual(tr.filename, "01 - Track One.FLAC")
        self.assertEqual(tr.stem, "01 - Track One")
        self.assertEqual(tr.ext, ".flac")
        self.assertEqual(tr.display_title, "01 - Track One")
        self.assertEqual(tr.display_label, "01 - Track One")

        # Reassigning path invalidates cached filename/stem/ext immediately
        tr.path = "/other/02 - Second.mp3"
        self.assertEqual(tr.filename, "02 - Second.mp3")
        self.assertEqual(tr.stem, "02 - Second")
        self.assertEqual(tr.ext, ".mp3")
        self.assertEqual(tr.display_title, "02 - Second")

        # Equality and repr ignore internal cache slots
        tr_fresh = Track(path="/other/02 - Second.mp3")
        self.assertEqual(tr, tr_fresh)
        self.assertNotIn("_cached", repr(tr))

    def test_track_display_properties_reflect_inplace_and_replaced_meta(self) -> None:
        tr = Track(path="/music/raw_file.mp3")
        self.assertEqual(tr.display_title, "raw_file")
        self.assertEqual(tr.display_artist, "")
        self.assertEqual(tr.display_label, "raw_file")

        # In-place mutation (as done by metadata.py:apply_live_tags)
        tr.meta.title = "Live Title"
        self.assertEqual(tr.display_title, "Live Title")
        self.assertEqual(tr.display_label, "Live Title")

        tr.meta.album_artist = "Album Collective"
        self.assertEqual(tr.display_artist, "Album Collective")
        self.assertEqual(tr.display_label, "Album Collective — Live Title")

        tr.meta.artist = "Lead Artist"
        self.assertEqual(tr.display_artist, "Lead Artist")
        self.assertEqual(tr.display_label, "Lead Artist — Live Title")

        # Full TrackMetadata replacement (as done by hydrate_tracks / discover_async)
        tr.meta = TrackMetadata(title="Discovered Song", artist="Discovered Band")
        self.assertEqual(tr.display_title, "Discovered Song")
        self.assertEqual(tr.display_artist, "Discovered Band")
        self.assertEqual(tr.display_label, "Discovered Band — Discovered Song")

    def test_track_metadata_copy_and_dict_roundtrip(self) -> None:
        orig = TrackMetadata(
            title="Song",
            artist="Band",
            album="LP",
            album_artist="VA",
            genre="Jazz",
            year="2024",
            track_number=2,
            disc_number=1,
            duration_ns=180 * GST_SECOND,
            bitrate=320,
            sample_rate=44100,
            channels=2,
            codec="FLAC",
            has_cover=True,
            cover_mime="image/png",
            mtime=1700000000.5,
            file_size=123456,
            discovered=True,
        )
        cp = orig.copy()
        self.assertEqual(cp, orig)
        self.assertIsNot(cp, orig)
        cp.title = "Changed"
        self.assertEqual(orig.title, "Song")
        self.assertEqual(TrackMetadata.from_dict(orig.to_dict()), orig)

    def test_copy_methods_and_enum_cycles(self) -> None:
        aud = AudioSettings(volume=0.7, eq_bands=[1.0] * EQ_BAND_COUNT)
        aud_cp = aud.copy()
        self.assertEqual(aud_cp, aud)
        aud_cp.eq_bands[0] = -5.0
        self.assertEqual(aud.eq_bands[0], 1.0)

        lp = LoopPoints(10, 20)
        lp_cp = lp.copy()
        self.assertEqual(lp_cp, lp)
        lp_cp.clear()
        self.assertTrue(lp.active)

        st = SleepTimerState(active=True, mode="time", end_monotonic=100.0)
        self.assertEqual(st.copy(), st)
        self.assertEqual(st.remaining_seconds(now=90.0), 10.0)
        self.assertEqual(st.remaining_seconds(now=110.0), 0.0)

        msg = StatusMessage("hi", "ok", 50.0)
        self.assertEqual(msg.copy(), msg)

        self.assertEqual(RepeatMode.OFF.next_mode(), RepeatMode.ALL)
        self.assertEqual(RepeatMode.ALL.next_mode(), RepeatMode.ONE)
        self.assertEqual(RepeatMode.ONE.next_mode(), RepeatMode.OFF)

        self.assertEqual(VisualizerStyle.BARS.next_style(), VisualizerStyle.MIRROR)
        self.assertEqual(VisualizerStyle.MIRROR.next_style(), VisualizerStyle.PEAKS)
        self.assertEqual(VisualizerStyle.PEAKS.next_style(), VisualizerStyle.WAVE)
        self.assertEqual(VisualizerStyle.WAVE.next_style(), VisualizerStyle.OFF)
        self.assertEqual(VisualizerStyle.OFF.next_style(), VisualizerStyle.BARS)

        # Bookmark validation
        with self.assertRaises(ValueError):
            Bookmark.from_dict({"name": "a", "track_path": "/a", "position_ns": True})
        with self.assertRaises(ValueError):
            Bookmark.from_dict({"name": "a", "track_path": "/a", "position_ns": 0, "created_at": float("nan")})


class TestParsersOptimization(unittest.TestCase):
    """Tests for parsers.py hot-path parity and edge cases."""

    def test_format_time_variants(self) -> None:
        self.assertEqual(format_time(None), "--:--")
        self.assertEqual(format_time(-1), "--:--")
        self.assertEqual(format_time(0), "0:00")
        self.assertEqual(format_time(0, show_ms=True), "0:00.000")
        self.assertEqual(format_time(65 * GST_SECOND), "1:05")
        self.assertEqual(format_time(3661 * GST_SECOND), "1:01:01")
        self.assertEqual(format_time(125_345_000_000, show_ms=True), "2:05.345")
        self.assertEqual(format_time(3725_007_000_000, show_ms=True), "1:02:05.007")

    def test_parse_time_and_seek_parity(self) -> None:
        self.assertEqual(parse_time("0"), 0)
        self.assertEqual(parse_time("90"), 90 * GST_SECOND)
        self.assertEqual(parse_time("12.5"), round(12.5 * GST_SECOND))
        self.assertEqual(parse_time("12:30"), 750 * GST_SECOND)
        self.assertEqual(parse_time("1:02:03"), 3723 * GST_SECOND)
        self.assertEqual(parse_time("1:02.5"), round(62.5 * GST_SECOND))
        self.assertEqual(parse_time("1h2m3s500ms"), round(3723.5 * GST_SECOND))
        self.assertEqual(parse_time("500ms"), 500_000_000)

        # Overflow protection
        with self.assertRaises(ValueError):
            parse_time("9" * 400)
        with self.assertRaises(ValueError):
            parse_time("")
        with self.assertRaises(ValueError):
            parse_time("1:2:3:4")

        dur = 200 * GST_SECOND
        self.assertEqual(parse_seek("+30", 60 * GST_SECOND, dur), 90 * GST_SECOND)
        self.assertEqual(parse_seek("-90", 60 * GST_SECOND, dur), 0)
        self.assertEqual(parse_seek("50%", 0, dur), 100 * GST_SECOND)
        self.assertEqual(parse_seek("+10%", 100 * GST_SECOND, dur), 120 * GST_SECOND)
        self.assertEqual(parse_seek("999", 0, dur), dur)
        with self.assertRaises(ValueError):
            parse_seek("50%", 0, None)

    def test_volume_speed_balance_bool_repeat_track_duration(self) -> None:
        self.assertEqual(parse_volume("mute"), (None, True))
        self.assertEqual(parse_volume("unmute"), (None, False))
        self.assertEqual(parse_volume("toggle"), (None, None))
        self.assertEqual(parse_volume("max"), (2.0, False))
        self.assertEqual(parse_volume("75"), (0.75, False))
        self.assertEqual(parse_volume("1.5"), (1.5, False))
        self.assertEqual(parse_volume("+10%", 0.8), (0.9, False))
        self.assertEqual(parse_volume("-0.2", 0.5), (0.3, False))

        self.assertEqual(parse_speed("normal"), 1.0)
        self.assertEqual(parse_speed("1.5x"), 1.5)
        self.assertEqual(parse_speed("150%"), 1.5)
        self.assertEqual(parse_speed("+25%", 1.0), 1.25)
        self.assertEqual(parse_speed("10"), 4.0)

        self.assertEqual(parse_balance("L"), -1.0)
        self.assertEqual(parse_balance("center"), 0.0)
        self.assertEqual(parse_balance("-50%"), -0.5)
        self.assertEqual(parse_balance("+=20%", 0.1), 0.3)

        self.assertIsNone(parse_bool(""))
        self.assertTrue(parse_bool("YES"))
        self.assertFalse(parse_bool("off"))
        with self.assertRaises(ValueError):
            parse_bool("maybe")

        self.assertEqual(parse_repeat("", RepeatMode.OFF), RepeatMode.ALL)
        self.assertEqual(parse_repeat("one", RepeatMode.OFF), RepeatMode.ONE)
        self.assertEqual(parse_count(""), 1)
        self.assertEqual(parse_count("0"), 1)
        self.assertEqual(parse_count("4"), 4)
        self.assertEqual(parse_track_target("first", 3, 10), 0)
        self.assertEqual(parse_track_target("$", 3, 10), 9)
        self.assertEqual(parse_track_target("+2", 3, 10), 5)
        self.assertEqual(parse_track_target("1", 3, 10), 0)

        self.assertEqual(parse_duration_spec("15"), 900.0)
        self.assertEqual(parse_duration_spec("1:30"), 90.0)
        self.assertEqual(parse_duration_spec("1h30m"), 5400.0)
        self.assertEqual(parse_duration_spec("2m30s"), 150.0)
        with self.assertRaises(ValueError):
            parse_duration_spec("0")

    def test_parse_eq_band_spec_matches_log2_reference(self) -> None:
        self.assertEqual(parse_eq_band_spec(["0", "+3.5dB"]), (0, 3.5))
        self.assertEqual(parse_eq_band_spec(["b9", "-30"]), (9, -24.0))
        self.assertEqual(parse_eq_band_spec(["band4", "15"]), (4, 12.0))
        for freq_str, freq_hz in [
            ("20Hz", 20.0),
            ("30", 30.0),
            ("60Hz", 60.0),
            ("250Hz", 250.0),
            ("1k", 1000.0),
            ("1.9kHz", 1900.0),
            ("4k", 4000.0),
            ("8k", 8000.0),
            ("16k", 16000.0),
            ("24kHz", 24000.0),
        ]:
            got_idx, got_gain = parse_eq_band_spec([freq_str, "+2"])
            expected_idx = min(
                range(EQ_BAND_COUNT),
                key=lambda i: abs(math.log2(freq_hz / EQ_BAND_FREQS[i])),
            )
            self.assertEqual(got_idx, expected_idx, msg=f"mismatch at {freq_str}")
            self.assertEqual(got_gain, 2.0)

    def test_formatters_parity(self) -> None:
        self.assertEqual(format_bitrate(None), "")
        self.assertEqual(format_bitrate(0), "")
        self.assertEqual(format_bitrate(320), "320 kbps")

        self.assertEqual(format_sample_rate(None), "")
        self.assertEqual(format_sample_rate(44100), "44.1 kHz")
        self.assertEqual(format_sample_rate(48000), "48 kHz")
        self.assertEqual(format_sample_rate(22050), "22.05 kHz")
        self.assertEqual(format_sample_rate(500), "500 Hz")
        self.assertEqual(format_sample_rate(12345), "12.35 kHz")

        self.assertEqual(format_filesize(-5), "0 B")
        self.assertEqual(format_filesize(512), "512 B")
        self.assertEqual(format_filesize(1024), "1.0 KB")
        self.assertEqual(format_filesize(int(1024 * 1023.96)), "1.0 MB")
        self.assertEqual(format_filesize(5 * 1024 * 1024), "5.0 MB")
        self.assertEqual(format_filesize(2 * 1024**3), "2.0 GB")
        self.assertEqual(format_filesize(3 * 1024**4), "3.0 TB")


if __name__ == "__main__":
    unittest.main()
