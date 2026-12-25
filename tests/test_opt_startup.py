"""Focused regression and startup-performance tests for mp3play package and launcher."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB_DIR = REPO_ROOT / "lib"
BIN_MP3PLAY = REPO_ROOT / "bin" / "mp3play"

EXPECTED_ALL = [
    "__version__",
    "__app_name__",
    "EQ_BAND_COUNT",
    "EQ_BAND_FREQS",
    "EQ_BAND_LABELS",
    "EQ_MIN_DB",
    "EQ_MAX_DB",
    "DEFAULT_SUPPORTED_EXTS",
    "RepeatMode",
    "PlayerMode",
    "ViewMode",
    "VisualizerStyle",
    "PlaybackStatus",
    "SortKey",
    "TrackMetadata",
    "Track",
    "LoopPoints",
    "Bookmark",
    "EqPreset",
    "BUILTIN_EQ_PRESETS",
    "AudioSettings",
    "SleepTimerState",
    "StatusMessage",
    "AppConfig",
    "PlayerSnapshot",
]

FORBIDDEN_EAGER_MODULES = (
    "mp3play.models",
    "mp3play.cli",
    "mp3play.app",
    "mp3play.ui",
    "mp3play.audio",
    "mp3play.themes",
    "dataclasses",
    "inspect",
    "typing",
    "enum",
    "re",
    "pathlib",
    "numpy",
    "PIL",
    "rich",
    "gi",
    "mutagen",
    "yt_dlp",
)


def _clean_env(*, with_pythonpath: bool = True) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if with_pythonpath:
        env["PYTHONPATH"] = str(LIB_DIR)
    else:
        env.pop("PYTHONPATH", None)
    return env


def _run_py(code: str, *, with_pythonpath: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_env(with_pythonpath=with_pythonpath),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


class TestLazyPackageImport(unittest.TestCase):
    """Verify PEP 562 lazy re-exports and minimal startup footprint in mp3play/__init__.py."""

    def test_import_mp3play_loads_only_package_module(self) -> None:
        code = (
            "import json, sys\n"
            "before = set(sys.modules)\n"
            "import mp3play\n"
            "after = set(sys.modules)\n"
            "new_mods = sorted(after - before)\n"
            "# Metadata, __all__, dir(), and failed lookups must stay lazy\n"
            "_ = mp3play.__version__, mp3play.__app_name__, mp3play.__all__, dir(mp3play)\n"
            "assert not hasattr(mp3play, '_definitely_missing_attr')\n"
            "assert getattr(mp3play, '_definitely_missing_attr', 'fallback') == 'fallback'\n"
            "after_meta = sorted(set(sys.modules) - before)\n"
            "print(json.dumps({'new_mods': new_mods, 'after_meta': after_meta}))\n"
        )
        res = _run_py(code)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        import json

        payload = json.loads(res.stdout)
        self.assertEqual(payload["new_mods"], ["mp3play"])
        self.assertEqual(payload["after_meta"], ["mp3play"])
        for forbidden in FORBIDDEN_EAGER_MODULES:
            self.assertNotIn(forbidden, payload["after_meta"])

    def test_dir_and_all_match_expected_exports_without_importing_models(self) -> None:
        code = (
            "import json, sys\n"
            "import mp3play\n"
            "d = dir(mp3play)\n"
            "models_loaded = 'mp3play.models' in sys.modules\n"
            "print(json.dumps({'all': mp3play.__all__, 'dir': d, 'models_loaded': models_loaded, "
            "'version': mp3play.__version__, 'app_name': mp3play.__app_name__}))\n"
        )
        res = _run_py(code)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        import json

        payload = json.loads(res.stdout)
        self.assertEqual(payload["all"], EXPECTED_ALL)
        self.assertEqual(payload["version"], "2.1.0")
        self.assertEqual(payload["app_name"], "mp3play")
        self.assertFalse(payload["models_loaded"])
        self.assertEqual(payload["dir"], sorted(payload["dir"]))
        for name in EXPECTED_ALL:
            self.assertIn(name, payload["dir"])

    def test_lazy_attribute_resolution_identity_and_caching(self) -> None:
        code = (
            "import sys\n"
            "import mp3play\n"
            "assert 'Track' not in mp3play.__dict__\n"
            "assert 'mp3play.models' not in sys.modules\n"
            "tr = mp3play.Track\n"
            "assert 'mp3play.models' in sys.modules\n"
            "assert 'Track' in mp3play.__dict__\n"
            "import mp3play.models as m\n"
            "assert tr is m.Track\n"
            "for name in mp3play.__all__:\n"
            "    if name in ('__version__', '__app_name__'):\n"
            "        continue\n"
            "    val = getattr(mp3play, name)\n"
            "    assert val is getattr(m, name), f'mismatch for {name}'\n"
            "    assert name in mp3play.__dict__, f'not cached: {name}'\n"
            "print('OK')\n"
        )
        res = _run_py(code)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "OK")

    def test_from_import_and_star_import_compatibility(self) -> None:
        code = (
            "from mp3play import (\n"
            "    __version__, __app_name__, EQ_BAND_COUNT, BUILTIN_EQ_PRESETS,\n"
            "    RepeatMode, Track, PlayerSnapshot,\n"
            ")\n"
            "import mp3play.models as m\n"
            "assert __version__ == '2.1.0'\n"
            "assert __app_name__ == 'mp3play'\n"
            "assert EQ_BAND_COUNT == 10\n"
            "assert BUILTIN_EQ_PRESETS is m.BUILTIN_EQ_PRESETS\n"
            "assert RepeatMode is m.RepeatMode\n"
            "assert Track is m.Track\n"
            "assert PlayerSnapshot is m.PlayerSnapshot\n"
            "ns = {}\n"
            "exec('from mp3play import *', ns)\n"
            "import mp3play\n"
            "for name in mp3play.__all__:\n"
            "    assert name in ns, f'star import missing {name}'\n"
            "print('OK')\n"
        )
        res = _run_py(code)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "OK")

    def test_missing_attribute_raises_proper_errors(self) -> None:
        code = (
            "import sys, mp3play\n"
            "try:\n"
            "    _ = mp3play.not_a_real_symbol\n"
            "except AttributeError as exc:\n"
            "    assert 'mp3play' in str(exc) and 'not_a_real_symbol' in str(exc)\n"
            "else:\n"
            "    raise AssertionError('expected AttributeError')\n"
            "try:\n"
            "    from mp3play import not_a_real_symbol\n"
            "except ImportError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('expected ImportError')\n"
            "assert 'mp3play.models' not in sys.modules\n"
            "print('OK')\n"
        )
        res = _run_py(code)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "OK")

    def test_mock_patch_compatibility(self) -> None:
        import mp3play
        import mp3play.models as models

        sentinel = object()
        with mock.patch("mp3play.Track", sentinel):
            self.assertIs(mp3play.Track, sentinel)
        self.assertIs(mp3play.Track, models.Track)

    def test_concurrent_lazy_access_thread_safety(self) -> None:
        code = (
            "from concurrent.futures import ThreadPoolExecutor\n"
            "import mp3play\n"
            "names = [n for n in mp3play.__all__ if not n.startswith('__')]\n"
            "def fetch(i):\n"
            "    return getattr(mp3play, names[i % len(names)])\n"
            "with ThreadPoolExecutor(max_workers=8) as pool:\n"
            "    results = list(pool.map(fetch, range(64)))\n"
            "import mp3play.models as m\n"
            "for i, val in enumerate(results):\n"
            "    assert val is getattr(m, names[i % len(names)])\n"
            "print('OK')\n"
        )
        res = _run_py(code)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "OK")

    def test_import_mp3play_speed_budget(self) -> None:
        code = (
            "import time\n"
            "t0 = time.perf_counter()\n"
            "import mp3play\n"
            "print((time.perf_counter() - t0) * 1000.0)\n"
        )
        samples: list[float] = []
        for _ in range(5):
            res = _run_py(code)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            samples.append(float(res.stdout.strip()))
        median_ms = statistics.median(samples)
        # Lazy import typically takes ~2ms; generous 30ms ceiling catches eager-import regressions.
        self.assertLess(
            median_ms,
            30.0,
            msg=f"import mp3play median={median_ms:.2f}ms (samples={samples})",
        )


class TestLauncherStartup(unittest.TestCase):
    """Verify bin/mp3play startup path, --version fast path, and edge-case passthrough."""

    def test_launcher_executable_and_version_fast_path_skips_heavy_imports(self) -> None:
        self.assertTrue(BIN_MP3PLAY.is_file())
        self.assertTrue(os.access(BIN_MP3PLAY, os.X_OK))

        res = subprocess.run(
            [sys.executable, "-X", "importtime", str(BIN_MP3PLAY), "--version"],
            env=_clean_env(with_pythonpath=False),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "mp3play 2.1.0")

        imported = {
            line.rsplit("|", 1)[-1].strip()
            for line in res.stderr.splitlines()
            if line.startswith("import time:") and "|" in line
        }
        self.assertIn("mp3play", imported)
        for forbidden in (
            "pathlib",
            "argparse",
            "mp3play.cli",
            "mp3play.models",
            "mp3play.ui",
            "rich",
            "gi",
            "numpy",
            "PIL",
        ):
            self.assertNotIn(
                forbidden,
                imported,
                msg=f"bin/mp3play --version unexpectedly imported {forbidden}",
            )

    def test_launcher_non_exact_version_args_fall_through_to_cli(self) -> None:
        env = _clean_env(with_pythonpath=False)

        # --version combined with --help must show argparse help
        res_help = subprocess.run(
            [str(BIN_MP3PLAY), "--version", "--help"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(res_help.returncode, 0, msg=res_help.stderr)
        self.assertIn("usage:", res_help.stdout.lower())

        # --version combined with an invalid flag must fail via argparse
        res_bad = subprocess.run(
            [str(BIN_MP3PLAY), "--version", "--definitely-not-a-flag"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(res_bad.returncode, 2)
        self.assertIn("unrecognized arguments", res_bad.stderr)

        # '-- --version' passes '--version' as a positional path, not the flag
        res_dash = subprocess.run(
            [str(BIN_MP3PLAY), "--", "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertNotEqual(res_dash.returncode, 0)
        self.assertIn("no audio files found", res_dash.stderr)

    def test_launcher_works_through_symlink_without_pythonpath(self) -> None:
        env = _clean_env(with_pythonpath=False)
        with tempfile.TemporaryDirectory(prefix="mp3play_symlink_") as tmp:
            link_path = Path(tmp) / "mp3play-link"
            os.symlink(BIN_MP3PLAY, link_path)

            res = subprocess.run(
                [str(link_path), "--version"],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(res.stdout.strip(), "mp3play 2.1.0")

    def test_launcher_main_forwards_explicit_arguments(self) -> None:
        loader = importlib.machinery.SourceFileLoader("mp3play_launcher_test", str(BIN_MP3PLAY))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)

        out = io.StringIO()
        err = io.StringIO()
        rc = mod.main(["--version"], stream=out, stderr=err)
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue().strip(), "mp3play 2.1.0")
        self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
