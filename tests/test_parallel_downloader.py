"""Tests and benchmarks for parallel downloading, thread safety, yt-dlp Python
API fast path, single-pass ffmpeg, SpotifyResolver concurrency, and CLI/TUI wiring.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.server
import io
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import gi

gi.require_version("GLib", "2.0")
from gi.repository import GLib  # noqa: E402
from PIL import Image

from mp3play.app import MP3PlayApp
from mp3play.cli import _CliDownloadProgressDisplay, main as cli_main
from mp3play.commands import create_default_registry
from mp3play.config import ConfigManager, XdgPaths
from mp3play.downloader import (
    DownloadCancelledError,
    DownloadError,
    DownloadProgress,
    SearchCandidate,
    TrackDownloader,
    _TrackProgressTracker,
)
from mp3play.library import SongLibrary
from mp3play.metadata import MetadataExtractor
from mp3play.models import (
    ActiveDownloadItem,
    AppConfig,
    DEFAULT_DOWNLOAD_WORKERS,
    ImportProgress,
    MAX_DOWNLOAD_WORKERS,
    PlayerMode,
    PlayerSnapshot,
    ViewMode,
)
from mp3play.songkey import song_key
from mp3play.spotify import (
    SpotifyCancelledError,
    SpotifyResolver,
    SpotifyTrack,
)
from mp3play.spotify_import import (
    ImportEntry,
    ImportResult,
    SpotifyImportCancelled,
    SpotifyImporter,
    build_importer,
)
from mp3play.themes import ColorCapability, cell_width, strip_ansi
from mp3play.ui import TerminalRenderer
from tests.conftest_helpers import create_test_audio


def _ffprobe_tags(path: str | Path) -> dict[str, str]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res.stdout)
    tags = dict((info.get("format") or {}).get("tags") or {})
    for stream in info.get("streams") or []:
        for k, v in (stream.get("tags") or {}).items():
            tags.setdefault(k, v)
    return {k.lower(): str(v) for k, v in tags.items()}


class _MapResolver:
    """Deterministic multi-URL resolver for importer tests."""

    def __init__(self, mapping: dict[str, list[SpotifyTrack]]) -> None:
        self.mapping = mapping
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def resolve(self, url: str, *, progress_cb=None, cancel_cb=None) -> list[SpotifyTrack]:
        if cancel_cb is not None and cancel_cb():
            raise SpotifyCancelledError("cancelled")
        with self._lock:
            self.calls.append(url)
        return list(self.mapping[url])


class _LatencyDownloader:
    """Thread-safe fake downloader tracking active concurrency and per-track delays."""

    def __init__(
        self,
        music_dir: Path,
        *,
        delays: dict[str, float] | None = None,
        default_delay: float = 0.06,
        fail_ids: set[str] | None = None,
    ) -> None:
        self.music_dir = music_dir
        self.delays = delays or {}
        self.default_delay = default_delay
        self.fail_ids = fail_ids or set()
        self._lock = threading.Lock()
        self.active = 0
        self.peak_active = 0
        self.calls: list[str] = []
        self.closed = False

    def download(
        self,
        track: SpotifyTrack,
        *,
        progress_cb=None,
        cancel_cb=None,
    ) -> str:
        if cancel_cb is not None and cancel_cb():
            raise DownloadCancelledError("cancelled")
        with self._lock:
            self.calls.append(track.spotify_id)
            self.active += 1
            if self.active > self.peak_active:
                self.peak_active = self.active
        try:
            delay = self.delays.get(track.spotify_id, self.default_delay)
            deadline = time.monotonic() + delay
            while True:
                if cancel_cb is not None and cancel_cb():
                    raise DownloadCancelledError("cancelled")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                time.sleep(min(0.01, rem))
            if progress_cb is not None:
                progress_cb(f"finished {track.title}")
            if track.spotify_id in self.fail_ids:
                raise DownloadError(f"forced failure for {track.spotify_id}")
            out = self.music_dir / f"{track.artist} - {track.title}.mp3"
            out.write_bytes(f"audio-{track.spotify_id}".encode("utf-8"))
            return str(out)
        finally:
            with self._lock:
                self.active -= 1

    def close(self) -> None:
        self.closed = True


class TestParallelImportSpeedupAndOrder(unittest.TestCase):
    def test_parallel_speedup_and_bounded_concurrency(self) -> None:
        """max_workers=4 runs substantially faster than max_workers=1 with bounded concurrency."""
        tracks = [
            SpotifyTrack(f"id{i}", f"Track {i}", (f"Artist {i}",))
            for i in range(8)
        ]
        url = "https://open.spotify.com/playlist/SPEED8"

        with tempfile.TemporaryDirectory() as td:
            dir_seq = Path(td) / "seq"
            dir_par = Path(td) / "par"
            dir_seq.mkdir()
            dir_par.mkdir()

            dl_seq = _LatencyDownloader(dir_seq, default_delay=0.06)
            imp_seq = SpotifyImporter(
                dir_seq,
                resolver=_MapResolver({url: tracks}),  # type: ignore[arg-type]
                downloader=dl_seq,  # type: ignore[arg-type]
                cache_path=Path(td) / "seq.sqlite3",
                max_workers=1,
            )
            t0 = time.monotonic()
            res_seq = imp_seq.import_url(url)
            seq_elapsed = time.monotonic() - t0

            dl_par = _LatencyDownloader(dir_par, default_delay=0.06)
            imp_par = SpotifyImporter(
                dir_par,
                resolver=_MapResolver({url: tracks}),  # type: ignore[arg-type]
                downloader=dl_par,  # type: ignore[arg-type]
                cache_path=Path(td) / "par.sqlite3",
                max_workers=4,
            )
            t1 = time.monotonic()
            res_par = imp_par.import_url(url)
            par_elapsed = time.monotonic() - t1

            self.assertEqual(res_seq.downloaded, 8)
            self.assertEqual(res_par.downloaded, 8)
            self.assertEqual(dl_seq.peak_active, 1)
            self.assertGreaterEqual(dl_par.peak_active, 2)
            self.assertLessEqual(dl_par.peak_active, 4)
            # 4 workers over 8 uniform tasks should achieve >1.8x real speedup.
            self.assertLess(
                par_elapsed,
                seq_elapsed * 0.55,
                msg=f"expected clear parallel speedup: par={par_elapsed:.3f}s vs seq={seq_elapsed:.3f}s",
            )

    def test_out_of_order_completion_preserves_exact_order_and_dedup(self) -> None:
        """Out-of-order workers still yield exact Spotify order and deduplicate repeats."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            existing_file = create_test_audio(
                root / "local-hit.mp3",
                duration_secs=1.0,
                tags={"title": "Existing Song (Remastered)", "artist": "Art 0"},
            )
            entries = [
                SpotifyTrack("t0", "Existing Song", ("Art 0",)),
                SpotifyTrack("t1", "Slow First", ("Art 1",)),
                SpotifyTrack("t2", "Medium Second", ("Art 2",)),
                SpotifyTrack("t3", "Fast Third", ("Art 3",)),
                SpotifyTrack("t1", "Slow First", ("Art 1",)),  # duplicate in same playlist
                SpotifyTrack("t4", "Fastest Fourth", ("Art 4",)),
            ]
            # Reverse delays so t4/t3 finish well before t1.
            delays = {"t1": 0.12, "t2": 0.08, "t3": 0.03, "t4": 0.01}
            dl = _LatencyDownloader(root, delays=delays)
            url = "https://open.spotify.com/playlist/ORDER"
            importer = SpotifyImporter(
                root,
                resolver=_MapResolver({url: entries}),  # type: ignore[arg-type]
                downloader=dl,  # type: ignore[arg-type]
                cache_path=Path(td) / "lib.sqlite3",
                max_workers=4,
            )
            res = importer.import_url(url)

            self.assertEqual(res.requested, 6)
            self.assertEqual(res.downloaded, 4)
            self.assertEqual(res.existing, 2)
            self.assertEqual(sorted(dl.calls), ["t1", "t2", "t3", "t4"])
            self.assertEqual(len(dl.calls), 4)
            self.assertEqual(
                [item.status for item in res.items],
                ["existing", "downloaded", "downloaded", "downloaded", "existing", "downloaded"],
            )
            self.assertEqual(
                res.paths,
                [
                    str(existing_file.resolve()),
                    str((root / "Art 1 - Slow First.mp3").resolve()),
                    str((root / "Art 2 - Medium Second.mp3").resolve()),
                    str((root / "Art 3 - Fast Third.mp3").resolve()),
                    str((root / "Art 1 - Slow First.mp3").resolve()),
                    str((root / "Art 4 - Fastest Fourth.mp3").resolve()),
                ],
            )

    def test_import_urls_single_scan_cross_url_dedup_and_error_isolation(self) -> None:
        """import_urls scans library once, deduplicates across URLs, and isolates errors."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            u1 = "https://open.spotify.com/playlist/U1"
            u2 = "https://open.spotify.com/playlist/U2"
            u3 = "https://open.spotify.com/track/U3"
            mapping = {
                u1: [
                    SpotifyTrack("s1", "Shared Track", ("Band",)),
                    SpotifyTrack("bad", "Broken Track", ("Band",)),
                ],
                u2: [
                    SpotifyTrack("s1", "Shared Track", ("Band",)),
                    SpotifyTrack("s2", "Second Track", ("Band",)),
                ],
                u3: [
                    SpotifyTrack("s3", "Third Track", ("Band",)),
                ],
            }
            lib = SongLibrary(root, cache_path=Path(td) / "lib.sqlite3")
            dl = _LatencyDownloader(root, default_delay=0.02, fail_ids={"bad"})
            with mock.patch.object(lib, "scan", wraps=lib.scan) as spy_scan:
                with SpotifyImporter(
                    root,
                    resolver=_MapResolver(mapping),  # type: ignore[arg-type]
                    downloader=dl,  # type: ignore[arg-type]
                    library=lib,
                    max_workers=4,
                ) as importer:
                    results = importer.import_urls([u1, u2, u3])
            self.assertTrue(dl.closed)
            self.assertEqual(spy_scan.call_count, 1)
            self.assertEqual(len(results), 3)
            # Shared track downloaded once across u1 and u2.
            self.assertEqual(dl.calls.count("s1"), 1)
            self.assertEqual(results[0].downloaded, 1)
            self.assertEqual(len(results[0].failures), 1)
            self.assertEqual(results[0].failures[0].track.spotify_id, "bad")
            self.assertEqual(results[1].existing, 1)
            self.assertEqual(results[1].downloaded, 1)
            self.assertEqual(
                [item.status for item in results[1].items],
                ["existing", "downloaded"],
            )
            self.assertEqual(results[2].downloaded, 1)
            self.assertEqual(
                results[2].paths, [str((root / "Band - Third Track.mp3").resolve())]
            )

    def test_progress_callbacks_are_strictly_serialized(self) -> None:
        """Concurrent worker progress updates never interleave/re-enter progress_cb."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            tracks = [
                SpotifyTrack(f"p{i}", f"Prog {i}", ("Act",))
                for i in range(6)
            ]
            url = "https://open.spotify.com/playlist/PROG"
            in_cb = threading.Lock()
            overlaps = [0]
            messages: list[str] = []

            def strict_progress(msg: str) -> None:
                if not in_cb.acquire(blocking=False):
                    overlaps[0] += 1
                    return
                try:
                    messages.append(msg)
                    time.sleep(0.003)
                finally:
                    in_cb.release()

            importer = SpotifyImporter(
                root,
                resolver=_MapResolver({url: tracks}),  # type: ignore[arg-type]
                downloader=_LatencyDownloader(root, default_delay=0.02),  # type: ignore[arg-type]
                cache_path=Path(td) / "lib.sqlite3",
                max_workers=4,
            )
            importer.import_url(url, progress_cb=strict_progress)
            self.assertEqual(overlaps[0], 0, "progress_cb was entered concurrently")
            self.assertTrue(
                any("active):" in m for m in messages),
                msg=f"expected active-concurrency progress update in {messages}",
            )


class TestThreadSafetyAndLibraryStress(unittest.TestCase):
    def test_concurrent_filename_collision_atomic_placement_no_overwrites(self) -> None:
        """8 threads racing on identical sanitized names create 8 distinct files, 0 overwrites."""
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            barrier = threading.Barrier(8)

            def runner(cmd, _timeout):
                if "--dump-single-json" in cmd:
                    q = cmd[-1]
                    return SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps(
                            {
                                "entries": [
                                    {
                                        "id": f"v-{abs(hash(q)) % 9999}",
                                        "title": "Artist - Collision Song",
                                        "channel": "Artist",
                                        "duration": 120,
                                    }
                                ]
                            }
                        ),
                        stderr="",
                    )
                if cmd[0] == "/fake/ffmpeg":
                    comment = [a for a in cmd if a.startswith("comment=")][0]
                    Path(cmd[-1]).write_bytes(comment.encode("utf-8"))
                    barrier.wait(timeout=5.0)
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                out_tpl = cmd[cmd.index("-o") + 1]
                Path(out_tpl.replace("%(ext)s", "mp3")).write_bytes(b"raw")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with TrackDownloader(
                music,
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner,
                use_python_api=False,
            ) as dl:
                # Characters stripped by _safe_component make all 8 share the same stem
                # while keeping distinct song_key hashes.
                tracks = [
                    SpotifyTrack(f"c{i}", f"Collision Song{'?' * (i + 1)}", ("Artist",), duration_ms=120_000)
                    for i in range(8)
                ]
                with ThreadPoolExecutor(max_workers=8) as pool:
                    paths = list(pool.map(dl.download, tracks))

            self.assertEqual(len(set(paths)), 8, f"duplicate destination path allocated: {paths}")
            for p in paths:
                self.assertTrue(Path(p).is_file())
            # Zero leftover .mp3play-* tempdirs.
            self.assertEqual(list(music.glob(".mp3play-*")), [])

    def test_song_library_concurrent_register_file_wal_and_batch_register_files(self) -> None:
        """Concurrent register_file writes under SQLite WAL persist 100% of rows; batch works."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            cache = Path(td) / "library.sqlite3"
            lib = SongLibrary(root, cache_path=cache)

            items: list[tuple[Path, str, str]] = []
            for i in range(40):
                p = root / f"Artist {i} - Track {i}.mp3"
                p.write_bytes(f"mp3-{i}".encode("utf-8"))
                items.append((p, f"Track {i}", f"Artist {i}"))

            barrier = threading.Barrier(10)

            def _worker(chunk: list[tuple[Path, str, str]]) -> None:
                barrier.wait(timeout=5.0)
                for path, title, artist in chunk:
                    lib.register_file(path, title, artist)

            chunks = [items[i::10] for i in range(10)]
            with ThreadPoolExecutor(max_workers=10) as pool:
                futs = [pool.submit(_worker, c) for c in chunks]
                for f in futs:
                    f.result()

            # Verify SQLite persisted every single row in WAL mode.
            fresh = SongLibrary(root, cache_path=cache)
            rows = fresh._load_cache_rows()
            self.assertEqual(len(rows), 40)
            for p, title, artist in items:
                self.assertIn(str(p.resolve()), rows)
                self.assertEqual(lib.lookup(title, artist), str(p.resolve()))

            # Batch register_files accepts both (path, title, artist) and bare paths.
            p_tuple = root / "Batch Artist - Batch One.mp3"
            p_tuple.write_bytes(b"b1")
            p_bare = create_test_audio(
                root / "BatchBare.mp3",
                duration_secs=1.0,
                tags={"title": "Batch Two", "artist": "Batch Artist"},
            )
            keys = lib.register_files([(p_tuple, "Batch One", "Batch Artist"), p_bare])
            self.assertEqual(
                keys,
                [song_key("Batch One", "Batch Artist"), song_key("Batch Two", "Batch Artist")],
            )
            self.assertEqual(lib.lookup("Batch One", "Batch Artist"), str(p_tuple.resolve()))
            self.assertEqual(lib.lookup("Batch Two", "Batch Artist"), str(p_bare.resolve()))


class TestConcurrentCancellationAndCleanup(unittest.TestCase):
    def test_mid_batch_cancel_skips_queued_preserves_completed_and_cleans_tempdirs(self) -> None:
        """Cancelling mid-batch stops queued work, keeps completed track in library, cleans up."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            tracks = [
                SpotifyTrack(f"k{i}", f"CancelTrack {i}", ("Act",))
                for i in range(10)
            ]
            url = "https://open.spotify.com/playlist/CANCEL10"
            cancel_flag = threading.Event()
            started: list[str] = []
            started_lock = threading.Lock()
            first_done = threading.Event()

            class _SlowCancellableDownloader:
                def download(self, track: SpotifyTrack, *, progress_cb=None, cancel_cb=None) -> str:
                    with started_lock:
                        started.append(track.spotify_id)
                    tempdir = tempfile.mkdtemp(prefix=".mp3play-", dir=str(root))
                    try:
                        if track.spotify_id == "k0":
                            out = root / f"{track.artist} - {track.title}.mp3"
                            out.write_bytes(b"completed-track-0")
                            first_done.set()
                            return str(out)
                        # Wait until k0 finishes, then trigger cancel while active.
                        first_done.wait(timeout=2.0)
                        cancel_flag.set()
                        deadline = time.monotonic() + 2.0
                        while time.monotonic() < deadline:
                            if cancel_cb is not None and cancel_cb():
                                raise DownloadCancelledError("cancelled")
                            time.sleep(0.01)
                        raise AssertionError("cancel_cb never fired")
                    finally:
                        shutil.rmtree(tempdir, ignore_errors=True)

            lib = SongLibrary(root, cache_path=Path(td) / "lib.sqlite3")
            importer = SpotifyImporter(
                root,
                resolver=_MapResolver({url: tracks}),  # type: ignore[arg-type]
                downloader=_SlowCancellableDownloader(),  # type: ignore[arg-type]
                library=lib,
                max_workers=3,
            )
            t0 = time.monotonic()
            with self.assertRaises(SpotifyImportCancelled):
                importer.import_url(url, cancel_cb=cancel_flag.is_set)
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 2.0)
            # Rolling window of 3 means later queued tracks never started.
            self.assertLess(len(started), 10)
            # Track k0 completed before cancel and must stay registered in library.
            self.assertEqual(
                lib.lookup("CancelTrack 0", "Act"),
                str((root / "Act - CancelTrack 0.mp3").resolve()),
            )
            self.assertEqual(list(root.glob(".mp3play-*")), [])

    def test_multi_worker_real_popen_cancel_kills_process_groups(self) -> None:
        """Cancelling 3 concurrent Popen workers kills both parents and grandchild processes."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cancel_event = threading.Event()
            pid_files = [root / f"child_{i}.pid" for i in range(3)]
            errors: list[BaseException] = []

            def _run_worker(i: int) -> None:
                dl = TrackDownloader(root, yt_dlp_cmd=["yt-dlp"], ffmpeg_bin="/usr/bin/ffmpeg")
                script = (
                    "import pathlib, subprocess; "
                    "p = subprocess.Popen(['sleep', '30']); "
                    f"pathlib.Path({str(pid_files[i])!r}).write_text(str(p.pid)); "
                    "p.wait()"
                )
                try:
                    dl._run(
                        [sys.executable, "-c", script],
                        15.0,
                        cancel_cb=cancel_event.is_set,
                    )
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    dl.close()

            t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = [pool.submit(_run_worker, i) for i in range(3)]
                # Wait until all 3 grandchild PIDs are spawned, then trigger cancel.
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not all(p.is_file() for p in pid_files):
                    time.sleep(0.02)
                self.assertTrue(all(p.is_file() for p in pid_files), "children did not start")
                cancel_event.set()
                for f in futs:
                    f.result()
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 3.0)
            self.assertEqual(len(errors), 3)
            self.assertTrue(all(isinstance(e, DownloadCancelledError) for e in errors))
            # Verify no grandchild `sleep` processes survived.
            time.sleep(0.08)
            for pf in pid_files:
                pid = int(pf.read_text().strip())
                alive = True
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    alive = False
                self.assertFalse(alive, f"orphaned grandchild process {pid} still alive")


class TestDownloaderOptimizations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        cls._root = Path(cls._td.name)
        cls._srv_dir = cls._root / "srv"
        cls._srv_dir.mkdir()
        Image.new("RGB", (24, 24), (20, 120, 220)).save(cls._srv_dir / "cover.jpg", "JPEG")
        for fname, args in (
            ("sample.webm", ["-c:a", "libopus", "-b:a", "96k"]),
            ("sample.m4a", ["-c:a", "aac", "-b:a", "96k"]),
            ("sample.mp3", ["-c:a", "libmp3lame", "-b:a", "128k"]),
            ("sample.flac", ["-c:a", "flac"]),
        ):
            res = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=0.6",
                    *args,
                    str(cls._srv_dir / fname),
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"failed to create fixture {fname}: {res.stderr}")
        # Larger file (~1.5 MB) to trigger mid-transfer progress_hook cancellation.
        (cls._srv_dir / "large.m4a").write_bytes(
            (cls._srv_dir / "sample.m4a").read_bytes() + b"\x00" * (1536 * 1024)
        )

        srv_dir_str = str(cls._srv_dir)

        class _QuietHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=srv_dir_str, **kw)

            def log_message(self, *a):
                return

        class _ReusableTCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

            def handle_error(self, request, client_address) -> None:
                # Mid-transfer cancellation intentionally resets the client socket.
                return

        cls._httpd = _ReusableTCPServer(("127.0.0.1", 0), _QuietHandler)
        port = cls._httpd.server_address[1]
        cls._base_url = f"http://127.0.0.1:{port}"
        cls._srv_thread = threading.Thread(target=cls._httpd.serve_forever, daemon=True)
        cls._srv_thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._httpd.shutdown()
        cls._httpd.server_close()
        cls._td.cleanup()

    def test_python_api_real_single_pass_ffmpeg_tags_cover_and_thread_reuse(self) -> None:
        """Real yt_dlp.YoutubeDL + single-pass ffmpeg converts/remuxes, tags, embeds cover, reuses instances."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ext = MetadataExtractor()
            for fmt, src_name in (
                ("mp3", "sample.webm"),
                ("m4a", "sample.m4a"),
                ("opus", "sample.webm"),
                ("flac", "sample.flac"),
            ):
                out_dir = root / f"dir_{fmt}"
                out_dir.mkdir()
                with TrackDownloader(
                    out_dir, audio_format=fmt, audio_quality="192", use_python_api=True
                ) as dl:
                    tr = SpotifyTrack(
                        f"s_{fmt}",
                        f"Title {fmt}",
                        ("Real Artist",),
                        album="Real Album",
                        duration_ms=600,
                        cover_url=f"{self._base_url}/cover.jpg",
                    )
                    cand = SearchCandidate(
                        url=f"{self._base_url}/{src_name}",
                        title=tr.title,
                        uploader="Real Artist",
                        duration_secs=0.6,
                    )
                    work_td = tempfile.mkdtemp(prefix=".mp3play-", dir=str(out_dir))
                    try:
                        final = dl._download_candidate(
                            tr, cand, work_td, song_key(tr.title, tr.artist)
                        )
                    finally:
                        shutil.rmtree(work_td, ignore_errors=True)

                    self.assertTrue(Path(final).is_file())
                    self.assertTrue(final.endswith("." + fmt))
                    tags = _ffprobe_tags(final)
                    self.assertEqual(tags.get("title"), tr.title)
                    self.assertEqual(tags.get("artist"), tr.artist)
                    self.assertEqual(tags.get("album"), tr.album)
                    self.assertEqual(tags.get("comment"), song_key(tr.title, tr.artist))
                    if fmt in ("mp3", "opus", "flac"):
                        meta = ext.extract(final, allow_gstreamer=False)
                        self.assertTrue(meta.has_cover, msg=f"missing cover in {fmt}")
                        cov_bytes, cov_mime = ext.extract_cover_fast(final)
                        self.assertTrue(cov_bytes, msg=f"empty cover bytes in {fmt}")
                        self.assertEqual(cov_mime, "image/jpeg")
                    elif fmt == "m4a":
                        meta_m4a, (cov_bytes, _cov_mime) = ext.discover_sync(
                            final, extract_cover=True
                        )
                        self.assertIsNotNone(meta_m4a)
                        self.assertTrue(meta_m4a.has_cover)
                        self.assertTrue(cov_bytes)

            # Verify per-thread YoutubeDL reuse across 4 downloads on 2 workers + close().
            reuse_dir = root / "reuse"
            reuse_dir.mkdir()
            dl = TrackDownloader(reuse_dir, audio_format="m4a", use_python_api=True)
            try:
                def _run_one(i: int) -> tuple[str, int]:
                    tr = SpotifyTrack(f"r{i}", f"Reuse {i}", ("Art",), duration_ms=600)
                    cand = SearchCandidate(
                        url=f"{self._base_url}/sample.m4a", title=tr.title, duration_secs=0.6
                    )
                    wtd = tempfile.mkdtemp(prefix=".mp3play-", dir=str(reuse_dir))
                    try:
                        p = dl._download_candidate(tr, cand, wtd, song_key(tr.title, tr.artist))
                        return p, id(dl._get_ydl_state().ydl)
                    finally:
                        shutil.rmtree(wtd, ignore_errors=True)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    out = list(pool.map(_run_one, range(4)))
                self.assertEqual(len({p for p, _ in out}), 4)
                self.assertLessEqual(len({yid for _, yid in out}), 2)
                self.assertLessEqual(len(dl._ydl_instances), 2)
            finally:
                dl.close()
                dl.close()  # idempotent
            self.assertEqual(dl._ydl_instances, [])

    def test_python_api_stream_copy_flags_and_transcode_fallback(self) -> None:
        """Opus source to opus target uses -c:a copy and falls back to libopus if copy fails."""
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            ffmpeg_cmds: list[list[str]] = []
            fail_first_copy = [True]

            class _FakeYoutubeDL:
                def __init__(self, opts: dict) -> None:
                    self.params = dict(opts)

                def extract_info(self, url: str, download: bool = False):
                    if not download:
                        return {
                            "entries": [
                                {
                                    "id": "opus1",
                                    "title": "Artist - Opus Hit",
                                    "channel": "Artist",
                                    "duration": 180,
                                }
                            ]
                        }
                    home = self.params["paths"]["home"]
                    raw = Path(home) / "source.webm"
                    raw.write_bytes(b"fake-opus-webm")
                    return {
                        "ext": "webm",
                        "acodec": "opus",
                        "requested_downloads": [{"filepath": str(raw), "acodec": "opus"}],
                    }

                def close(self) -> None:
                    return

            def fake_ffmpeg_runner(cmd, _timeout):
                ffmpeg_cmds.append(list(cmd))
                if "-c:a" in cmd and cmd[cmd.index("-c:a") + 1] == "copy" and fail_first_copy[0]:
                    fail_first_copy[0] = False
                    return SimpleNamespace(returncode=1, stdout="", stderr="remux failed")
                Path(cmd[-1]).write_bytes(b"final-opus")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch("yt_dlp.YoutubeDL", _FakeYoutubeDL):
                with TrackDownloader(
                    music,
                    audio_format="opus",
                    audio_quality="192",
                    ffmpeg_bin="/fake/ffmpeg",
                    runner=fake_ffmpeg_runner,
                    use_python_api=True,
                ) as dl:
                    out_path = dl.download(
                        SpotifyTrack("o1", "Opus Hit", ("Artist",), duration_ms=180_000)
                    )

            self.assertTrue(Path(out_path).is_file())
            self.assertEqual(len(ffmpeg_cmds), 2)
            # First attempt uses zero-reencode stream copy.
            self.assertEqual(ffmpeg_cmds[0][ffmpeg_cmds[0].index("-c:a") + 1], "copy")
            # Second attempt cleanly falls back to libopus transcode.
            self.assertEqual(ffmpeg_cmds[1][ffmpeg_cmds[1].index("-c:a") + 1], "libopus")

    def test_python_api_progress_hook_download_cancelled(self) -> None:
        """yt_dlp DownloadCancelled triggered in progress_hook maps to DownloadCancelledError."""
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            checks = [0]

            def cancel_on_progress() -> bool:
                checks[0] += 1
                return checks[0] >= 2

            with TrackDownloader(music, audio_format="m4a", use_python_api=True) as dl:
                cand = SearchCandidate(
                    url=f"{self._base_url}/large.m4a", title="Large", duration_secs=1.0
                )
                wtd = tempfile.mkdtemp(prefix=".mp3play-", dir=str(music))
                try:
                    with self.assertRaises(DownloadCancelledError):
                        dl._download_raw_api(cand, wtd, cancel_cb=cancel_on_progress)
                finally:
                    shutil.rmtree(wtd, ignore_errors=True)
            self.assertGreaterEqual(checks[0], 2)

    def test_overlapped_single_flight_cover_cache(self) -> None:
        """6 concurrent requests for the same cover_url invoke opener exactly once."""
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            calls = [0]
            lock = threading.Lock()

            def opener(_url: str) -> bytes:
                with lock:
                    calls[0] += 1
                time.sleep(0.04)
                return b"\x89PNG\r\n\x1a\ncover-bytes"

            with TrackDownloader(music, opener=opener) as dl:
                barrier = threading.Barrier(6)

                def _fetch(_i: int) -> bytes | None:
                    barrier.wait(timeout=5.0)
                    return dl._get_cover_bytes_cached("https://i.scdn.co/image/album42")

                with ThreadPoolExecutor(max_workers=6) as pool:
                    results = list(pool.map(_fetch, range(6)))

                self.assertTrue(all(r == b"\x89PNG\r\n\x1a\ncover-bytes" for r in results))
                self.assertEqual(calls[0], 1)
                # Subsequent lookup hits LRU cache with zero opener calls.
                self.assertEqual(
                    dl._get_cover_bytes_cached("https://i.scdn.co/image/album42"),
                    b"\x89PNG\r\n\x1a\ncover-bytes",
                )
                self.assertEqual(calls[0], 1)

    def test_transient_429_retry_and_cli_network_flags(self) -> None:
        """HTTP 429 retries YouTube once without SC fallback, and CLI mode passes network flags."""
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            cmds: list[list[str]] = []

            def runner(cmd, _timeout):
                cmds.append(list(cmd))
                if "--dump-single-json" in cmd:
                    if len(cmds) == 1:
                        return SimpleNamespace(
                            returncode=1,
                            stdout="",
                            stderr="ERROR: HTTP Error 429: Too Many Requests",
                        )
                    return SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps(
                            {
                                "entries": [
                                    {
                                        "id": "ok1",
                                        "title": "Art - Retry Track",
                                        "channel": "Art",
                                        "duration": 150,
                                    }
                                ]
                            }
                        ),
                        stderr="",
                    )
                if cmd[0] == "/fake/ffmpeg":
                    Path(cmd[-1]).write_bytes(b"tagged")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                out_tpl = cmd[cmd.index("-o") + 1]
                Path(out_tpl.replace("%(ext)s", "mp3")).write_bytes(b"raw")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch("mp3play.downloader._cancellable_sleep") as sleep_mock:
                with TrackDownloader(
                    music,
                    yt_dlp_cmd=["yt-dlp"],
                    ffmpeg_bin="/fake/ffmpeg",
                    runner=runner,
                    concurrent_fragments=6,
                    socket_timeout=15.0,
                    retries=2,
                    use_python_api=False,
                ) as dl:
                    out = dl.download(
                        SpotifyTrack("r429", "Retry Track", ("Art",), duration_ms=150_000)
                    )

            self.assertTrue(Path(out).is_file())
            self.assertEqual(sleep_mock.call_count, 1)
            search_cmds = [c for c in cmds if "--dump-single-json" in c]
            self.assertEqual(len(search_cmds), 2)
            self.assertTrue(all(c[-1].startswith("ytsearch5:") for c in search_cmds))
            dl_cmd = cmds[2]
            self.assertEqual(dl_cmd[dl_cmd.index("--concurrent-fragments") + 1], "6")
            self.assertEqual(dl_cmd[dl_cmd.index("--socket-timeout") + 1], "15")
            self.assertEqual(dl_cmd[dl_cmd.index("--retries") + 1], "2")
            self.assertEqual(dl_cmd[dl_cmd.index("--fragment-retries") + 1], "3")


class TestSpotifyResolverConcurrencyAndCancel(unittest.TestCase):
    def test_parallel_multipage_playlist_and_album_pagination_preserves_order(self) -> None:
        """Remaining API pages fetch in parallel while reconstructing exact track order."""
        resolver = SpotifyResolver(client_id="cid", client_secret="sec")
        lock = threading.Lock()
        active = [0]
        peak = [0]

        def fake_api_get(url: str, params=None):
            offset = int((params or {}).get("offset", 0))
            if offset > 0:
                with lock:
                    active[0] += 1
                    peak[0] = max(peak[0], active[0])
                try:
                    # Reverse latency so higher offsets finish first.
                    time.sleep(0.05 if offset == 2 else 0.01)
                finally:
                    with lock:
                        active[0] -= 1
            if "/playlists/" in url:
                return {
                    "items": [
                        {
                            "track": {
                                "id": f"pl_{offset + j}",
                                "name": f"PL {offset + j}",
                                "artists": [{"name": "Act"}],
                                "duration_ms": 100_000,
                            }
                        }
                        for j in range(2)
                    ],
                    "offset": offset,
                    "limit": 2,
                    "total": 8,
                    "next": None,
                }
            if url.endswith("/albums/ALB4"):
                return {
                    "id": "ALB4",
                    "name": "Big Album",
                    "images": [{"url": "http://img/alb"}],
                    "tracks": {
                        "items": [
                            {"id": f"a_{j}", "name": f"Alb {j}", "artists": [{"name": "Act"}], "duration_ms": 90_000}
                            for j in range(2)
                        ],
                        "offset": 0,
                        "limit": 2,
                        "total": 6,
                        "next": None,
                    },
                }
            return {
                "items": [
                    {"id": f"a_{offset + j}", "name": f"Alb {offset + j}", "artists": [{"name": "Act"}], "duration_ms": 90_000}
                    for j in range(2)
                ],
                "offset": offset,
                "limit": 2,
                "total": 6,
                "next": None,
            }

        with mock.patch.object(resolver, "_api_get_json", side_effect=fake_api_get):
            pl_tracks = resolver._resolve_api("playlist", "PL4")
            alb_tracks = resolver._resolve_api("album", "ALB4")

        self.assertGreaterEqual(peak[0], 2, "expected parallel API page fetching")
        self.assertEqual(
            [t.title for t in pl_tracks],
            [f"PL {i}" for i in range(8)],
        )
        self.assertEqual(
            [t.title for t in alb_tracks],
            [f"Alb {i}" for i in range(6)],
        )
        self.assertTrue(all(t.album == "Big Album" and t.cover_url == "http://img/alb" for t in alb_tracks))

    def test_token_lock_single_flight(self) -> None:
        """Concurrent _get_access_token calls authenticate only once."""
        resolver = SpotifyResolver(client_id="cid", client_secret="sec")
        post_calls = [0]

        def slow_post(_data, _headers):
            post_calls[0] += 1
            time.sleep(0.04)
            return {"access_token": "tok-123"}

        barrier = threading.Barrier(6)
        with mock.patch.object(resolver, "_http_post_token", side_effect=slow_post):
            def _grab(_i: int) -> str:
                barrier.wait(timeout=5.0)
                return resolver._get_access_token()

            with ThreadPoolExecutor(max_workers=6) as pool:
                tokens = list(pool.map(_grab, range(6)))

        self.assertEqual(post_calls[0], 1)
        self.assertEqual(tokens, ["tok-123"] * 6)

    def test_cancel_cb_raises_spotify_cancelled_without_embed_fallback(self) -> None:
        """Cancellation during API resolve raises SpotifyCancelledError and never falls back to embed."""
        resolver = SpotifyResolver(client_id="cid", client_secret="sec")
        with mock.patch.object(resolver, "_resolve_embed") as embed_mock:
            with self.assertRaises(SpotifyCancelledError):
                resolver.resolve(
                    "https://open.spotify.com/playlist/PLX",
                    cancel_cb=lambda: True,
                )
            embed_mock.assert_not_called()

            # Also verify cancellation mid-pagination aborts without calling embed.
            cancel_after = [False]

            def page1_then_cancel(_url, params=None):
                cancel_after[0] = True
                return {
                    "items": [{"track": {"id": "t1", "name": "One", "artists": [{"name": "A"}]}}],
                    "offset": 0,
                    "limit": 100,
                    "total": 250,
                    "next": None,
                }

            with mock.patch.object(resolver, "_api_get_json", side_effect=page1_then_cancel):
                with self.assertRaises(SpotifyCancelledError):
                    resolver.resolve(
                        "https://open.spotify.com/playlist/PLMID",
                        cancel_cb=lambda: cancel_after[0],
                    )
            embed_mock.assert_not_called()


class TestCLIConfigAndAppWiring(unittest.TestCase):
    def _pump_until(self, predicate, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout
        ctx = GLib.MainContext.default()
        while time.monotonic() < deadline:
            while ctx.pending():
                ctx.iteration(False)
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_config_download_workers_validation_clamping_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xdg = XdgPaths(base_dir=Path(td) / "xdg")
            cm = ConfigManager(xdg)
            self.assertEqual(cm.validate({}).download_workers, DEFAULT_DOWNLOAD_WORKERS)
            self.assertEqual(cm.validate({"download_workers": 0}).download_workers, 1)
            self.assertEqual(
                cm.validate({"download_workers": 99}).download_workers,
                MAX_DOWNLOAD_WORKERS,
            )
            self.assertEqual(
                cm.validate({"download_workers": True}).download_workers,
                DEFAULT_DOWNLOAD_WORKERS,
            )
            cfg = AppConfig(download_workers=7)
            cm.save(cfg)
            loaded = cm.load()
            self.assertEqual(loaded.download_workers, 7)

    def test_cli_jobs_flag_precedence_and_multi_url_import_urls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_local1 = create_test_audio(root / "local1.mp3", duration_secs=0.5)
            p_local2 = create_test_audio(root / "local2.mp3", duration_secs=0.5)
            p_sp1 = create_test_audio(root / "sp1.mp3", duration_secs=0.5)
            p_sp2 = create_test_audio(root / "sp2.mp3", duration_secs=0.5)
            xdg = XdgPaths(base_dir=root / "xdg")
            ConfigManager(xdg).save(AppConfig(download_workers=6))

            # -j 0 rejected with exit code 2.
            err_bad = io.StringIO()
            rc_bad = cli_main(
                ["-j", "0", "--list", str(p_local1)],
                xdg_paths=xdg,
                is_tty=False,
                stream=io.StringIO(),
                stderr=err_bad,
            )
            self.assertEqual(rc_bad, 2)
            self.assertIn("--jobs", err_bad.getvalue())

            # Precedence: CLI -j > MP3PLAY_DOWNLOAD_WORKERS > config.download_workers > default.
            captured_workers: list[int] = []
            batch_calls: list[list[str]] = []
            closed_count = [0]

            def fake_build(config, **kwargs):
                captured_workers.append(kwargs["max_workers"])

                class _FakeImp:
                    music_dir = str(root)

                    def import_urls(self, urls, *, progress_cb=None):
                        batch_calls.append(list(urls))
                        return [
                            ImportResult(paths=[str(p_sp1)]),
                            ImportResult(paths=[str(p_sp2)]),
                        ]

                    def import_url(self, url, *, progress_cb=None):
                        return ImportResult(paths=[str(p_sp1)])

                    def close(self) -> None:
                        closed_count[0] += 1

                return _FakeImp()

            u1 = "https://open.spotify.com/track/T1"
            u2 = "https://open.spotify.com/track/T2"
            with mock.patch("mp3play.cli.build_importer", side_effect=fake_build):
                # 1. Config value (6) when neither CLI nor env set.
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("MP3PLAY_DOWNLOAD_WORKERS", None)
                    out = io.StringIO()
                    rc = cli_main(
                        ["--list", str(p_local1), u1, str(p_local2), u2],
                        xdg_paths=xdg,
                        is_tty=False,
                        stream=out,
                        stderr=io.StringIO(),
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(captured_workers[-1], 6)
                self.assertEqual(batch_calls[-1], [u1, u2])
                self.assertEqual(closed_count[0], 1)
                # Exact interleaved CLI order: local1, sp1, local2, sp2.
                lines = [ln for ln in out.getvalue().splitlines() if ln.strip()]
                self.assertEqual(len(lines), 4)
                self.assertIn("local1", lines[0])
                self.assertIn("sp1", lines[1])
                self.assertIn("local2", lines[2])
                self.assertIn("sp2", lines[3])

                # 2. Env overrides config (env=9).
                with mock.patch.dict(os.environ, {"MP3PLAY_DOWNLOAD_WORKERS": "9"}):
                    rc = cli_main(
                        ["--list", u1],
                        xdg_paths=xdg,
                        is_tty=False,
                        stream=io.StringIO(),
                        stderr=io.StringIO(),
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(captured_workers[-1], 9)

                # 3. CLI -j overrides env, and > MAX clamps to MAX_DOWNLOAD_WORKERS.
                with mock.patch.dict(os.environ, {"MP3PLAY_DOWNLOAD_WORKERS": "9"}):
                    rc = cli_main(
                        ["--list", "-j", "99", u1],
                        xdg_paths=xdg,
                        is_tty=False,
                        stream=io.StringIO(),
                        stderr=io.StringIO(),
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(captured_workers[-1], MAX_DOWNLOAD_WORKERS)

            # build_importer itself also respects explicit > env > config > default.
            with mock.patch.dict(os.environ, {"MP3PLAY_DOWNLOAD_WORKERS": "8"}):
                imp_env = build_importer(AppConfig(download_workers=3), music_dir=root)
                self.assertEqual(imp_env.max_workers, 8)
                imp_exp = build_importer(
                    AppConfig(download_workers=3), music_dir=root, max_workers=2
                )
                self.assertEqual(imp_exp.max_workers, 2)
                imp_env.close()
                imp_exp.close()

    def test_spotify_workers_command_completion_status_and_app_multi_url(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = create_test_audio(root / "init.mp3", duration_secs=0.5)
            t2 = create_test_audio(root / "imp1.mp3", duration_secs=0.5)
            t3 = create_test_audio(root / "imp2.mp3", duration_secs=0.5)
            xdg = XdgPaths(base_dir=root / "xdg")
            out_buf = io.StringIO()

            app = MP3PlayApp(
                [str(t1)],
                xdg_paths=xdg,
                audio_sink="fakesink",
                is_tty=False,
                stream=out_buf,
                discover_async=False,
                mpris_enabled=False,
                save_session_on_exit=False,
                music_dir=root,
                download_workers=5,
            )
            try:
                self.assertEqual(app.download_workers, 5)
                # Tab completion for `spotify workers`
                reg = create_default_registry()
                completed, matches = reg.complete(app, "spotify w")
                self.assertEqual(completed, "spotify workers")
                self.assertEqual(matches, ["workers"])
                _, num_matches = reg.complete(app, "spotify workers ")
                self.assertIn("4", num_matches)
                self.assertIn("12", num_matches)

                # Update workers via command, clamp > 12, reject 0, persist to config.
                app.execute_command("spotify workers 8")
                self.assertEqual(app.download_workers, 8)
                self.assertEqual(ConfigManager(xdg).load().download_workers, 8)

                app.execute_command("spotify jobs 99")
                self.assertEqual(app.download_workers, MAX_DOWNLOAD_WORKERS)

                with self.assertRaises(ValueError):
                    reg.execute(app, "spotify workers 0")

                # Status includes worker count.
                app.execute_command("spotify status")
                self.assertIn(f"workers    : {MAX_DOWNLOAD_WORKERS}", out_buf.getvalue())

                # Multi-URL add through app worker uses import_urls + passes max_workers + closes importer.
                seen: dict[str, object] = {}

                class _FakeAppImporter:
                    def import_urls(self, urls, *, progress_cb=None, cancel_cb=None):
                        seen["urls"] = list(urls)
                        return [
                            ImportResult(
                                paths=[str(t2)],
                                requested=1,
                                downloaded=1,
                                items=[ImportEntry(SpotifyTrack("a", "A", ("X",)), "downloaded", str(t2))],
                            ),
                            ImportResult(
                                paths=[str(t3)],
                                requested=1,
                                existing=1,
                                items=[ImportEntry(SpotifyTrack("b", "B", ("Y",)), "existing", str(t3))],
                            ),
                        ]

                    def close(self) -> None:
                        seen["closed"] = True

                def fake_app_build(config, **kwargs):
                    seen["max_workers"] = kwargs["max_workers"]
                    return _FakeAppImporter()

                with mock.patch("mp3play.app.build_importer", side_effect=fake_app_build):
                    app.execute_command(
                        "add https://open.spotify.com/track/A1 https://open.spotify.com/track/B2"
                    )
                    self.assertTrue(self._pump_until(lambda: app.playlist.total == 3))
                    self.assertTrue(self._pump_until(lambda: seen.get("closed") is True))

                self.assertEqual(seen["max_workers"], MAX_DOWNLOAD_WORKERS)
                self.assertEqual(
                    seen["urls"],
                    [
                        "https://open.spotify.com/track/A1",
                        "https://open.spotify.com/track/B2",
                    ],
                )
            finally:
                app.cleanup()


class TestLiveProgressReporting(unittest.TestCase):
    def _pump_until(self, predicate, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout
        ctx = GLib.MainContext.default()
        while time.monotonic() < deadline:
            while ctx.pending():
                ctx.iteration(False)
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_downloader_real_local_http_stage_progression_and_callback_safety(self) -> None:
        """Real local HTTP + yt_dlp + ffmpeg emits monotonic stage progression and guards bad callbacks."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            srv_dir = root / "srv"
            srv_dir.mkdir()
            for fname, args in (
                ("a.webm", ["-c:a", "libopus", "-b:a", "96k"]),
                ("b.m4a", ["-c:a", "aac", "-b:a", "96k"]),
            ):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "sine=frequency=440:duration=0.6",
                        *args,
                        str(srv_dir / fname),
                    ],
                    check=True,
                )

            srv_str = str(srv_dir)

            class _Handler(http.server.SimpleHTTPRequestHandler):
                def __init__(self, *a, **kw):
                    super().__init__(*a, directory=srv_str, **kw)

                def log_message(self, *a):
                    return

            class _Server(socketserver.ThreadingTCPServer):
                allow_reuse_address = True

            httpd = _Server(("127.0.0.1", 0), _Handler)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                tr = SpotifyTrack("p1", "Stage Song", ("Stage Artist",), duration_ms=600)
                for fmt, src, expected_ff_stage in (
                    ("mp3", "a.webm", "converting"),
                    ("m4a", "b.m4a", "tagging"),
                ):
                    out_dir = root / f"out_{fmt}"
                    out_dir.mkdir()
                    events: list[DownloadProgress] = []
                    with TrackDownloader(
                        out_dir, audio_format=fmt, use_python_api=True
                    ) as dl:
                        dl._search = lambda _t, _p, cancel_cb=None, s=src: [  # type: ignore[method-assign]
                            SearchCandidate(
                                url=f"http://127.0.0.1:{port}/{s}",
                                title="Stage Artist - Stage Song",
                                uploader="Stage Artist",
                                duration_secs=0.6,
                            )
                        ]
                        out_path = dl.download(tr, track_progress_cb=events.append)
                        self.assertTrue(Path(out_path).is_file())

                    stages = [e.stage for e in events]
                    pcts = [e.percent for e in events]
                    self.assertEqual(stages[0], "searching")
                    self.assertEqual(pcts[0], 2.0)
                    self.assertIn("downloading", stages)
                    self.assertIn(expected_ff_stage, stages)
                    self.assertEqual(stages[-1], "done")
                    self.assertEqual(pcts[-1], 100.0)
                    self.assertEqual(pcts, sorted(pcts))

                # Failing track_progress_cb must never abort a download.
                safe_dir = root / "out_safe"
                safe_dir.mkdir()
                with TrackDownloader(safe_dir, audio_format="m4a", use_python_api=True) as dl:
                    dl._search = lambda _t, _p, cancel_cb=None: [  # type: ignore[method-assign]
                        SearchCandidate(
                            url=f"http://127.0.0.1:{port}/b.m4a",
                            title="Stage Artist - Stage Song",
                            uploader="Stage Artist",
                            duration_secs=0.6,
                        )
                    ]

                    def _boom(_ev: DownloadProgress) -> None:
                        raise RuntimeError("callback crash")

                    out_path = dl.download(tr, track_progress_cb=_boom)
                    self.assertTrue(Path(out_path).is_file())
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_downloader_tracker_variants_throttling_and_cli_streaming_parser(self) -> None:
        """Tracker parses bytes/estimate/fragments/ANSI %, throttles, and _run_streaming parses CLI lines."""
        tr = SpotifyTrack("id1", "Track", ("Artist",), duration_ms=1000)
        evts: list[DownloadProgress] = []
        tracker = _TrackProgressTracker(tr, evts.append)

        tracker.emit("searching", 2.0, force=True)
        tracker.emit("searching", 5.0, force=True)
        # total_bytes
        tracker.handle_ytdlp_hook(
            {
                "status": "downloading",
                "downloaded_bytes": 500,
                "total_bytes": 1000,
                "speed": 64000.0,
                "eta": 1.5,
            }
        )
        self.assertEqual(evts[-1].stage, "downloading")
        self.assertEqual(evts[-1].percent, 47.5)
        self.assertEqual(evts[-1].downloaded_bytes, 500)
        self.assertEqual(evts[-1].total_bytes, 1000)
        self.assertEqual(evts[-1].speed_bps, 64000.0)
        self.assertEqual(evts[-1].eta_secs, 1.5)

        # Monotonicity: lower percentage never moves backwards.
        n_before = len(evts)
        tracker.handle_ytdlp_hook(
            {"status": "downloading", "downloaded_bytes": 100, "total_bytes": 1000}
        )
        self.assertEqual(len(evts), n_before)

        # Throttling: tiny <2% increase within <0.10s is suppressed.
        tracker.handle_ytdlp_hook(
            {"status": "downloading", "downloaded_bytes": 510, "total_bytes": 1000}
        )
        self.assertEqual(len(evts), n_before)

        # total_bytes_estimate fallback
        tracker.handle_ytdlp_hook(
            {"status": "downloading", "downloaded_bytes": 750, "total_bytes_estimate": 1000}
        )
        self.assertEqual(evts[-1].percent, 68.8)

        # fragment_index / fragment_count fallback
        tracker.handle_ytdlp_hook(
            {"status": "downloading", "fragment_index": 9, "fragment_count": 10}
        )
        self.assertEqual(evts[-1].percent, 81.5)

        # ANSI-colored _percent_str fallback
        tracker.handle_ytdlp_hook(
            {"status": "downloading", "_percent_str": "\x1b[0;94m 96.0%\x1b[0m"}
        )
        self.assertEqual(evts[-1].percent, 86.6)

        # finished -> 90.0% (and duplicate 90.0% suppressed)
        tracker.handle_ytdlp_hook({"status": "finished", "total_bytes": 1000})
        self.assertEqual(evts[-1].percent, 90.0)
        count_at_90 = len(evts)
        tracker.handle_ytdlp_hook({"status": "finished", "total_bytes": 1000})
        self.assertEqual(len(evts), count_at_90)

        # reset_attempt allows fresh retry starting at 2.0%
        tracker.reset_attempt()
        tracker.emit("searching", 2.0, force=True)
        self.assertEqual(evts[-1].percent, 2.0)

        # Real POSIX streaming subprocess with 80KB stderr + CLI [download] lines.
        cli_evts: list[DownloadProgress] = []
        cli_tracker = _TrackProgressTracker(tr, cli_evts.append)
        with tempfile.TemporaryDirectory() as td:
            dl = TrackDownloader(td, yt_dlp_cmd=["yt-dlp"], ffmpeg_bin="/usr/bin/ffmpeg")
            try:
                res = dl._run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys; sys.stderr.write('x' * 80000); sys.stderr.flush(); "
                            "print('[download]  20.0% of 4.00MiB', flush=True); "
                            "print('[download]  60.0% of 4.00MiB', flush=True); "
                            "print('[download] 100.0% of 4.00MiB', flush=True)"
                        ),
                    ],
                    10.0,
                    line_cb=cli_tracker.handle_cli_line,
                )
            finally:
                dl.close()
        self.assertEqual(res.returncode, 0)
        self.assertEqual(len(res.stderr), 80000)
        self.assertEqual([e.percent for e in cli_evts], [22.0, 56.0, 90.0])

    def test_importer_live_overall_percent_monotonic_active_order_and_failures(self) -> None:
        """SpotifyImporter aggregates ordered active tracks, monotonic overall %, failures, and +N cap."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            tracks = [
                SpotifyTrack("id0", "Retry Song", ("Art 0",)),
                SpotifyTrack("id1", "Steady Song", ("Art 1",)),
                SpotifyTrack("id2", "Fail Song", ("Art 2",)),
                SpotifyTrack("id3", "Fourth Song", ("Art 3",)),
            ]
            url = "https://open.spotify.com/playlist/LIVE4"
            all_active = threading.Barrier(4)

            class _ProgressDownloader:
                def download(
                    self,
                    track: SpotifyTrack,
                    *,
                    progress_cb=None,
                    cancel_cb=None,
                    track_progress_cb=None,
                ) -> str:
                    assert track_progress_cb is not None
                    track_progress_cb(DownloadProgress(track, "searching", 2.0))
                    # Synchronize so all 4 workers are concurrently active.
                    all_active.wait(timeout=4.0)
                    if track.spotify_id == "id0":
                        track_progress_cb(DownloadProgress(track, "downloading", 60.0))
                        time.sleep(0.03)
                        # Simulate YT->SC fallback resetting individual track % back to 2%.
                        track_progress_cb(DownloadProgress(track, "searching", 2.0))
                        time.sleep(0.02)
                        track_progress_cb(DownloadProgress(track, "downloading", 80.0))
                        track_progress_cb(DownloadProgress(track, "converting", 92.0))
                    elif track.spotify_id == "id2":
                        track_progress_cb(DownloadProgress(track, "downloading", 40.0))
                        time.sleep(0.04)
                        raise DownloadError("source unavailable")
                    else:
                        track_progress_cb(DownloadProgress(track, "downloading", 50.0))
                        time.sleep(0.04)
                        track_progress_cb(DownloadProgress(track, "tagging", 92.0))
                    out = root / f"{track.artist} - {track.title}.mp3"
                    out.write_bytes(f"ok-{track.spotify_id}".encode("utf-8"))
                    track_progress_cb(DownloadProgress(track, "done", 100.0))
                    return str(out)

            statuses: list[ImportProgress] = []
            messages: list[str] = []
            importer = SpotifyImporter(
                root,
                resolver=_MapResolver({url: tracks}),  # type: ignore[arg-type]
                downloader=_ProgressDownloader(),  # type: ignore[arg-type]
                cache_path=Path(td) / "lib.sqlite3",
                max_workers=4,
            )
            res = importer.import_url(
                url,
                progress_cb=messages.append,
                status_cb=statuses.append,
            )

            self.assertEqual(res.downloaded, 3)
            self.assertEqual(len(res.failures), 1)
            phases = [s.phase for s in statuses]
            self.assertIn("resolving", phases)
            self.assertIn("scanning", phases)
            self.assertIn("downloading", phases)
            self.assertEqual(phases[-1], "done")

            dl_and_done = [s for s in statuses if s.phase in ("downloading", "done")]
            overalls = [s.overall_percent for s in dl_and_done]
            # Monotonic despite id0 resetting 60% -> 2% mid-batch.
            self.assertEqual(overalls, sorted(overalls), f"overall went backwards: {overalls}")
            # Never hits 100.0 before all jobs complete.
            for s in dl_and_done:
                if s.completed < s.total:
                    self.assertLessEqual(s.overall_percent, 99.9)
            self.assertEqual(dl_and_done[-1].overall_percent, 100.0)
            self.assertEqual(dl_and_done[-1].completed, 4)
            self.assertEqual(dl_and_done[-1].total, 4)
            self.assertEqual(dl_and_done[-1].failed, 1)
            self.assertEqual(dl_and_done[-1].active, ())

            # Active track tuples stay in strict playlist slot order.
            expected_order = [t.display_label for t in tracks]
            saw_multi_active = False
            for s in dl_and_done:
                if len(s.active) >= 2:
                    saw_multi_active = True
                    indices = [expected_order.index(item.label) for item in s.active]
                    self.assertEqual(indices, sorted(indices))
            self.assertTrue(saw_multi_active)

            # Enriched 1-line progress_cb keeps "active):", shows %, and caps >2 items with +N.
            self.assertTrue(any("active):" in m and "%" in m for m in messages))
            self.assertTrue(any("+2" in m or "+1" in m for m in messages))

            # Exploding status_cb never fails the import.
            res2 = importer.import_url(
                url,
                status_cb=lambda _p: (_ for _ in ()).throw(RuntimeError("ui error")),
            )
            self.assertEqual(res2.existing, 3)

    def test_importer_zero_downloads_100_percent_and_legacy_downloader_compat(self) -> None:
        """All-existing import finishes at 100%, and legacy downloaders without track_progress_cb work."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            create_test_audio(
                root / "Art - Local One.mp3",
                duration_secs=0.5,
                tags={"title": "Local One", "artist": "Art"},
            )
            create_test_audio(
                root / "Art - Local Two.mp3",
                duration_secs=0.5,
                tags={"title": "Local Two", "artist": "Art"},
            )
            url_existing = "https://open.spotify.com/playlist/ALL_LOCAL"
            entries_existing = [
                SpotifyTrack("e1", "Local One", ("Art",)),
                SpotifyTrack("e2", "Local Two", ("Art",)),
            ]
            statuses: list[ImportProgress] = []
            imp = SpotifyImporter(
                root,
                resolver=_MapResolver({url_existing: entries_existing}),  # type: ignore[arg-type]
                downloader=_LatencyDownloader(root, default_delay=0.01),  # type: ignore[arg-type]
                cache_path=Path(td) / "lib.sqlite3",
            )
            res = imp.import_url(url_existing, status_cb=statuses.append)
            self.assertEqual(res.existing, 2)
            self.assertEqual(res.downloaded, 0)
            self.assertEqual(statuses[-1].phase, "done")
            self.assertEqual(statuses[-1].overall_percent, 100.0)
            self.assertEqual(statuses[-1].total, 0)
            self.assertEqual(statuses[-1].existing, 2)

            # Legacy downloader accepting only (track, progress_cb, cancel_cb) still works with status_cb.
            class _LegacyDownloader:
                def download(self, track: SpotifyTrack, *, progress_cb=None, cancel_cb=None) -> str:
                    if progress_cb:
                        progress_cb(f"legacy {track.title}")
                    out = root / f"{track.artist} - {track.title}.mp3"
                    out.write_bytes(b"legacy")
                    return str(out)

            url_new = "https://open.spotify.com/track/LEG1"
            leg_statuses: list[ImportProgress] = []
            imp2 = SpotifyImporter(
                root,
                resolver=_MapResolver({url_new: [SpotifyTrack("l1", "Legacy Track", ("Art",))]}),  # type: ignore[arg-type]
                downloader=_LegacyDownloader(),  # type: ignore[arg-type]
                cache_path=Path(td) / "lib2.sqlite3",
                max_workers=2,
            )
            res_leg = imp2.import_url(url_new, status_cb=leg_statuses.append)
            self.assertEqual(res_leg.downloaded, 1)
            self.assertEqual(leg_statuses[-1].phase, "done")
            self.assertEqual(leg_statuses[-1].overall_percent, 100.0)

    def test_tui_spotify_working_panel_overall_bar_active_pct_and_sizes(self) -> None:
        """_dash_spotify_panel renders overall % bar, active track %/icons, and overflow cleanly."""
        active = (
            ActiveDownloadItem("Artist One - Track Alpha", 68.4, "downloading"),
            ActiveDownloadItem("夜に駆ける - 日本語曲", 92.0, "converting"),
            ActiveDownloadItem("Artist Three - Finding Track", 2.0, "searching"),
            ActiveDownloadItem("Artist Four - Almost Done", 95.0, "tagging"),
            ActiveDownloadItem("Artist Five - Extra Active", 15.0, "downloading"),
        )
        snap = PlayerSnapshot(
            mode=PlayerMode.SPOTIFY,
            view_mode=ViewMode.DASHBOARD,
            spotify_phase="working",
            spotify_progress="Downloading 44% [2/8] (5 active): Artist One - Track Alpha 68% · …",
            spotify_overall_percent=44.2,
            spotify_active_downloads=active,
            spotify_music_dir="~/Music",
            spotify_format="mp3 320k",
        )
        nan_snap = PlayerSnapshot(
            mode=PlayerMode.SPOTIFY,
            view_mode=ViewMode.DASHBOARD,
            spotify_phase="working",
            spotify_progress="Working…",
            spotify_overall_percent=float("nan"),
            spotify_active_downloads=(ActiveDownloadItem("Bad Pct", float("nan"), "downloading"),),
        )

        for cap in (ColorCapability.TRUECOLOR, ColorCapability.NONE):
            renderer = TerminalRenderer(stream=io.StringIO(), capability=cap, is_tty=True)
            for s in (snap, nan_snap):
                for cols, rows in ((1, 1), (8, 4), (40, 12), (80, 24), (120, 32)):
                    lines = renderer.render_dashboard_lines(s, cols, rows)
                    self.assertEqual(len(lines), rows)
                    for ln in lines:
                        self.assertLessEqual(cell_width(ln), cols)
                        if cap == ColorCapability.NONE:
                            self.assertNotIn("\x1b", ln)

            wide = strip_ansi("\n".join(renderer.render_dashboard_lines(snap, 100, 28)))
            self.assertIn("44% · Esc cancel", wide)
            self.assertIn("Overall", wide)
            self.assertIn("44% est.", wide)
            self.assertIn("Artist One - Track Alpha", wide)
            self.assertIn("68%", wide)
            self.assertIn("92%", wide)
            self.assertIn("↓", wide)
            self.assertIn("⚙", wide)
            self.assertIn("⌕", wide)

            # Tight vertical height triggers overflow line `… +N more`.
            tight = strip_ansi("\n".join(renderer.render_dashboard_lines(snap, 80, 10)))
            self.assertIn("… +", tight)

    def test_app_status_cb_wiring_coalescing_and_state_resets(self) -> None:
        """MP3PlayApp wires status_cb, keeps resolving overall=None, updates snapshot, and resets cleanly."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = create_test_audio(root / "init.mp3", duration_secs=0.5)
            t2 = create_test_audio(root / "done.mp3", duration_secs=0.5)
            xdg = XdgPaths(base_dir=root / "xdg")

            gate_resolve = threading.Event()
            gate_download = threading.Event()
            saw_resolving = threading.Event()
            saw_downloading = threading.Event()

            def fake_import(url, *, progress_cb=None, status_cb=None, cancel_cb=None):
                assert status_cb is not None
                status_cb(ImportProgress(phase="resolving", message="Resolving…", overall_percent=0.0))
                saw_resolving.set()
                gate_resolve.wait(timeout=3.0)
                if cancel_cb and cancel_cb():
                    raise SpotifyImportCancelled("cancelled")
                # Burst 15 rapid updates to exercise coalescing.
                for pct in range(10, 85, 5):
                    status_cb(
                        ImportProgress(
                            phase="downloading",
                            message=f"Downloading {pct}% [0/1] (1 active): Song {pct}%",
                            overall_percent=float(pct),
                            completed=0,
                            total=1,
                            active=(ActiveDownloadItem("Artist - Song", float(pct), "downloading"),),
                        )
                    )
                saw_downloading.set()
                gate_download.wait(timeout=3.0)
                if cancel_cb and cancel_cb():
                    raise SpotifyImportCancelled("cancelled")
                status_cb(
                    ImportProgress(
                        phase="done",
                        message="Downloaded 100% [1/1]",
                        overall_percent=100.0,
                        completed=1,
                        total=1,
                    )
                )
                return ImportResult(paths=[str(t2)], requested=1, downloaded=1)

            app = MP3PlayApp(
                [str(t1)],
                xdg_paths=xdg,
                audio_sink="fakesink",
                is_tty=False,
                stream=io.StringIO(),
                discover_async=False,
                mpris_enabled=False,
                save_session_on_exit=False,
                music_dir=root,
                spotify_import_fn=fake_import,
            )
            try:
                self.assertTrue(app.start_spotify_import("https://open.spotify.com/track/T1"))
                self.assertTrue(saw_resolving.wait(timeout=2.0))
                self._pump_until(lambda: app.build_snapshot().spotify_progress == "Resolving…")
                snap_res = app.build_snapshot()
                self.assertIsNone(snap_res.spotify_overall_percent)
                self.assertEqual(snap_res.spotify_active_downloads, ())

                gate_resolve.set()
                self.assertTrue(saw_downloading.wait(timeout=2.0))
                self.assertTrue(
                    self._pump_until(
                        lambda: app.build_snapshot().spotify_overall_percent == 80.0
                    )
                )
                snap_dl = app.build_snapshot()
                self.assertEqual(snap_dl.spotify_overall_percent, 80.0)
                self.assertEqual(len(snap_dl.spotify_active_downloads), 1)
                self.assertEqual(snap_dl.spotify_active_downloads[0].label, "Artist - Song")
                self.assertEqual(snap_dl.spotify_active_downloads[0].percent, 80.0)

                gate_download.set()
                self.assertTrue(self._pump_until(lambda: app.spotify_import_phase == "choice"))
                # On finish -> choice phase, working progress fields are cleared cleanly.
                snap_choice = app.build_snapshot()
                self.assertIsNone(snap_choice.spotify_overall_percent)
                self.assertEqual(snap_choice.spotify_active_downloads, ())

                # Cancel during downloading also resets progress fields cleanly.
                saw_resolving.clear()
                saw_downloading.clear()
                gate_resolve.set()
                gate_download.clear()
                self.assertTrue(app.start_spotify_import("https://open.spotify.com/track/T2"))
                self.assertTrue(saw_downloading.wait(timeout=2.0))
                app.cancel_spotify_import()
                gate_download.set()
                snap_cancel = app.build_snapshot()
                self.assertIsNone(snap_cancel.spotify_overall_percent)
                self.assertEqual(snap_cancel.spotify_active_downloads, ())
            finally:
                gate_resolve.set()
                gate_download.set()
                app.cleanup()

    def test_cli_progress_display_tty_nontty_and_clean_stdout_list(self) -> None:
        """_CliDownloadProgressDisplay renders TTY multi-line & non-TTY plain, and CLI --list keeps stdout pure."""
        # 1. TTY stderr mode: overall bar, active lines, +N overflow, and clean finish().
        tty_buf = io.StringIO()
        disp_tty = _CliDownloadProgressDisplay(
            tty_buf, is_tty=True, min_interval=0.0, width=80, max_active_lines=2
        )
        disp_tty.on_status(
            ImportProgress(
                phase="downloading",
                overall_percent=45.0,
                completed=2,
                total=6,
                existing=1,
                active=(
                    ActiveDownloadItem("Artist A - Track 1", 70.0, "downloading"),
                    ActiveDownloadItem("Artist B - Track 2", 92.0, "converting"),
                    ActiveDownloadItem("Artist C - Track 3", 10.0, "searching"),
                ),
            )
        )
        disp_tty.on_status(
            ImportProgress(
                phase="done",
                overall_percent=100.0,
                completed=6,
                total=6,
                existing=1,
            )
        )
        disp_tty.finish()
        tty_text = tty_buf.getvalue()
        self.assertIn("45% est.", tty_text)
        self.assertIn("2/6 done · 3 active · 1 local", tty_text)
        self.assertIn("Artist A - Track 1", tty_text)
        self.assertIn("70% (downloading)", tty_text)
        self.assertIn("92% (converting)", tty_text)
        self.assertIn("… +1 more", tty_text)
        self.assertIn("100% est.", tty_text)
        # Cursor-up / clear-EOL ANSI control emitted in TTY mode.
        self.assertIn("\x1b[K", tty_text)

        # 2. Non-TTY stderr mode: zero ANSI escapes, throttled <10% ticks, prints >=10% jumps.
        plain_buf = io.StringIO()
        disp_plain = _CliDownloadProgressDisplay(plain_buf, is_tty=False)
        disp_plain.on_status(
            ImportProgress(
                phase="downloading",
                overall_percent=20.0,
                completed=0,
                total=4,
                active=(ActiveDownloadItem("A - One", 80.0, "downloading"),),
            )
        )
        # Small +4% jump should be throttled in non-TTY mode.
        disp_plain.on_status(
            ImportProgress(
                phase="downloading",
                overall_percent=24.0,
                completed=0,
                total=4,
                active=(ActiveDownloadItem("A - One", 96.0, "downloading"),),
            )
        )
        # Legacy on_message ignored once structured status received.
        disp_plain.on_message("should be suppressed")
        # >=10% jump prints cleanly.
        disp_plain.on_status(
            ImportProgress(
                phase="downloading",
                overall_percent=35.0,
                completed=0,
                total=4,
                active=(ActiveDownloadItem("A - One", 98.0, "converting"),),
            )
        )
        disp_plain.on_status(
            ImportProgress(phase="done", overall_percent=100.0, completed=4, total=4)
        )
        disp_plain.finish()
        plain_out = plain_buf.getvalue()
        self.assertNotIn("\x1b", plain_out)
        self.assertIn("20% est.", plain_out)
        self.assertNotIn("24% est.", plain_out)
        self.assertNotIn("should be suppressed", plain_out)
        self.assertIn("35% est.", plain_out)
        self.assertIn("100% est.", plain_out)

        # 3. End-to-end CLI --list streams live progress to stderr while keeping stdout pure.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            track_file = create_test_audio(root / "clean_song.mp3", duration_secs=0.5)
            xdg = XdgPaths(base_dir=root / "xdg")

            class _LiveFakeImporter:
                music_dir = str(root)

                def import_url(self, url, *, progress_cb=None, status_cb=None):
                    assert status_cb is not None
                    status_cb(
                        ImportProgress(
                            phase="downloading",
                            overall_percent=50.0,
                            completed=0,
                            total=1,
                            active=(ActiveDownloadItem("Clean Artist - Clean Song", 50.0, "downloading"),),
                        )
                    )
                    status_cb(
                        ImportProgress(phase="done", overall_percent=100.0, completed=1, total=1)
                    )
                    return ImportResult(paths=[str(track_file)], requested=1, downloaded=1)

                def close(self) -> None:
                    return

            out_s = io.StringIO()
            err_s = io.StringIO()
            with mock.patch("mp3play.cli.build_importer", return_value=_LiveFakeImporter()):
                rc = cli_main(
                    ["--list", "https://open.spotify.com/track/CLEAN1"],
                    xdg_paths=xdg,
                    is_tty=False,
                    stream=out_s,
                    stderr=err_s,
                )
            self.assertEqual(rc, 0)
            self.assertIn("clean_song", out_s.getvalue())
            self.assertNotIn("% est.", out_s.getvalue())
            self.assertIn("50% est.", err_s.getvalue())
            self.assertIn("Clean Artist - Clean Song 50%", err_s.getvalue())
            self.assertNotIn("\x1b", err_s.getvalue())


if __name__ == "__main__":
    unittest.main()
