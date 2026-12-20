"""Tests for Spotify link resolution, canonical song hashing, local library
matching, yt-dlp download orchestration, CLI expansion, and MENU-mode import.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import gi

gi.require_version("GLib", "2.0")
from gi.repository import GLib  # noqa: E402

from mp3play.app import MP3PlayApp
from mp3play.cli import main as cli_main
from mp3play.commands import create_default_registry
from mp3play.config import AppConfig, XdgPaths
from mp3play.downloader import (
    SearchCandidate,
    TrackDownloader,
    score_candidate,
    select_candidate,
)
from mp3play.input_handler import InputHandler
from mp3play.library import SongLibrary
from mp3play.models import PlayerMode, RepeatMode, Track
from mp3play.playlist import Playlist
from mp3play.songkey import (
    canonical_artist,
    canonical_title,
    filename_artist_title,
    is_song_key,
    song_key,
    song_key_from_filename,
)
from mp3play.spotify import (
    SpotifyError,
    SpotifyResolver,
    SpotifyTrack,
    is_spotify_url,
    parse_spotify_url,
)
from mp3play.spotify_import import (
    ImportResult,
    SpotifyImportCancelled,
    SpotifyImporter,
)
from tests.conftest_helpers import create_test_audio


class TestSongKey(unittest.TestCase):
    def test_loose_normalization_matches_same_song_variants(self) -> None:
        base = song_key("Midnight City", "M83")
        variants = [
            song_key("midnight city", "M83"),
            song_key("Midnight City (Remastered 2011)", "M83"),
            song_key("Midnight City [Official Video]", "M83 feat. Guest"),
            song_key("Midnight City - 2011 Remaster", "M83, Guest"),
            song_key("Mïdnight Cïty (Lyrics)", "M83"),
        ]
        self.assertTrue(is_song_key(base))
        for key in variants:
            self.assertEqual(key, base)
        self.assertEqual(canonical_artist("Artist A feat. B, C"), "artist a")
        self.assertEqual(canonical_title("Song (Official Audio)"), "song")

    def test_distinct_artist_and_version_do_not_collide(self) -> None:
        a = song_key("Hello", "Adele")
        b = song_key("Hello", "Lionel Richie")
        live = song_key("Hello (Live)", "Adele")
        remix = song_key("Hello (Tiesto Remix)", "Adele")
        acoustic = song_key("Hello (Acoustic)", "Adele")
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, live)
        self.assertNotEqual(a, remix)
        self.assertNotEqual(a, acoustic)
        self.assertNotEqual(live, acoustic)
        self.assertEqual(
            song_key("Hello (Live at Wembley)", "Adele"),
            song_key("Hello [Live at Wembley]", "Adele feat. X"),
        )

    def test_filename_fallback(self) -> None:
        self.assertEqual(
            filename_artist_title("/music/Artist A - Song Name.mp3"),
            ("Song Name", "Artist A"),
        )
        key = song_key_from_filename("/music/Artist A - Song Name.mp3")
        self.assertEqual(key, song_key("Song Name", "Artist A"))
        self.assertEqual(filename_artist_title("/music/NoSeparator.flac"), ("NoSeparator", ""))


class TestSongLibrary(unittest.TestCase):
    def test_non_recursive_scan_and_tag_matching(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            top = create_test_audio(
                root / "whatever-filename.mp3",
                duration_secs=1.0,
                tags={"title": "Song A (Remastered)", "artist": "Artist A feat. B"},
            )
            nested_dir = root / "sub"
            nested_dir.mkdir()
            create_test_audio(
                nested_dir / "Artist B - Song B.mp3",
                duration_secs=1.0,
                tags={"title": "Song B", "artist": "Artist B"},
            )
            cache = Path(td) / "cache" / "library.sqlite3"
            lib = SongLibrary(root, cache_path=cache)
            index = lib.scan()
            self.assertEqual(len(index), 1)
            self.assertEqual(lib.lookup("Song A", "Artist A"), str(top.resolve()))
            self.assertIsNone(lib.lookup("Song B", "Artist B"))
            # Re-scan uses cache and stays deterministic.
            self.assertEqual(lib.scan(), index)

            # Registering a new downloaded file makes it immediately matchable.
            new_path = root / "Artist B - Song B.mp3"
            create_test_audio(
                new_path,
                duration_secs=1.0,
                tags={"title": "Song B", "artist": "Artist B"},
            )
            lib.register_file(new_path, "Song B", "Artist B")
            self.assertEqual(lib.lookup("Song B", "Artist B"), str(new_path.resolve()))


class TestSpotifyResolver(unittest.TestCase):
    def test_url_parsing(self) -> None:
        self.assertTrue(is_spotify_url("https://open.spotify.com/track/abc123"))
        self.assertEqual(
            parse_spotify_url("https://open.spotify.com/intl-de/playlist/PL123?si=x"),
            ("playlist", "PL123"),
        )
        self.assertEqual(parse_spotify_url("spotify:track:TRK999"), ("track", "TRK999"))
        self.assertIsNone(parse_spotify_url("https://youtube.com/watch?v=x"))

    def test_embed_playlist_resolution(self) -> None:
        payload = {
            "props": {
                "pageProps": {
                    "state": {
                        "data": {
                            "entity": {
                                "trackList": [
                                    {
                                        "title": "First Song",
                                        "subtitle": "Artist One",
                                        "duration": 201000,
                                        "uri": "spotify:track:id1",
                                    },
                                    {
                                        "title": "Second Song",
                                        "subtitle": "Artist Two, Guest",
                                        "duration": 180,
                                        "uri": "spotify:track:id2",
                                    },
                                ]
                            }
                        }
                    }
                }
            }
        }
        page = (
            "<html><script id=\"__NEXT_DATA__\" type=\"application/json\">"
            + json.dumps(payload)
            + "</script></html>"
        )
        resolver = SpotifyResolver(client_id="", client_secret="")
        with mock.patch.object(resolver, "_http_get", return_value=page) as get:
            tracks = resolver.resolve("https://open.spotify.com/playlist/PL1")
        self.assertEqual([t.title for t in tracks], ["First Song", "Second Song"])
        self.assertEqual(tracks[0].artists, ("Artist One",))
        self.assertEqual(tracks[0].duration_ms, 201000)
        self.assertEqual(tracks[1].duration_ms, 180000)
        self.assertEqual(tracks[1].spotify_id, "id2")
        self.assertIn("/embed/playlist/PL1", get.call_args.args[0])

    def test_api_track_and_playlist_pagination(self) -> None:
        resolver = SpotifyResolver(client_id="cid", client_secret="secret")
        track_payload = {
            "id": "t1",
            "name": "Track One",
            "artists": [{"name": "Artist A"}, {"name": "Artist B"}],
            "album": {"name": "Album", "images": [{"url": "http://cover"}]},
            "duration_ms": 123000,
            "external_ids": {"isrc": "ISRC1"},
        }
        page1 = {
            "items": [
                {"track": track_payload},
                {"track": None},
            ],
            "offset": 0,
            "total": 3,
            "next": None,
        }
        page2 = {
            "items": [
                {
                    "track": {
                        "id": "t2",
                        "name": "Track Two",
                        "artists": [{"name": "Artist C"}],
                        "duration_ms": 90000,
                    }
                }
            ],
            "offset": 2,
            "total": 3,
            "next": None,
        }
        responses = [page1, page2]

        def fake_api_get(_url, params=None):
            return responses.pop(0)

        with mock.patch.object(resolver, "_api_get_json", side_effect=fake_api_get):
            tracks = resolver._resolve_api("playlist", "PL1")
        self.assertEqual([t.title for t in tracks], ["Track One", "Track Two"])
        self.assertEqual(tracks[0].artist, "Artist A, Artist B")
        self.assertEqual(tracks[0].isrc, "ISRC1")
        self.assertEqual(tracks[0].cover_url, "http://cover")

    def test_invalid_link_raises(self) -> None:
        resolver = SpotifyResolver(client_id="", client_secret="")
        with self.assertRaises(SpotifyError):
            resolver.resolve("not a spotify link")


class TestDownloader(unittest.TestCase):
    def _track(self) -> SpotifyTrack:
        return SpotifyTrack(
            spotify_id="id",
            title="Song A",
            artists=("Artist A",),
            album="Album",
            duration_ms=200_000,
            cover_url="http://cover/img.png",
        )

    def test_candidate_scoring_prefers_matching_audio(self) -> None:
        track = self._track()
        candidates = [
            SearchCandidate(
                url="http://bad",
                title="Song A (Karaoke Version)",
                uploader="Karaoke Channel",
                duration_secs=200,
            ),
            SearchCandidate(
                url="http://wrong",
                title="Completely Different Track",
                uploader="Other",
                duration_secs=200,
            ),
            SearchCandidate(
                url="http://good",
                title="Artist A - Song A (Official Audio)",
                uploader="Artist A - Topic",
                duration_secs=201,
            ),
        ]
        scores = [score_candidate(track, c) for c in candidates]
        self.assertLess(scores[0], 0)
        self.assertLess(scores[1], 0.48)
        self.assertGreater(scores[2], 0.8)
        best = select_candidate(track, candidates)
        self.assertIsNotNone(best)
        assert best is not None
        self.assertEqual(best.url, "http://good")

    def test_download_writes_tagged_audio_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            calls: list[list[str]] = []

            def runner(cmd, _timeout):
                calls.append(list(cmd))
                if "--dump-single-json" in cmd:
                    payload = {
                        "entries": [
                            {
                                "id": "vid1",
                                "title": "Artist A - Song A (Official Audio)",
                                "channel": "Artist A - Topic",
                                "duration": 201,
                            }
                        ]
                    }
                    return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
                if cmd[0] == "/fake/ffmpeg":
                    out = Path(cmd[-1])
                    out.write_bytes(b"tagged-audio")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                # yt-dlp download command
                out_tpl = cmd[cmd.index("-o") + 1]
                src = Path(out_tpl.replace("%(ext)s", "mp3"))
                src.write_bytes(b"raw-audio")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            dl = TrackDownloader(
                music,
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner,
                opener=lambda _url: b"\x89PNG\r\n\x1a\ncover",
            )
            track = self._track()
            path = dl.download(track)
            self.assertTrue(Path(path).is_file())
            self.assertEqual(Path(path).name, "Artist A - Song A.mp3")
            self.assertEqual(Path(path).read_bytes(), b"tagged-audio")
            self.assertEqual(list(music.glob(".mp3play-*")), [])
            # Third call is ffmpeg tagging with canonical metadata + song key.
            ff_cmd = calls[-1]
            self.assertEqual(ff_cmd[0], "/fake/ffmpeg")
            self.assertIn(f"title={track.title}", ff_cmd)
            self.assertIn(f"artist={track.artist}", ff_cmd)
            self.assertIn(f"comment={song_key(track.title, track.artist)}", ff_cmd)
            self.assertIn("-id3v2_version", ff_cmd)

    def test_download_falls_back_and_reports_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()

            def runner(cmd, _timeout):
                if "--dump-single-json" in cmd:
                    return SimpleNamespace(returncode=1, stdout="", stderr="search exploded")
                return SimpleNamespace(returncode=1, stdout="", stderr="nope")

            dl = TrackDownloader(
                music,
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner,
            )
            with self.assertRaises(Exception) as ctx:
                dl.download(self._track())
            self.assertIn("failed to download", str(ctx.exception))


class _FakeResolver:
    def __init__(self, tracks: list[SpotifyTrack]) -> None:
        self.tracks = tracks

    def resolve(self, url: str, *, progress_cb=None):
        if progress_cb:
            progress_cb("fake resolve")
        return list(self.tracks)


class _FakeDownloader:
    def __init__(self, music_dir: Path) -> None:
        self.music_dir = music_dir
        self.calls: list[SpotifyTrack] = []

    def download(self, track: SpotifyTrack, *, progress_cb=None, cancel_cb=None) -> str:
        self.calls.append(track)
        path = self.music_dir / f"{track.artist} - {track.title}.mp3"
        path.write_bytes(b"fake-mp3-" + track.spotify_id.encode())
        return str(path)


class TestSpotifyImporter(unittest.TestCase):
    def test_preserves_order_reuses_existing_and_downloads_only_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            existing = create_test_audio(
                root / "existing.mp3",
                duration_secs=1.0,
                tags={"title": "Song A (Remastered)", "artist": "Artist A"},
            )
            entries = [
                SpotifyTrack("id1", "Song A", ("Artist A",)),
                SpotifyTrack("id2", "Song B", ("Artist B",)),
                SpotifyTrack("id2", "Song B", ("Artist B",)),  # repeated in playlist
                SpotifyTrack("id3", "Song C", ("Artist C",)),
            ]
            downloader = _FakeDownloader(root)
            resolver = _FakeResolver(entries)
            importer = SpotifyImporter(
                root,
                resolver=resolver,  # type: ignore[arg-type]
                downloader=downloader,  # type: ignore[arg-type]
                cache_path=Path(td) / "lib.sqlite3",
            )
            result = importer.import_url("https://open.spotify.com/playlist/P")
            self.assertEqual(result.requested, 4)
            self.assertEqual(result.downloaded, 2)
            self.assertEqual(result.existing, 2)
            self.assertEqual([t.spotify_id for t in downloader.calls], ["id2", "id3"])
            self.assertEqual(
                result.paths,
                [
                    str(existing.resolve()),
                    str((root / "Artist B - Song B.mp3").resolve()),
                    str((root / "Artist B - Song B.mp3").resolve()),
                    str((root / "Artist C - Song C.mp3").resolve()),
                ],
            )

    def test_no_download_mode_reports_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            entries = [SpotifyTrack("id1", "Song A", ("Artist A",))]
            downloader = _FakeDownloader(root)
            importer = SpotifyImporter(
                root,
                resolver=_FakeResolver(entries),  # type: ignore[arg-type]
                downloader=downloader,  # type: ignore[arg-type]
                download_missing=False,
                cache_path=Path(td) / "lib.sqlite3",
            )
            result = importer.import_url("https://open.spotify.com/track/id1")
            self.assertEqual(result.paths, [])
            self.assertEqual(len(result.missing), 1)
            self.assertEqual(downloader.calls, [])

    def test_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            importer = SpotifyImporter(
                root,
                resolver=_FakeResolver([SpotifyTrack("id", "T", ("A",))]),  # type: ignore[arg-type]
                downloader=_FakeDownloader(root),  # type: ignore[arg-type]
                cache_path=Path(td) / "lib.sqlite3",
            )
            with self.assertRaises(SpotifyImportCancelled):
                importer.import_url(
                    "https://open.spotify.com/track/id", cancel_cb=lambda: True
                )


class TestCLISpotifyExpansion(unittest.TestCase):
    def test_list_expands_spotify_in_order_and_never_downloads_with_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            p1 = create_test_audio(
                root / "one.mp3",
                duration_secs=1.0,
                tags={"title": "First Song", "artist": "Artist One"},
            )
            p2 = create_test_audio(
                root / "two.mp3",
                duration_secs=1.0,
                tags={"title": "Second Song", "artist": "Artist Two"},
            )
            xdg = XdgPaths(base_dir=Path(td) / "xdg")
            out = io.StringIO()
            err = io.StringIO()
            fake_importer = SimpleNamespace(
                music_dir=str(root),
                import_url=lambda url, progress_cb=None: ImportResult(
                    paths=[str(p2), str(p1)]
                ),
            )
            with mock.patch("mp3play.cli.build_importer", return_value=fake_importer) as build:
                code = cli_main(
                    [
                        "--list",
                        "--music-dir",
                        str(root),
                        "--no-download",
                        "https://open.spotify.com/playlist/PLORDER",
                    ],
                    xdg_paths=xdg,
                    is_tty=False,
                    stream=out,
                    stderr=err,
                )
            self.assertEqual(code, 0, msg=err.getvalue())
            self.assertEqual(build.call_args.kwargs["download_missing"], False)
            lines = [ln for ln in out.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2)
            # --list stays zero-metadata fast path, so assert filename/stem order.
            self.assertIn("two", lines[0])
            self.assertIn("one", lines[1])


class _SpotifyMenuCtx:
    def __init__(self) -> None:
        self.phase = "input"
        self.opened = 0
        self.started: list[str] = []
        self.applied: list[str] = []
        self.cancelled = 0
        self.said: list[tuple[str, str]] = []
        self.view_mode = None
        self.mode_changes: list[PlayerMode] = []

    @property
    def spotify_import_phase(self) -> str:
        return self.phase

    def open_spotify_import(self) -> None:
        self.opened += 1
        self.phase = "input"

    def start_spotify_import(self, url: str) -> bool:
        self.started.append(url)
        self.phase = "choice"
        return True

    def apply_spotify_import(self, choice: str) -> None:
        self.applied.append(choice)

    def cancel_spotify_import(self) -> None:
        self.cancelled += 1
        self.phase = "input"

    def say(self, text: str, level: str = "info") -> None:
        self.said.append((text, level))

    def on_mode_change(self, mode: PlayerMode) -> None:
        self.mode_changes.append(mode)


class TestSpotifyMenuInputHandler(unittest.TestCase):
    def test_menu_key_S_paste_link_and_choose_replace_or_add(self) -> None:
        ih = InputHandler(create_default_registry())
        ctx = _SpotifyMenuCtx()
        ih.set_mode(PlayerMode.MENU, ctx)
        ih.handle_key(ctx, "S")
        self.assertEqual(ih.mode, PlayerMode.SPOTIFY)
        self.assertEqual(ctx.opened, 1)
        for ch in "https://open.spotify.com/track/abc123":
            ih.handle_key(ctx, ch)
        ih.handle_key(ctx, "enter")
        self.assertEqual(ctx.started, ["https://open.spotify.com/track/abc123"])
        self.assertEqual(ih.mode, PlayerMode.SPOTIFY)
        ih.handle_key(ctx, "r")
        self.assertEqual(ctx.applied, ["replace"])
        self.assertEqual(ih.mode, PlayerMode.NORMAL)

        # Add path
        ih.set_mode(PlayerMode.MENU, ctx)
        ih.handle_key(ctx, "S")
        ctx.phase = "input"
        for ch in "https://open.spotify.com/playlist/PL1":
            ih.handle_key(ctx, ch)
        ih.handle_key(ctx, "enter")
        ih.handle_key(ctx, "a")
        self.assertEqual(ctx.applied[-1], "add")
        self.assertEqual(ih.mode, PlayerMode.NORMAL)

        # Escape in choice cancels and returns to MENU
        ih.set_mode(PlayerMode.MENU, ctx)
        ih.handle_key(ctx, "S")
        ctx.phase = "choice"
        ih.handle_key(ctx, "esc")
        self.assertGreaterEqual(ctx.cancelled, 1)
        self.assertEqual(ih.mode, PlayerMode.MENU)


class TestSpotifyMenuAppIntegration(unittest.TestCase):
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

    def test_app_import_add_and_replace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / "Music"
            music.mkdir()
            initial = [
                create_test_audio(
                    music / "Initial One.mp3",
                    duration_secs=1.0,
                    tags={"title": "Initial One", "artist": "Init"},
                ),
                create_test_audio(
                    music / "Initial Two.mp3",
                    duration_secs=1.0,
                    tags={"title": "Initial Two", "artist": "Init"},
                ),
            ]
            incoming = [
                create_test_audio(
                    music / "Incoming A.mp3",
                    duration_secs=1.0,
                    tags={"title": "Incoming A", "artist": "New"},
                ),
                create_test_audio(
                    music / "Incoming B.mp3",
                    duration_secs=1.0,
                    tags={"title": "Incoming B", "artist": "New"},
                ),
            ]

            results = [
                ImportResult(paths=[str(incoming[0]), str(incoming[1])], requested=2, existing=2),
                ImportResult(paths=[str(incoming[1])], requested=1, existing=1),
            ]
            calls: list[str] = []

            def fake_import(url, *, progress_cb=None, cancel_cb=None):
                calls.append(url)
                if progress_cb:
                    progress_cb("working…")
                return results.pop(0)

            app = MP3PlayApp(
                [str(p) for p in initial],
                xdg_paths=XdgPaths(base_dir=root / "xdg"),
                audio_sink="fakesink",
                is_tty=False,
                stream=io.StringIO(),
                discover_async=False,
                mpris_enabled=False,
                save_session_on_exit=False,
                spotify_import_fn=fake_import,
            )
            try:
                self.assertTrue(app.start_spotify_import("https://open.spotify.com/playlist/P1"))
                self.assertTrue(self._pump_until(lambda: app.spotify_import_phase == "choice"))
                app.apply_spotify_import("replace")
                self.assertEqual(app.playlist.total, 2)
                self.assertEqual(
                    [tr.path for _, tr, _ in app.playlist.get_window(0, 2)],
                    [str(incoming[0].resolve()), str(incoming[1].resolve())],
                )

                self.assertTrue(app.start_spotify_import("https://open.spotify.com/track/T2"))
                self.assertTrue(self._pump_until(lambda: app.spotify_import_phase == "choice"))
                app.apply_spotify_import("add")
                self.assertEqual(app.playlist.total, 3)
                ordered = [tr.path for _, tr, _ in app.playlist.get_window(0, 3)]
                self.assertEqual(
                    ordered,
                    [
                        str(incoming[0].resolve()),
                        str(incoming[1].resolve()),
                        str(incoming[1].resolve()),
                    ],
                )
                self.assertEqual(len(calls), 2)
            finally:
                app.cleanup()

    def test_playlist_replace_tracks_resets_order_filters_and_queue(self) -> None:
        old = [Track(path="/tmp/a.mp3"), Track(path="/tmp/b.mp3")]
        pl = Playlist(old, shuffle=True)
        pl.apply_filter("a")
        pl.enqueue(0)
        new = [Track(path="/tmp/c.mp3"), Track(path="/tmp/d.mp3")]
        pl.replace_tracks(new)
        self.assertEqual([tr.path for _, tr, _ in pl.get_window(0, 2)], ["/tmp/c.mp3", "/tmp/d.mp3"])
        self.assertFalse(pl.shuffle)
        self.assertFalse(pl.is_filtered)
        self.assertEqual(pl.queue_len, 0)
        self.assertEqual(pl.current_index, 0)


if __name__ == "__main__":
    unittest.main()
