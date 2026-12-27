"""Tests for Spotify link resolution, canonical song hashing, local library
matching, yt-dlp download orchestration, CLI expansion, and MENU-mode import.
"""

from __future__ import annotations

import fcntl
import io
import json
import os
from pathlib import Path
import pty
import struct
import sys
import tempfile
import termios
import threading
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
    DownloadCancelledError,
    DownloadError,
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
    ImportEntry,
    ImportFailure,
    ImportResult,
    SpotifyImportCancelled,
    SpotifyImporter,
)
from mp3play.themes import strip_ansi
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

    def test_shared_cache_isolates_different_music_directories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dir_a = Path(td) / "DirA"
            dir_b = Path(td) / "DirB"
            dir_a.mkdir()
            dir_b.mkdir()
            fa = create_test_audio(
                dir_a / "Artist A - Song A.mp3",
                duration_secs=1.0,
                tags={"title": "Song A", "artist": "Artist A"},
            )
            fb = create_test_audio(
                dir_b / "Artist B - Song B.mp3",
                duration_secs=1.0,
                tags={"title": "Song B", "artist": "Artist B"},
            )
            cache = Path(td) / "shared_library.sqlite3"
            lib_a = SongLibrary(dir_a, cache_path=cache)
            lib_b = SongLibrary(dir_b, cache_path=cache)
            self.assertEqual(lib_a.scan(), {song_key("Song A", "Artist A"): str(fa.resolve())})
            self.assertEqual(lib_b.scan(), {song_key("Song B", "Artist B"): str(fb.resolve())})
            # DirA's cached row must still be present in SQLite after scanning DirB.
            cached_rows = lib_a._load_cache_rows()
            self.assertIn(str(fa.resolve()), cached_rows)
            self.assertIn(str(fb.resolve()), cached_rows)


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

    def test_album_and_legacy_user_playlist_urls_and_embed_album(self) -> None:
        self.assertEqual(
            parse_spotify_url("https://open.spotify.com/album/ALB42?si=xyz"),
            ("album", "ALB42"),
        )
        self.assertEqual(
            parse_spotify_url("spotify:album:ALB42"),
            ("album", "ALB42"),
        )
        self.assertEqual(
            parse_spotify_url("https://open.spotify.com/user/alice/playlist/PL77?si=1"),
            ("playlist", "PL77"),
        )
        self.assertEqual(
            parse_spotify_url("spotify:user:alice:playlist:PL77"),
            ("playlist", "PL77"),
        )
        self.assertEqual(
            parse_spotify_url("Check this out: https://open.spotify.com/album/ALB99"),
            ("album", "ALB99"),
        )

        # Embed album inherits album title, cover from visualIdentity, and splits NBSP artists
        payload = {
            "props": {
                "pageProps": {
                    "state": {
                        "data": {
                            "entity": {
                                "type": "album",
                                "name": "Midnight Album",
                                "visualIdentity": {
                                    "image": [{"url": "https://i.scdn.co/image/albcover"}]
                                },
                                "trackList": [
                                    {
                                        "title": "Intro",
                                        "subtitle": "Band A,\xa0Guest B",
                                        "duration": 145000,
                                        "uri": "spotify:track:tr1",
                                    }
                                ],
                            }
                        }
                    }
                }
            }
        }
        page = (
            '<html><script id="__NEXT_DATA__" type="application/json">'
            + json.dumps(payload)
            + "</script></html>"
        )
        resolver = SpotifyResolver(client_id="", client_secret="")
        with mock.patch.object(resolver, "_http_get", return_value=page) as get:
            tracks = resolver.resolve("https://open.spotify.com/album/ALB42")
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].album, "Midnight Album")
        self.assertEqual(tracks[0].artists, ("Band A", "Guest B"))
        self.assertEqual(tracks[0].cover_url, "https://i.scdn.co/image/albcover")
        self.assertIn("/embed/album/ALB42", get.call_args.args[0])

    def test_api_album_pagination_inherits_album_and_cover(self) -> None:
        resolver = SpotifyResolver(client_id="cid", client_secret="sec")
        album_resp = {
            "id": "ALB1",
            "name": "LP One",
            "images": [{"url": "http://img/lp1"}],
            "tracks": {
                "items": [{"id": "t1", "name": "Side A", "artists": [{"name": "Act"}], "duration_ms": 100000}],
                "offset": 0,
                "total": 2,
                "next": "https://api.spotify.com/v1/albums/ALB1/tracks?offset=1",
            },
        }
        page2 = {
            "items": [{"id": "t2", "name": "Side B", "artists": [{"name": "Act"}], "duration_ms": 110000}],
            "offset": 1,
            "total": 2,
            "next": None,
        }
        responses = [album_resp, page2]
        with mock.patch.object(resolver, "_api_get_json", side_effect=lambda _u, params=None: responses.pop(0)):
            tracks = resolver._resolve_api("album", "ALB1")
        self.assertEqual([t.title for t in tracks], ["Side A", "Side B"])
        self.assertTrue(all(t.album == "LP One" for t in tracks))
        self.assertTrue(all(t.cover_url == "http://img/lp1" for t in tracks))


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

    def test_candidate_scoring_rejects_30s_preview_clip(self) -> None:
        track = self._track()  # expected 200s
        preview = SearchCandidate(
            url="https://soundcloud.com/artist/song",
            title="Song A (feat. Guest)",
            uploader="Artist A",
            duration_secs=29.75,
            source="scsearch3",
        )
        self.assertLess(score_candidate(track, preview), 0.0)
        self.assertIsNone(select_candidate(track, [preview]))

    def test_format_selector_excludes_preview_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for fmt in ("mp3", "m4a", "opus", "flac", "wav"):
                sel = TrackDownloader(td, audio_format=fmt)._format_selector()
                branches = sel.split("/")
                self.assertTrue(branches)
                for branch in branches:
                    self.assertIn(
                        "format_id!*=?preview",
                        branch,
                        msg=f"{fmt} selector branch lacks preview filter: {branch}",
                    )

    def test_download_rejects_soundcloud_preview_only_result(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            calls: list[list[str]] = []

            def runner(cmd, _timeout):
                calls.append(list(cmd))
                if "--dump-single-json" in cmd:
                    query = cmd[-1]
                    if query.startswith("ytsearch5:"):
                        return SimpleNamespace(
                            returncode=1, stdout="", stderr="search exploded"
                        )
                    payload = {
                        "entries": [
                            {
                                "id": "sc-preview",
                                "title": "Artist A - Song A",
                                "channel": "Artist A",
                                "duration": 30,
                            }
                        ]
                    }
                    return SimpleNamespace(
                        returncode=0, stdout=json.dumps(payload), stderr=""
                    )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            dl = TrackDownloader(
                music,
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner,
                use_python_api=False,
            )
            with self.assertRaises(DownloadError) as ctx:
                dl.download(self._track())
            self.assertIn("failed to download", str(ctx.exception))
            self.assertTrue(all("--dump-single-json" in c for c in calls))
            self.assertFalse(list(music.glob("*.opus")))
            self.assertFalse(list(music.glob("*.mp3")))

    def test_download_rejects_preview_format_and_duration_info(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()

            class _FakeYoutubeDL:
                def __init__(self, opts: dict) -> None:
                    self.params = dict(opts)

                def extract_info(self, url: str, download: bool = False):
                    home = Path(self.params["paths"]["home"])
                    raw = home / "source.mp3"
                    raw.write_bytes(b"preview")
                    return {
                        "format_id": "http_29_0_preview",
                        "ext": "mp3",
                        "acodec": "mp3",
                        "duration": 30,
                        "requested_downloads": [
                            {
                                "filepath": str(raw),
                                "format_id": "http_mp3_1_0_preview",
                                "duration": 30,
                            }
                        ],
                    }

                def close(self) -> None:
                    return

            with mock.patch("yt_dlp.YoutubeDL", _FakeYoutubeDL):
                with TrackDownloader(
                    music,
                    ffmpeg_bin="/fake/ffmpeg",
                    use_python_api=True,
                ) as dl:
                    cand = SearchCandidate(
                        url="https://soundcloud.com/artist/song",
                        title="Artist A - Song A",
                        uploader="Artist A",
                        duration_secs=200.0,
                    )
                    wtd = tempfile.mkdtemp(prefix=".mp3play-", dir=str(music))
                    try:
                        with self.assertRaises(DownloadError) as ctx:
                            dl._download_raw_api(cand, wtd, track=self._track())
                        self.assertIn("preview", str(ctx.exception).lower())
                    finally:
                        import shutil

                        shutil.rmtree(wtd, ignore_errors=True)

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
                fmt_ext = cmd[cmd.index("--audio-format") + 1]
                src = Path(out_tpl.replace("%(ext)s", fmt_ext))
                src.write_bytes(b"raw-audio")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            # Default format is opus with METADATA_BLOCK_PICTURE ffmetadata cover embedding.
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
            self.assertEqual(Path(path).name, "Artist A - Song A.opus")
            self.assertEqual(Path(path).read_bytes(), b"tagged-audio")
            self.assertEqual(list(music.glob(".mp3play-*")), [])
            # Third call is ffmpeg tagging with canonical metadata + song key + ffmetadata cover.
            ff_cmd = calls[-1]
            self.assertEqual(ff_cmd[0], "/fake/ffmpeg")
            self.assertIn(f"title={track.title}", ff_cmd)
            self.assertIn(f"artist={track.artist}", ff_cmd)
            self.assertIn(f"comment={song_key(track.title, track.artist)}", ff_cmd)
            self.assertIn("-map_metadata", ff_cmd)
            self.assertTrue(any(str(a).endswith("cover.ffmetadata") for a in ff_cmd))

            # Explicit mp3 format embeds cover via ID3v2 attached video stream.
            calls.clear()
            dl_mp3 = TrackDownloader(
                music,
                audio_format="mp3",
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner,
                opener=lambda _url: b"\x89PNG\r\n\x1a\ncover",
            )
            path_mp3 = dl_mp3.download(track)
            self.assertEqual(Path(path_mp3).name, "Artist A - Song A.mp3")
            ff_mp3 = calls[-1]
            self.assertIn("-id3v2_version", ff_mp3)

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

    def test_download_cancellation_and_format_quality_flags(self) -> None:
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
                    Path(cmd[-1]).write_bytes(b"flac-tagged")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                out_tpl = cmd[cmd.index("-o") + 1]
                Path(out_tpl.replace("%(ext)s", "flac")).write_bytes(b"raw-flac")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            # Cancel immediately before search raises DownloadCancelledError
            dl_cancel = TrackDownloader(
                music, yt_dlp_cmd=["yt-dlp"], ffmpeg_bin="/fake/ffmpeg", runner=runner
            )
            with self.assertRaises(DownloadCancelledError):
                dl_cancel.download(self._track(), cancel_cb=lambda: True)
            self.assertEqual(calls, [])

            # Cancel after search before download raises DownloadCancelledError
            cancel_state = [False]

            def runner_cancel_after_search(cmd, timeout):
                res = runner(cmd, timeout)
                cancel_state[0] = True
                return res

            dl_mid = TrackDownloader(
                music,
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner_cancel_after_search,
            )
            with self.assertRaises(DownloadCancelledError):
                dl_mid.download(self._track(), cancel_cb=lambda: cancel_state[0])
            self.assertEqual(len(calls), 1)

            # FLAC forces --audio-quality 0; opus appends K for bitrate strings
            calls.clear()
            dl_flac = TrackDownloader(
                music,
                audio_format="flac",
                audio_quality="320",
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner,
            )
            out_path = dl_flac.download(self._track())
            self.assertTrue(out_path.endswith(".flac"))
            dl_cmd = calls[1]
            self.assertEqual(dl_cmd[dl_cmd.index("--audio-quality") + 1], "0")

            calls.clear()
            def runner_opus(cmd, timeout):
                calls.append(list(cmd))
                if "--dump-single-json" in cmd:
                    return SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps({
                            "entries": [{
                                "id": "vid2",
                                "title": "Artist A - Song A (Official Audio)",
                                "channel": "Artist A - Topic",
                                "duration": 200,
                            }]
                        }),
                        stderr="",
                    )
                if cmd[0] == "/fake/ffmpeg":
                    Path(cmd[-1]).write_bytes(b"opus-tagged")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                out_tpl = cmd[cmd.index("-o") + 1]
                Path(out_tpl.replace("%(ext)s", "opus")).write_bytes(b"raw-opus")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            dl_opus = TrackDownloader(
                music,
                audio_format="opus",
                audio_quality="192",
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner_opus,
            )
            dl_opus.download(self._track())
            self.assertEqual(calls[1][calls[1].index("--audio-quality") + 1], "192K")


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

    def test_import_items_and_download_cancelled_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            create_test_audio(
                root / "Artist A - Song A.mp3",
                duration_secs=1.0,
                tags={"title": "Song A", "artist": "Artist A"},
            )
            entries = [
                SpotifyTrack("id1", "Song A", ("Artist A",)),
                SpotifyTrack("id2", "Song B", ("Artist B",)),
                SpotifyTrack("id3", "Song C", ("Artist C",)),
            ]

            class _PartialDownloader:
                def download(self, track, *, progress_cb=None, cancel_cb=None):
                    if track.spotify_id == "id3":
                        raise RuntimeError("boom")
                    p = root / f"{track.artist} - {track.title}.mp3"
                    p.write_bytes(b"ok")
                    return str(p)

            importer = SpotifyImporter(
                root,
                resolver=_FakeResolver(entries),  # type: ignore[arg-type]
                downloader=_PartialDownloader(),  # type: ignore[arg-type]
                cache_path=Path(td) / "lib.sqlite3",
            )
            res = importer.import_url("https://open.spotify.com/playlist/P")
            self.assertEqual(
                [item.status for item in res.items],
                ["existing", "downloaded", "failed"],
            )
            self.assertEqual(res.items[2].detail, "boom")

            # DownloadCancelledError must abort the whole import, never become a per-track failure
            class _CancellingDownloader:
                def download(self, track, *, progress_cb=None, cancel_cb=None):
                    raise DownloadCancelledError("download cancelled")

            importer_cancel = SpotifyImporter(
                root,
                resolver=_FakeResolver([SpotifyTrack("id9", "New", ("Act",))]),  # type: ignore[arg-type]
                downloader=_CancellingDownloader(),  # type: ignore[arg-type]
                cache_path=Path(td) / "lib2.sqlite3",
            )
            with self.assertRaises(SpotifyImportCancelled):
                importer_cancel.import_url("https://open.spotify.com/track/id9")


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
        self.cleared_errors = 0
        self.preview_count = 0
        self.said: list[tuple[str, str]] = []
        self.view_mode = None
        self.mode_changes: list[PlayerMode] = []

    @property
    def spotify_import_phase(self) -> str:
        return self.phase

    @property
    def spotify_preview_count(self) -> int:
        return self.preview_count

    def open_spotify_import(self) -> None:
        self.opened += 1
        self.phase = "input"

    def clear_spotify_error(self) -> None:
        self.cleared_errors += 1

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

    def test_spotify_modal_word_editing_long_paste_and_preview_scrolling(self) -> None:
        ih = InputHandler(create_default_registry(), max_input=64)
        ctx = _SpotifyMenuCtx()
        ih.set_mode(PlayerMode.MENU, ctx)
        ih.handle_key(ctx, "S")

        # Word editing + error clearing on edit
        for ch in "hello world":
            ih.handle_key(ctx, ch)
        self.assertGreater(ctx.cleared_errors, 0)
        ih.handle_key(ctx, "ctrl-left")
        ih.handle_key(ctx, "ctrl-k")
        self.assertEqual(ih.buf, "hello ")
        ih.handle_key(ctx, "ctrl-u")
        self.assertEqual(ih.buf, "")

        # Long share URL (> 64 and > 256 chars) is NOT clipped prematurely
        long_url = "https://open.spotify.com/playlist/PL1?si=" + ("a" * 260)
        for ch in long_url:
            ih.handle_key(ctx, ch)
        self.assertEqual(ih.buf, long_url)

        # Preview scrolling in choice phase (j/k/pgdn/pgup/g/G)
        ctx.phase = "choice"
        ctx.preview_count = 15
        ih.handle_key(ctx, "j")
        self.assertEqual(ih.spotify_cursor, 1)
        ih.handle_key(ctx, "pgdn")
        self.assertEqual(ih.spotify_cursor, 11)
        ih.handle_key(ctx, "G")
        self.assertEqual(ih.spotify_cursor, 14)
        ih.handle_key(ctx, "pgup")
        self.assertEqual(ih.spotify_cursor, 4)
        ih.handle_key(ctx, "k")
        self.assertEqual(ih.spotify_cursor, 3)
        ih.handle_key(ctx, "g")
        self.assertEqual(ih.spotify_cursor, 0)

        # Esc during working phase cancels and returns to MENU
        ctx.phase = "working"
        cancels_before = ctx.cancelled
        ih.handle_key(ctx, "esc")
        self.assertEqual(ctx.cancelled, cancels_before + 1)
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

    def test_app_normal_commands_snapshot_fields_and_cli_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / "CustomMusic"
            music.mkdir()
            alt_dir = root / "AltMusic"
            alt_dir.mkdir()
            t1 = create_test_audio(
                music / "Initial.mp3",
                duration_secs=1.0,
                tags={"title": "Initial", "artist": "Init"},
            )
            t2 = create_test_audio(
                music / "Added.mp3",
                duration_secs=1.0,
                tags={"title": "Added Song", "artist": "Spot"},
            )
            t3 = create_test_audio(
                music / "Replaced.mp3",
                duration_secs=1.0,
                tags={"title": "Replaced Song", "artist": "Spot"},
            )

            # 1. Verify CLI forwards --music-dir and --no-download to MP3PlayApp
            captured: dict[str, object] = {}
            orig_run = MP3PlayApp.run

            def _capture_run(self_app: MP3PlayApp) -> int:
                captured["music_dir"] = self_app.music_dir
                captured["download_missing"] = self_app.spotify_download_missing
                snap = self_app.build_snapshot()
                captured["snap_format"] = snap.spotify_format
                captured["snap_dir"] = snap.spotify_music_dir
                GLib.timeout_add(40, lambda: (self_app.quit(), False)[1])
                return orig_run(self_app)

            MP3PlayApp.run = _capture_run  # type: ignore[method-assign]
            try:
                rc = cli_main(
                    ["--music-dir", str(music), "--no-download", "--no-mpris", str(t1)],
                    xdg_paths=XdgPaths(base_dir=root / "xdg_cli"),
                    audio_sink="fakesink",
                    is_tty=False,
                    stream=io.StringIO(),
                    stderr=io.StringIO(),
                )
            finally:
                MP3PlayApp.run = orig_run  # type: ignore[method-assign]

            self.assertEqual(rc, 0)
            self.assertEqual(captured["music_dir"], str(music.resolve()))
            self.assertEqual(captured["download_missing"], False)
            self.assertEqual(captured["snap_format"], "local-only")
            self.assertTrue(str(captured["snap_dir"]).endswith("CustomMusic"))

            # 2. Verify NORMAL commands (`spotify dir`, `download`, `status`, `add`, `replace`, bare URL, `add <url>`)
            out_buf = io.StringIO()
            tr_added = SpotifyTrack("id2", "Added Song", ("Spot",))
            tr_rep = SpotifyTrack("id3", "Replaced Song", ("Spot",))
            tr_miss = SpotifyTrack("id4", "Missing Song", ("Spot",))

            def fake_import(url, *, progress_cb=None, cancel_cb=None):
                if progress_cb:
                    progress_cb(f"fetching {url}")
                if "ADD" in url:
                    return ImportResult(
                        paths=[str(t2)],
                        requested=2,
                        downloaded=1,
                        missing=[tr_miss],
                        items=[
                            ImportEntry(tr_added, "downloaded", str(t2)),
                            ImportEntry(tr_miss, "missing", None, "not in library"),
                        ],
                    )
                if "REP" in url:
                    return ImportResult(
                        paths=[str(t3)],
                        requested=1,
                        existing=1,
                        items=[ImportEntry(tr_rep, "existing", str(t3))],
                    )
                return ImportResult(
                    paths=[str(t2), str(t3)],
                    requested=2,
                    downloaded=1,
                    existing=1,
                    items=[
                        ImportEntry(tr_added, "downloaded", str(t2)),
                        ImportEntry(tr_rep, "existing", str(t3)),
                    ],
                )

            app = MP3PlayApp(
                [str(t1)],
                config=AppConfig(download_format="flac"),
                xdg_paths=XdgPaths(base_dir=root / "xdg_cmd"),
                audio_sink="fakesink",
                is_tty=False,
                stream=out_buf,
                discover_async=False,
                mpris_enabled=False,
                save_session_on_exit=False,
                music_dir=music,
                spotify_download_missing=False,
                spotify_import_fn=fake_import,
            )
            try:
                snap0 = app.build_snapshot()
                self.assertEqual(snap0.spotify_format, "local-only")
                self.assertTrue(snap0.spotify_music_dir.endswith("CustomMusic"))

                # spotify download on -> switches snapshot format to configured "flac"
                app.execute_command("spotify download on")
                self.assertTrue(app.spotify_download_missing)
                self.assertEqual(app.build_snapshot().spotify_format, "flac")

                # spotify dir <path>
                app.execute_command(f'spotify dir "{alt_dir}"')
                self.assertEqual(app.music_dir, str(alt_dir.resolve()))

                # spotify status (prints block in non-TTY)
                app.execute_command("spotify status")
                self.assertIn("Spotify Import:", out_buf.getvalue())
                self.assertIn("AltMusic", out_buf.getvalue())

                # spotify add <url> auto-appends without manual confirmation
                app.execute_command("spotify add https://open.spotify.com/album/ADD1")
                self.assertTrue(self._pump_until(lambda: app.playlist.total == 2))
                self.assertEqual(app.spotify_import_phase, "input")

                # spotify replace <url> auto-replaces playlist
                app.execute_command("spotify replace https://open.spotify.com/playlist/REP1")
                self.assertTrue(
                    self._pump_until(
                        lambda: app.playlist.total == 1
                        and app.playlist.current() is not None
                        and app.playlist.current().path == str(t3.resolve())
                    )
                )

                # `add <spotify-url>` appends via Spotify importer
                app.execute_command("add https://open.spotify.com/track/ADD2")
                self.assertTrue(self._pump_until(lambda: app.playlist.total == 2))

                # Bare Spotify URL paste -> enters choice phase with populated preview & summary
                app.execute_command("https://open.spotify.com/album/PROMPT1")
                self.assertTrue(self._pump_until(lambda: app.spotify_import_phase == "choice"))
                snap_choice = app.build_snapshot()
                self.assertEqual(snap_choice.spotify_phase, "choice")
                self.assertIn("2 track(s) ready", snap_choice.spotify_summary)
                self.assertEqual(len(snap_choice.spotify_preview), 2)
                self.assertEqual(snap_choice.spotify_preview[0][0], "downloaded")
                self.assertEqual(snap_choice.spotify_preview[1][0], "existing")

                # Applying ready choice via NORMAL command `spotify add`
                app.execute_command("spotify add")
                self.assertEqual(app.playlist.total, 4)
                self.assertEqual(app.spotify_import_phase, "input")
            finally:
                app.cleanup()

    def test_cancel_and_restart_guards_against_stale_worker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = create_test_audio(root / "one.mp3", duration_secs=1.0)
            t2 = create_test_audio(root / "two.mp3", duration_secs=1.0)
            gate1 = threading.Event()
            started1 = threading.Event()

            def fake_import(url, *, progress_cb=None, cancel_cb=None):
                if "SLOW" in url:
                    started1.set()
                    gate1.wait(timeout=3.0)
                    return ImportResult(paths=[str(t1)], requested=1, existing=1)
                return ImportResult(paths=[str(t2)], requested=1, existing=1)

            app = MP3PlayApp(
                [str(t1)],
                xdg_paths=XdgPaths(base_dir=root / "xdg_race"),
                audio_sink="fakesink",
                is_tty=False,
                stream=io.StringIO(),
                discover_async=False,
                mpris_enabled=False,
                save_session_on_exit=False,
                spotify_import_fn=fake_import,
            )
            try:
                self.assertTrue(app.start_spotify_import("https://open.spotify.com/track/SLOW"))
                self.assertTrue(started1.wait(timeout=2.0))
                app.cancel_spotify_import()
                self.assertEqual(app.spotify_import_phase, "input")

                # Immediately start a second import before worker 1 finishes
                self.assertTrue(app.start_spotify_import("https://open.spotify.com/track/FAST"))
                self.assertTrue(self._pump_until(lambda: app.spotify_import_phase == "choice"))
                # Now let stale worker 1 finish and pump GLib loop
                gate1.set()
                time.sleep(0.05)
                self._pump_until(lambda: False, timeout=0.1)
                # Worker 2's choice result must still be intact!
                self.assertEqual(app.spotify_import_phase, "choice")
                app.apply_spotify_import("replace")
                self.assertEqual(app.playlist.current().path, str(t2.resolve()))  # type: ignore[union-attr]
            finally:
                gate1.set()
                app.cleanup()

    def test_pty_menu_spotify_paste_browse_and_replace_e2e(self) -> None:
        """Real PTY E2E: MENU -> S -> paste Spotify link -> browse preview -> r replace -> quit."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1 = create_test_audio(
                root / "Initial.mp3",
                duration_secs=3.0,
                tags={"title": "Initial Track", "artist": "Init"},
            )
            t2 = create_test_audio(
                root / "SpotOne.mp3",
                duration_secs=3.0,
                tags={"title": "Spotify Hit One", "artist": "Band"},
            )
            t3 = create_test_audio(
                root / "SpotTwo.mp3",
                duration_secs=3.0,
                tags={"title": "Spotify Hit Two", "artist": "Band"},
            )

            def fake_import(url, *, progress_cb=None, cancel_cb=None):
                if progress_cb:
                    progress_cb("Matching ~/Music…")
                return ImportResult(
                    paths=[str(t2), str(t3)],
                    requested=2,
                    downloaded=1,
                    existing=1,
                    items=[
                        ImportEntry(SpotifyTrack("s1", "Spotify Hit One", ("Band",)), "downloaded", str(t2)),
                        ImportEntry(SpotifyTrack("s2", "Spotify Hit Two", ("Band",)), "existing", str(t3)),
                    ],
                )

            master_fd, slave_fd = pty.openpty()
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 28, 100, 0, 0))
            os.set_blocking(master_fd, False)
            slave_out = os.fdopen(
                os.dup(slave_fd), "w", buffering=1, encoding="utf-8", errors="replace"
            )
            rendered_chunks: list[str] = []

            def _drain() -> None:
                while True:
                    try:
                        chunk = os.read(master_fd, 65536)
                        if not chunk:
                            break
                        rendered_chunks.append(chunk.decode("utf-8", errors="replace"))
                    except BlockingIOError:
                        break

            try:
                app = MP3PlayApp(
                    [str(t1)],
                    xdg_paths=XdgPaths(base_dir=root / "xdg_pty_sp"),
                    audio_sink="fakesink",
                    is_tty=True,
                    mpris_enabled=False,
                    stream=slave_out,
                    stdin_fd=slave_fd,
                    discover_async=False,
                    save_session_on_exit=False,
                    music_dir=root,
                    spotify_import_fn=fake_import,
                )

                events = [
                    (120, b"m"),                                          # MENU mode
                    (200, b"S"),                                          # SPOTIFY modal
                    (280, b"https://open.spotify.com/album/ALBPTY123"),   # paste link
                    (360, b"\r"),                                         # Enter to fetch
                    (620, b"j"),                                          # scroll preview down
                    (700, b"k"),                                          # scroll preview up
                    (780, b"r"),                                          # replace playlist
                    (920, b"m"),                                          # MENU mode
                    (980, b"q"),                                          # quit cleanly
                ]
                for ms, payload in events:
                    def _send(data: bytes = payload) -> bool:
                        os.write(master_fd, data)
                        _drain()
                        return False

                    GLib.timeout_add(ms, _send)

                GLib.timeout_add(5000, lambda: (app.quit(), False)[1])
                rc = app.run()
                _drain()

                self.assertEqual(rc, 0)
                self.assertEqual(app.playlist.total, 2)
                self.assertEqual(
                    [tr.path for _, tr, _ in app.playlist.get_window(0, 2)],
                    [str(t2.resolve()), str(t3.resolve())],
                )
                plain_screen = strip_ansi("".join(rendered_chunks))
                self.assertIn("Spotify Import", plain_screen)
                self.assertIn("Valid Spotify album", plain_screen)
                self.assertIn("[NEW]", plain_screen)
                self.assertIn("[LOCAL]", plain_screen)
            finally:
                slave_out.close()
                os.close(slave_fd)
                os.close(master_fd)

    def test_spotify_ctrl_v_paste_playlist_S_shortcut_and_popen_cancel(self) -> None:
        """Ctrl-V pastes clipboard into SPOTIFY modal, S opens from PLAYLIST, Popen cancel stops fast."""
        ih = InputHandler(create_default_registry())
        ctx = _SpotifyMenuCtx()
        ctx.total_tracks = 3
        ctx.current_track_index = 0
        ctx.read_clipboard = lambda: "https://open.spotify.com/track/CLIP123\n"

        # PLAYLIST -> S -> Ctrl-V -> Esc returns to PLAYLIST
        ih.set_mode(PlayerMode.PLAYLIST, ctx)
        ih.handle_key(ctx, "S")
        self.assertEqual(ih.mode, PlayerMode.SPOTIFY)
        ih.handle_key(ctx, "ctrl-v")
        self.assertEqual(ih.buf, "https://open.spotify.com/track/CLIP123")
        ih.handle_key(ctx, "esc")
        self.assertEqual(ih.mode, PlayerMode.PLAYLIST)

        # Mid-subprocess cancellation terminates child process quickly
        from mp3play.downloader import DownloadCancelledError

        with tempfile.TemporaryDirectory() as td:
            dl = TrackDownloader(td, yt_dlp_cmd=["yt-dlp"], ffmpeg_bin="/fake/ffmpeg")
            cancel_flag = [False]
            t_start = time.monotonic()

            def _cancel_after() -> bool:
                if time.monotonic() - t_start >= 0.08:
                    cancel_flag[0] = True
                return cancel_flag[0]

            with self.assertRaises(DownloadCancelledError):
                dl._run([sys.executable, "-c", "import time; time.sleep(10)"], 10.0, cancel_cb=_cancel_after)
            self.assertLess(time.monotonic() - t_start, 2.5)


if __name__ == "__main__":
    unittest.main()
