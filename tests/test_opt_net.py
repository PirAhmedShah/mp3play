"""Regression, parity, concurrency, and optimization tests for
mp3play.spotify, mp3play.downloader, and mp3play.spotify_import.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import difflib
import gzip
import http.server
import io
import json
import os
from pathlib import Path
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error
import urllib.request

from mp3play.downloader import (
    DownloadCancelledError,
    DownloadError,
    DownloadFailureInfo,
    DownloadProgress,
    DownloadResult,
    SearchCandidate,
    TrackDownloader,
    _TrackProgressTracker,
    _VERSION_WORDS,
    _extract_ytdlp_progress_fraction,
    _parse_search_entries,
    classify_download_error,
    score_candidate,
    select_candidate,
    select_candidates,
)
from mp3play.library import SongLibrary
from mp3play.songkey import canonical_artist, canonical_title, song_key
from mp3play.spotify import (
    SpotifyCancelledError,
    SpotifyError,
    SpotifyResolver,
    SpotifyTrack,
    _find_next_data_span,
    _first_image_url,
    _normalize_duration_ms,
    _split_artists_text,
    is_spotify_url,
    parse_spotify_url,
)
from mp3play.spotify_import import (
    SpotifyImportCancelled,
    SpotifyImporter,
)


def _reference_score_candidate(track: SpotifyTrack, candidate: SearchCandidate) -> float:
    """Unoptimized reference implementation of score_candidate for parity checks."""
    exp_title = canonical_title(track.title)
    exp_artist = canonical_artist(track.artist)
    cand_title = canonical_title(candidate.title)
    if not exp_title or not cand_title:
        return 0.0
    cand_all = f"{candidate.title} {candidate.uploader}".casefold()
    cand_words = set(canonical_title(candidate.title).split()) | set(
        canonical_title(candidate.uploader).split()
    )
    exp_low = f"{track.title} {track.artist}".casefold()
    cand_low = f"{candidate.title} {candidate.uploader}".casefold()
    for marker in _VERSION_WORDS:
        if re.search(rf"\b{re.escape(marker)}\b", cand_low) and not re.search(
            rf"\b{re.escape(marker)}\b", exp_low
        ):
            return -1.0
    if candidate.duration_secs > 0:
        is_sc = candidate.source.lower().startswith("scsearch") or "soundcloud.com" in candidate.url.lower()
        expected_s = track.duration_ms / 1000.0 if track.duration_ms > 0 else 0.0
        if is_sc and candidate.duration_secs <= 35.0 and (expected_s <= 0.0 or expected_s > 40.0):
            return -1.0
        if expected_s > 0.0:
            tolerance = expected_s * 0.22
            if tolerance < 25.0:
                tolerance = 25.0
            if abs(candidate.duration_secs - expected_s) > tolerance:
                return -1.0
    seq = difflib.SequenceMatcher(None, exp_title, cand_title).ratio()
    exp_t_words = tuple(w for w in canonical_title(track.title).split() if w)
    title_cov = (
        sum(1 for w in exp_t_words if w in cand_words) / len(exp_t_words)
        if exp_t_words
        else 0.0
    )
    title_score = max(seq, title_cov)
    exp_a_words = (
        tuple(w for w in canonical_title(exp_artist).split() if w) if exp_artist else ()
    )
    artist_cov = (
        sum(1 for w in exp_a_words if w in cand_words) / len(exp_a_words)
        if exp_a_words
        else 0.0
    )
    artist_seq = difflib.SequenceMatcher(None, exp_artist.casefold(), cand_all).ratio()
    artist_score = max(artist_cov, min(1.0, artist_seq * 1.15))
    if exp_a_words and artist_score < 0.25:
        return -1.0
    duration_score = 0.6
    if track.duration_ms > 0 and candidate.duration_secs > 0:
        diff = abs(candidate.duration_secs - track.duration_ms / 1000.0)
        if diff <= 5:
            duration_score = 1.0
        elif diff <= 15:
            duration_score = 0.75
        elif diff <= 30:
            duration_score = 0.45
        else:
            duration_score = 0.0
    score = 0.58 * title_score + 0.30 * artist_score + 0.12 * duration_score
    if re.search(r"\b(topic|official audio|official)\b", cand_all):
        score += 0.05
    if "vevo" in cand_all:
        score += 0.03
    if track.duration_ms > 0 and candidate.duration_secs > 0:
        if abs(candidate.duration_secs - track.duration_ms / 1000.0) > 90:
            score -= 0.25
    return max(-1.0, min(1.3, score))


class TestLazyImportsNetModules(unittest.TestCase):
    def test_spotify_and_downloader_defer_heavy_network_imports(self) -> None:
        """Importing spotify/downloader/spotify_import must not eagerly load requests/urllib.request/concurrent.futures."""
        lib_dir = str(Path(__file__).resolve().parent.parent / "lib")
        env = dict(os.environ)
        env["PYTHONPATH"] = lib_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys\n"
            "import mp3play.spotify as sp\n"
            "assert sp.is_spotify_url('https://open.spotify.com/track/abc123')\n"
            "assert not sp.is_spotify_url('/home/user/Music/song.mp3')\n"
            "heavy = [m for m in ('requests', 'urllib.request', 'concurrent.futures', 'json', 'html') if m in sys.modules]\n"
            "assert not heavy, f'spotify eagerly imported: {heavy}'\n"
            "import mp3play.downloader as dl\n"
            "heavy_dl = [m for m in ('requests', 'urllib.request', 'concurrent.futures', 'shutil', 'subprocess') if m in sys.modules]\n"
            "assert not heavy_dl, f'downloader eagerly imported: {heavy_dl}'\n"
            "import mp3play.spotify_import as si\n"
            "heavy_si = [m for m in ('requests', 'urllib.request', 'concurrent.futures') if m in sys.modules]\n"
            "assert not heavy_si, f'spotify_import eagerly imported: {heavy_si}'\n"
            "print('OK')\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "OK")


class TestSpotifyOptCorrectnessAndCaching(unittest.TestCase):
    def test_url_parsing_edge_cases_and_precedence(self) -> None:
        cases = [
            ("https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT", ("track", "4cOdK2wGLETKBW3PvgPWqT")),
            ("https://open.spotify.com/track/abc123?si=xyz&nd=1", ("track", "abc123")),
            ("HTTP://OPEN.SPOTIFY.COM/INTL-DE/ALBUM/Alb99", ("album", "Alb99")),
            ("https://open.spotify.com/embed/playlist/PL42?utm=1", ("playlist", "PL42")),
            ("https://open.spotify.com/user/bob/playlist/PL77", ("playlist", "PL77")),
            ("spotify:track:Trk001", ("track", "Trk001")),
            ("SPOTIFY:ALBUM:Alb002", ("album", "Alb002")),
            ("spotify:user:bob:playlist:PL88", ("playlist", "PL88")),
            ("spotify:track:abc123?extra=1", ("track", "abc123")),
            # Precedence: URL wins over URI when both appear in the same share string.
            ("spotify:track:URI1 https://open.spotify.com/track/URL2", ("track", "URL2")),
            # Rejections
            ("", None),
            ("   ", None),
            (None, None),
            ("/home/user/Music/Spotify Downloads/01.mp3", None),
            ("https://youtube.com/watch?v=dQw4w9WgXcQ", None),
            ("spotify:artist:12345", None),
            ("https://open.spotify.com/artist/12345", None),
        ]
        for raw, expected in cases:
            self.assertEqual(parse_spotify_url(raw), expected, msg=f"raw={raw!r}")
            self.assertEqual(is_spotify_url(raw), expected is not None, msg=f"raw={raw!r}")

    def test_helpers_and_track_properties(self) -> None:
        self.assertEqual(_normalize_duration_ms(201000), 201000)
        self.assertEqual(_normalize_duration_ms(180), 180000)
        self.assertEqual(_normalize_duration_ms(0), 0)
        self.assertEqual(_normalize_duration_ms(-5), 0)
        self.assertEqual(_normalize_duration_ms(True), 0)
        self.assertEqual(_normalize_duration_ms(None), 0)
        self.assertEqual(_normalize_duration_ms(float("nan")), 0)
        self.assertEqual(_normalize_duration_ms(float("inf")), 0)
        self.assertEqual(_normalize_duration_ms("180.5"), 180500)

        self.assertEqual(_split_artists_text("Solo Artist"), ["Solo Artist"])
        self.assertEqual(_split_artists_text("A,\xa0B , , C "), ["A", "B", "C"])
        self.assertEqual(_split_artists_text("  \xa0 "), [])

        self.assertEqual(_first_image_url(None), "")
        self.assertEqual(_first_image_url([]), "")
        self.assertEqual(_first_image_url([{"url": "https://img/1"}]), "https://img/1")
        self.assertEqual(
            _first_image_url({"image": [{"url": "https://img/vis"}]}),
            "https://img/vis",
        )

        self.assertEqual(SpotifyTrack("1", "T", ()).artist, "")
        self.assertEqual(SpotifyTrack("1", "T", ("Solo",)).artist, "Solo")
        self.assertEqual(SpotifyTrack("1", "T", ("A", "B")).artist, "A, B")
        self.assertEqual(SpotifyTrack("1", "T", ("A", "", "C")).artist, "A, C")
        self.assertEqual(SpotifyTrack("1", "T", ("A", "B")).display_label, "A, B - T")

    def test_next_data_span_entities_uppercase_and_trailing_garbage(self) -> None:
        payload = {"props": {"pageProps": {"state": {"data": {"entity": {
            "trackList": [{"title": "R&B Hit", "subtitle": "A, B", "duration": 120, "uri": "spotify:track:Tr1"}]
        }}}}}}
        # 1. Zero-copy path (no '&'), with whitespace and decoy attribute before real tag
        page_plain = (
            '<html><div data-id="__NEXT_DATA__">nope</div>'
            '<script type="application/json" id="__NEXT_DATA__">  '
            + json.dumps(payload).replace("R&B", "RnB")
            + "  </script></html>"
        )
        resolver = SpotifyResolver(client_id="", client_secret="")
        with mock.patch.object(resolver, "_http_get", return_value=page_plain):
            tracks = resolver._resolve_embed("playlist", "PL1")
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].title, "RnB Hit")
        self.assertEqual(tracks[0].spotify_id, "Tr1")

        # 2. Entity unescaping path ('&amp;') + uppercase </SCRIPT>
        page_ent = (
            '<html><SCRIPT ID="__NEXT_DATA__">'
            + json.dumps(payload).replace("R&B", "R&amp;B")
            + "</SCRIPT></html>"
        )
        with mock.patch.object(resolver, "_http_get", return_value=page_ent):
            tracks_ent = resolver._resolve_embed("playlist", "PL2")
        self.assertEqual(tracks_ent[0].title, "R&B Hit")

        # 3. Trailing garbage inside __NEXT_DATA__ must still raise SpotifyError
        page_bad = '<html><script id="__NEXT_DATA__">{"a": 1} TRAILING</script></html>'
        with mock.patch.object(resolver, "_http_get", return_value=page_bad):
            with self.assertRaises(SpotifyError):
                resolver._resolve_embed("playlist", "PLBAD")

        # 4. Single-pass fallback tree walk: prefers trackList over single track, falls back to single track
        tree_single = {
            "noise": [{"title": "Ignored", "type": "other"}] * 20,
            "deep": {"node": {"type": "track", "title": "Solo Track", "subtitle": "Act", "uri": "spotify:track:S1"}},
        }
        res_single = SpotifyResolver._extract_embed_tracks(tree_single)
        self.assertEqual([t.title for t in res_single], ["Solo Track"])
        self.assertEqual(res_single[0].spotify_id, "S1")

    def test_bounded_lru_ttl_cache_hook_invalidation_and_single_flight(self) -> None:
        def _embed_page(title: str) -> str:
            payload = {
                "props": {"pageProps": {"state": {"data": {"entity": {
                    "trackList": [{"title": title, "subtitle": "Art", "duration": 180000, "uri": "spotify:track:T1"}]
                }}}}}
            }
            return f'<html><script id="__NEXT_DATA__">{json.dumps(payload)}</script></html>'

        # 1. Canonical URL variants share one cache entry; mutating returned list doesn't corrupt cache.
        resolver = SpotifyResolver(client_id="", client_secret="", cache_maxsize=2, cache_ttl=60.0)
        with mock.patch.object(resolver, "_http_get", return_value=_embed_page("Hit A")) as get_mock:
            t1 = resolver.resolve("https://open.spotify.com/playlist/PL1?si=1")
            t1.clear()  # caller mutates returned list
            t2 = resolver.resolve("spotify:playlist:PL1")
            t3 = resolver.resolve("https://open.spotify.com/intl-fr/playlist/PL1")
        self.assertEqual(get_mock.call_count, 1)
        self.assertEqual([t.title for t in t2], ["Hit A"])
        self.assertEqual([t.title for t in t3], ["Hit A"])

        # 2. Re-patching _http_get on the SAME resolver automatically invalidates cache.
        with mock.patch.object(resolver, "_http_get", return_value=_embed_page("Hit B")) as get_mock2:
            t4 = resolver.resolve("https://open.spotify.com/playlist/PL1")
        self.assertEqual(get_mock2.call_count, 1)
        self.assertEqual([t.title for t in t4], ["Hit B"])

        # 3. Bounded LRU eviction (maxsize=2) + clear_cache().
        calls: list[str] = []
        with mock.patch.object(
            resolver,
            "_http_get",
            side_effect=lambda u, headers=None: (calls.append(u), _embed_page(u))[1],
        ):
            resolver.clear_cache()
            resolver.resolve("https://open.spotify.com/playlist/A")
            resolver.resolve("https://open.spotify.com/playlist/B")
            resolver.resolve("https://open.spotify.com/playlist/A")  # refreshes A
            resolver.resolve("https://open.spotify.com/playlist/C")  # evicts B
            resolver.resolve("https://open.spotify.com/playlist/A")  # still cached
            resolver.resolve("https://open.spotify.com/playlist/B")  # re-fetched
        self.assertEqual(len(calls), 4)

        # 4. Concurrent single-flight deduplication: 6 threads resolve same URL -> 1 HTTP fetch.
        sf_resolver = SpotifyResolver(client_id="", client_secret="")
        sf_calls = [0]
        sf_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def slow_get(_u, headers=None):
            with sf_lock:
                sf_calls[0] += 1
            time.sleep(0.04)
            return _embed_page("Shared Hit")

        with mock.patch.object(sf_resolver, "_http_get", side_effect=slow_get):
            def _worker(i: int) -> list[SpotifyTrack]:
                barrier.wait(timeout=5.0)
                u = (
                    "https://open.spotify.com/playlist/SF1"
                    if i % 2 == 0
                    else "spotify:playlist:SF1"
                )
                return sf_resolver.resolve(u)

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(_worker, range(6)))

        self.assertEqual(sf_calls[0], 1)
        self.assertTrue(all(len(r) == 1 and r[0].title == "Shared Hit" for r in results))

        # 5. Cancelled call still raises SpotifyCancelledError even on a warm cache.
        with self.assertRaises(SpotifyCancelledError):
            sf_resolver.resolve("https://open.spotify.com/playlist/SF1", cancel_cb=lambda: True)

    def test_token_expiry_401_refresh_429_retry_and_urlopen_mock_compat(self) -> None:
        # 1. Token 401 automatic refresh (retries once with new token).
        auth_headers_seen: list[str] = []
        token_counter = [0]

        def opener_401(url: str, headers=None):
            auth = (headers or {}).get("Authorization", "")
            auth_headers_seen.append(auth)
            if auth == "Bearer stale-tok":
                raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b""))
            return json.dumps({
                "id": "t1",
                "name": "Refreshed Track",
                "artists": [{"name": "Act"}],
                "duration_ms": 120000,
            })

        resolver = SpotifyResolver(
            client_id="cid",
            client_secret="sec",
            opener=opener_401,
            max_retries=1,
            retry_backoff=0.01,
        )
        resolver._token = "stale-tok"

        def fake_post(_data, _headers):
            token_counter[0] += 1
            return {"access_token": f"fresh-tok-{token_counter[0]}", "expires_in": 3600}

        with mock.patch.object(resolver, "_http_post_token", side_effect=fake_post):
            tracks = resolver.resolve("https://open.spotify.com/track/t1")
        self.assertEqual(token_counter[0], 1)
        self.assertEqual(auth_headers_seen, ["Bearer stale-tok", "Bearer fresh-tok-1"])
        self.assertEqual([t.title for t in tracks], ["Refreshed Track"])

        # 2. 429 Retry-After retry succeeds, and cancellation during retry aborts immediately.
        attempts = [0]

        def opener_429(url: str, headers=None):
            attempts[0] += 1
            if attempts[0] == 1:
                raise urllib.error.HTTPError(
                    url, 429, "Too Many Requests", {"Retry-After": "0.01"}, io.BytesIO(b"")
                )
            return '{"id": "t2", "name": "After 429", "artists": [{"name": "Act"}], "duration_ms": 90000}'

        r429 = SpotifyResolver(
            client_id="cid",
            client_secret="sec",
            opener=opener_429,
            max_retries=2,
            retry_backoff=0.01,
        )
        r429._token = "tok"
        tracks429 = r429.resolve("https://open.spotify.com/track/t2")
        self.assertEqual(attempts[0], 2)
        self.assertEqual(tracks429[0].title, "After 429")

        # 3. Monkeypatching urllib.request.urlopen works even when requests is installed, including gzip!
        embed_body = (
            '<html><script id="__NEXT_DATA__">'
            + json.dumps({
                "props": {"pageProps": {"state": {"data": {"entity": {
                    "trackList": [{"title": "Gzip Song", "subtitle": "Zip Artist", "duration": 200000, "uri": "spotify:track:GZ1"}]
                }}}}}
            })
            + "</script></html>"
        ).encode("utf-8")
        gz_bytes = gzip.compress(embed_body)

        class _FakeResp:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self.headers = {"Content-Encoding": "gzip"}

            def read(self) -> bytes:
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        r_urlopen = SpotifyResolver(client_id="", client_secret="")
        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(gz_bytes)) as u_mock:
            gz_tracks = r_urlopen.resolve("https://open.spotify.com/track/GZ1")
        self.assertEqual(u_mock.call_count, 1)
        self.assertEqual(gz_tracks[0].title, "Gzip Song")
        self.assertEqual(gz_tracks[0].spotify_id, "GZ1")

    def test_large_500_track_api_parallel_pagination_and_order(self) -> None:
        """500-track API playlist resolves all 500 tracks in exact order with worker-side parsing."""
        total = 500
        page_size = 100
        pages = {}
        for off in range(0, total, page_size):
            pages[off] = json.dumps({
                "items": [
                    {
                        "track": {
                            "id": f"trk{off + j:04d}",
                            "name": f"Song {off + j}",
                            "artists": [{"name": f"Artist {(off + j) % 25}"}],
                            "album": {"name": "Big PL", "images": [{"url": "https://img/c"}]},
                            "duration_ms": 180_000 + j * 1000,
                            "external_ids": {"isrc": f"US{off + j:06d}"},
                        }
                    }
                    for j in range(page_size)
                ],
                "offset": off,
                "limit": page_size,
                "total": total,
                "next": None,
            })

        resolver = SpotifyResolver(client_id="cid", client_secret="sec")
        resolver._token = "tok"

        def fake_get(url: str, headers=None) -> str:
            off = int(url.split("offset=")[1].split("&")[0]) if "offset=" in url else 0
            return pages[off]

        with mock.patch.object(resolver, "_http_get", side_effect=fake_get):
            tracks = resolver.resolve("https://open.spotify.com/playlist/PL500")
        self.assertEqual(len(tracks), 500)
        self.assertEqual([t.spotify_id for t in tracks], [f"trk{i:04d}" for i in range(500)])
        self.assertEqual(tracks[0].title, "Song 0")
        self.assertEqual(tracks[499].title, "Song 499")


class TestDownloaderOptParityAndStreaming(unittest.TestCase):
    def test_score_candidate_and_select_candidate_exact_parity(self) -> None:
        """Optimized score_candidate / select_candidate match reference implementation bit-for-bit."""
        tracks = [
            SpotifyTrack("1", "Midnight City", ("M83",), duration_ms=243_000),
            SpotifyTrack("2", "Hello (Live)", ("Adele", "Guest"), duration_ms=295_000),
            SpotifyTrack("3", "Sunset (Remastered 2020)", ("The Midnight",), duration_ms=210_000),
            SpotifyTrack("4", "Solo Instrumental Track", ("",), duration_ms=0),
            SpotifyTrack("5", "", ("No Title",), duration_ms=100_000),
        ]
        candidates = [
            SearchCandidate("http://1", "M83 - Midnight City (Official Audio)", "M83 - Topic", 244.0, "ytsearch5"),
            SearchCandidate("http://2", "Midnight City (Karaoke Version)", "Karaoke", 243.0, "ytsearch5"),
            SearchCandidate("http://3", "Hello (Live) (Remix)", "DJ Remix", 295.0, "ytsearch5"),
            SearchCandidate("http://4", "Adele - Hello (Live at Wembley)", "AdeleVEVO", 296.0, "ytsearch5"),
            SearchCandidate("http://5", "The Midnight - Sunset (Slowed + Reverb)", "Vibes", 250.0, "ytsearch5"),
            SearchCandidate("http://6", "The Midnight - Sunset", "The Midnight - Topic", 211.0, "ytsearch5"),
            SearchCandidate("http://7", "Completely Different Song", "Other", 400.0, "ytsearch5"),
            SearchCandidate("http://8", "(Official Video)", "Karaoke", 200.0, "ytsearch5"),
            SearchCandidate("http://9", "Solo Instrumental Track", "Artist", 180.0, "ytsearch5"),
        ]
        for tr in tracks:
            ref_scores = [_reference_score_candidate(tr, c) for c in candidates]
            opt_scores = [score_candidate(tr, c) for c in candidates]
            for c, r_sc, o_sc in zip(candidates, ref_scores, opt_scores):
                self.assertAlmostEqual(
                    o_sc,
                    r_sc,
                    places=12,
                    msg=f"score mismatch for track={tr.title!r} cand={c.title!r}: opt={o_sc} ref={r_sc}",
                )
            # Check select_candidate winner & tie-breaking parity
            passing = [
                (i, sc, c)
                for i, (sc, c) in enumerate(zip(ref_scores, candidates))
                if sc >= 0.48
            ]
            expected_winner = (
                max(passing, key=lambda x: (x[1], -x[0]))[2].url if passing else None
            )
            got = select_candidate(tr, candidates)
            self.assertEqual(got.url if got else None, expected_winner)

        # Monkeypatching score_candidate is respected by select_candidate!
        with mock.patch("mp3play.downloader.score_candidate", return_value=0.99) as patched:
            picked = select_candidate(tracks[0], candidates[:2])
        self.assertEqual(patched.call_count, 2)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked.url, "http://1")
        self.assertEqual(picked.score, 0.99)

    def test_progress_tracker_and_search_entry_parsing(self) -> None:
        tr = SpotifyTrack("p1", "Track", ("Art",), duration_ms=120_000)
        events: list[DownloadProgress] = []
        tracker = _TrackProgressTracker(tr, events.append)
        tracker.handle_ytdlp_hook({"status": "downloading", "downloaded_bytes": 500, "total_bytes": 1000})
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].percent, 47.5)
        self.assertEqual(events[0].detail, "48%")
        # Non-percentage CLI lines are ignored cleanly
        tracker.handle_cli_line("[info] Extracting URL")
        self.assertEqual(len(events), 1)
        tracker.handle_cli_line("\x1b[0;94m[download]\x1b[0m  80.0% of 5.00MiB")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1].percent, 73.0)

        frac, dl_b, tot_b = _extract_ytdlp_progress_fraction(
            {"downloaded_bytes": 250, "total_bytes": 1000}
        )
        self.assertEqual((frac, dl_b, tot_b), (0.25, 250, 1000))

        cands = _parse_search_entries(
            {"entries": [{"id": "abc", "title": "Song", "channel": "Chan", "duration": 120}]},
            "ytsearch5",
        )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].url, "https://www.youtube.com/watch?v=abc")

    def test_fast_ffmpeg_encoder_flags_and_format_selectors(self) -> None:
        """Fast codec compression flags and native stream selectors are emitted cleanly."""
        with tempfile.TemporaryDirectory() as td:
            dl_mp3 = TrackDownloader(td, audio_format="mp3", audio_quality="320")
            self.assertEqual(
                dl_mp3._audio_encode_args(),
                ["-c:a", "libmp3lame", "-b:a", "320k", "-compression_level", "7"],
            )
            self.assertIn("ext=mp3", dl_mp3._format_selector())
            self.assertIn("format_id!*=?preview", dl_mp3._format_selector())

            dl_vbr = TrackDownloader(td, audio_format="mp3", audio_quality="0")
            self.assertEqual(
                dl_vbr._audio_encode_args(),
                ["-c:a", "libmp3lame", "-q:a", "0", "-compression_level", "7"],
            )

            dl_m4a = TrackDownloader(td, audio_format="m4a", audio_quality="256")
            self.assertEqual(
                dl_m4a._audio_encode_args(),
                ["-c:a", "aac", "-b:a", "256k", "-aac_coder", "fast"],
            )

            dl_opus = TrackDownloader(td, audio_format="opus", audio_quality="192")
            self.assertEqual(
                dl_opus._audio_encode_args(),
                ["-c:a", "libopus", "-b:a", "192k", "-compression_level", "5"],
            )

            dl_flac = TrackDownloader(td, audio_format="flac")
            self.assertEqual(
                dl_flac._audio_encode_args(),
                ["-c:a", "flac", "-compression_level", "1"],
            )
            self.assertIn("ext=flac", dl_flac._format_selector())
            self.assertIn("format_id!*=?preview", dl_flac._format_selector())

            # Verify cancellation while encode semaphore is fully occupied raises promptly.
            dl_sem = TrackDownloader(td, audio_format="mp3")
            cap = max(1, os.cpu_count() or 2)
            for _ in range(cap):
                dl_sem._encode_sem.acquire()
            try:
                with self.assertRaises(DownloadCancelledError):
                    dl_sem._run_ffmpeg_transcode(
                        ["ffmpeg"], 5.0, cancel_cb=lambda: True, is_transcode=True
                    )
            finally:
                for _ in range(cap):
                    dl_sem._encode_sem.release()


class TestSpotifyImporterBatchRegistration(unittest.TestCase):
    def test_importer_batches_sqlite_registration_via_register_files(self) -> None:
        """SpotifyImporter flushes all completed downloads in a single register_files() call."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            tracks = [
                SpotifyTrack(f"b{i}", f"Batch Song {i}", (f"Artist {i % 3}",))
                for i in range(12)
            ]
            # Include duplicate track in playlist to verify dedup + memoized slot planning.
            tracks.append(tracks[0])

            class _Res:
                def resolve(self, url, *, progress_cb=None, cancel_cb=None):
                    return list(tracks)

            class _Dl:
                def download(self, track, *, progress_cb=None, cancel_cb=None):
                    p = root / f"{track.artist} - {track.title}.mp3"
                    p.write_bytes(b"audio")
                    return str(p)

            lib = SongLibrary(root, cache_path=Path(td) / "lib.sqlite3")
            with (
                mock.patch.object(lib, "register_files", wraps=lib.register_files) as spy_batch,
                mock.patch.object(lib, "register_file", wraps=lib.register_file) as spy_single,
            ):
                imp = SpotifyImporter(
                    root,
                    resolver=_Res(),  # type: ignore[arg-type]
                    downloader=_Dl(),  # type: ignore[arg-type]
                    library=lib,
                    max_workers=4,
                )
                res = imp.import_url("https://open.spotify.com/playlist/BATCH12")

            self.assertEqual(res.requested, 13)
            self.assertEqual(res.downloaded, 12)
            self.assertEqual(res.existing, 1)
            self.assertEqual(spy_batch.call_count, 1)
            self.assertEqual(len(spy_batch.call_args.args[0]), 12)
            self.assertEqual(spy_single.call_count, 0)
            for i in range(12):
                self.assertIsNotNone(lib.lookup(f"Batch Song {i}", f"Artist {i % 3}"))

    def test_importer_legacy_library_without_register_files_and_cancel_flush(self) -> None:
        """Fallback to register_file() when mock library lacks register_files(), and flush on cancel."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            registered: list[tuple[str, str, str]] = []

            class _LegacyLibrary:
                def scan(self):
                    return {}

                def register_file(self, path, title, artist):
                    registered.append((str(path), title, artist))

            tracks = [
                SpotifyTrack("c0", "First", ("Act",)),
                SpotifyTrack("c1", "Second", ("Act",)),
            ]
            cancel_flag = [False]

            class _CancellingDl:
                def download(self, track, *, progress_cb=None, cancel_cb=None):
                    if track.spotify_id == "c0":
                        p = root / "Act - First.mp3"
                        p.write_bytes(b"ok")
                        cancel_flag[0] = True
                        return str(p)
                    raise DownloadCancelledError("cancelled")

            class _Res:
                def resolve(self, url, *, progress_cb=None, cancel_cb=None):
                    return list(tracks)

            imp = SpotifyImporter(
                root,
                resolver=_Res(),  # type: ignore[arg-type]
                downloader=_CancellingDl(),  # type: ignore[arg-type]
                library=_LegacyLibrary(),  # type: ignore[arg-type]
                max_workers=1,
            )
            with self.assertRaises(SpotifyImportCancelled):
                imp.import_url("https://open.spotify.com/playlist/C", cancel_cb=lambda: cancel_flag[0])

            # First completed track must still have been flushed on cancel via register_file fallback!
            self.assertEqual(len(registered), 1)
            self.assertEqual(registered[0][1:], ("First", "Act"))


class TestRobustFailureHandlingAndRetry(unittest.TestCase):
    def test_classify_download_error_categories_and_hints(self) -> None:
        cases = [
            ("Sign in to confirm you're not a bot", "bot_check", True),
            ("ERROR: HTTP Error 429: Too Many Requests", "rate_limited", True),
            ("Sign in to confirm your age. This video may be inappropriate", "age_restricted", False),
            ("Video is not available in your country", "geo_blocked", False),
            ("ERROR: Private video", "unavailable", False),
            ("ERROR: HTTP Error 403: Forbidden", "forbidden", True),
            ("Connection reset by peer / read timeout", "network_timeout", True),
            ("ffmpeg conversion/tagging failed", "ffmpeg_encode_error", False),
            ("yt-dlp is not installed", "missing_dependency", False),
            ("OSError: [Errno 28] No space left on device", "disk_error", False),
            ("ytsearch5: no good match", "no_match", False),
            ("selected SoundCloud source is a 30s preview clip", "preview_only", False),
            ("downloaded audio duration 30s does not match expected 230s", "duration_mismatch", False),
            ("some bizarre message", "unknown", True),
        ]
        for raw, exp_cat, exp_retry in cases:
            info = classify_download_error(raw)
            self.assertEqual(info.category, exp_cat, msg=f"raw={raw!r}")
            self.assertEqual(info.retryable, exp_retry, msg=f"raw={raw!r}")
            self.assertTrue(info.reason)
            self.assertTrue(info.hint)

    def test_multi_candidate_fallback_skips_bad_video_without_sleep(self) -> None:
        """Video-specific error on top candidate immediately tries candidate #2 without wasting retry sleep."""
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            tried_urls: list[str] = []

            def runner(cmd, _timeout):
                if "--dump-single-json" in cmd:
                    return SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps({
                            "entries": [
                                {"id": "bad1", "title": "Act - Song (Official Audio)", "channel": "Act - Topic", "duration": 200},
                                {"id": "good2", "title": "Act - Song", "channel": "Act", "duration": 201},
                            ]
                        }),
                        stderr="",
                    )
                if cmd[0] == "/fake/ffmpeg":
                    Path(cmd[-1]).write_bytes(b"ok-mp3")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                url = cmd[-1]
                tried_urls.append(url)
                if "bad1" in url:
                    return SimpleNamespace(
                        returncode=1,
                        stdout="",
                        stderr="ERROR: Video unavailable in your country",
                    )
                out_tpl = cmd[cmd.index("-o") + 1]
                Path(out_tpl.replace("%(ext)s", "mp3")).write_bytes(b"raw")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch("mp3play.downloader._cancellable_sleep") as sleep_mock:
                with TrackDownloader(
                    music,
                    yt_dlp_cmd=["yt-dlp"],
                    ffmpeg_bin="/fake/ffmpeg",
                    runner=runner,
                    retries=2,
                    use_python_api=False,
                ) as dl:
                    tr = SpotifyTrack("id1", "Song", ("Act",), duration_ms=200_000)
                    res = dl.download_with_result(tr)

            self.assertEqual(res.status, "downloaded")
            self.assertIsNotNone(res.path)
            self.assertTrue(Path(res.path).is_file())
            self.assertEqual(len(tried_urls), 2)
            self.assertIn("bad1", tried_urls[0])
            self.assertIn("good2", tried_urls[1])
            sleep_mock.assert_not_called()

    def test_download_with_result_failure_classification_and_importer_retry_failed(self) -> None:
        """Importer records actionable failure metadata and retry_failed merges recovered tracks in order."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Music"
            root.mkdir()
            tracks = [
                SpotifyTrack("t0", "Good Song", ("Art",)),
                SpotifyTrack("t1", "Flaky 429 Song", ("Art",)),
                SpotifyTrack("t2", "Geo Blocked Song", ("Art",)),
                SpotifyTrack("t3", "Last Song", ("Art",)),
            ]
            t1_calls = [0]

            class _MixedDl:
                def download(self, track: SpotifyTrack, *, progress_cb=None, cancel_cb=None) -> str:
                    if track.spotify_id == "t1":
                        t1_calls[0] += 1
                        if t1_calls[0] == 1:
                            raise DownloadError(
                                "failed to download Flaky 429 Song: Rate limited (HTTP 429)",
                                category="rate_limited",
                                reason="Rate limited (HTTP 429)",
                                hint="Retry later or lower workers",
                                retryable=True,
                                attempts=2,
                            )
                    elif track.spotify_id == "t2":
                        raise DownloadError(
                            "failed to download Geo Blocked Song: Region-blocked source",
                            category="geo_blocked",
                            reason="Region-blocked source",
                            hint="Try retrying via alternate source or VPN",
                            retryable=False,
                            attempts=2,
                        )
                    p = root / f"{track.artist} - {track.title}.mp3"
                    p.write_bytes(b"mp3")
                    return str(p)

            class _Res:
                def resolve(self, url, *, progress_cb=None, cancel_cb=None):
                    return list(tracks)

            lib = SongLibrary(root, cache_path=Path(td) / "lib.sqlite3")
            imp = SpotifyImporter(
                root,
                resolver=_Res(),  # type: ignore[arg-type]
                downloader=_MixedDl(),  # type: ignore[arg-type]
                library=lib,
                max_workers=2,
            )
            first = imp.import_url("https://open.spotify.com/playlist/MIXED")
            self.assertEqual(first.downloaded, 2)
            self.assertEqual(len(first.failures), 2)
            self.assertEqual([f.category for f in first.failures], ["rate_limited", "geo_blocked"])
            self.assertEqual(len(first.retryable_failures), 1)
            self.assertEqual(len(first.permanent_failures), 1)
            self.assertIn("rate limited", first.format_failure_summary())
            self.assertIn("retry 1 retryable", first.format_failure_summary())
            # Actionable reason + hint flows into ImportEntry.detail for TUI preview immediately
            self.assertIn("Rate limited (HTTP 429)", first.items[1].detail)
            self.assertIn("Region-blocked source", first.items[2].detail)

            # Retry ONLY retryable failures -> t1 recovers and merges in exact original order!
            merged = imp.retry_failed(first, only_retryable=True)
            self.assertEqual(merged.downloaded, 3)
            self.assertEqual(len(merged.failures), 1)
            self.assertEqual(merged.failures[0].track.spotify_id, "t2")
            self.assertEqual(
                [Path(p).name for p in merged.paths],
                ["Art - Good Song.mp3", "Art - Flaky 429 Song.mp3", "Art - Last Song.mp3"],
            )
            self.assertEqual(
                [it.status for it in merged.items],
                ["downloaded", "downloaded", "failed", "downloaded"],
            )

    def test_strict_soundcloud_preview_wrong_artist_and_ffprobe_guard(self) -> None:
        """SoundCloud 30s previews (even with unknown/short duration), wrong artists, and disguised files are rejected."""
        # 1) SoundCloud 30s preview rejected even when Spotify duration_ms == 0 or track is 60s
        short_tr = SpotifyTrack("s1", "Interlude", ("The Weeknd",), duration_ms=60_000)
        nodur_tr = SpotifyTrack("s2", "Starboy", ("The Weeknd",), duration_ms=0)
        sc_preview = SearchCandidate(
            url="https://soundcloud.com/theweeknd/starboy-1",
            title="The Weeknd - Interlude",
            uploader="The Weeknd",
            duration_secs=30.0,
            source="scsearch3",
        )
        self.assertLess(score_candidate(short_tr, sc_preview), 0.0)
        sc_preview_nodur = SearchCandidate(
            url="https://soundcloud.com/theweeknd/starboy-1",
            title="Starboy",
            uploader="The Weeknd",
            duration_secs=29.8,
            source="scsearch3",
        )
        self.assertLess(score_candidate(nodur_tr, sc_preview_nodur), 0.0)

        # 2) Same-title song by completely different artist is rejected
        weeknd_tr = SpotifyTrack("s3", "Six Feet Under", ("The Weeknd",), duration_ms=237_600)
        billie_cand = SearchCandidate(
            url="https://soundcloud.com/billieeilish/six-feet-under",
            title="Six Feet Under",
            uploader="Billie Eilish",
            duration_secs=195.0,
            source="scsearch3",
        )
        self.assertLess(score_candidate(weeknd_tr, billie_cand), 0.0)

        # 3) Post-download ffprobe duration validation rejects disguised 30s SoundCloud file
        with tempfile.TemporaryDirectory() as td:
            dl = TrackDownloader(td)
            cand = SearchCandidate(
                url="https://soundcloud.com/theweeknd/starboy-1",
                title="The Weeknd - Starboy",
                uploader="The Weeknd",
                duration_secs=230.0,
                source="scsearch3",
            )
            with mock.patch.object(dl, "_probe_audio_duration", return_value=29.8):
                with self.assertRaises(DownloadError) as ctx:
                    dl._validate_downloaded_file(
                        os.path.join(td, "fake.mp3"),
                        SpotifyTrack("s4", "Starboy", ("The Weeknd",), duration_ms=230_000),
                        cand,
                    )
            self.assertEqual(ctx.exception.category, "preview_only")

    def test_retries_honored_with_progress_and_bot_check_stops_hammering(self) -> None:
        """retries=2 performs 3 attempts on transient 429 and emits retry progress; bot_check stops hammering YT."""
        with tempfile.TemporaryDirectory() as td:
            music = Path(td) / "Music"
            music.mkdir()
            attempts = [0]
            messages: list[str] = []

            def runner_429(cmd, _timeout):
                if "--dump-single-json" in cmd:
                    attempts[0] += 1
                    if attempts[0] < 3:
                        return SimpleNamespace(
                            returncode=1, stdout="", stderr="ERROR: HTTP Error 429: Too Many Requests"
                        )
                    return SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps({
                            "entries": [
                                {"id": "ok1", "title": "Act - Song", "channel": "Act", "duration": 200}
                            ]
                        }),
                        stderr="",
                    )
                if cmd[0] == "/fake/ffmpeg":
                    Path(cmd[-1]).write_bytes(b"ok-mp3")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                out_tpl = cmd[cmd.index("-o") + 1]
                Path(out_tpl.replace("%(ext)s", "mp3")).write_bytes(b"raw")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch("mp3play.downloader._cancellable_sleep") as sleep_mock:
                with TrackDownloader(
                    music,
                    yt_dlp_cmd=["yt-dlp"],
                    ffmpeg_bin="/fake/ffmpeg",
                    runner=runner_429,
                    retries=2,
                    use_python_api=False,
                ) as dl:
                    out = dl.download(
                        SpotifyTrack("r1", "Song", ("Act",), duration_ms=200_000),
                        progress_cb=messages.append,
                    )
            self.assertTrue(Path(out).is_file())
            self.assertEqual(attempts[0], 3)
            self.assertEqual(sleep_mock.call_count, 2)
            self.assertTrue(any("Retrying" in m and "2/3" in m for m in messages))
            self.assertTrue(any("Retrying" in m and "3/3" in m for m in messages))

            # bot_check should NOT hammer candidates #2 and #3 on YouTube
            yt_dl_urls: list[str] = []

            def runner_bot(cmd, _timeout):
                if "--dump-single-json" in cmd:
                    if cmd[-1].startswith("ytsearch5:"):
                        return SimpleNamespace(
                            returncode=0,
                            stdout=json.dumps({
                                "entries": [
                                    {"id": "yt1", "title": "Act - Song", "channel": "Act", "duration": 200},
                                    {"id": "yt2", "title": "Act - Song (Audio)", "channel": "Act", "duration": 200},
                                    {"id": "yt3", "title": "Act - Song (Lyrics)", "channel": "Act", "duration": 200},
                                ]
                            }),
                            stderr="",
                        )
                    return SimpleNamespace(returncode=0, stdout=json.dumps({"entries": []}), stderr="")
                yt_dl_urls.append(cmd[-1])
                return SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr="ERROR: [youtube] yt1: Sign in to confirm you're not a bot",
                )

            with TrackDownloader(
                music,
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner_bot,
                retries=2,
                use_python_api=False,
            ) as dl:
                res = dl.download_with_result(
                    SpotifyTrack("b1", "Song", ("Act",), duration_ms=200_000)
                )
            self.assertEqual(res.status, "failed")
            self.assertEqual(res.category, "bot_check")
            self.assertEqual(len(yt_dl_urls), 1)

    def test_opt_in_cookies_flags_forwarded_to_ytdlp(self) -> None:
        """User-configured cookies_from_browser / cookies_file flow to yt-dlp CLI and API opts."""
        with tempfile.TemporaryDirectory() as td:
            dl = TrackDownloader(
                td,
                cookies_from_browser="firefox:work",
                cookies_file="~/cookies.txt",
            )
            cli_args = dl._ytdlp_cookie_cli_args()
            self.assertIn("--cookies-from-browser", cli_args)
            self.assertIn("firefox:work", cli_args)
            self.assertIn("--cookies", cli_args)
            self.assertIn(os.path.expanduser("~/cookies.txt"), cli_args)

    def test_chromium_profile_display_name_resolution_and_auth_error(self) -> None:
        """Chrome display names like chrome:addax3 resolve to folder names like Profile 2."""
        from mp3play.downloader import (
            classify_download_error,
            parse_browser_cookie_spec,
            resolve_browser_cookie_spec,
        )

        self.assertEqual(
            parse_browser_cookie_spec("chrome+gnomekeyring:Profile 2"),
            ("chrome", "Profile 2", "GNOMEKEYRING", None),
        )
        self.assertEqual(
            parse_browser_cookie_spec("firefox:work::Personal"),
            ("firefox", "work", None, "Personal"),
        )

        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            chrome_dir = home / ".config" / "google-chrome"
            (chrome_dir / "Default").mkdir(parents=True)
            (chrome_dir / "Profile 2").mkdir(parents=True)
            (chrome_dir / "Local State").write_text(
                json.dumps(
                    {
                        "profile": {
                            "info_cache": {
                                "Default": {"name": "Your Chrome"},
                                "Profile 2": {"name": "Addax3"},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            norm, tup, note = resolve_browser_cookie_spec(
                "chrome:addax3", home_dir=str(home)
            )
            self.assertEqual(norm, "chrome:Profile 2")
            self.assertEqual(tup, ("chrome", "Profile 2", None, None))
            self.assertIsNotNone(note)
            self.assertIn("Profile 2", note or "")

            # Exact folder name stays unchanged
            norm2, tup2, note2 = resolve_browser_cookie_spec(
                "chrome:Profile 2", home_dir=str(home)
            )
            self.assertEqual(norm2, "chrome:Profile 2")
            self.assertEqual(tup2, ("chrome", "Profile 2", None, None))
            self.assertIsNone(note2)

            # Missing cookie DB or secretstorage classifies as non-retryable auth_error
            err_msg = 'search failed: ERROR: could not find chrome cookies database in "/tmp/nope"'
            info = classify_download_error(err_msg)
            self.assertEqual(info.category, "auth_error")
            self.assertFalse(info.retryable)

            ss_info = classify_download_error(
                "ERROR: secretstorage not available as the `secretstorage` module is not installed"
            )
            self.assertEqual(ss_info.category, "auth_error")
            self.assertFalse(ss_info.retryable)
            self.assertIn("secretstorage", ss_info.hint)

            # YouTube "Requested format is not available" must NOT be mislabeled as preview_only
            fmt_info = classify_download_error(
                "ERROR: [youtube] sK-T-cmznY8: Requested format is not available"
            )
            self.assertEqual(fmt_info.category, "format_unavailable")
            self.assertNotEqual(fmt_info.category, "preview_only")

            # JS runtime detection picks up installed runtimes (e.g. node)
            with TrackDownloader(
                home / "music",
                which_fn=lambda name: "/usr/bin/node" if name == "node" else None,
            ) as dl_js:
                self.assertEqual(
                    dl_js._detect_js_runtimes(),
                    {"node": {"path": "/usr/bin/node"}},
                )

            calls: list[list[str]] = []

            def runner_cookie_fail(cmd, _timeout):
                calls.append(list(cmd))
                return SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr='ERROR: could not find chrome cookies database in "/tmp/nope"',
                )

            with TrackDownloader(
                home / "music",
                yt_dlp_cmd=["yt-dlp"],
                ffmpeg_bin="/fake/ffmpeg",
                runner=runner_cookie_fail,
                retries=2,
                use_python_api=False,
            ) as dl:
                res = dl.download_with_result(
                    SpotifyTrack("a1", "Song", ("Act",), duration_ms=200_000)
                )
            self.assertEqual(res.status, "failed")
            self.assertEqual(res.category, "auth_error")
            # Fatal local auth error aborts immediately (no retry, no SoundCloud fallback)
            self.assertEqual(len(calls), 1)


class TestHighWorkerMemorySafety(unittest.TestCase):
    """Verify persistent Node JSC solver, shared cookiejar, fragment scaling, and subprocess bounds."""

    def test_persistent_node_worker_32_threads_single_spawn_restart_and_shutdown(self) -> None:
        import shutil
        import signal
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        from mp3play.yt_jsc import PersistentNodeWorker

        node_path = shutil.which("node")
        if not node_path:
            self.skipTest("node runtime not installed")

        # Detect installed Node version tuple for permission flag compatibility.
        ver_raw = subprocess.run(
            [node_path, "--version"], capture_output=True, text=True, check=True
        ).stdout.strip().lstrip("v")
        ver_tuple = tuple(int(p) for p in ver_raw.split(".")[:3])

        # Minimal jsc stub implementing yt-dlp EJS contract (player -> output_preprocessed -> solvers).
        stub_boot = r"""
        var jsc = {
          default: function(input) {
            const pre = "_result.n = (x) => 'N:' + x.split('').reverse().join(''); _result.sig = (s) => 'S:' + s.toUpperCase();";
            const obj = { n: null, sig: null };
            Function("_result", pre)(obj);
            const responses = input.requests.map((req) => {
              const fn = obj[req.type];
              const data = {};
              for (const ch of req.challenges) data[ch] = fn(ch);
              return { type: "result", data };
            });
            const out = { type: "result", responses };
            if (input.type === "player" && input.output_preprocessed) {
              out.preprocessed_player = pre;
            }
            return out;
          }
        };
        """

        worker = PersistentNodeWorker()
        player_fetches = 0
        fetch_lock = threading.Lock()
        barrier = threading.Barrier(32)

        def _fetch_player() -> str:
            nonlocal player_fetches
            with fetch_lock:
                player_fetches += 1
            time.sleep(0.05)  # widen race window so all 32 threads collide on single-flight
            return "/* fake player js */"

        def _solve_one(idx: int) -> dict[str, Any]:
            barrier.wait(timeout=10.0)
            return worker.solve(
                player_url="https://www.youtube.com/s/player/abc123/base.js",
                requests_payload=[
                    {"type": "n", "challenges": [f"ch{idx}"]},
                    {"type": "sig", "challenges": [f"sig{idx}"]},
                ],
                get_player_fn=_fetch_player,
                get_boot_fn=lambda: stub_boot,
                node_path=node_path,
                version_tuple=ver_tuple,
            )

        try:
            with ThreadPoolExecutor(max_workers=32) as pool:
                results = list(pool.map(_solve_one, range(32)))

            self.assertEqual(len(results), 32)
            for idx, res in enumerate(results):
                self.assertEqual(res.get("type"), "result")
                resps = res.get("responses") or []
                self.assertEqual(resps[0]["data"][f"ch{idx}"], "N:" + f"ch{idx}"[::-1])
                self.assertEqual(resps[1]["data"][f"sig{idx}"], f"S:SIG{idx}")

            st = worker.stats()
            self.assertEqual(player_fetches, 1, "base.js must be fetched exactly once across 32 threads")
            self.assertEqual(st["spawns"], 1, "only 1 persistent node process may be spawned")
            self.assertEqual(st["cold_solves"], 1)
            self.assertEqual(st["warm_solves"], 31)
            first_pid = st["pid"]
            self.assertIsNotNone(first_pid)

            # Kill the persistent Node process mid-flight and verify transparent auto-restart.
            os.kill(first_pid, signal.SIGKILL)
            time.sleep(0.05)
            res_after = worker.solve(
                player_url="https://www.youtube.com/s/player/abc123/base.js",
                requests_payload=[{"type": "n", "challenges": ["recover"]}],
                get_player_fn=_fetch_player,
                get_boot_fn=lambda: stub_boot,
                node_path=node_path,
                version_tuple=ver_tuple,
            )
            self.assertEqual(res_after["responses"][0]["data"]["recover"], "N:revocer")
            st2 = worker.stats()
            self.assertEqual(st2["spawns"], 2)
            second_pid = st2["pid"]
            self.assertIsNotNone(second_pid)
            self.assertNotEqual(second_pid, first_pid)
        finally:
            pid_before_shutdown = worker.stats()["pid"]
            worker.shutdown()

        self.assertIsNone(worker.stats()["pid"])
        if pid_before_shutdown is not None:
            alive = True
            try:
                os.kill(pid_before_shutdown, 0)
            except ProcessLookupError:
                alive = False
            self.assertFalse(alive, f"node worker pid {pid_before_shutdown} leaked after shutdown")

    def test_register_persistent_node_jcp_idempotent_and_preferred(self) -> None:
        from mp3play.yt_jsc import register_persistent_node_jcp

        try:
            from yt_dlp.extractor.youtube.jsc._builtin.node import NodeJCP
            from yt_dlp.extractor.youtube.jsc._registry import (
                _jsc_preferences,
                _jsc_providers,
            )
        except ImportError:
            self.skipTest("yt_dlp JSC provider API not available")

        self.assertTrue(register_persistent_node_jcp())
        self.assertTrue(register_persistent_node_jcp())  # idempotent
        self.assertIn("Mp3PlayNode", _jsc_providers.value)
        mp3_cls = _jsc_providers.value["Mp3PlayNode"]
        mp3_dummy = object.__new__(mp3_cls)
        node_dummy = object.__new__(NodeJCP)
        mp3_score = sum(p(mp3_dummy, []) for p in _jsc_preferences.value)
        node_score = sum(p(node_dummy, []) for p in _jsc_preferences.value)
        self.assertGreater(mp3_score, node_score)

    def test_shared_cookiejar_single_flight_and_fragment_scaling(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from mp3play.downloader import recommended_concurrent_fragments
        from mp3play.models import AppConfig
        from mp3play.spotify_import import build_importer

        self.assertEqual(recommended_concurrent_fragments(1), 4)
        self.assertEqual(recommended_concurrent_fragments(4), 4)
        self.assertEqual(recommended_concurrent_fragments(6), 2)
        self.assertEqual(recommended_concurrent_fragments(8), 2)
        self.assertEqual(recommended_concurrent_fragments(16), 1)
        self.assertEqual(recommended_concurrent_fragments(32), 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            imp32 = build_importer(AppConfig(), music_dir=root, max_workers=32)
            try:
                self.assertEqual(imp32.downloader.concurrent_fragments, 1)
            finally:
                imp32.close()

            cookie_file = root / "cookies.txt"
            cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

            import sys
            import yt_dlp

            ydl_mod = sys.modules[yt_dlp.YoutubeDL.__module__]
            orig_load = ydl_mod.load_cookies
            load_calls = 0

            def _counting_load(*a, **kw):
                nonlocal load_calls
                load_calls += 1
                return orig_load(*a, **kw)

            with mock.patch.object(ydl_mod, "load_cookies", side_effect=_counting_load):
                with TrackDownloader(
                    root, cookies_file=str(cookie_file), use_python_api=True
                ) as dl:
                    def _get_jar(_i: int) -> int:
                        st = dl._get_ydl_state()
                        return id(st.ydl.cookiejar)

                    with ThreadPoolExecutor(max_workers=8) as pool:
                        jar_ids = list(pool.map(_get_jar, range(8)))

            self.assertEqual(len(set(jar_ids)), 1, "all worker threads must share 1 cookiejar")
            self.assertEqual(load_calls, 1)

    def test_subproc_sem_cancellation_on_remux_and_ffprobe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dummy = root / "sample.opus"
            dummy.write_bytes(b"OggS")
            with TrackDownloader(root, audio_format="opus") as dl:
                cap = max(2, min(8, (os.cpu_count() or 2) * 2))
                for _ in range(cap):
                    dl._subproc_sem.acquire()
                try:
                    with self.assertRaises(DownloadCancelledError):
                        dl._run_ffmpeg_transcode(
                            ["ffmpeg"], 5.0, cancel_cb=lambda: True, is_transcode=False
                        )
                    if dl._ffprobe():
                        with self.assertRaises(DownloadCancelledError):
                            dl._probe_audio_duration(str(dummy), cancel_cb=lambda: True)
                finally:
                    for _ in range(cap):
                        dl._subproc_sem.release()


if __name__ == "__main__":
    unittest.main()
