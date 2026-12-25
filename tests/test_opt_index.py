"""Regression, parity, cache-invalidation, and index-sync tests for
songkey.py, library.py, metadata.py, and playlist.py optimizations.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from mp3play.config import MetadataCache
from mp3play.library import SongLibrary
from mp3play.metadata import (
    MetadataExtractor,
    MetadataManager,
    parse_id3v2,
    path_to_uri,
)
from mp3play.models import RepeatMode, SortKey, Track, TrackMetadata
from mp3play.parsers import GST_SECOND
from mp3play.playlist import (
    Playlist,
    _track_search_score,
    collect_paths,
    export_m3u8,
    export_pls,
    fuzzy_score,
    load_m3u,
    load_pls,
)
from mp3play.songkey import (
    SONG_KEY_PREFIX,
    canonical_artist,
    canonical_title,
    filename_artist_title,
    is_song_key,
    key_for_metadata,
    song_key,
    song_key_from_filename,
    title_words,
)
from tests.conftest_helpers import create_test_audio


class TestSongKeyParityAndEdgeCases(unittest.TestCase):
    """Verify fused regexes, ASCII fast path, and Unicode parity in songkey.py."""

    def test_canonical_title_noise_version_and_unicode(self) -> None:
        # Noise brackets and suffixes dropped
        self.assertEqual(
            canonical_title("Bohemian Rhapsody (Official Music Video) [2011 Remaster]"),
            "bohemian rhapsody",
        )
        self.assertEqual(
            canonical_title("Track Name - Official Audio (Lyrics)"),
            "track name",
        )
        # Version markers preserved
        self.assertEqual(
            canonical_title("Hotel California (Live 1994 Remaster)"),
            "hotel california live",
        )
        self.assertEqual(
            canonical_title("Wonderwall (Acoustic Version feat. Someone)"),
            "wonderwall acoustic version",
        )
        # Accents, smart quotes, casefolding
        self.assertEqual(canonical_title("Rainy Café ’24"), "rainy cafe 24")
        self.assertEqual(canonical_title("Über `Song` (Remix)"), "uber song remix")
        self.assertEqual(canonical_title("   "), "")
        self.assertEqual(canonical_title(""), "")

    def test_canonical_artist_and_key_helpers(self) -> None:
        self.assertEqual(canonical_artist("Daft Punk feat. Pharrell Williams"), "daft punk")
        self.assertEqual(canonical_artist("Björk ft. Thom Yorke"), "bjork")
        self.assertEqual(canonical_artist("Simon & Garfunkel"), "simon")
        self.assertEqual(canonical_artist(""), "")

        k1 = song_key("Sunrise (Official Video)", "Alpha feat. Beta")
        k2 = song_key("Sunrise [2020 Remastered]", "Alpha")
        self.assertEqual(k1, k2)
        self.assertTrue(is_song_key(k1))
        self.assertFalse(is_song_key("not-a-key"))
        self.assertFalse(is_song_key(SONG_KEY_PREFIX + "short"))
        self.assertFalse(is_song_key(SONG_KEY_PREFIX + "Z" * 64))

        self.assertEqual(filename_artist_title("/music/Daft Punk - Discovery.mp3"), ("Discovery", "Daft Punk"))
        self.assertEqual(filename_artist_title("/music/NoSeparator.flac"), ("NoSeparator", ""))
        self.assertEqual(
            song_key_from_filename("/music/Alpha - Sunrise (2021 Remaster).mp3"),
            song_key("Sunrise", "Alpha"),
        )
        self.assertEqual(
            key_for_metadata("", "", "/music/Alpha - Sunrise.mp3"),
            song_key("Sunrise", "Alpha"),
        )
        self.assertEqual(title_words("Neon Horizons (Live)"), ("neon", "horizons", "live"))


class TestSongLibraryPersistenceAndInvalidation(unittest.TestCase):
    """Verify persistent SQLite WAL connection, mtime/size invalidation, and stale deletion."""

    def test_scan_mtime_size_invalidation_deletion_and_close(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mp3play_opt_lib_") as td:
            music_dir = Path(td) / "Music"
            music_dir.mkdir()
            cache = Path(td) / "lib.sqlite3"

            f1 = create_test_audio(
                music_dir / "01.mp3",
                duration_secs=0.4,
                tags={"title": "First Title", "artist": "Artist One"},
            )
            f2 = create_test_audio(
                music_dir / "02.mp3",
                duration_secs=0.4,
                tags={"title": "Second Title", "artist": "Artist Two"},
            )

            lib = SongLibrary(music_dir, cache_path=cache)
            try:
                idx1 = lib.scan()
                self.assertEqual(len(idx1), 2)
                self.assertEqual(lib.lookup("First Title", "Artist One"), str(f1.resolve()))
                self.assertEqual(lib.lookup("Second Title", "Artist Two"), str(f2.resolve()))

                # Rewrite f1 with different tags and bump mtime -> cache must invalidate!
                create_test_audio(
                    f1,
                    duration_secs=0.45,
                    tags={"title": "Renamed Title", "artist": "Artist One"},
                )
                st = f1.stat()
                os.utime(f1, (st.st_atime, st.st_mtime + 10.0))

                # Delete f2 -> stale row must be purged on scan()
                f2.unlink()

                idx2 = lib.scan()
                self.assertEqual(len(idx2), 1)
                self.assertIsNone(lib.lookup("First Title", "Artist One"))
                self.assertIsNone(lib.lookup("Second Title", "Artist Two"))
                self.assertEqual(lib.lookup("Renamed Title", "Artist One"), str(f1.resolve()))

                rows = lib._load_cache_rows()
                self.assertIn(str(f1.resolve()), rows)
                self.assertNotIn(str(f2.resolve()), rows)
            finally:
                lib.close()

    def test_concurrent_register_file_persistent_wal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mp3play_opt_lib_conc_") as td:
            root = Path(td) / "Music"
            root.mkdir()
            cache = Path(td) / "lib.sqlite3"
            lib = SongLibrary(root, cache_path=cache)
            try:
                files = []
                for i in range(30):
                    p = root / f"t_{i:02d}.mp3"
                    p.write_bytes(b"mp3")
                    files.append((p, f"Song {i}", f"Act {i}"))

                def _reg(chunk: list[tuple[Path, str, str]]) -> None:
                    for p, t, a in chunk:
                        lib.register_file(p, t, a)

                with ThreadPoolExecutor(max_workers=6) as pool:
                    futs = [pool.submit(_reg, files[i::6]) for i in range(6)]
                    for f in futs:
                        f.result()

                self.assertEqual(len(lib._load_cache_rows()), 30)
                for p, t, a in files:
                    self.assertEqual(lib.lookup(t, a), str(p.resolve()))
            finally:
                lib.close()


class TestMetadataLazyImportsAndFastParsers(unittest.TestCase):
    """Verify lazy GStreamer/mutagen loading, path_to_uri parity, and fast MP3 parsing."""

    def test_import_metadata_and_library_does_not_load_gi_or_gst(self) -> None:
        code = (
            "import sys; "
            "import mp3play.songkey, mp3play.library, mp3play.metadata, mp3play.playlist; "
            "loaded = [m for m in ('gi', 'gi.repository', 'gi.repository.Gst', 'mutagen') if m in sys.modules]; "
            "assert not loaded, f'eagerly imported: {loaded}'; "
            "u = mp3play.metadata.path_to_uri('/tmp/Rainy Café #1 [50%]?.mp3'); "
            "assert u.startswith('file:///') and '%20' in u and '%23' in u and '%3F' in u; "
            "assert 'gi' not in sys.modules"
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "lib")
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")

    def test_apply_live_tags_dict_does_not_import_gi(self) -> None:
        code = (
            "import sys; "
            "from mp3play.metadata import MetadataManager; "
            "from mp3play.models import Track; "
            "mgr = MetadataManager(); "
            "tr = Track('/tmp/nonexistent_live_tag_test.mp3'); "
            "changed = mgr.apply_live_tags(tr, {'title': 'Live Title', 'artist': 'Live Artist', 'bitrate': 320000}); "
            "assert changed and tr.meta.title == 'Live Title' and tr.meta.bitrate == 320; "
            "assert 'gi' not in sys.modules"
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "lib")
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")

    def test_path_to_uri_exact_parity_with_glib(self) -> None:
        import gi

        gi.require_version("GLib", "2.0")
        from gi.repository import GLib

        cases = [
            "/tmp/simple.mp3",
            "/tmp/Rainy Café #1 [50%]?.mp3",
            "/tmp/a+b&c=d(e)f!g@h:i;j,k$l~m_n-o.mp3",
            "/tmp/spaces   and   quotes'\"back\\slash.flac",
        ]
        for p in cases:
            self.assertEqual(path_to_uri(p), GLib.filename_to_uri(p, None))

    def test_buffered_mp3_parse_and_metadata_copy_no_aliasing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mp3play_opt_meta_") as td:
            mp3 = create_test_audio(
                Path(td) / "sample.mp3",
                duration_secs=0.5,
                fmt="mp3",
                tags={"title": "Buffered ID3", "artist": "Fast Parser", "album": "Bench"},
                cover_rgb=(12, 34, 56),
            )
            parsed = parse_id3v2(str(mp3), extract_cover=True)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            meta, (cov, mime) = parsed
            self.assertEqual(meta.title, "Buffered ID3")
            self.assertEqual(meta.artist, "Fast Parser")
            self.assertEqual(meta.album, "Bench")
            self.assertTrue(meta.has_cover)
            self.assertEqual(mime, "image/png")
            self.assertTrue(cov.startswith(b"\x89PNG"))

            # Verify discover_async with cache produces unaliased TrackMetadata copies
            cache = MetadataCache(Path(td) / "meta.sqlite3")
            mgr = MetadataManager(cache=cache)
            try:
                mgr.get_metadata(str(mp3))
                t1 = Track(str(mp3))
                t2 = Track(str(mp3))
                done = threading.Event()
                mgr.discover_async([t1, t2], on_finished=done.set)
                self.assertTrue(done.wait(timeout=5.0))
                self.assertEqual(t1.meta.title, "Buffered ID3")
                self.assertEqual(t2.meta.title, "Buffered ID3")
                self.assertIsNot(t1.meta, t2.meta)
                t1.meta.title = "Mutated"
                self.assertEqual(t2.meta.title, "Buffered ID3")
            finally:
                mgr.close(close_cache=True)


class TestPlaylistIndicesSearchAndMutations(unittest.TestCase):
    """Verify O(1) index sync on every mutation, live Track.meta updates, and exact search parity."""

    def _make_tracks(self, n: int = 200) -> list[Track]:
        artists = ("Alpha", "Beta", "Gamma", "Daft Punk", "Radiohead")
        albums = ("Neon Horizons", "Midnight Circuit", "Acoustic Sessions", "Polar Singles")
        return [
            Track(
                f"/music/{artists[i % len(artists)].lower().replace(' ', '_')}/t_{i:04d}.mp3",
                TrackMetadata(
                    title=f"Song {i} {'Sunrise' if i % 7 == 0 else 'Drift'}",
                    artist=artists[i % len(artists)],
                    album=albums[i % len(albums)],
                    album_artist=f"{artists[i % len(artists)]} Ensemble" if i % 4 == 0 else artists[i % len(artists)],
                    year=str(2000 + (i % 25)),
                    track_number=(i % 12) + 1,
                    disc_number=(i % 2) + 1,
                    duration_ns=(150 + i) * GST_SECOND,
                    mtime=1000.0 + i,
                ),
                favorite=(i % 5 == 0),
            )
            for i in range(n)
        ]

    def test_search_haystack_reflects_external_inplace_and_replaced_meta(self) -> None:
        tracks = self._make_tracks(50)
        pl = Playlist(tracks)

        # Warm the search entry cache
        self.assertEqual(pl.search_all("zxq_unique_token"), [])
        self.assertEqual(pl.apply_filter("zxq_unique_token"), 0)
        pl.clear_filter()

        # 1) External in-place mutation (like MetadataManager.apply_live_tags)
        tracks[17].meta.title = "zxq_unique_token In-Place"
        res1 = pl.search_all("zxq_unique_token")
        self.assertEqual([idx for idx, _, _ in res1], [17])
        self.assertEqual(pl.search_next("zxq_unique_token"), 17)
        self.assertEqual(pl.apply_filter("zxq_unique_token"), 1)
        self.assertEqual(pl.current(), tracks[17])
        pl.clear_filter()

        # 2) External Track.meta replacement (like MetadataManager.discover_async / hydrate_tracks)
        tracks[33].meta = TrackMetadata(title="zxq_replaced_meta", artist="Fresh Artist")
        res2 = pl.search_all("zxq_replaced_meta")
        self.assertEqual([idx for idx, _, _ in res2], [33])
        self.assertEqual(pl.apply_filter("zxq_replaced_meta"), 1)
        self.assertEqual(pl.current(), tracks[33])
        pl.clear_filter()

        # 3) External Track.favorite mutation
        tracks[12].favorite = False
        tracks[13].favorite = True
        pl.filter_favorites()
        fav_tracks = [pl.tracks[i] for i in pl.order]
        self.assertNotIn(tracks[12], fav_tracks)
        self.assertIn(tracks[13], fav_tracks)
        pl.clear_filter()

    def test_search_all_exact_parity_with_reference_scoring(self) -> None:
        tracks = self._make_tracks(120)
        # Add tricky Unicode, empty metadata, and multi-space tracks
        tracks.append(Track("/music/untagged_file.mp3"))
        tracks.append(Track("/music/cafe.mp3", TrackMetadata(title="Rainy Café", artist="Björk")))
        tracks.append(Track("/music/nospace.mp3", TrackMetadata(title="alphabeta", artist="gamma")))
        pl = Playlist(tracks, shuffle=True, seed=19)

        queries = [
            "a",
            "daft",
            "daft punk",
            "neon sunrise",
            "snrs drft",
            "café",
            "alpha beta",
            "ensemble",
            "untagged",
            "zzzz_no_match",
        ]
        for q in queries:
            for lim in (5, 25, 200):
                got = pl.search_all(q, limit=lim)
                # Reference brute-force calculation
                ref = []
                for order_idx, tidx in enumerate(pl.order):
                    sc = _track_search_score(q, pl.tracks[tidx])
                    if sc > 0.0:
                        ref.append((order_idx, pl.tracks[tidx], sc))
                ref.sort(key=lambda item: (-item[2], item[0]))
                ref = ref[:lim]
                self.assertEqual(got, ref, f"search_all mismatch for q={q!r}, limit={lim}")

            # Also verify apply_filter exact parity
            pl.apply_filter(q)
            got_order = list(pl.order)
            pl.clear_filter()
            ref_order = [
                tidx
                for tidx in pl.order
                if (
                    q.lower() in pl.tracks[tidx].filename.lower()
                    or q.lower() in pl.tracks[tidx].meta.title.lower()
                    or q.lower() in pl.tracks[tidx].meta.artist.lower()
                    or q.lower() in pl.tracks[tidx].meta.album.lower()
                    or q.lower() in pl.tracks[tidx].meta.album_artist.lower()
                    or _track_search_score(q, pl.tracks[tidx]) > 0.0
                )
            ]
            self.assertEqual(got_order, ref_order, f"apply_filter mismatch for q={q!r}")

    def test_o1_path_and_order_indices_stay_synced_across_all_mutations(self) -> None:
        tracks = self._make_tracks(40)
        pl = Playlist(tracks, repeat=RepeatMode.ALL, seed=7)

        # Initial O(1) path lookups
        self.assertTrue(pl.contains_path(tracks[10].path))
        self.assertEqual(pl.index_of_path(tracks[10].path), 10)
        self.assertFalse(pl.contains_path("/music/does_not_exist.mp3"))
        self.assertIsNone(pl.index_of_path("/music/does_not_exist.mp3"))

        # Enqueue by Track object, then sort, then advance
        pl.enqueue(tracks[15])
        pl.enqueue_next(tracks[25])
        pl.sort(SortKey.TITLE, reverse=True)
        expected_25 = pl.order.index(25)
        self.assertEqual(pl.index_of_path(tracks[25].path), expected_25)
        self.assertEqual(pl.advance(), tracks[25])
        self.assertEqual(pl.current_index, expected_25)

        # Move tracks and verify O(1) pos tracking + index_of_path
        anchor = pl.current()
        pl.move(0, 10)
        self.assertEqual(pl.current(), anchor)
        self.assertEqual(pl.index_of_path(pl.tracks[pl.order[10]].path), 10)
        pl.move(10, 0)
        self.assertEqual(pl.current(), anchor)

        # add_tracks while indices are already populated
        extra = Track("/music/extra/new_track.mp3", TrackMetadata(title="New Track"))
        pl.add_tracks([extra])
        self.assertTrue(pl.contains_path(extra.path))
        self.assertEqual(pl.index_of_path(extra.path), pl.total - 1)
        self.assertEqual(pl.enqueue(extra), extra)

        # remove_at updates indices & queue counts cleanly
        removed_path = pl.tracks[pl.order[5]].path
        pl.remove_at(5)
        self.assertFalse(pl.contains_path(removed_path))
        self.assertIsNone(pl.index_of_path(removed_path))
        self.assertEqual(pl.index_of_path(extra.path), pl.total - 1)

        # remove_indices batch removal matches sequential removal semantics
        pl.jump(10)
        cur_before = pl.current()
        batch_removed = pl.remove_indices([2, 5, 15, 20])
        self.assertEqual(len(batch_removed), 4)
        self.assertEqual(pl.current(), cur_before)
        self.assertEqual(pl.current_index, 8)
        for tr in batch_removed:
            self.assertFalse(pl.contains_path(tr.path))
        self.assertEqual(sorted(pl.order), list(range(len(pl.tracks))))

        # remove_indices removing current track clamps cleanly
        pl.jump(5)
        pl.remove_indices([4, 5, 6])
        self.assertEqual(pl.current_index, 4)
        self.assertEqual(sorted(pl.order), list(range(len(pl.tracks))))

        # deduplicate & replace_tracks reset indices cleanly
        pl.add_tracks([Track(extra.path, TrackMetadata(title="Dup Extra"))])
        self.assertEqual(pl.deduplicate(), 1)
        self.assertTrue(pl.contains_path(extra.path))

        fresh = [Track("/music/fresh_1.mp3"), Track("/music/fresh_2.mp3")]
        pl.replace_tracks(fresh)
        self.assertFalse(pl.contains_path(extra.path))
        self.assertEqual(pl.index_of_path("/music/fresh_2.mp3"), 1)
        self.assertEqual(pl.queue_len, 0)

    def test_playlist_io_roundtrip_and_scandir_collect(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mp3play_opt_io_") as td:
            root = Path(td)
            music = root / "lib"
            sub = music / "sub"
            sub.mkdir(parents=True)
            f1 = music / "01_a.mp3"
            f2 = sub / "02_b.flac"
            f3 = sub / "ignore.txt"
            for f in (f1, f2, f3):
                f.write_bytes(b"data")

            # Symlink to a directory must not cause infinite recursion
            sym_dir = sub / "loop"
            sym_dir.symlink_to(music)

            found = collect_paths([music], recursive=True)
            self.assertEqual(found, [str(f1.resolve()), str(f2.resolve())])

            tracks = [
                Track(str(f1), TrackMetadata(title="One", artist="A", duration_ns=60 * GST_SECOND)),
                Track(str(f2), TrackMetadata(title="Two", artist="B", duration_ns=90 * GST_SECOND)),
            ]
            m3u = root / "out.m3u8"
            pls = root / "out.pls"
            self.assertEqual(export_m3u8(m3u, tracks, relative=False), 2)
            self.assertEqual(load_m3u(m3u), [str(f1.resolve()), str(f2.resolve())])
            self.assertEqual(export_pls(pls, tracks, relative=True), 2)
            self.assertEqual(load_pls(pls), [str(f1.resolve()), str(f2.resolve())])


if __name__ == "__main__":
    unittest.main()
