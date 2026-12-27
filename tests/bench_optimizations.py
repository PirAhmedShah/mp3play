#!/usr/bin/env python3
"""Deterministic, dependency-tolerant benchmark suite for mp3play hot paths.

Run directly:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=lib python3 tests/bench_optimizations.py

Save baseline JSON / compare before vs after:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=lib python3 tests/bench_optimizations.py --json /tmp/base.json
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=lib python3 tests/bench_optimizations.py --compare /tmp/base.json
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

# Ensure repo lib/ is importable when executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_LIB_DIR = _REPO_ROOT / "lib"
if str(_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(_LIB_DIR))


# ---------------------------------------------------------------------------
# Helpers & timing harness
# ---------------------------------------------------------------------------

class BenchResult:
    __slots__ = ("name", "category", "iters", "total_ms", "per_op_us", "ops_per_sec", "note")

    def __init__(
        self,
        name: str,
        category: str,
        iters: int,
        total_ms: float,
        note: str = "",
    ) -> None:
        self.name = name
        self.category = category
        self.iters = iters
        self.total_ms = total_ms
        self.per_op_us = (total_ms * 1000.0 / iters) if iters > 0 else 0.0
        self.ops_per_sec = (iters / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        self.note = note

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "iters": self.iters,
            "total_ms": round(self.total_ms, 4),
            "per_op_us": round(self.per_op_us, 4),
            "ops_per_sec": round(self.ops_per_sec, 2),
            "note": self.note,
        }


def _time_fn(
    name: str,
    category: str,
    iters: int,
    fn: Callable[[], Any],
    *,
    warmup: int = 1,
    repeats: int = 3,
    note: str = "",
) -> BenchResult:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = statistics.median(samples_ms)
    return BenchResult(name=name, category=category, iters=iters, total_ms=median_ms, note=note)


def _measure_subprocess_ms(cmd: Sequence[str], *, runs: int = 5) -> float:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(_LIB_DIR)
    samples: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        _ = proc.returncode
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


# ---------------------------------------------------------------------------
# Synthetic data generators (100% deterministic, zero external media files)
# ---------------------------------------------------------------------------

_ARTISTS = (
    "Daft Punk",
    "Pink Floyd",
    "Radiohead",
    "Tame Impala",
    "Beyoncé",
    "Björk",
    "Sigur Rós",
    "M83",
    "Boards of Canada",
    "Massive Attack",
    "Portishead",
    "The Midnight",
    "Kavinsky",
    "Tycho",
    "Bonobo",
    "Nujabes",
    "Kendrick Lamar",
    "Frank Ocean",
    "Miles Davis",
    "John Coltrane",
)

_TITLES = (
    "Midnight Drive",
    "Sunrise Overture",
    "Neon Horizons",
    "Velvet Jazz",
    "Rainy Café",
    "Aurora Drift",
    "Electric Dreams",
    "Analog Heart",
    "Starlight Echo",
    "Crystal Waves",
    "Golden Hour",
    "Nightcall",
    "Solaris",
    "Paper Trails",
    "Deep Blue",
    "Afterglow",
)

_SUFFIXES = (
    "",
    " (Official Audio)",
    " (Official Music Video)",
    " (2011 Remaster)",
    " [Remastered 2020]",
    " (feat. Guest Artist)",
    " (Acoustic)",
    " (Live at Red Rocks)",
    " (Synthwave Remix)",
    " - Radio Edit",
    " [Lyrics]",
    " (HD)",
)

_ALBUMS = (
    "Discovery",
    "Currents",
    "Midnight Sessions",
    "Neon Horizons",
    "Acoustic Tales",
    "Polar Singles",
    "Nocturne",
    "Blue Echoes",
)

_GENRES = ("Electronic", "Synthwave", "Jazz", "Rock", "Ambient", "Indie", "Hip-Hop", "Acoustic")


def _make_synthetic_tracks(count: int, seed: int = 42) -> list[Any]:
    from mp3play.models import Track, TrackMetadata
    from mp3play.parsers import GST_SECOND

    rng = random.Random(seed)
    tracks: list[Track] = []
    for i in range(count):
        artist = _ARTISTS[i % len(_ARTISTS)]
        title_base = _TITLES[(i // len(_ARTISTS)) % len(_TITLES)]
        suffix = _SUFFIXES[i % len(_SUFFIXES)]
        title = f"{title_base} #{i}{suffix}"
        album = _ALBUMS[(i // 7) % len(_ALBUMS)]
        genre = _GENRES[i % len(_GENRES)]
        dur_s = 120 + (i * 17) % 240
        meta = TrackMetadata(
            title=title,
            artist=artist,
            album=album,
            album_artist=artist,
            genre=genre,
            year=str(1995 + (i % 30)),
            track_number=(i % 16) + 1,
            disc_number=(i % 2) + 1,
            duration_ns=dur_s * GST_SECOND,
            bitrate=320 if i % 3 else 192,
            sample_rate=44100 if i % 4 else 48000,
            channels=2,
            codec="MPEG-1 Layer 3 (MP3)",
            has_cover=(i % 2 == 0),
            cover_mime="image/png" if (i % 2 == 0) else "",
            mtime=1700000000.0 + (i % 10000),
            file_size=4_000_000 + rng.randrange(0, 6_000_000),
            discovered=True,
        )
        path = f"/music/{artist.replace(' ', '_')}/{album.replace(' ', '_')}/{i:05d}_{title_base.replace(' ', '_')}.mp3"
        tracks.append(
            Track(
                path=path,
                meta=meta,
                favorite=(i % 11 == 0),
                play_count=i % 25,
            )
        )
    return tracks


def _make_synthetic_mp3_bytes(title: str, artist: str, album: str) -> bytes:
    """Build a tiny, valid ID3v2.3 + MPEG-1 Layer 3 (128kbps 44.1kHz) byte payload."""
    def _text_frame(fid: str, text: str) -> bytes:
        body = b"\x03" + text.encode("utf-8")
        return fid.encode("ascii") + struct.pack(">IH", len(body), 0) + body

    frames = b"".join(
        (
            _text_frame("TIT2", title),
            _text_frame("TPE1", artist),
            _text_frame("TALB", album),
            _text_frame("TDRC", "2024"),
            _text_frame("TRCK", "3/12"),
            _text_frame("TCON", "(17)Rock"),
        )
    )
    size = len(frames)
    synchsafe = bytes(
        (
            (size >> 21) & 0x7F,
            (size >> 14) & 0x7F,
            (size >> 7) & 0x7F,
            size & 0x7F,
        )
    )
    id3 = b"ID3\x03\x00\x00" + synchsafe + frames
    # MPEG-1 (ver=3), Layer 3 (bits=1), no CRC (1), 128kbps (idx=9), 44100Hz (idx=0), no pad, stereo
    # frame_len = (144 * 128000) // 44100 = 417 bytes
    mpeg_frame = b"\xff\xfb\x90\x00" + (b"\x00" * (417 - 4))
    return id3 + (mpeg_frame * 8)


def _make_synthetic_png_bytes(width: int = 256, height: int = 256, seed: int = 0) -> bytes | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    # Deterministic RGB gradient + geometric pattern (non-trivial for LANCZOS & ANSI diff).
    raw = bytearray(width * height * 3)
    idx = 0
    s_off = (seed * 37) & 0xFF
    for y in range(height):
        g_base = (y * 255) // max(1, height - 1)
        for x in range(width):
            raw[idx] = ((x * 255) // max(1, width - 1) + s_off) & 0xFF
            raw[idx + 1] = g_base
            raw[idx + 2] = ((x ^ y) + s_off) & 0xFF
            idx += 3
    img = Image.frombytes("RGB", (width, height), bytes(raw))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _BenchMockCtx:
    """Minimal fast CommandContext mock for command dispatch & completion benchmarks."""

    def __init__(self, total_tracks: int = 1000) -> None:
        from mp3play.models import (
            BUILTIN_EQ_PRESETS,
            AudioSettings,
            LoopPoints,
            RepeatMode,
            SleepTimerState,
            ViewMode,
            VisualizerStyle,
        )

        self.current_track_index = 42
        self.total_tracks = total_tracks
        self.position_ns = 60_000_000_000
        self.duration_ns = 240_000_000_000
        self.audio = AudioSettings()
        self.repeat_mode = RepeatMode.OFF
        self.shuffle = False
        self.loop_points = LoopPoints()
        self.timer_state = SleepTimerState()
        self.theme_name = "catppuccin"
        self.view_mode = ViewMode.DASHBOARD
        self.visualizer_style = VisualizerStyle.BARS
        self.show_art = True
        self.command_history = ("status", "vol 80", "eq rock", "theme nord")
        self._presets = tuple(BUILTIN_EQ_PRESETS.keys())
        self._bookmarks = ("intro", "chorus", "bridge", "outro")
        self.ops = 0

    def say(self, text: str, level: str = "info") -> None:
        self.ops += 1

    def print_block(self, text: str) -> None:
        self.ops += 1

    def quit(self) -> None:
        self.ops += 1

    def show_help(self) -> None:
        self.ops += 1

    def show_playlist(self) -> None:
        self.ops += 1

    def show_status(self) -> None:
        self.ops += 1

    def show_track_info(self) -> None:
        self.ops += 1

    def show_history(self) -> None:
        self.ops += 1

    def clear_screen(self) -> None:
        self.ops += 1

    def next_track(self) -> None:
        self.ops += 1

    def prev_track(self) -> None:
        self.ops += 1

    def step_track(self, direction: int, count: int = 1) -> None:
        self.ops += 1

    def jump_track(self, index: int) -> None:
        self.current_track_index = index
        self.ops += 1

    def toggle_pause(self, force: bool | None = None) -> None:
        self.ops += 1

    def seek_abs(self, position_ns: int) -> None:
        self.position_ns = position_ns
        self.ops += 1

    def seek_relative(self, delta_secs: float) -> None:
        self.ops += 1

    def search_track(self, query: str) -> None:
        self.ops += 1

    def set_volume(self, volume: float) -> None:
        self.audio.volume = volume
        self.ops += 1

    def set_muted(self, muted: bool | None = None) -> None:
        self.audio.muted = (not self.audio.muted) if muted is None else muted
        self.ops += 1

    def set_speed(self, speed: float) -> None:
        self.audio.speed = speed
        self.ops += 1

    def set_balance(self, balance: float) -> None:
        self.audio.balance = balance
        self.ops += 1

    def set_replay_gain(self, enabled: bool | None = None) -> None:
        self.audio.replay_gain = (not self.audio.replay_gain) if enabled is None else enabled
        self.ops += 1

    def open_eq(self) -> None:
        self.ops += 1

    def show_eq(self) -> None:
        self.ops += 1

    def set_eq_enabled(self, enabled: bool | None = None) -> None:
        self.audio.eq_enabled = (not self.audio.eq_enabled) if enabled is None else enabled
        self.ops += 1

    def set_eq_preset(self, preset_name: str) -> None:
        self.audio.eq_preset = preset_name
        self.ops += 1

    def set_eq_band(self, band_index: int, gain_db: float) -> None:
        self.audio.eq_bands[band_index] = gain_db
        self.ops += 1

    def reset_eq(self) -> None:
        self.ops += 1

    def get_eq_preset_names(self) -> Sequence[str]:
        return self._presets

    def set_shuffle(self, value: bool | None = None) -> None:
        self.shuffle = (not self.shuffle) if value is None else value
        self.ops += 1

    def set_repeat(self, mode: Any) -> None:
        self.repeat_mode = mode
        self.ops += 1

    def set_loop_a(self, position_ns: int | None = None) -> None:
        self.loop_points.set_a(self.position_ns if position_ns is None else position_ns)
        self.ops += 1

    def set_loop_b(self, position_ns: int | None = None) -> None:
        self.loop_points.set_b(self.position_ns if position_ns is None else position_ns)
        self.ops += 1

    def clear_loop(self) -> None:
        self.loop_points.clear()
        self.ops += 1

    def queue_add(self, track_indices: list[int]) -> None:
        self.ops += 1

    def queue_list(self) -> None:
        self.ops += 1

    def queue_clear(self) -> None:
        self.ops += 1

    def queue_remove(self, queue_pos: int) -> None:
        self.ops += 1

    def bookmark_save(self, name: str, note: str = "") -> None:
        self.ops += 1

    def bookmark_load(self, name: str) -> None:
        self.ops += 1

    def bookmark_delete(self, name: str) -> None:
        self.ops += 1

    def bookmark_list(self) -> None:
        self.ops += 1

    def get_bookmark_names(self) -> Sequence[str]:
        return self._bookmarks

    def toggle_favorite(self, track_index: int | None = None) -> None:
        self.ops += 1

    def list_favorites(self) -> None:
        self.ops += 1

    def filter_favorites(self) -> None:
        self.ops += 1

    def sort_playlist(self, key: Any, reverse: bool = False) -> None:
        self.ops += 1

    def set_filter(self, query: str) -> None:
        self.ops += 1

    def add_paths(self, paths: list[str], recursive: bool = False) -> None:
        self.ops += 1

    def remove_track(self, track_index: int | None = None) -> None:
        self.ops += 1

    def dedupe_playlist(self) -> None:
        self.ops += 1

    def export_playlist(self, path: str) -> None:
        self.ops += 1

    def set_sleep_timer_time(self, seconds: float, action: str = "pause") -> None:
        self.ops += 1

    def set_sleep_timer_tracks(self, count: int, action: str = "pause") -> None:
        self.ops += 1

    def cancel_sleep_timer(self) -> None:
        self.ops += 1

    def show_sleep_timer(self) -> None:
        self.ops += 1

    def set_theme(self, name: str) -> None:
        self.theme_name = name
        self.ops += 1

    def next_theme(self) -> None:
        self.ops += 1

    def set_view_mode(self, mode: Any) -> None:
        self.view_mode = mode
        self.ops += 1

    def set_visualizer(self, style: Any) -> None:
        self.visualizer_style = style
        self.ops += 1

    def set_show_art(self, enabled: bool | None = None) -> None:
        self.show_art = (not self.show_art) if enabled is None else enabled
        self.ops += 1

    def open_spotify(self) -> None:
        self.ops += 1

    def spotify_import(self, url: str, mode: str = "prompt") -> None:
        self.ops += 1

    def cancel_spotify_import(self) -> None:
        self.ops += 1

    def show_spotify_status(self) -> None:
        self.ops += 1

    def set_spotify_music_dir(self, path: str | None = None) -> None:
        self.ops += 1

    def set_spotify_download_missing(self, enabled: bool | None = None) -> None:
        self.ops += 1

    def update_search(self, query: str) -> list[int]:
        return [0, 1, 2]

    def get_search_matches(self) -> list[int]:
        return [0, 1, 2]

    def on_mode_change(self, mode: Any) -> None:
        self.ops += 1


# ---------------------------------------------------------------------------
# Benchmark groups
# ---------------------------------------------------------------------------

def bench_startup(results: list[BenchResult], import_runs: int) -> None:
    ms_pkg = _measure_subprocess_ms(
        [sys.executable, "-c", "import mp3play"],
        runs=import_runs,
    )
    results.append(BenchResult("import_mp3play", "startup", 1, ms_pkg, f"median/{import_runs}"))

    ms_cli = _measure_subprocess_ms(
        [sys.executable, "-c", "import mp3play; import mp3play.cli"],
        runs=import_runs,
    )
    results.append(BenchResult("import_mp3play_cli", "startup", 1, ms_cli, f"median/{import_runs}"))

    ms_ver = _measure_subprocess_ms(
        [sys.executable, str(_REPO_ROOT / "bin" / "mp3play"), "--version"],
        runs=import_runs,
    )
    results.append(BenchResult("cli_version_cold", "startup", 1, ms_ver, f"median/{import_runs}"))


def bench_songkey_and_fuzzy(results: list[BenchResult]) -> None:
    from mp3play.playlist import fuzzy_score
    from mp3play.songkey import (
        canonical_artist,
        canonical_title,
        filename_artist_title,
        song_key,
    )

    pairs = [
        (
            f"{_TITLES[i % len(_TITLES)]}{_SUFFIXES[i % len(_SUFFIXES)]}",
            f"{_ARTISTS[i % len(_ARTISTS)]} feat. {_ARTISTS[(i + 5) % len(_ARTISTS)]}",
        )
        for i in range(2000)
    ]
    filenames = [f"/music/{a} - {t}.mp3" for t, a in pairs]

    def _run_songkey() -> int:
        acc = 0
        for t, a in pairs:
            acc += len(song_key(t, a))
        return acc

    results.append(_time_fn("songkey_hash_2k", "songkey", len(pairs), _run_songkey))

    def _run_canonical() -> int:
        acc = 0
        for t, a in pairs:
            acc += len(canonical_title(t)) + len(canonical_artist(a))
        return acc

    results.append(_time_fn("songkey_canonical_2k", "songkey", len(pairs), _run_canonical))

    def _run_fname() -> int:
        acc = 0
        for fn in filenames:
            t, a = filename_artist_title(fn)
            acc += len(t) + len(a)
        return acc

    results.append(_time_fn("songkey_filename_2k", "songkey", len(filenames), _run_fname))

    queries = ("midnight", "neon hor", "daft punk", "velvet jazz", "mndr", "nonexistent xyz")
    texts = [f"{a} - {t}" for t, a in pairs]

    def _run_fuzzy() -> float:
        total = 0.0
        qlen = len(queries)
        for i, txt in enumerate(texts):
            total += fuzzy_score(queries[i % qlen], txt)
        return total

    results.append(_time_fn("fuzzy_score_2k", "songkey", len(texts), _run_fuzzy))


def bench_library_5k(results: list[BenchResult]) -> None:
    from mp3play.library import SongLibrary

    class _StubExtractor:
        def extract(self, _path: str, *, allow_gstreamer: bool = False) -> None:
            return None

    n = 5000
    with tempfile.TemporaryDirectory(prefix="mp3play_bench_lib_") as tmp:
        music_dir = Path(tmp) / "music"
        music_dir.mkdir()
        cache_db = Path(tmp) / "library.sqlite3"

        entries: list[tuple[str, str, str]] = []
        lookup_pairs: list[tuple[str, str]] = []
        for i in range(n):
            artist = _ARTISTS[i % len(_ARTISTS)]
            title = f"{_TITLES[(i // len(_ARTISTS)) % len(_TITLES)]} {i}"
            fpath = music_dir / f"{i:05d}_{artist.replace(' ', '_')}_{title.replace(' ', '_')}.mp3"
            # Fast empty file creation for os.scandir / os.stat / os.path.isfile
            with open(fpath, "wb"):
                pass
            entries.append((str(fpath), title, artist))
            lookup_pairs.append((title, artist))

        def _run_register() -> int:
            if cache_db.exists():
                cache_db.unlink()
            lib = SongLibrary(music_dir, cache_path=cache_db, extractor=_StubExtractor())
            keys = lib.register_files(entries)
            return len(keys)

        results.append(
            _time_fn("library_register_5k", "library", n, _run_register, warmup=0, repeats=2)
        )

        # Ensure populated cache for warm scan & lookup tests
        lib = SongLibrary(music_dir, cache_path=cache_db, extractor=_StubExtractor())
        lib.register_files(entries)

        def _run_warm_scan() -> int:
            idx = lib.scan()
            return len(idx)

        results.append(
            _time_fn("library_scan_5k_warm", "library", n, _run_warm_scan, warmup=1, repeats=3)
        )

        def _run_lookups() -> int:
            hits = 0
            for t, a in lookup_pairs:
                if lib.lookup(t, a) is not None:
                    hits += 1
            return hits

        results.append(
            _time_fn("library_lookup_5k", "library", n, _run_lookups, warmup=1, repeats=3)
        )


def bench_playlist_10k(results: list[BenchResult]) -> None:
    from mp3play.models import SortKey
    from mp3play.playlist import Playlist

    n = 10_000
    tracks = _make_synthetic_tracks(n)

    def _run_add() -> int:
        pl = Playlist()
        pl.add_tracks(tracks)
        return pl.total

    results.append(_time_fn("playlist_add_10k", "playlist", n, _run_add))

    pl = Playlist(tracks, seed=123)

    def _run_shuffle() -> bool:
        pl.set_shuffle(True)
        return pl.set_shuffle(False)

    results.append(_time_fn("playlist_shuffle_10k", "playlist", 2, _run_shuffle, note="on+off"))

    def _run_sort() -> None:
        pl.sort(SortKey.ARTIST)
        pl.sort(SortKey.TITLE)

    results.append(_time_fn("playlist_sort_10k", "playlist", 2, _run_sort, note="artist+title"))

    def _run_filter() -> int:
        c1 = pl.apply_filter("neon")
        pl.clear_filter()
        c2 = pl.apply_filter("daft midnight")
        pl.clear_filter()
        return c1 + c2

    results.append(
        _time_fn("playlist_filter_10k", "playlist", 2, _run_filter, note="1tok+2tok+clear")
    )

    def _run_search_all() -> int:
        res = pl.search_all("midnight neon", limit=50)
        return len(res)

    results.append(_time_fn("playlist_search_all_10k", "playlist", 1, _run_search_all))

    def _run_search_next() -> int:
        hits = 0
        for q in ("midnight", "aurora", "velvet", "zzzz_miss_fallback"):
            if pl.search_next(q) is not None:
                hits += 1
        return hits

    results.append(
        _time_fn("playlist_search_next_10k", "playlist", 4, _run_search_next, note="3hit+1fuzzy")
    )

    for q_idx in range(50):
        pl.enqueue(q_idx * 100)

    def _run_window() -> int:
        acc = 0
        for i in range(1000):
            acc += len(pl.get_window((i * 7) % (n - 40), 40))
        return acc

    results.append(_time_fn("playlist_get_window_1k", "playlist", 1000, _run_window, note="50 queued"))
    pl.clear_queue()

    # Deduplicate with 10% duplicates
    dup_tracks = tracks + tracks[:1000]

    def _run_dedupe() -> int:
        dpl = Playlist(dup_tracks)
        return dpl.deduplicate()

    results.append(_time_fn("playlist_dedupe_11k", "playlist", len(dup_tracks), _run_dedupe))


def bench_parsers(results: list[BenchResult]) -> None:
    from mp3play.models import RepeatMode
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
    from mp3play.playlist import export_m3u8, export_pls, load_m3u, load_pls

    tracks_5k = _make_synthetic_tracks(5000)
    with tempfile.TemporaryDirectory(prefix="mp3play_bench_pl_") as tmp:
        m3u_path = Path(tmp) / "playlist.m3u8"
        pls_path = Path(tmp) / "playlist.pls"

        export_m3u8(m3u_path, tracks_5k)
        export_pls(pls_path, tracks_5k)

        results.append(
            _time_fn("parsers_load_m3u_5k", "parsers", 5000, lambda: load_m3u(m3u_path))
        )
        results.append(
            _time_fn("parsers_load_pls_5k", "parsers", 5000, lambda: load_pls(pls_path))
        )
        results.append(
            _time_fn(
                "parsers_export_m3u8_5k",
                "parsers",
                5000,
                lambda: export_m3u8(m3u_path, tracks_5k),
                warmup=0,
                repeats=2,
            )
        )
        results.append(
            _time_fn(
                "parsers_export_pls_5k",
                "parsers",
                5000,
                lambda: export_pls(pls_path, tracks_5k),
                warmup=0,
                repeats=2,
            )
        )

    time_specs = ("12:30", "1:02:03.5", "45m", "1h2m3s", "500ms", "90.5")
    seek_specs = ("50%", "+10%", "-15", "+1:00", "2:30", "90")
    vol_specs = ("80", "40%", "+10", "-5%", "1.5", "mute", "toggle")
    dur_specs = ("15", "30m", "1h30m", "90s", "2:30")
    eq_specs = (["0", "+3.5"], ["band4", "-2dB"], ["1kHz", "+4"], ["60Hz", "5.5dB"])
    dur_ns = 240 * GST_SECOND
    cur_ns = 60 * GST_SECOND

    n_ops = 2000

    def _run_cmd_parsers() -> int:
        acc = 0
        for i in range(n_ops):
            t = parse_time(time_specs[i % len(time_specs)])
            acc += len(format_time(t, show_ms=(i % 4 == 0)))
            acc += parse_seek(seek_specs[i % len(seek_specs)], cur_ns, dur_ns) & 1
            parse_volume(vol_specs[i % len(vol_specs)], 0.8)
            parse_speed("+0.25" if i % 2 else "150%", 1.0)
            parse_balance("+=10%" if i % 2 else "-0.5", 0.0)
            parse_bool("on" if i % 2 else "off")
            parse_repeat("toggle", RepeatMode.OFF)
            parse_count("3")
            parse_track_target("+2" if i % 2 else "42", 10, 100)
            parse_duration_spec(dur_specs[i % len(dur_specs)])
            parse_eq_band_spec(eq_specs[i % len(eq_specs)])
            acc += len(format_bitrate(320)) + len(format_sample_rate(44100)) + len(format_filesize(7_500_000))
        return acc

    results.append(
        _time_fn("parsers_cmd_format_2k_bundles", "parsers", n_ops, _run_cmd_parsers, note="15 calls/bundle")
    )


def bench_models_and_metadata(results: list[BenchResult]) -> None:
    from mp3play.config import MetadataCache
    from mp3play.models import AudioSettings, LoopPoints, PlayerSnapshot, SleepTimerState, Track, TrackMetadata

    def _run_models() -> int:
        acc = 0
        for i in range(5000):
            m = TrackMetadata(
                title=f"Track {i}",
                artist="Artist",
                album="Album",
                duration_ns=200_000_000_000,
                bitrate=320,
                sample_rate=44100,
                channels=2,
                mtime=1700000000.0,
                file_size=5_000_000,
                discovered=True,
            )
            d = m.to_dict()
            m2 = TrackMetadata.from_dict(d)
            tr = Track(path=f"/music/t_{i}.mp3", meta=m2)
            acc += len(tr.display_label)
        return acc

    results.append(_time_fn("models_track_roundtrip_5k", "metadata", 5000, _run_models))

    sample_track = _make_synthetic_tracks(1)[0]
    audio = AudioSettings()
    loop = LoopPoints()
    timer = SleepTimerState()
    bars = tuple(0.5 for _ in range(48))

    def _run_snapshots() -> int:
        acc = 0
        for i in range(5000):
            snap = PlayerSnapshot(
                track=sample_track,
                track_index=i,
                total_tracks=1000,
                position_ns=i * 1000,
                duration_ns=200_000_000_000,
                audio=audio.copy(),
                loop=loop.copy(),
                timer=timer.copy(),
                spectrum_bars=bars,
                spectrum_peaks=bars,
            )
            acc += snap.track_index
        return acc

    results.append(_time_fn("models_snapshot_5k", "metadata", 5000, _run_snapshots))

    tracks_2k = _make_synthetic_tracks(2000)
    with tempfile.TemporaryDirectory(prefix="mp3play_bench_meta_") as tmp:
        db_path = Path(tmp) / "metadata.sqlite3"
        items = [(tr.path, tr.meta) for tr in tracks_2k]
        keys = [(tr.path, tr.meta.mtime, tr.meta.file_size) for tr in tracks_2k]

        cache = MetadataCache(db_path=db_path)
        try:
            results.append(
                _time_fn(
                    "metadata_cache_put_many_2k",
                    "metadata",
                    2000,
                    lambda: cache.put_many(items),
                    warmup=0,
                    repeats=2,
                )
            )
            results.append(
                _time_fn(
                    "metadata_cache_get_many_2k",
                    "metadata",
                    2000,
                    lambda: cache.get_many(keys),
                )
            )

            sub_keys = keys[:1000]

            def _run_get_1k() -> int:
                hits = 0
                for p, mt, sz in sub_keys:
                    if cache.get(p, mt, sz) is not None:
                        hits += 1
                return hits

            results.append(_time_fn("metadata_cache_get_1k", "metadata", 1000, _run_get_1k))
        finally:
            cache.close()

        # Pure-Python ID3v2 + MPEG frame header parser
        try:
            from mp3play.metadata import parse_id3v2

            mp3_file = Path(tmp) / "sample.mp3"
            mp3_file.write_bytes(_make_synthetic_mp3_bytes("Midnight Drive", "The Midnight", "Nocturne"))
            mp3_path_s = str(mp3_file)

            def _run_id3() -> int:
                ok = 0
                for _ in range(500):
                    res = parse_id3v2(mp3_path_s, extract_cover=False)
                    if res is not None:
                        ok += 1
                return ok

            results.append(_time_fn("metadata_parse_id3v2_500", "metadata", 500, _run_id3))
        except Exception as exc:
            results.append(BenchResult("metadata_parse_id3v2_500", "metadata", 0, 0.0, f"SKIP: {exc}"))


def bench_spectrum(results: list[BenchResult]) -> None:
    try:
        import numpy as np
        from mp3play.spectrum import SpectrumAnalyzer, render_multi_row
    except ImportError as exc:
        results.append(BenchResult("spectrum_process_1000", "spectrum", 0, 0.0, f"SKIP: {exc}"))
        return

    rng = np.random.default_rng(42)
    frames = [rng.uniform(-75.0, -5.0, size=128).astype(np.float32) for _ in range(1000)]
    analyzer = SpectrumAnalyzer(num_bars=48)

    def _run_process() -> float:
        vu = 0.0
        for fr in frames:
            _, _, vu = analyzer.process(fr)
        return vu

    results.append(_time_fn("spectrum_process_1000", "spectrum", 1000, _run_process, note="128->48"))

    # Pre-capture 200 bar/peak frames for render benchmark
    analyzer.reset()
    rendered_frames = [analyzer.process(frames[i]) for i in range(200)]
    styles = ("bars", "peaks", "mirror", "wave")

    try:
        from mp3play.themes import ColorCapability, StyleEngine

        se = StyleEngine("catppuccin", ColorCapability.TRUECOLOR)
        peak_hex = se.theme.viz_peak

        def color_fn(glyph: str, level: float, is_peak: bool) -> str:
            if is_peak:
                return se.paint(glyph, fg=peak_hex, bold=True)
            return se.paint(glyph, fg=se.viz_color(level))
    except Exception:
        color_fn = None

    def _run_render_multi() -> int:
        lines = 0
        for i in range(1000):
            bars, peaks, _ = rendered_frames[i % 200]
            rows = render_multi_row(
                bars,
                peaks,
                height=6,
                style=styles[i % 4],
                color_fn=color_fn,
            )
            lines += len(rows)
        return lines

    results.append(
        _time_fn("spectrum_render_multi_1000", "spectrum", 1000, _run_render_multi, note="48x6 colored")
    )


def bench_art(results: list[BenchResult]) -> None:
    png_bytes = _make_synthetic_png_bytes(256, 256, seed=1)
    if png_bytes is None:
        results.append(BenchResult("art_render_cold_truecolor_30", "art", 0, 0.0, "SKIP: Pillow missing"))
        return

    try:
        from mp3play.art import AlbumArtRenderer
        from mp3play.themes import ColorCapability
    except ImportError as exc:
        results.append(BenchResult("art_render_cold_truecolor_30", "art", 0, 0.0, f"SKIP: {exc}"))
        return

    renderer = AlbumArtRenderer("catppuccin", ColorCapability.TRUECOLOR)

    def _run_cold_tc() -> int:
        acc = 0
        for _ in range(30):
            renderer.clear_cache()
            lines = renderer.render_cover(png_bytes, width=24, height=12, capability=ColorCapability.TRUECOLOR)
            acc += len(lines)
        return acc

    results.append(
        _time_fn("art_render_cold_truecolor_30", "art", 30, _run_cold_tc, note="256px->24x12")
    )

    def _run_cold_256() -> int:
        acc = 0
        for _ in range(30):
            renderer.clear_cache()
            lines = renderer.render_cover(png_bytes, width=24, height=12, capability=ColorCapability.ANSI256)
            acc += len(lines)
        return acc

    results.append(
        _time_fn("art_render_cold_ansi256_30", "art", 30, _run_cold_256, note="256px->24x12")
    )

    # Warm cache hit path (30 FPS steady state)
    renderer.clear_cache()
    renderer.render_cover(png_bytes, width=24, height=12, capability=ColorCapability.TRUECOLOR)

    def _run_cached() -> int:
        acc = 0
        for _ in range(1000):
            acc += len(
                renderer.render_cover(png_bytes, width=24, height=12, capability=ColorCapability.TRUECOLOR)
            )
        return acc

    results.append(_time_fn("art_render_cached_1k", "art", 1000, _run_cached))

    def _run_placeholder() -> int:
        acc = 0
        for _ in range(200):
            renderer.clear_cache()
            acc += len(renderer.render_placeholder(24, 12, capability=ColorCapability.TRUECOLOR))
        return acc

    results.append(_time_fn("art_placeholder_cold_200", "art", 200, _run_placeholder))


def bench_themes(results: list[BenchResult]) -> None:
    from mp3play.themes import (
        ColorCapability,
        StyleEngine,
        cell_width,
        gradient_color,
        list_themes,
        strip_ansi,
        truncate_cells,
    )

    se = StyleEngine("catppuccin", ColorCapability.TRUECOLOR)
    theme_names = list_themes()
    levels = [i / 99.0 for i in range(100)]
    tokens = ("primary", "secondary", "accent", "success", "warning", "error", "info", "text_dim")

    def _run_paint_viz() -> int:
        acc = 0
        for i in range(20_000):
            if i % 4 == 0:
                c = se.viz_color(levels[i % 100])
                acc += len(se.paint("█", fg=c))
            elif i % 4 == 1:
                acc += len(se.paint("Track Title", fg=tokens[i % len(tokens)], bold=(i % 8 == 1)))
            elif i % 4 == 2:
                acc += len(gradient_color(levels[i % 100], "#89b4fa", "#cba6f7", "#f5c2e7"))
            else:
                acc += len(se.fg_seq(tokens[i % len(tokens)]))
        return acc

    results.append(_time_fn("themes_style_viz_20k", "themes", 20_000, _run_paint_viz))

    def _run_theme_switch() -> int:
        acc = 0
        for i in range(700):
            se.set_theme(theme_names[i % len(theme_names)])
            rt = se.to_rich_theme()
            acc += len(rt.styles)
        return acc

    results.append(_time_fn("themes_switch_rich_700", "themes", 700, _run_theme_switch))

    styled_samples = (
        "The Midnight — Sunset (2016 Remaster)",
        "\x1b[1;38;2;137;180;250m▶ Playing:\x1b[0m \x1b[38;2;205;214;244mSunrise Overture\x1b[0m",
        "坂本龍一 — Merry Christmas Mr. Lawrence 🎵✨",
        "\x1b[38;2;245;194;231m東京ナイト\x1b[0m — Neon Horizons (Live Acoustic)",
    )

    def _run_text_utils() -> int:
        acc = 0
        for i in range(10_000):
            s = styled_samples[i & 3]
            acc += cell_width(s)
            acc += len(truncate_cells(s, 22))
            if i & 1:
                acc += len(strip_ansi(s))
        return acc

    results.append(_time_fn("themes_cell_width_trunc_10k", "themes", 10_000, _run_text_utils))


def bench_ui(results: list[BenchResult]) -> None:
    try:
        from mp3play.models import (
            AudioSettings,
            LoopPoints,
            PlaybackStatus,
            PlayerMode,
            PlayerSnapshot,
            RepeatMode,
            SleepTimerState,
            StatusMessage,
            ViewMode,
            VisualizerStyle,
        )
        from mp3play.parsers import GST_SECOND
        from mp3play.themes import ColorCapability
        from mp3play.ui import TerminalRenderer
    except ImportError as exc:
        results.append(BenchResult("ui_dashboard_200", "ui", 0, 0.0, f"SKIP: {exc}"))
        return

    tracks = _make_synthetic_tracks(50)
    png_bytes = _make_synthetic_png_bytes(128, 128, seed=2)
    playlist_items = [(i, tr, i in (3, 7, 12)) for i, tr in enumerate(tracks[:30])]
    audio = AudioSettings(volume=0.85, speed=1.0, eq_preset="rock", eq_bands=[4.5, 3.5, 2.0, -1.0, -2.0, -1.0, 1.5, 3.0, 4.0, 4.5])
    loop = LoopPoints(start_ns=30 * GST_SECOND, end_ns=120 * GST_SECOND)
    now_mono = time.monotonic()
    timer = SleepTimerState(active=True, mode="time", end_monotonic=now_mono + 900.0)
    msg = StatusMessage(text="EQ preset: rock", level="ok", until=now_mono + 60.0)

    # Pre-build 50 slightly varying frames (simulating live 30 FPS spectrum + progress updates)
    dash_snaps: list[PlayerSnapshot] = []
    compact_snaps: list[PlayerSnapshot] = []
    for f in range(50):
        bars = tuple(round(0.15 + 0.75 * abs(math.sin((f * 0.3) + (b * 0.25))), 3) for b in range(48))
        peaks = tuple(min(1.0, v + 0.08) for v in bars)
        base_kwargs = dict(
            track=tracks[2],
            next_track=tracks[3],
            track_index=2,
            total_tracks=50,
            position_ns=(45 + f) * GST_SECOND,
            duration_ns=240 * GST_SECOND,
            status=PlaybackStatus.PLAYING,
            mode=PlayerMode.NORMAL,
            repeat=RepeatMode.ALL,
            shuffle=True,
            audio=audio,
            loop=loop,
            timer=timer,
            queue_len=3,
            spectrum_bars=bars,
            spectrum_peaks=peaks,
            vu_level=0.62,
            visualizer=VisualizerStyle.PEAKS,
            input_buffer="",
            cursor_pos=0,
            completion_hint="",
            message=msg,
            playlist_items=playlist_items,
            playlist_scroll=0,
            playlist_cursor=2,
            cover_bytes=png_bytes,
            theme_name="catppuccin",
            show_art=True,
        )
        dash_snaps.append(PlayerSnapshot(view_mode=ViewMode.DASHBOARD, **base_kwargs))
        compact_snaps.append(PlayerSnapshot(view_mode=ViewMode.COMPACT, **base_kwargs))

    buf = io.StringIO()
    renderer = TerminalRenderer(
        stream=buf,
        theme_name="catppuccin",
        capability=ColorCapability.TRUECOLOR,
        is_tty=True,
    )

    def _run_dashboard() -> int:
        acc = 0
        for i in range(200):
            lines = renderer.render_dashboard_lines(dash_snaps[i % 50], 120, 36, now=now_mono)
            acc += len(lines)
        return acc

    results.append(_time_fn("ui_dashboard_200", "ui", 200, _run_dashboard, note="120x36+art+viz"))

    def _run_compact() -> int:
        acc = 0
        for i in range(500):
            lines = renderer.render_compact_lines(compact_snaps[i % 50], 100, 24, now=now_mono)
            acc += len(lines)
        return acc

    results.append(_time_fn("ui_compact_500", "ui", 500, _run_compact, note="100x24"))

    def _run_render_diff() -> int:
        buf.seek(0)
        buf.truncate(0)
        written = 0
        # 100 changing frames + 100 duplicate frames (diff skip path)
        for i in range(100):
            snap = dash_snaps[i % 50]
            if renderer.render(snap, size=(120, 36), now=now_mono):
                written += 1
            if renderer.render(snap, size=(120, 36), now=now_mono):
                written += 1
        return written

    results.append(_time_fn("ui_render_diff_200", "ui", 200, _run_render_diff, note="100chg+100dup"))

    def _run_static_blocks() -> int:
        acc = 0
        for _ in range(10):
            acc += len(renderer.render_playlist_block(tracks, current_pos=2, queued_indices={3, 7}))
            acc += len(renderer.render_status_block(dash_snaps[0]))
            acc += len(renderer.render_track_info_block(tracks[2]))
            acc += len(renderer.render_eq_block(audio))
        return acc

    results.append(_time_fn("ui_static_blocks_10", "ui", 10, _run_static_blocks, warmup=1, repeats=2, note="4 Rich blocks"))


def bench_commands_and_input(results: list[BenchResult]) -> None:
    from mp3play.commands import create_default_registry
    from mp3play.input_handler import InputHandler, KeyDecoder

    reg = create_default_registry()
    ctx = _BenchMockCtx()

    cmds = (
        "vol +5",
        "next 2",
        "+30",
        "50%",
        "eq rock",
        "theme nord",
        "repeat all",
        "goto 1:23",
        "/midnight",
        "speed 1.25x",
        "balance L",
        "shuffle toggle",
        "queue 1 3 5-8",
        "sort artist",
        "timer 15m",
    )

    def _run_dispatch() -> int:
        clen = len(cmds)
        for i in range(5000):
            reg.execute(ctx, cmds[i % clen])
        return ctx.ops

    results.append(_time_fn("commands_dispatch_5k", "commands", 5000, _run_dispatch))

    comp_bufs = ("th", "theme c", "eq r", "sort a", "vol ", "bm ", "viz p", "repeat o")

    def _run_complete() -> int:
        acc = 0
        blen = len(comp_bufs)
        for i in range(5000):
            b = comp_bufs[i % blen]
            nb, m = reg.complete(ctx, b)
            h = reg.inline_hint(ctx, b)
            acc += len(nb) + len(m) + len(h)
        return acc

    results.append(_time_fn("commands_complete_5k", "commands", 5000, _run_complete))

    decoder = KeyDecoder()
    chunks = (
        b"vol +10\r",
        b"\x1b[A\x1b[B\x1b[C\x1b[D",
        b"\x1b[1;5C\x1b[1;5D\x1b[5~\x1b[6~",
        b"\x1bOP\x1bOQ\x1b[Z\x1b[<64;10;12M",
        "café 🎵 東京".encode("utf-8"),
        b"\x1bb\x1bf\x1b\x7f\x01\x05\x0b\x17",
    )

    def _run_decoder() -> int:
        acc = 0
        clen = len(chunks)
        for i in range(10_000):
            acc += len(decoder.feed(chunks[i % clen]))
        return acc

    results.append(_time_fn("input_keydecoder_10k", "input", 10_000, _run_decoder))

    handler = InputHandler(reg, initial_history=("vol 80", "eq rock", "theme nord", "next 2"))
    key_seq = (
        "v", "o", "l", " ", "9", "0", "left", "left", "backspace", "8", "end",
        "tab", "enter", "up", "down", "m", " ", "n", "p", "esc",
    )

    def _run_input_handler() -> int:
        klen = len(key_seq)
        for i in range(5000):
            handler.handle_key(ctx, key_seq[i % klen])
        return ctx.ops

    results.append(_time_fn("input_handler_keys_5k", "input", 5000, _run_input_handler))


def bench_config(results: list[BenchResult]) -> None:
    from mp3play.config import ConfigManager, SessionData, SessionStore, XdgPaths
    from mp3play.models import AppConfig

    raw_cfg = {
        "theme": "tokyo-night",
        "view_mode": "dashboard",
        "visualizer": "peaks",
        "volume": 0.9,
        "speed": 1.1,
        "replay_gain": True,
        "eq_preset": "rock",
        "eq_bands": [4.5, 3.5, 2.0, -1.0, -2.0, -1.0, 1.5, 3.0, 4.0, 4.5],
        "show_art": True,
        "mpris_enabled": True,
        "resume_enabled": True,
        "tick_ms": 80,
        "seek_step_secs": 5.0,
        "big_seek_secs": 30.0,
        "supported_exts": [".mp3", ".flac", ".ogg", ".opus"],
        "music_dir": "~/Music",
        "download_format": "opus",
        "download_quality": "320",
        "download_workers": 4,
    }

    def _run_validate() -> int:
        acc = 0
        for _ in range(5000):
            cfg = ConfigManager.validate(raw_cfg)
            d = ConfigManager.to_dict(cfg)
            acc += len(d)
        return acc

    results.append(_time_fn("config_validate_todict_5k", "config", 5000, _run_validate))

    with tempfile.TemporaryDirectory(prefix="mp3play_bench_cfg_") as tmp:
        paths = XdgPaths(base_dir=tmp)
        mgr = ConfigManager(paths)
        store = SessionStore(paths)
        cfg = ConfigManager.validate(raw_cfg)
        sess = SessionData(
            track_path="/music/track_001.mp3",
            position_ns=65_000_000_000,
            playlist_paths=[f"/music/track_{i:04d}.mp3" for i in range(200)],
            volume=0.85,
            speed=1.0,
            shuffle=True,
            repeat="all",
            eq_preset="rock",
            theme="tokyo-night",
        )

        def _run_cfg_io() -> int:
            acc = 0
            for _ in range(30):
                mgr.save(cfg)
                loaded = mgr.load()
                acc += loaded.tick_ms
            return acc

        results.append(
            _time_fn("config_save_load_30", "config", 30, _run_cfg_io, warmup=0, repeats=2, note="fsync I/O")
        )

        def _run_session_io() -> int:
            acc = 0
            for _ in range(30):
                store.save_session(sess)
                loaded = store.load_session()
                acc += len(loaded.playlist_paths) if loaded else 0
            return acc

        results.append(
            _time_fn("session_save_load_30", "config", 30, _run_session_io, warmup=0, repeats=2, note="200 tracks")
        )


def bench_spotify_and_downloader(results: list[BenchResult]) -> None:
    from mp3play.downloader import (
        SearchCandidate,
        _TrackProgressTracker,
        _extract_ytdlp_progress_fraction,
        _parse_search_entries,
        score_candidate,
        select_candidate,
    )
    from mp3play.spotify import SpotifyResolver, SpotifyTrack, is_spotify_url, parse_spotify_url

    urls = (
        "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc123",
        "https://open.spotify.com/intl-en/album/2noRn2Aes5aoNVsU6iWThc",
        "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M",
        "spotify:track:4cOdK2wGLETKBW3PvgPWqT",
        "spotify:user:alice:playlist:37i9dQZF1DXcBWIGoYBM5M",
        "Check out https://open.spotify.com/embed/track/0VjIjW4GlUZAMYd2vXMi3b!",
        "/home/user/Music/Artist - Song.mp3",
        "https://example.com/not-spotify/track/123",
    )

    def _run_parse_url() -> int:
        hits = 0
        ulen = len(urls)
        for i in range(10_000):
            if parse_spotify_url(urls[i % ulen]) is not None:
                hits += 1
            if i & 1 and is_spotify_url(urls[(i + 1) % ulen]):
                hits += 1
        return hits

    results.append(_time_fn("spotify_parse_url_10k", "spotify", 10_000, _run_parse_url))

    embed_payload = {
        "props": {
            "pageProps": {
                "state": {
                    "data": {
                        "entity": {
                            "type": "playlist",
                            "name": "Synthwave Classics",
                            "trackList": [
                                {
                                    "uri": f"spotify:track:trk{i:019d}",
                                    "title": f"{_TITLES[i % len(_TITLES)]} {i}",
                                    "subtitle": f"{_ARTISTS[i % len(_ARTISTS)]}, {_ARTISTS[(i + 3) % len(_ARTISTS)]}",
                                    "duration": 185_000 + (i * 1000),
                                    "coverUrl": f"https://i.scdn.co/image/cover{i}",
                                }
                                for i in range(100)
                            ],
                        }
                    }
                }
            }
        }
    }

    def _run_embed_extract() -> int:
        acc = 0
        for _ in range(200):
            acc += len(SpotifyResolver._extract_embed_tracks(embed_payload))
        return acc

    results.append(
        _time_fn("spotify_embed_extract_200x100", "spotify", 200, _run_embed_extract, note="20k tracks")
    )

    # Downloader candidate scoring & selection
    sp_tracks = [
        SpotifyTrack(
            spotify_id=f"sp{i:010d}",
            title=f"{_TITLES[i % len(_TITLES)]}{_SUFFIXES[i % 4]}",
            artists=(_ARTISTS[i % len(_ARTISTS)],),
            album=_ALBUMS[i % len(_ALBUMS)],
            duration_ms=210_000,
        )
        for i in range(200)
    ]
    cand_pools = [
        [
            SearchCandidate(
                url=f"https://www.youtube.com/watch?v=vid{i:04d}{j}",
                title=(
                    f"{tr.artist} - {tr.title} (Official Audio)"
                    if j == 2
                    else (
                        f"{tr.title} (Live Cover)"
                        if j == 5
                        else f"{tr.artist} - {tr.title} variant {j}"
                    )
                ),
                uploader=f"{tr.artist} - Topic" if j == 2 else "Uploader Channel",
                duration_secs=211.0 if j == 2 else 190.0 + j * 12.0,
                source="ytsearch5",
            )
            for j in range(10)
        ]
        for i, tr in enumerate(sp_tracks)
    ]

    def _run_score_select() -> int:
        hits = 0
        for tr, cands in zip(sp_tracks, cand_pools):
            best = select_candidate(tr, cands)
            if best is not None:
                hits += 1
        return hits

    results.append(
        _time_fn("downloader_select_200x10", "downloader", 2000, _run_score_select, note="2k scorings")
    )

    # Downloader search entry JSON parsing + progress parsing
    raw_yt_entries = {
        "entries": [
            {
                "id": f"abc12345{j:03d}",
                "title": f"The Midnight - Sunset (Official Audio) #{j}",
                "channel": "The Midnight - Topic",
                "duration": 245,
            }
            for j in range(10)
        ]
    }
    status_dicts = [
        {
            "status": "downloading",
            "downloaded_bytes": i * 50_000,
            "total_bytes": 5_000_000,
            "speed": 450_000.0,
            "eta": 10.0,
        }
        for i in range(1, 101)
    ]
    cli_lines = [f"\x1b[0;94m[download]\x1b[0m  {i}.5% of 5.00MiB at 1.20MiB/s ETA 00:03" for i in range(100)]

    def _run_dl_parsing() -> int:
        events = 0
        tracker = _TrackProgressTracker(sp_tracks[0], lambda _ev: None)
        for i in range(2000):
            if i % 20 == 0:
                events += len(_parse_search_entries(raw_yt_entries, "ytsearch10"))
            frac, _, _ = _extract_ytdlp_progress_fraction(status_dicts[i % 100])
            if frac is not None:
                events += 1
            tracker.handle_ytdlp_hook(status_dicts[i % 100])
            tracker.handle_cli_line(cli_lines[i % 100])
        return events

    results.append(_time_fn("downloader_progress_parse_2k", "downloader", 2000, _run_dl_parsing))


def bench_timer(results: list[BenchResult]) -> None:
    from mp3play.timer import SleepTimer

    timer = SleepTimer()
    t0 = 1000.0
    timer.start_seconds(3600.0, action="pause", fade_secs=5.0, now_monotonic=t0)

    def _run_timer() -> int:
        acc = 0
        for i in range(50_000):
            now = t0 + (i * 0.05)
            timer.poll(now_monotonic=now)
            if (i & 7) == 0:
                acc += len(timer.format_remaining(now_monotonic=now))
        return acc

    results.append(_time_fn("timer_poll_50k", "timer", 50_000, _run_timer))


# ---------------------------------------------------------------------------
# Output & comparison formatting
# ---------------------------------------------------------------------------

def _print_table(results: Sequence[BenchResult]) -> None:
    print(f"{'Benchmark':<32} {'Category':<11} {'Iters':>7} {'Total ms':>10} {'us/op':>10} {'Note'}")
    print("-" * 88)
    for r in results:
        if r.iters == 0:
            print(f"{r.name:<32} {r.category:<11} {'-':>7} {'-':>10} {'-':>10} {r.note}")
        else:
            print(
                f"{r.name:<32} {r.category:<11} {r.iters:>7d} {r.total_ms:>10.2f} {r.per_op_us:>10.2f} {r.note}"
            )


def _print_comparison(baseline_path: Path, results: Sequence[BenchResult]) -> None:
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_map = {item["name"]: item for item in raw.get("benchmarks", [])}
    print()
    print("Before vs After Comparison")
    print(
        f"{'Benchmark':<32} {'Before ms':>10} {'After ms':>10} {'Speedup':>9} {'Delta':>9}"
    )
    print("-" * 76)
    for r in results:
        b = base_map.get(r.name)
        if not b or r.iters == 0 or b.get("total_ms", 0) <= 0 or r.total_ms <= 0:
            continue
        b_ms = float(b["total_ms"])
        a_ms = r.total_ms
        speedup = b_ms / a_ms
        pct = ((a_ms - b_ms) / b_ms) * 100.0
        print(f"{r.name:<32} {b_ms:>10.2f} {a_ms:>10.2f} {speedup:>8.2f}x {pct:>+8.1f}%")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="mp3play optimization benchmark suite")
    ap.add_argument("--filter", type=str, default="", help="Only run groups matching substring")
    ap.add_argument("--import-runs", type=int, default=5, help="Subprocess runs per import benchmark")
    ap.add_argument("--json", type=str, default="", help="Write benchmark results JSON to path")
    ap.add_argument("--compare", type=str, default="", help="Compare against baseline JSON path")
    args = ap.parse_args(argv)

    groups: list[tuple[str, Callable[[list[BenchResult]], None]]] = [
        ("startup", lambda out: bench_startup(out, args.import_runs)),
        ("songkey", bench_songkey_and_fuzzy),
        ("library", bench_library_5k),
        ("playlist", bench_playlist_10k),
        ("parsers", bench_parsers),
        ("metadata", bench_models_and_metadata),
        ("spectrum", bench_spectrum),
        ("art", bench_art),
        ("themes", bench_themes),
        ("ui", bench_ui),
        ("commands", bench_commands_and_input),
        ("config", bench_config),
        ("spotify", bench_spotify_and_downloader),
        ("timer", bench_timer),
    ]

    flt = args.filter.strip().lower()
    results: list[BenchResult] = []
    t_all = time.perf_counter()
    for grp_name, fn in groups:
        if flt and flt not in grp_name:
            continue
        fn(results)
    elapsed_s = time.perf_counter() - t_all

    _print_table(results)
    print(f"\nTotal benchmark wall time: {elapsed_s:.2f}s ({len(results)} benchmarks)")

    if args.json:
        payload = {
            "python": sys.version.split()[0],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_secs": round(elapsed_s, 3),
            "benchmarks": [r.to_dict() for r in results],
        }
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.compare:
        _print_comparison(Path(args.compare), results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
