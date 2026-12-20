"""Non-recursive ~/Music library index keyed by canonical song hash.

Only direct children of the configured music directory are indexed. The
SQLite cache stores ``(path, mtime, size) -> metadata + song_key`` so repeated
Spotify playlist imports are fast and stale entries are recomputed
automatically.
"""

from __future__ import annotations

from collections.abc import Iterable
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any

from .metadata import MetadataExtractor
from .models import DEFAULT_SUPPORTED_EXTS
from .songkey import key_for_metadata, song_key

__all__ = ["SongLibrary"]


def _mtime_matches(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= 1e-6


class SongLibrary:
    """Index of audio files directly inside one music directory."""

    def __init__(
        self,
        music_dir: str | os.PathLike[str],
        *,
        cache_path: str | os.PathLike[str] | None = None,
        extractor: MetadataExtractor | None = None,
        supported_exts: Iterable[str] = DEFAULT_SUPPORTED_EXTS,
    ) -> None:
        self.music_dir = os.path.abspath(os.path.expanduser(os.fspath(music_dir)))
        self.cache_path = (
            os.path.abspath(os.path.expanduser(os.fspath(cache_path)))
            if cache_path is not None
            else None
        )
        self.extractor = extractor if extractor is not None else MetadataExtractor()
        self.supported_exts = tuple(
            (e if str(e).startswith(".") else "." + str(e)).lower()
            for e in supported_exts
            if str(e).strip()
        ) or DEFAULT_SUPPORTED_EXTS
        self._index: dict[str, str] = {}
        self._loaded = False
        self._lock = threading.RLock()

    # ---- SQLite cache ----------------------------------------------------

    def _connect(self) -> sqlite3.Connection | None:
        if self.cache_path is None:
            return None
        try:
            Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.cache_path, timeout=10.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS library (
                    path TEXT PRIMARY KEY,
                    mtime REAL NOT NULL,
                    size INTEGER NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    artist TEXT NOT NULL DEFAULT '',
                    song_key TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_library_song_key ON library(song_key)"
            )
            return conn
        except sqlite3.Error:
            return None

    def _load_cache_rows(self) -> dict[str, tuple[float, int, str, str, str]]:
        conn = self._connect()
        if conn is None:
            return {}
        try:
            rows = conn.execute(
                "SELECT path, mtime, size, title, artist, song_key FROM library"
            ).fetchall()
            return {
                str(r[0]): (float(r[1]), int(r[2]), str(r[3]), str(r[4]), str(r[5]))
                for r in rows
            }
        except sqlite3.Error:
            return {}
        finally:
            conn.close()

    def _upsert_rows(self, rows: list[tuple[str, float, int, str, str, str]]) -> None:
        if not rows:
            return
        conn = self._connect()
        if conn is None:
            return
        try:
            conn.executemany(
                """
                INSERT INTO library(path, mtime, size, title, artist, song_key)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    mtime=excluded.mtime,
                    size=excluded.size,
                    title=excluded.title,
                    artist=excluded.artist,
                    song_key=excluded.song_key
                """,
                rows,
            )
            conn.commit()
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    def _delete_missing(self, active_paths: set[str]) -> None:
        conn = self._connect()
        if conn is None:
            return
        try:
            existing = [
                str(r[0]) for r in conn.execute("SELECT path FROM library").fetchall()
            ]
            stale = [(p,) for p in existing if p not in active_paths]
            if stale:
                conn.executemany("DELETE FROM library WHERE path=?", stale)
                conn.commit()
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    # ---- Scanning & lookup ----------------------------------------------

    def _top_level_audio_files(self) -> list[str]:
        try:
            entries = sorted(os.scandir(self.music_dir), key=lambda e: e.name.lower())
        except OSError:
            return []
        files: list[str] = []
        for entry in entries:
            try:
                if not entry.is_file(follow_symlinks=True):
                    continue
            except OSError:
                continue
            if os.path.splitext(entry.name)[1].lower() not in self.supported_exts:
                continue
            files.append(os.path.abspath(entry.path))
        return files

    def _compute_key(self, path: str) -> tuple[str, str, str]:
        try:
            meta = self.extractor.extract(path, allow_gstreamer=False)
        except Exception:
            meta = None
        title = (getattr(meta, "title", "") or "").strip()
        artist = (getattr(meta, "artist", "") or "").strip()
        if not artist and meta is not None:
            artist = (getattr(meta, "album_artist", "") or "").strip()
        key = key_for_metadata(title, artist, path)
        return title, artist, key

    def scan(self) -> dict[str, str]:
        """Refresh the top-level index and return ``{song_key: path}``."""
        with self._lock:
            files = self._top_level_audio_files()
            cached = self._load_cache_rows()
            active: set[str] = set()
            to_store: list[tuple[str, float, int, str, str, str]] = []
            index: dict[str, str] = {}

            for path in files:
                active.add(path)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                hit = cached.get(path)
                if (
                    hit is not None
                    and _mtime_matches(hit[0], st.st_mtime)
                    and hit[1] == int(st.st_size)
                ):
                    _mt, _sz, title, artist, key = hit
                else:
                    title, artist, key = self._compute_key(path)
                    to_store.append((path, st.st_mtime, int(st.st_size), title, artist, key))
                # Deterministic first occurrence wins if two files hash alike.
                index.setdefault(key, path)

            self._upsert_rows(to_store)
            self._delete_missing(active)
            self._index = index
            self._loaded = True
            return dict(index)

    def index(self) -> dict[str, str]:
        with self._lock:
            if not self._loaded:
                return self.scan()
            return dict(self._index)

    def find(self, key: str) -> str | None:
        with self._lock:
            if not self._loaded:
                self.scan()
            path = self._index.get(key)
            return path if path and os.path.isfile(path) else None

    def lookup(self, title: str, artist: str) -> str | None:
        return self.find(song_key(title, artist))

    def register_file(
        self,
        path: str | os.PathLike[str],
        title: str,
        artist: str,
    ) -> str:
        """Record a freshly downloaded/tagged file and return its song key."""
        abs_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
        key = song_key(title, artist)
        try:
            st = os.stat(abs_path)
            mtime, size = float(st.st_mtime), int(st.st_size)
        except OSError:
            mtime, size = 0.0, 0
        self._upsert_rows([(abs_path, mtime, size, title, artist, key)])
        with self._lock:
            self._index[key] = abs_path
            self._loaded = True
        return key
