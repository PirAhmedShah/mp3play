"""Non-recursive ~/Music library index keyed by canonical song hash.

Only direct children of the configured music directory are indexed. The
SQLite cache stores ``(path, mtime, size) -> metadata + song_key`` so repeated
Spotify playlist imports are fast and stale entries are recomputed
automatically.
"""

from __future__ import annotations

from collections.abc import Iterable
import os
import random
import sqlite3
import stat as stat_mod
import threading
import time
from typing import TYPE_CHECKING, Any

from .models import DEFAULT_SUPPORTED_EXTS
from .songkey import key_for_metadata, song_key

if TYPE_CHECKING:
    from .metadata import MetadataExtractor

__all__ = ["SongLibrary"]

_LOCK_RETRY_ATTEMPTS = 8
_IS_POSIX = os.name == "posix"
_UPSERT_SQL = """
INSERT INTO library(path, mtime, size, title, artist, song_key)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(path) DO UPDATE SET
    mtime=excluded.mtime,
    size=excluded.size,
    title=excluded.title,
    artist=excluded.artist,
    song_key=excluded.song_key
"""


def _fast_abspath_expanduser(path: str | os.PathLike[str]) -> str:
    raw = path if type(path) is str else os.fspath(path)
    if (
        _IS_POSIX
        and raw
        and raw[0] == "/"
        and "//" not in raw
        and "/." not in raw
        and (len(raw) == 1 or raw[-1] != "/")
    ):
        return raw
    return os.path.abspath(os.path.expanduser(raw))


def _mtime_matches(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= 1e-6


def _is_locked_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _run_with_lock_retry(fn: Any) -> Any:
    delay = 0.01
    for attempt in range(_LOCK_RETRY_ATTEMPTS):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if not _is_locked_error(exc) or attempt == _LOCK_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(delay + random.uniform(0.0, delay))
            delay = min(0.25, delay * 2.0)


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
        self.music_dir = _fast_abspath_expanduser(music_dir)
        self.cache_path = (
            _fast_abspath_expanduser(cache_path) if cache_path is not None else None
        )
        if extractor is None:
            from .metadata import MetadataExtractor as _MetadataExtractor

            self.extractor: Any = _MetadataExtractor()
        else:
            self.extractor = extractor
        self.supported_exts = tuple(
            (e if str(e).startswith(".") else "." + str(e)).lower()
            for e in supported_exts
            if str(e).strip()
        ) or DEFAULT_SUPPORTED_EXTS
        self._supported_exts_set: frozenset[str] = frozenset(self.supported_exts)
        self._index: dict[str, str] = {}
        self._loaded = False
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    # ---- SQLite cache ----------------------------------------------------

    def _open_conn(self) -> sqlite3.Connection | None:
        if self.cache_path is None:
            return None
        try:
            parent = os.path.dirname(self.cache_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

            def _open_and_init() -> sqlite3.Connection:
                conn = sqlite3.connect(
                    self.cache_path, timeout=10.0, check_same_thread=False
                )
                try:
                    # Configure busy_timeout FIRST before any write-locking PRAGMA or DDL.
                    conn.execute("PRAGMA busy_timeout=10000")
                    cur_mode = conn.execute("PRAGMA journal_mode").fetchone()
                    if not cur_mode or str(cur_mode[0]).lower() != "wal":
                        conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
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
                except Exception:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                    raise

            return _run_with_lock_retry(_open_and_init)
        except sqlite3.Error:
            return None

    def _connect(self) -> sqlite3.Connection | None:
        return self._open_conn()

    def _get_conn_locked(self) -> sqlite3.Connection | None:
        if self.cache_path is None:
            return None
        if self._conn is not None:
            return self._conn
        conn = self._open_conn()
        self._conn = conn
        return conn

    def _reset_conn_locked(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def close(self) -> None:
        """Close the persistent SQLite cache connection if open."""
        with self._lock:
            self._reset_conn_locked()

    def __del__(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            self._conn = None
            try:
                conn.close()
            except Exception:
                pass

    def _load_cache_rows(self) -> dict[str, tuple[float, int, str, str, str]]:
        with self._lock:
            conn = self._get_conn_locked()
            if conn is None:
                return {}
            try:
                rows = _run_with_lock_retry(
                    lambda: conn.execute(
                        "SELECT path, mtime, size, title, artist, song_key FROM library"
                    ).fetchall()
                )
                return {
                    str(r[0]): (float(r[1]), int(r[2]), str(r[3]), str(r[4]), str(r[5]))
                    for r in rows
                }
            except sqlite3.Error:
                self._reset_conn_locked()
                return {}

    def _upsert_rows(self, rows: list[tuple[str, float, int, str, str, str]]) -> None:
        if not rows:
            return
        with self._lock:
            conn = self._get_conn_locked()
            if conn is None:
                return
            try:

                def _do_upsert() -> None:
                    conn.executemany(_UPSERT_SQL, rows)
                    conn.commit()

                _run_with_lock_retry(_do_upsert)
            except sqlite3.Error:
                self._reset_conn_locked()

    def _delete_missing(self, active_paths: set[str]) -> None:
        with self._lock:
            conn = self._get_conn_locked()
            if conn is None:
                return
            try:

                def _do_delete() -> None:
                    existing = [
                        str(r[0]) for r in conn.execute("SELECT path FROM library").fetchall()
                    ]
                    stale = [
                        (p,)
                        for p in existing
                        if os.path.dirname(p) == self.music_dir and p not in active_paths
                    ]
                    if stale:
                        conn.executemany("DELETE FROM library WHERE path=?", stale)
                        conn.commit()

                _run_with_lock_retry(_do_delete)
            except sqlite3.Error:
                self._reset_conn_locked()

    # ---- Scanning & lookup ----------------------------------------------

    def _scan_top_level_audio(self) -> list[tuple[str, float, int]]:
        """Scan top-level audio files in one pass, reusing ``DirEntry.stat()``."""
        ext_set = self._supported_exts_set
        is_reg = stat_mod.S_ISREG
        prefix = self.music_dir if self.music_dir.endswith(os.sep) else self.music_dir + os.sep
        found: list[tuple[str, str, float, int]] = []
        try:
            with os.scandir(self.music_dir) as it:
                for entry in it:
                    name = entry.name
                    dot = name.rfind(".")
                    if dot <= 0 or name[dot:].lower() not in ext_set:
                        continue
                    try:
                        st = entry.stat(follow_symlinks=True)
                    except OSError:
                        continue
                    if not is_reg(st.st_mode):
                        continue
                    found.append((name.lower(), prefix + name, st.st_mtime, int(st.st_size)))
        except OSError:
            return []
        found.sort(key=lambda item: item[0])
        return [(path, mtime, size) for _, path, mtime, size in found]

    def _top_level_audio_files(self) -> list[str]:
        return [path for path, _mt, _sz in self._scan_top_level_audio()]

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
            scanned = self._scan_top_level_audio()
            cached = self._load_cache_rows()
            active: set[str] = set()
            to_store: list[tuple[str, float, int, str, str, str]] = []
            index: dict[str, str] = {}

            for path, mtime, size in scanned:
                active.add(path)
                hit = cached.get(path)
                if (
                    hit is not None
                    and abs(hit[0] - mtime) <= 1e-6
                    and hit[1] == size
                ):
                    key = hit[4]
                else:
                    title, artist, key = self._compute_key(path)
                    to_store.append((path, mtime, size, title, artist, key))
                # Deterministic first occurrence wins if two files hash alike.
                if key not in index:
                    index[key] = path

            music_dir = self.music_dir
            stale = [
                (p,)
                for p in cached
                if os.path.dirname(p) == music_dir and p not in active
            ]
            if to_store or stale:
                conn = self._get_conn_locked()
                if conn is not None:
                    try:

                        def _do_sync() -> None:
                            if to_store:
                                conn.executemany(_UPSERT_SQL, to_store)
                            if stale:
                                conn.executemany("DELETE FROM library WHERE path=?", stale)
                            conn.commit()

                        _run_with_lock_retry(_do_sync)
                    except sqlite3.Error:
                        self._reset_conn_locked()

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
        abs_path = _fast_abspath_expanduser(path)
        key = song_key(title, artist)
        try:
            st = os.stat(abs_path)
            mtime, size = float(st.st_mtime), int(st.st_size)
        except OSError:
            mtime, size = 0.0, 0
        with self._lock:
            self._upsert_rows([(abs_path, mtime, size, title, artist, key)])
            self._index[key] = abs_path
            self._loaded = True
        return key

    def register_files(
        self,
        entries: Iterable[
            str | os.PathLike[str] | tuple[str | os.PathLike[str], str, str]
        ],
    ) -> list[str]:
        """Batch-record files in a single SQLite transaction and return song keys.

        Each item may be either a filesystem path (metadata extracted via
        :meth:`_compute_key`) or a ``(path, title, artist)`` 3-tuple.
        """
        rows: list[tuple[str, float, int, str, str, str]] = []
        updates: list[tuple[str, str]] = []
        keys: list[str] = []

        for item in entries:
            if isinstance(item, (str, os.PathLike)):
                abs_path = _fast_abspath_expanduser(item)
                title, artist, key = self._compute_key(abs_path)
            else:
                raw_path, title, artist = item
                abs_path = _fast_abspath_expanduser(raw_path)
                key = song_key(title, artist)
            try:
                st = os.stat(abs_path)
                mtime, size = float(st.st_mtime), int(st.st_size)
            except OSError:
                mtime, size = 0.0, 0
            rows.append((abs_path, mtime, size, title, artist, key))
            updates.append((key, abs_path))
            keys.append(key)

        if not rows:
            return []

        with self._lock:
            self._upsert_rows(rows)
            idx = self._index
            for key, abs_path in updates:
                idx[key] = abs_path
            self._loaded = True
        return keys
