"""Configuration, XDG paths, session persistence, and SQLite metadata cache."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import tempfile
import threading
import time
import tomllib
from typing import Any

from .models import (
    BUILTIN_EQ_PRESETS,
    DEFAULT_SUPPORTED_EXTS,
    EQ_BAND_COUNT,
    EQ_MAX_DB,
    EQ_MIN_DB,
    AppConfig,
    Bookmark,
    RepeatMode,
    TrackMetadata,
    ViewMode,
    VisualizerStyle,
)

__all__ = [
    "XdgPaths",
    "ConfigManager",
    "SessionData",
    "SessionStore",
    "MetadataCache",
]

_VALID_VIEW_MODES = {m.value for m in ViewMode}
_VALID_VISUALIZERS = {v.value for v in VisualizerStyle}
_VALID_REPEATS = {"off", "all", "one"}
_SQLITE_CHUNK_SIZE = 500


def _resolve_xdg_env(env_var: str, fallback: Path) -> Path:
    raw = os.environ.get(env_var, "").strip()
    if raw and os.path.isabs(raw):
        return Path(raw)
    return fallback


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically via a sibling temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            json.dump(data, fh, indent=2, ensure_ascii=False, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _read_json_safe(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError, ValueError, RecursionError):
        return None


def _read_toml_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
        if not isinstance(raw, dict):
            return None
        # Allow optional [mp3play] table wrapper (standalone or alongside top-level keys)
        if "mp3play" in raw and isinstance(raw["mp3play"], dict):
            merged = {k: v for k, v in raw.items() if k != "mp3play"}
            merged.update(raw["mp3play"])
            return merged
        return raw
    except (OSError, tomllib.TOMLDecodeError, ValueError, RecursionError):
        return None


def _coerce_float(val: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    f = float(val)
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def _coerce_int(val: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        return default
    return max(lo, min(hi, val))


def _coerce_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    return default


def _coerce_eq_bands(val: Any) -> list[float]:
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
        return [0.0] * EQ_BAND_COUNT
    if len(val) != EQ_BAND_COUNT:
        return [0.0] * EQ_BAND_COUNT
    out: list[float] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return [0.0] * EQ_BAND_COUNT
        f = float(item)
        if not math.isfinite(f):
            return [0.0] * EQ_BAND_COUNT
        out.append(round(max(EQ_MIN_DB, min(EQ_MAX_DB, f)), 2))
    return out


def _coerce_str(val: Any, default: str) -> str:
    if isinstance(val, str):
        stripped = val.strip()
        if stripped:
            return stripped
    return default


def _coerce_exts(val: Any) -> tuple[str, ...]:
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
        return DEFAULT_SUPPORTED_EXTS
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in val:
        if not isinstance(item, str):
            continue
        ext = item.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        if ext not in seen:
            seen.add(ext)
            cleaned.append(ext)
    return tuple(cleaned) if cleaned else DEFAULT_SUPPORTED_EXTS


_DOWNLOAD_FORMATS = ("mp3", "m4a", "opus", "flac")


def _coerce_download_format(val: Any, default: str) -> str:
    if isinstance(val, str):
        clean = val.strip().lstrip(".").lower()
        if clean in _DOWNLOAD_FORMATS:
            return clean
    return default


def _coerce_download_quality(val: Any, default: str) -> str:
    if isinstance(val, (str, int)) and not isinstance(val, bool):
        clean = str(val).strip().upper().rstrip("K")
        if clean in ("128", "192", "256", "320", "0"):
            return clean
    return default


class XdgPaths:
    """Resolves XDG Base Directory paths for mp3play, with isolated test override."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        app_name: str = "mp3play",
    ) -> None:
        self.app_name = app_name
        if base_dir is not None:
            root = Path(base_dir)
            self.config_dir = root / "config"
            self.state_dir = root / "state"
            self.cache_dir = root / "cache"
        else:
            home = Path.home()
            self.config_dir = _resolve_xdg_env("XDG_CONFIG_HOME", home / ".config") / app_name
            self.state_dir = _resolve_xdg_env("XDG_STATE_HOME", home / ".local" / "state") / app_name
            self.cache_dir = _resolve_xdg_env("XDG_CACHE_HOME", home / ".cache") / app_name

    @property
    def config_file(self) -> Path:
        return self.config_dir / "config.json"

    @property
    def config_toml_file(self) -> Path:
        return self.config_dir / "config.toml"

    @property
    def session_file(self) -> Path:
        return self.state_dir / "session.json"

    @property
    def favorites_file(self) -> Path:
        return self.state_dir / "favorites.json"

    @property
    def play_counts_file(self) -> Path:
        return self.state_dir / "play_counts.json"

    @property
    def bookmarks_file(self) -> Path:
        return self.state_dir / "bookmarks.json"

    @property
    def history_file(self) -> Path:
        return self.state_dir / "history.json"

    @property
    def metadata_db(self) -> Path:
        return self.cache_dir / "metadata.sqlite3"

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


class ConfigManager:
    """Loads, validates, and atomically saves ``AppConfig``."""

    def __init__(self, paths: XdgPaths | None = None) -> None:
        self.paths = paths if paths is not None else XdgPaths()

    @staticmethod
    def validate(raw: Mapping[str, Any] | None) -> AppConfig:
        """Build a validated ``AppConfig`` from an untrusted mapping."""
        defaults = AppConfig()
        if not isinstance(raw, Mapping):
            return defaults

        theme_raw = raw.get("theme")
        theme = theme_raw.strip() if isinstance(theme_raw, str) and theme_raw.strip() else defaults.theme

        vm_raw = raw.get("view_mode")
        view_mode = (
            vm_raw.strip().lower()
            if isinstance(vm_raw, str) and vm_raw.strip().lower() in _VALID_VIEW_MODES
            else defaults.view_mode
        )

        vis_raw = raw.get("visualizer")
        visualizer = (
            vis_raw.strip().lower()
            if isinstance(vis_raw, str) and vis_raw.strip().lower() in _VALID_VISUALIZERS
            else defaults.visualizer
        )

        eq_preset_raw = raw.get("eq_preset")
        eq_preset = (
            eq_preset_raw.strip().lower()
            if isinstance(eq_preset_raw, str) and eq_preset_raw.strip()
            else defaults.eq_preset
        )

        if raw.get("eq_bands") is None and eq_preset in BUILTIN_EQ_PRESETS:
            eq_bands = list(BUILTIN_EQ_PRESETS[eq_preset].bands)
        else:
            eq_bands = _coerce_eq_bands(raw.get("eq_bands"))

        return AppConfig(
            theme=theme,
            view_mode=view_mode,
            visualizer=visualizer,
            volume=round(_coerce_float(raw.get("volume"), defaults.volume, 0.0, 2.0), 4),
            speed=round(_coerce_float(raw.get("speed"), defaults.speed, 0.25, 4.0), 4),
            replay_gain=_coerce_bool(raw.get("replay_gain"), defaults.replay_gain),
            eq_preset=eq_preset,
            eq_bands=eq_bands,
            show_art=_coerce_bool(raw.get("show_art"), defaults.show_art),
            mpris_enabled=_coerce_bool(raw.get("mpris_enabled"), defaults.mpris_enabled),
            resume_enabled=_coerce_bool(raw.get("resume_enabled"), defaults.resume_enabled),
            tick_ms=_coerce_int(raw.get("tick_ms"), defaults.tick_ms, 20, 1000),
            seek_step_secs=round(
                _coerce_float(raw.get("seek_step_secs"), defaults.seek_step_secs, 0.5, 300.0),
                2,
            ),
            big_seek_secs=round(
                _coerce_float(raw.get("big_seek_secs"), defaults.big_seek_secs, 1.0, 3600.0),
                2,
            ),
            supported_exts=_coerce_exts(raw.get("supported_exts")),
            music_dir=_coerce_str(raw.get("music_dir"), defaults.music_dir),
            download_format=_coerce_download_format(raw.get("download_format"), defaults.download_format),
            download_quality=_coerce_download_quality(raw.get("download_quality"), defaults.download_quality),
            spotify_client_id=_coerce_str(raw.get("spotify_client_id"), ""),
            spotify_client_secret=_coerce_str(raw.get("spotify_client_secret"), ""),
        )

    @staticmethod
    def to_dict(config: AppConfig) -> dict[str, Any]:
        clean = ConfigManager.validate(
            {
                "theme": config.theme,
                "view_mode": config.view_mode,
                "visualizer": config.visualizer,
                "volume": config.volume,
                "speed": config.speed,
                "replay_gain": config.replay_gain,
                "eq_preset": config.eq_preset,
                "eq_bands": list(config.eq_bands),
                "show_art": config.show_art,
                "mpris_enabled": config.mpris_enabled,
                "resume_enabled": config.resume_enabled,
                "tick_ms": config.tick_ms,
                "seek_step_secs": config.seek_step_secs,
                "big_seek_secs": config.big_seek_secs,
                "supported_exts": list(config.supported_exts),
                "music_dir": config.music_dir,
                "download_format": config.download_format,
                "download_quality": config.download_quality,
                "spotify_client_id": config.spotify_client_id,
                "spotify_client_secret": config.spotify_client_secret,
            }
        )
        return {
            "theme": clean.theme,
            "view_mode": clean.view_mode,
            "visualizer": clean.visualizer,
            "volume": clean.volume,
            "speed": clean.speed,
            "replay_gain": clean.replay_gain,
            "eq_preset": clean.eq_preset,
            "eq_bands": list(clean.eq_bands),
            "show_art": clean.show_art,
            "mpris_enabled": clean.mpris_enabled,
            "resume_enabled": clean.resume_enabled,
            "tick_ms": clean.tick_ms,
            "seek_step_secs": clean.seek_step_secs,
            "big_seek_secs": clean.big_seek_secs,
            "supported_exts": list(clean.supported_exts),
            "music_dir": clean.music_dir,
            "download_format": clean.download_format,
            "download_quality": clean.download_quality,
            "spotify_client_id": clean.spotify_client_id,
            "spotify_client_secret": clean.spotify_client_secret,
        }

    def load(self) -> AppConfig:
        """Load config from ``config.toml`` (if present) overlaid with ``config.json``."""
        merged: dict[str, Any] = {}
        toml_data = _read_toml_safe(self.paths.config_toml_file)
        if toml_data:
            merged.update(toml_data)
        json_data = _read_json_safe(self.paths.config_file)
        if isinstance(json_data, dict):
            merged.update(json_data)
        return self.validate(merged)

    def save(self, config: AppConfig) -> Path:
        """Atomically persist ``config`` to ``config.json``."""
        payload = self.to_dict(config)
        _atomic_write_json(self.paths.config_file, payload)
        return self.paths.config_file


def _normalize_repeat(val: Any) -> str:
    if isinstance(val, RepeatMode):
        return val.value
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in _VALID_REPEATS:
            return norm
    return "off"


@dataclass(slots=True)
class SessionData:
    """Persisted playback session snapshot for resume support."""

    track_path: str = ""
    position_ns: int = 0
    playlist_paths: list[str] = field(default_factory=list)
    volume: float = 1.0
    speed: float = 1.0
    shuffle: bool = False
    repeat: str = "off"
    eq_preset: str = "flat"
    eq_bands: list[float] = field(default_factory=lambda: [0.0] * EQ_BAND_COUNT)
    theme: str = "catppuccin"
    saved_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        pos = 0 if isinstance(self.position_ns, bool) else max(0, int(self.position_ns))
        saved_at = (
            float(self.saved_at)
            if isinstance(self.saved_at, (int, float))
            and not isinstance(self.saved_at, bool)
            and math.isfinite(float(self.saved_at))
            and float(self.saved_at) > 0.0
            else time.time()
        )
        return {
            "track_path": self.track_path,
            "position_ns": pos,
            "playlist_paths": list(self.playlist_paths),
            "volume": round(_coerce_float(self.volume, 1.0, 0.0, 2.0), 4),
            "speed": round(_coerce_float(self.speed, 1.0, 0.25, 4.0), 4),
            "shuffle": bool(self.shuffle),
            "repeat": _normalize_repeat(self.repeat),
            "eq_preset": self.eq_preset or "flat",
            "eq_bands": _coerce_eq_bands(self.eq_bands),
            "theme": self.theme or "catppuccin",
            "saved_at": saved_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionData:
        raw_paths = data.get("playlist_paths")
        playlist_paths = (
            [p for p in raw_paths if isinstance(p, str) and p]
            if isinstance(raw_paths, list)
            else []
        )
        pos_raw = data.get("position_ns", 0)
        position_ns = (
            max(0, int(pos_raw))
            if isinstance(pos_raw, int) and not isinstance(pos_raw, bool)
            else 0
        )
        repeat = _normalize_repeat(data.get("repeat", "off"))
        theme_raw = data.get("theme", "catppuccin")
        theme = theme_raw.strip() if isinstance(theme_raw, str) and theme_raw.strip() else "catppuccin"
        eq_raw = data.get("eq_preset", "flat")
        eq_preset = eq_raw.strip() if isinstance(eq_raw, str) and eq_raw.strip() else "flat"
        tp_raw = data.get("track_path", "")
        track_path = tp_raw if isinstance(tp_raw, str) else ""
        saved_raw = data.get("saved_at", 0.0)
        saved_at = (
            float(saved_raw)
            if isinstance(saved_raw, (int, float)) and not isinstance(saved_raw, bool) and math.isfinite(float(saved_raw))
            else 0.0
        )
        return cls(
            track_path=track_path,
            position_ns=position_ns,
            playlist_paths=playlist_paths,
            volume=round(_coerce_float(data.get("volume"), 1.0, 0.0, 2.0), 4),
            speed=round(_coerce_float(data.get("speed"), 1.0, 0.25, 4.0), 4),
            shuffle=_coerce_bool(data.get("shuffle"), False),
            repeat=repeat,
            eq_preset=eq_preset,
            eq_bands=_coerce_eq_bands(data.get("eq_bands")),
            theme=theme,
            saved_at=saved_at,
        )


class SessionStore:
    """Thread-safe persistence for last session, favorites, play counts, bookmarks, and history."""

    def __init__(
        self,
        paths: XdgPaths | None = None,
        max_history: int = 500,
    ) -> None:
        self.paths = paths if paths is not None else XdgPaths()
        self.max_history = max(1, int(max_history))
        self._lock = threading.RLock()

    # ---- Last session -----------------------------------------------------

    def load_session(self) -> SessionData | None:
        with self._lock:
            raw = _read_json_safe(self.paths.session_file)
            if not isinstance(raw, dict):
                return None
            return SessionData.from_dict(raw)

    def save_session(self, session: SessionData | Mapping[str, Any]) -> None:
        with self._lock:
            data = session if isinstance(session, SessionData) else SessionData.from_dict(session)
            payload = data.to_dict()
            if not payload["saved_at"]:
                payload["saved_at"] = time.time()
            _atomic_write_json(self.paths.session_file, payload)

    # ---- Favorites --------------------------------------------------------

    def load_favorites(self) -> set[str]:
        with self._lock:
            raw = _read_json_safe(self.paths.favorites_file)
            if not isinstance(raw, list):
                return set()
            return {item for item in raw if isinstance(item, str) and item}

    def save_favorites(self, favorites: Iterable[str]) -> None:
        with self._lock:
            items = sorted({p for p in favorites if isinstance(p, str) and p})
            _atomic_write_json(self.paths.favorites_file, items)

    def toggle_favorite(self, path: str) -> bool:
        if not isinstance(path, str) or not path:
            raise ValueError("track path must be a non-empty string")
        with self._lock:
            favs = self.load_favorites()
            if path in favs:
                favs.remove(path)
                is_fav = False
            else:
                favs.add(path)
                is_fav = True
            self.save_favorites(favs)
            return is_fav

    # ---- Play counts ------------------------------------------------------

    def load_play_counts(self) -> dict[str, int]:
        with self._lock:
            raw = _read_json_safe(self.paths.play_counts_file)
            if not isinstance(raw, dict):
                return {}
            out: dict[str, int] = {}
            for k, v in raw.items():
                if isinstance(k, str) and k and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    out[k] = v
            return out

    def save_play_counts(self, counts: Mapping[str, int]) -> None:
        with self._lock:
            clean = {
                k: int(v)
                for k, v in counts.items()
                if isinstance(k, str) and k and isinstance(v, int) and not isinstance(v, bool) and v >= 0
            }
            _atomic_write_json(self.paths.play_counts_file, clean)

    def increment_play_count(self, path: str) -> int:
        if not isinstance(path, str) or not path:
            raise ValueError("track path must be a non-empty string")
        with self._lock:
            counts = self.load_play_counts()
            counts[path] = counts.get(path, 0) + 1
            self.save_play_counts(counts)
            return counts[path]

    # ---- Bookmarks --------------------------------------------------------

    def load_bookmarks(self) -> dict[str, Bookmark]:
        with self._lock:
            raw = _read_json_safe(self.paths.bookmarks_file)
            if not isinstance(raw, dict):
                return {}
            out: dict[str, Bookmark] = {}
            for key, item in raw.items():
                if not isinstance(key, str) or not key or not isinstance(item, dict):
                    continue
                try:
                    entry = item if "name" in item else {**item, "name": key}
                    bm = Bookmark.from_dict(entry)
                    out[key] = bm
                except (KeyError, ValueError, TypeError):
                    continue
            return out

    def save_bookmarks(self, bookmarks: Mapping[str, Bookmark]) -> None:
        with self._lock:
            payload = {
                name: bm.to_dict()
                for name, bm in bookmarks.items()
                if isinstance(name, str) and name and isinstance(bm, Bookmark)
            }
            _atomic_write_json(self.paths.bookmarks_file, payload)

    def add_bookmark(self, bookmark: Bookmark) -> None:
        if not isinstance(bookmark.name, str) or not bookmark.name:
            raise ValueError("bookmark name must be a non-empty string")
        with self._lock:
            bookmarks = self.load_bookmarks()
            bookmarks[bookmark.name] = bookmark
            self.save_bookmarks(bookmarks)

    def remove_bookmark(self, name: str) -> bool:
        with self._lock:
            bookmarks = self.load_bookmarks()
            if name not in bookmarks:
                return False
            del bookmarks[name]
            self.save_bookmarks(bookmarks)
            return True

    # ---- Command history --------------------------------------------------

    def load_history(self) -> list[str]:
        with self._lock:
            raw = _read_json_safe(self.paths.history_file)
            if not isinstance(raw, list):
                return []
            cleaned = [item for item in raw if isinstance(item, str) and item.strip()]
            return cleaned[-self.max_history :]

    def save_history(self, history: Sequence[str]) -> None:
        with self._lock:
            cleaned = [item for item in history if isinstance(item, str) and item.strip()]
            trimmed = cleaned[-self.max_history :]
            _atomic_write_json(self.paths.history_file, trimmed)

    def append_history(self, cmd: str) -> list[str]:
        c = cmd.strip()
        with self._lock:
            history = self.load_history()
            if not c:
                return history
            if not history or history[-1] != c:
                history.append(c)
            history = history[-self.max_history :]
            self.save_history(history)
            return history


_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS track_metadata (
        path TEXT PRIMARY KEY,
        mtime REAL NOT NULL,
        file_size INTEGER NOT NULL,
        title TEXT NOT NULL DEFAULT '',
        artist TEXT NOT NULL DEFAULT '',
        album TEXT NOT NULL DEFAULT '',
        album_artist TEXT NOT NULL DEFAULT '',
        genre TEXT NOT NULL DEFAULT '',
        year TEXT NOT NULL DEFAULT '',
        track_number INTEGER,
        disc_number INTEGER,
        duration_ns INTEGER,
        bitrate INTEGER,
        sample_rate INTEGER,
        channels INTEGER,
        codec TEXT NOT NULL DEFAULT '',
        has_cover INTEGER NOT NULL DEFAULT 0,
        cover_mime TEXT NOT NULL DEFAULT '',
        cover_blob BLOB,
        updated_at REAL NOT NULL DEFAULT 0.0
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_track_metadata_updated
        ON track_metadata(updated_at)
    """,
)

_SELECT_META_COLS = (
    "path, mtime, file_size, title, artist, album, album_artist, genre, year, "
    "track_number, disc_number, duration_ns, bitrate, sample_rate, channels, "
    "codec, has_cover, cover_mime"
)

_UPSERT_SQL = """
INSERT INTO track_metadata (
    path, mtime, file_size, title, artist, album, album_artist, genre, year,
    track_number, disc_number, duration_ns, bitrate, sample_rate, channels,
    codec, has_cover, cover_mime, cover_blob, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(path) DO UPDATE SET
    mtime = excluded.mtime,
    file_size = excluded.file_size,
    title = excluded.title,
    artist = excluded.artist,
    album = excluded.album,
    album_artist = excluded.album_artist,
    genre = excluded.genre,
    year = excluded.year,
    track_number = excluded.track_number,
    disc_number = excluded.disc_number,
    duration_ns = excluded.duration_ns,
    bitrate = excluded.bitrate,
    sample_rate = excluded.sample_rate,
    channels = excluded.channels,
    codec = excluded.codec,
    has_cover = excluded.has_cover,
    cover_mime = excluded.cover_mime,
    cover_blob = CASE
        WHEN excluded.cover_blob IS NOT NULL THEN excluded.cover_blob
        WHEN excluded.has_cover = 0 THEN NULL
        WHEN abs(track_metadata.mtime - excluded.mtime) <= 1e-6
             AND track_metadata.file_size = excluded.file_size
            THEN track_metadata.cover_blob
        ELSE NULL
    END,
    updated_at = excluded.updated_at
"""

_LOCK_RETRY_ATTEMPTS = 8
_CORRUPT_MARKERS = ("malformed", "not a database", "corrupt", "file is encrypted", "disk image")


def _is_locked_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _is_corrupt_db_error(exc: sqlite3.DatabaseError) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _CORRUPT_MARKERS)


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


def _row_to_meta(row: tuple[Any, ...]) -> TrackMetadata:
    return TrackMetadata(
        title=row[3] or "",
        artist=row[4] or "",
        album=row[5] or "",
        album_artist=row[6] or "",
        genre=row[7] or "",
        year=row[8] or "",
        track_number=row[9],
        disc_number=row[10],
        duration_ns=row[11],
        bitrate=row[12],
        sample_rate=row[13],
        channels=row[14],
        codec=row[15] or "",
        has_cover=bool(row[16]),
        cover_mime=row[17] or "",
        mtime=float(row[1]),
        file_size=int(row[2]),
        discovered=True,
    )


def _mtime_matches(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-6


class MetadataCache:
    """Thread- and multi-process-safe SQLite metadata and cover-art cache keyed by ``(path, mtime, file_size)``."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        paths: XdgPaths | None = None,
    ) -> None:
        if db_path is not None:
            self._is_memory = str(db_path) == ":memory:"
            self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        else:
            p = paths if paths is not None else XdgPaths()
            self._is_memory = False
            self.db_path = p.metadata_db

        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._open()

    def _open(self) -> None:
        with self._lock:
            if not self._is_memory:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._conn = _run_with_lock_retry(self._connect_and_init)
            except sqlite3.DatabaseError as exc:
                # Only destroy & recreate the cache file on genuine corruption,
                # NEVER on transient lock / permission / IO errors.
                if self._is_memory or not _is_corrupt_db_error(exc):
                    raise
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except sqlite3.Error:
                        pass
                    self._conn = None
                for suffix in ("", "-wal", "-shm"):
                    p = Path(str(self.db_path) + suffix)
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._conn = _run_with_lock_retry(self._connect_and_init)

    def _connect_and_init(self) -> sqlite3.Connection:
        target = ":memory:" if self._is_memory else str(self.db_path)
        conn = sqlite3.connect(target, check_same_thread=False, timeout=10.0)
        try:
            # Set busy_timeout FIRST before any write-locking PRAGMA or DDL.
            conn.execute("PRAGMA busy_timeout=10000;")
            if not self._is_memory:
                cur_mode = conn.execute("PRAGMA journal_mode;").fetchone()
                if not cur_mode or str(cur_mode[0]).lower() != "wal":
                    conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            with conn:
                for stmt in _SCHEMA_STATEMENTS:
                    conn.execute(stmt)
            return conn
        except Exception:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            raise

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._open()
        assert self._conn is not None
        return self._conn

    @property
    def journal_mode(self) -> str:
        with self._lock:
            conn = self._require_conn()
            row = _run_with_lock_retry(lambda: conn.execute("PRAGMA journal_mode;").fetchone())
            return str(row[0]).lower() if row else ""

    def get(self, path: str, mtime: float, file_size: int) -> TrackMetadata | None:
        """Fetch cached ``TrackMetadata`` if ``(path, mtime, file_size)`` matches."""
        mt = float(mtime)
        if not math.isfinite(mt):
            return None
        with self._lock:
            conn = self._require_conn()
            row = _run_with_lock_retry(
                lambda: conn.execute(
                    f"SELECT {_SELECT_META_COLS} FROM track_metadata WHERE path = ?",
                    (path,),
                ).fetchone()
            )
            if row is None:
                return None
            if not _mtime_matches(float(row[1]), mt) or int(row[2]) != int(file_size):
                return None
            return _row_to_meta(row)

    def get_with_cover(
        self,
        path: str,
        mtime: float,
        file_size: int,
    ) -> tuple[TrackMetadata, bytes | None] | None:
        """Fetch cached ``(TrackMetadata, cover_blob)`` on exact ``(path, mtime, file_size)`` hit."""
        mt = float(mtime)
        if not math.isfinite(mt):
            return None
        with self._lock:
            conn = self._require_conn()
            row = _run_with_lock_retry(
                lambda: conn.execute(
                    f"SELECT {_SELECT_META_COLS}, cover_blob FROM track_metadata WHERE path = ?",
                    (path,),
                ).fetchone()
            )
            if row is None:
                return None
            if not _mtime_matches(float(row[1]), mt) or int(row[2]) != int(file_size):
                return None
            blob = bytes(row[18]) if row[18] is not None else None
            return (_row_to_meta(row), blob)

    def get_cover(
        self,
        path: str,
        mtime: float | None = None,
        file_size: int | None = None,
    ) -> bytes | None:
        """Fetch cached cover-art thumbnail bytes for ``path`` (optionally checking mtime/size)."""
        mt: float | None = None
        if mtime is not None:
            mt = float(mtime)
            if not math.isfinite(mt):
                return None
        with self._lock:
            conn = self._require_conn()
            row = _run_with_lock_retry(
                lambda: conn.execute(
                    "SELECT mtime, file_size, cover_blob FROM track_metadata WHERE path = ?",
                    (path,),
                ).fetchone()
            )
            if row is None or row[2] is None:
                return None
            if mt is not None and not _mtime_matches(float(row[0]), mt):
                return None
            if file_size is not None and int(row[1]) != int(file_size):
                return None
            return bytes(row[2])

    def put(
        self,
        path: str,
        meta: TrackMetadata,
        cover_blob: bytes | None = None,
    ) -> None:
        """Insert or update cached metadata (and optional cover art) for ``path``."""
        mt = float(meta.mtime)
        if not math.isfinite(mt):
            raise ValueError(f"mtime must be finite, got {meta.mtime!r}")
        now = time.time()
        params = (
            path,
            mt,
            int(meta.file_size),
            meta.title,
            meta.artist,
            meta.album,
            meta.album_artist,
            meta.genre,
            meta.year,
            meta.track_number,
            meta.disc_number,
            meta.duration_ns,
            meta.bitrate,
            meta.sample_rate,
            meta.channels,
            meta.codec,
            1 if meta.has_cover else 0,
            meta.cover_mime,
            sqlite3.Binary(cover_blob) if cover_blob is not None else None,
            now,
        )
        with self._lock:
            conn = self._require_conn()

            def _do_put() -> None:
                with conn:
                    conn.execute(_UPSERT_SQL, params)

            _run_with_lock_retry(_do_put)

    def get_many(self, keys: Iterable[tuple[str, float, int]]) -> dict[str, TrackMetadata]:
        """Batch lookup for ``(path, mtime, file_size)`` tuples."""
        key_map: dict[str, tuple[float, int]] = {}
        for p, mt, sz in keys:
            mt_f = float(mt)
            if math.isfinite(mt_f):
                key_map[p] = (mt_f, int(sz))
        if not key_map:
            return {}

        paths = list(key_map.keys())
        result: dict[str, TrackMetadata] = {}
        with self._lock:
            conn = self._require_conn()
            for i in range(0, len(paths), _SQLITE_CHUNK_SIZE):
                chunk = paths[i : i + _SQLITE_CHUNK_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                rows = _run_with_lock_retry(
                    lambda c=chunk, ph=placeholders: conn.execute(
                        f"SELECT {_SELECT_META_COLS} FROM track_metadata WHERE path IN ({ph})",
                        c,
                    ).fetchall()
                )
                for row in rows:
                    p = str(row[0])
                    expected = key_map.get(p)
                    if expected is None:
                        continue
                    exp_mtime, exp_size = expected
                    if _mtime_matches(float(row[1]), exp_mtime) and int(row[2]) == exp_size:
                        result[p] = _row_to_meta(row)
        return result

    def put_many(
        self,
        items: Iterable[tuple[str, TrackMetadata] | tuple[str, TrackMetadata, bytes | None]],
    ) -> int:
        """Batch insert/update metadata rows in a single transaction.

        Each item may be ``(path, meta)`` or ``(path, meta, cover_blob)``.
        """
        now = time.time()
        rows: list[tuple[Any, ...]] = []
        for item in items:
            if len(item) == 2:
                path, meta = item
                cover_blob: bytes | None = None
            elif len(item) == 3:
                path, meta, cover_blob = item
            else:
                raise ValueError("put_many items must be 2-tuples or 3-tuples")
            mt = float(meta.mtime)
            if not math.isfinite(mt):
                raise ValueError(f"mtime must be finite, got {meta.mtime!r}")
            rows.append(
                (
                    path,
                    mt,
                    int(meta.file_size),
                    meta.title,
                    meta.artist,
                    meta.album,
                    meta.album_artist,
                    meta.genre,
                    meta.year,
                    meta.track_number,
                    meta.disc_number,
                    meta.duration_ns,
                    meta.bitrate,
                    meta.sample_rate,
                    meta.channels,
                    meta.codec,
                    1 if meta.has_cover else 0,
                    meta.cover_mime,
                    sqlite3.Binary(cover_blob) if cover_blob is not None else None,
                    now,
                )
            )
        if not rows:
            return 0
        with self._lock:
            conn = self._require_conn()

            def _do_put_many() -> None:
                with conn:
                    conn.executemany(_UPSERT_SQL, rows)

            _run_with_lock_retry(_do_put_many)
        return len(rows)

    def prune(
        self,
        *,
        remove_missing: bool = True,
        max_entries: int | None = None,
        max_age_secs: float | None = None,
    ) -> int:
        """Remove stale, missing, or excess rows from the cache; returns rows deleted."""
        with self._lock:
            conn = self._require_conn()

            def _do_prune() -> int:
                deleted = 0
                with conn:
                    if remove_missing:
                        all_paths = [
                            r[0] for r in conn.execute("SELECT path FROM track_metadata").fetchall()
                        ]
                        missing = [p for p in all_paths if not os.path.exists(p)]
                        for i in range(0, len(missing), _SQLITE_CHUNK_SIZE):
                            chunk = missing[i : i + _SQLITE_CHUNK_SIZE]
                            placeholders = ",".join("?" for _ in chunk)
                            cur = conn.execute(
                                f"DELETE FROM track_metadata WHERE path IN ({placeholders})",
                                chunk,
                            )
                            deleted += cur.rowcount

                    if max_age_secs is not None:
                        cutoff = time.time() - max(0.0, float(max_age_secs))
                        cur = conn.execute(
                            "DELETE FROM track_metadata WHERE updated_at < ?",
                            (cutoff,),
                        )
                        deleted += cur.rowcount

                    if max_entries is not None:
                        limit = max(0, int(max_entries))
                        cur = conn.execute(
                            """
                            DELETE FROM track_metadata
                            WHERE path NOT IN (
                                SELECT path FROM track_metadata
                                ORDER BY updated_at DESC, rowid DESC
                                LIMIT ?
                            )
                            """,
                            (limit,),
                        )
                        deleted += cur.rowcount
                return deleted

            return int(_run_with_lock_retry(_do_prune))

    def count(self) -> int:
        with self._lock:
            conn = self._require_conn()
            row = _run_with_lock_retry(
                lambda: conn.execute("SELECT COUNT(*) FROM track_metadata").fetchone()
            )
            return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._lock:
            conn = self._require_conn()

            def _do_clear() -> None:
                with conn:
                    conn.execute("DELETE FROM track_metadata")

            _run_with_lock_retry(_do_clear)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def __enter__(self) -> MetadataCache:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
