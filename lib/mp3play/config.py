"""Configuration, XDG paths, session persistence, and SQLite metadata cache."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import os
import stat
import threading
import time
from typing import TYPE_CHECKING, Any

from .models import (
    BUILTIN_EQ_PRESETS,
    DEFAULT_DOWNLOAD_WORKERS,
    DEFAULT_SUPPORTED_EXTS,
    DOWNLOAD_FORMATS,
    DOWNLOAD_QUALITIES,
    EQ_BAND_COUNT,
    EQ_MAX_DB,
    EQ_MIN_DB,
    MAX_DOWNLOAD_WORKERS,
    AppConfig,
    Bookmark,
    RepeatMode,
    TrackMetadata,
    ViewMode,
    VisualizerStyle,
)

if TYPE_CHECKING:
    from pathlib import Path
    import sqlite3

__all__ = [
    "XdgPaths",
    "ConfigManager",
    "SessionData",
    "SessionStore",
    "MetadataCache",
]

# ---- Lazy stdlib loaders (keep startup / CLI import overhead minimal) ----

_path_cls: type[Path] | None = None
_json_state: tuple[Any, Any] | None = None
_tomllib_mod: Any = None
_sqlite3_mod: Any = None
_random_mod: Any = None


def _get_path_cls() -> type[Path]:
    global _path_cls
    cls = _path_cls
    if cls is None:
        from pathlib import Path as _Path

        _path_cls = _Path
        return _Path
    return cls


def _get_json_state() -> tuple[Any, Any]:
    global _json_state
    state = _json_state
    if state is None:
        import json as _json

        enc = _json.JSONEncoder(indent=2, ensure_ascii=False, allow_nan=False)
        state = (_json, enc)
        _json_state = state
    return state


def _get_tomllib() -> Any:
    global _tomllib_mod
    mod = _tomllib_mod
    if mod is None:
        import tomllib as _tomllib

        _tomllib_mod = _tomllib
        return _tomllib
    return mod


def _get_sqlite3() -> Any:
    global _sqlite3_mod
    mod = _sqlite3_mod
    if mod is None:
        import sqlite3 as _sqlite3

        _sqlite3_mod = _sqlite3
        return _sqlite3
    return mod


def _get_random() -> Any:
    global _random_mod
    mod = _random_mod
    if mod is None:
        import random as _random

        _random_mod = _random
        return _random
    return mod


# ---- Constants & default config template ---------------------------------

_VALID_VIEW_MODES: frozenset[str] = frozenset(m.value for m in ViewMode)
_VALID_VISUALIZERS: frozenset[str] = frozenset(v.value for v in VisualizerStyle)
_VALID_REPEATS: frozenset[str] = frozenset(("off", "all", "one"))
_DOWNLOAD_FORMATS: frozenset[str] = frozenset(DOWNLOAD_FORMATS)
_DOWNLOAD_QUALITIES: frozenset[str] = frozenset(DOWNLOAD_QUALITIES)
_SQLITE_CHUNK_SIZE = 500
_PLACEHOLDERS_STR = ",".join("?" * _SQLITE_CHUNK_SIZE)
_O_RDONLY_FLAGS = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
_O_TMP_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)

# Extract AppConfig defaults once at import time to avoid allocating a throwaway
# AppConfig() instance on every validate() / to_dict() call.
_DEFAULT_CFG = AppConfig()
_DEF_THEME: str = _DEFAULT_CFG.theme
_DEF_VIEW_MODE: str = _DEFAULT_CFG.view_mode
_DEF_VISUALIZER: str = _DEFAULT_CFG.visualizer
_DEF_VOLUME: float = _DEFAULT_CFG.volume
_DEF_SPEED: float = _DEFAULT_CFG.speed
_DEF_REPLAY_GAIN: bool = _DEFAULT_CFG.replay_gain
_DEF_EQ_PRESET: str = _DEFAULT_CFG.eq_preset
_DEF_SHOW_ART: bool = _DEFAULT_CFG.show_art
_DEF_MPRIS_ENABLED: bool = _DEFAULT_CFG.mpris_enabled
_DEF_RESUME_ENABLED: bool = _DEFAULT_CFG.resume_enabled
_DEF_TICK_MS: int = _DEFAULT_CFG.tick_ms
_DEF_SEEK_STEP_SECS: float = _DEFAULT_CFG.seek_step_secs
_DEF_BIG_SEEK_SECS: float = _DEFAULT_CFG.big_seek_secs
_DEF_MUSIC_DIR: str = _DEFAULT_CFG.music_dir
_DEF_DOWNLOAD_FORMAT: str = _DEFAULT_CFG.download_format
_DEF_DOWNLOAD_QUALITY: str = _DEFAULT_CFG.download_quality
del _DEFAULT_CFG


def _resolve_xdg_env(env_var: str, home: Path, *fallback_parts: str) -> Path:
    raw = os.environ.get(env_var, "").strip()
    if raw and os.path.isabs(raw):
        return _get_path_cls()(raw)
    return home.joinpath(*fallback_parts)


def _read_bytes_safe(path: Path | str) -> bytes | None:
    """Read raw file bytes in a single open/read/close, returning ``None`` on error."""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        return None


def _read_fd_exact(fd: int, expected_len: int) -> bytes | None:
    """Read exactly *expected_len* bytes from *fd*, returning ``None`` on mismatch."""
    chunk = os.read(fd, expected_len + 1)
    n = len(chunk)
    if n == expected_len:
        return chunk
    if n > expected_len or n == 0:
        return None
    chunks = [chunk]
    total = n
    while total <= expected_len:
        part = os.read(fd, expected_len + 1 - total)
        if not part:
            break
        chunks.append(part)
        total += len(part)
    if total != expected_len:
        return None
    return b"".join(chunks)


def _encode_json_bytes(data: Any) -> bytes:
    """Serialize *data* to canonical pretty-printed UTF-8 JSON bytes with trailing newline."""
    _, encoder = _get_json_state()
    return (encoder.encode(data) + "\n").encode("utf-8")


def _atomic_write_bytes(path: Path | str, payload: bytes) -> bool:
    """Atomically write *payload* to *path* via temp file, fsync, and os.replace.

    Skips all write I/O (temp file creation, write, fsync, replace) if *path*
    is already a regular file whose exact bytes match *payload*.
    Returns ``True`` if a write occurred, ``False`` if skipped as unchanged.
    """
    path_str = os.fspath(path)
    payload_len = len(payload)
    parent_exists = False

    try:
        rfd = os.open(path_str, _O_RDONLY_FLAGS)
    except OSError:
        pass
    else:
        parent_exists = True
        try:
            st = os.fstat(rfd)
            if stat.S_ISREG(st.st_mode) and st.st_size == payload_len:
                if payload_len == 0:
                    return False
                if _read_fd_exact(rfd, payload_len) == payload:
                    return False
        except OSError:
            pass
        finally:
            os.close(rfd)

    parent_dir = os.path.dirname(path_str)
    base_name = os.path.basename(path_str)
    if not parent_exists and parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    target_dir = parent_dir or "."

    pid = os.getpid()
    fd: int | None = None
    tmp_path: str | None = None
    try:
        for _ in range(32):
            candidate = os.path.join(
                target_dir, f".{base_name}.{pid}.{os.urandom(6).hex()}.tmp"
            )
            try:
                fd = os.open(candidate, _O_TMP_FLAGS, 0o600)
                tmp_path = candidate
                break
            except FileExistsError:
                continue
            except FileNotFoundError:
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                continue
        if fd is None or tmp_path is None:
            raise FileExistsError(f"Could not create unique temporary file for {path_str}")

        view = memoryview(payload)
        written = 0
        while written < payload_len:
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write to temporary file")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(tmp_path, path_str)
        tmp_path = None
        return True
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically via a sibling temp file, fsync, and os.replace."""
    _atomic_write_bytes(path, _encode_json_bytes(data))


def _decode_json_bytes_safe(raw: bytes | None) -> Any | None:
    if not raw:
        return None
    json_mod, _ = _get_json_state()
    try:
        return json_mod.loads(raw.decode("utf-8"))
    except (json_mod.JSONDecodeError, ValueError, RecursionError):
        return None


def _read_json_safe(path: Path) -> Any | None:
    return _decode_json_bytes_safe(_read_bytes_safe(path))


def _decode_toml_bytes_safe(raw_bytes: bytes | None) -> dict[str, Any] | None:
    if raw_bytes is None:
        return None
    if not raw_bytes.strip():
        return {}
    tomllib_mod = _get_tomllib()
    try:
        raw = tomllib_mod.loads(raw_bytes.decode("utf-8"))
    except (tomllib_mod.TOMLDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    # Allow optional [mp3play] table wrapper (standalone or alongside top-level keys)
    mp3play_tbl = raw.get("mp3play")
    if isinstance(mp3play_tbl, dict):
        if len(raw) == 1:
            return mp3play_tbl
        merged = {k: v for k, v in raw.items() if k != "mp3play"}
        merged.update(mp3play_tbl)
        return merged
    return raw


def _read_toml_safe(path: Path) -> dict[str, Any] | None:
    return _decode_toml_bytes_safe(_read_bytes_safe(path))


def _coerce_float(val: Any, default: float, lo: float, hi: float) -> float:
    t = type(val)
    if t is float:
        f = val
    elif t is int:
        f = float(val)
    elif val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    else:
        f = float(val)
    if not math.isfinite(f):
        return default
    if f < lo:
        return lo
    if f > hi:
        return hi
    return f


def _coerce_int(val: Any, default: int, lo: int, hi: int) -> int:
    t = type(val)
    if t is int:
        v = val
    elif val is None or isinstance(val, bool) or not isinstance(val, int):
        return default
    else:
        v = int(val)
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _coerce_bool(val: Any, default: bool) -> bool:
    if type(val) is bool:
        return val
    if isinstance(val, bool):
        return val
    return default


def _coerce_eq_bands(val: Any) -> list[float]:
    t = type(val)
    if t is not list and t is not tuple:
        if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
            return [0.0] * EQ_BAND_COUNT
    if len(val) != EQ_BAND_COUNT:
        return [0.0] * EQ_BAND_COUNT
    isfinite = math.isfinite
    out: list[float] = []
    append = out.append
    for item in val:
        it = type(item)
        if it is float:
            f = item
        elif it is int:
            f = float(item)
        elif isinstance(item, bool) or not isinstance(item, (int, float)):
            return [0.0] * EQ_BAND_COUNT
        else:
            f = float(item)
        if not isfinite(f):
            return [0.0] * EQ_BAND_COUNT
        if f < EQ_MIN_DB:
            f = EQ_MIN_DB
        elif f > EQ_MAX_DB:
            f = EQ_MAX_DB
        append(round(f, 2))
    return out


def _coerce_str(val: Any, default: str) -> str:
    if type(val) is str or isinstance(val, str):
        stripped = val.strip()
        if stripped:
            return stripped
    return default


def _coerce_exts_list(val: Any) -> list[str] | None:
    if val is DEFAULT_SUPPORTED_EXTS:
        return list(DEFAULT_SUPPORTED_EXTS)
    t = type(val)
    if t is not list and t is not tuple:
        if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
            return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in val:
        if type(item) is not str and not isinstance(item, str):
            continue
        ext = item.strip().lower()
        if not ext:
            continue
        if ext[0] != ".":
            ext = "." + ext
        if ext not in seen:
            seen.add(ext)
            cleaned.append(ext)
    return cleaned if cleaned else None


def _coerce_exts(val: Any) -> tuple[str, ...]:
    if val is DEFAULT_SUPPORTED_EXTS:
        return DEFAULT_SUPPORTED_EXTS
    cleaned = _coerce_exts_list(val)
    return tuple(cleaned) if cleaned else DEFAULT_SUPPORTED_EXTS


def _coerce_download_format(val: Any, default: str) -> str:
    if type(val) is str or isinstance(val, str):
        clean = val.strip().lstrip(".").lower()
        if clean in _DOWNLOAD_FORMATS:
            return clean
    return default


def _coerce_download_quality(val: Any, default: str) -> str:
    t = type(val)
    if t is str:
        raw = val.strip().upper()
    elif t is int:
        raw = str(val)
    elif isinstance(val, (str, int)) and not isinstance(val, bool):
        raw = str(val).strip().upper()
    else:
        return default
    if raw in ("BEST", "VBR", "AUTO"):
        return "0"
    if raw.endswith("KBPS"):
        clean = raw[:-4].strip()
    elif raw.endswith("K"):
        clean = raw[:-1].strip()
    else:
        clean = raw
    if clean in _DOWNLOAD_QUALITIES:
        return clean
    return default


def _clone_app_config(cfg: AppConfig) -> AppConfig:
    """Shallow-clone *cfg*, copying only its mutable ``eq_bands`` list."""
    return AppConfig(
        theme=cfg.theme,
        view_mode=cfg.view_mode,
        visualizer=cfg.visualizer,
        volume=cfg.volume,
        speed=cfg.speed,
        replay_gain=cfg.replay_gain,
        eq_preset=cfg.eq_preset,
        eq_bands=list(cfg.eq_bands),
        show_art=cfg.show_art,
        mpris_enabled=cfg.mpris_enabled,
        resume_enabled=cfg.resume_enabled,
        tick_ms=cfg.tick_ms,
        seek_step_secs=cfg.seek_step_secs,
        big_seek_secs=cfg.big_seek_secs,
        supported_exts=cfg.supported_exts,
        music_dir=cfg.music_dir,
        download_format=cfg.download_format,
        download_quality=cfg.download_quality,
        download_workers=cfg.download_workers,
        spotify_client_id=cfg.spotify_client_id,
        spotify_client_secret=cfg.spotify_client_secret,
        ytdlp_cookies_from_browser=cfg.ytdlp_cookies_from_browser,
        ytdlp_cookies_file=cfg.ytdlp_cookies_file,
    )


class XdgPaths:
    """Resolves XDG Base Directory paths for mp3play, with isolated test override."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        app_name: str = "mp3play",
    ) -> None:
        path_cls = _get_path_cls()
        self.app_name = app_name
        if base_dir is not None:
            root = base_dir if isinstance(base_dir, path_cls) else path_cls(base_dir)
            self.config_dir: Path = root / "config"
            self.state_dir: Path = root / "state"
            self.cache_dir: Path = root / "cache"
        else:
            home = path_cls.home()
            self.config_dir = _resolve_xdg_env("XDG_CONFIG_HOME", home, ".config") / app_name
            self.state_dir = _resolve_xdg_env("XDG_STATE_HOME", home, ".local", "state") / app_name
            self.cache_dir = _resolve_xdg_env("XDG_CACHE_HOME", home, ".cache") / app_name

        self._cached_config_dir: Path | None = None
        self._config_file_cache: Path | None = None
        self._config_toml_cache: Path | None = None
        self._cached_state_dir: Path | None = None
        self._session_file_cache: Path | None = None
        self._favorites_file_cache: Path | None = None
        self._play_counts_file_cache: Path | None = None
        self._bookmarks_file_cache: Path | None = None
        self._history_file_cache: Path | None = None
        self._cached_cache_dir: Path | None = None
        self._metadata_db_cache: Path | None = None

    def _sync_config_paths(self) -> None:
        d = self.config_dir
        if self._cached_config_dir is not d:
            self._config_file_cache = d / "config.json"
            self._config_toml_cache = d / "config.toml"
            self._cached_config_dir = d

    def _sync_state_paths(self) -> None:
        d = self.state_dir
        if self._cached_state_dir is not d:
            self._session_file_cache = d / "session.json"
            self._favorites_file_cache = d / "favorites.json"
            self._play_counts_file_cache = d / "play_counts.json"
            self._bookmarks_file_cache = d / "bookmarks.json"
            self._history_file_cache = d / "history.json"
            self._cached_state_dir = d

    @property
    def config_file(self) -> Path:
        if self._cached_config_dir is not self.config_dir:
            self._sync_config_paths()
        assert self._config_file_cache is not None
        return self._config_file_cache

    @property
    def config_toml_file(self) -> Path:
        if self._cached_config_dir is not self.config_dir:
            self._sync_config_paths()
        assert self._config_toml_cache is not None
        return self._config_toml_cache

    @property
    def session_file(self) -> Path:
        if self._cached_state_dir is not self.state_dir:
            self._sync_state_paths()
        assert self._session_file_cache is not None
        return self._session_file_cache

    @property
    def favorites_file(self) -> Path:
        if self._cached_state_dir is not self.state_dir:
            self._sync_state_paths()
        assert self._favorites_file_cache is not None
        return self._favorites_file_cache

    @property
    def play_counts_file(self) -> Path:
        if self._cached_state_dir is not self.state_dir:
            self._sync_state_paths()
        assert self._play_counts_file_cache is not None
        return self._play_counts_file_cache

    @property
    def bookmarks_file(self) -> Path:
        if self._cached_state_dir is not self.state_dir:
            self._sync_state_paths()
        assert self._bookmarks_file_cache is not None
        return self._bookmarks_file_cache

    @property
    def history_file(self) -> Path:
        if self._cached_state_dir is not self.state_dir:
            self._sync_state_paths()
        assert self._history_file_cache is not None
        return self._history_file_cache

    @property
    def metadata_db(self) -> Path:
        d = self.cache_dir
        if self._cached_cache_dir is not d:
            self._metadata_db_cache = d / "metadata.sqlite3"
            self._cached_cache_dir = d
        assert self._metadata_db_cache is not None
        return self._metadata_db_cache

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


class ConfigManager:
    """Loads, validates, and atomically saves ``AppConfig``."""

    def __init__(self, paths: XdgPaths | None = None) -> None:
        self.paths = paths if paths is not None else XdgPaths()
        # Cached (toml_bytes, json_bytes, immutable_template_cfg) for zero-reparse reads
        self._load_cache: tuple[bytes | None, bytes | None, AppConfig] | None = None

    @staticmethod
    def validate(raw: Mapping[str, Any] | None) -> AppConfig:
        """Build a validated ``AppConfig`` from an untrusted mapping."""
        if raw is None or (type(raw) is not dict and not isinstance(raw, Mapping)) or not raw:
            return AppConfig()

        raw_get = raw.get

        theme_raw = raw_get("theme")
        theme = (
            theme_raw.strip()
            if (type(theme_raw) is str or isinstance(theme_raw, str)) and theme_raw.strip()
            else _DEF_THEME
        )

        vm_raw = raw_get("view_mode")
        if type(vm_raw) is str or isinstance(vm_raw, str):
            vm_norm = vm_raw.strip().lower()
            view_mode = vm_norm if vm_norm in _VALID_VIEW_MODES else _DEF_VIEW_MODE
        else:
            view_mode = _DEF_VIEW_MODE

        vis_raw = raw_get("visualizer")
        if type(vis_raw) is str or isinstance(vis_raw, str):
            vis_norm = vis_raw.strip().lower()
            visualizer = vis_norm if vis_norm in _VALID_VISUALIZERS else _DEF_VISUALIZER
        else:
            visualizer = _DEF_VISUALIZER

        eq_preset_raw = raw_get("eq_preset")
        if type(eq_preset_raw) is str or isinstance(eq_preset_raw, str):
            eq_norm = eq_preset_raw.strip().lower()
            eq_preset = eq_norm if eq_norm else _DEF_EQ_PRESET
        else:
            eq_preset = _DEF_EQ_PRESET

        eq_bands_raw = raw_get("eq_bands")
        if eq_bands_raw is None:
            preset_obj = BUILTIN_EQ_PRESETS.get(eq_preset)
            eq_bands = list(preset_obj.bands) if preset_obj is not None else [0.0] * EQ_BAND_COUNT
        else:
            eq_bands = _coerce_eq_bands(eq_bands_raw)

        vol_raw = raw_get("volume")
        volume = (
            round(_coerce_float(vol_raw, _DEF_VOLUME, 0.0, 2.0), 4)
            if vol_raw is not None
            else _DEF_VOLUME
        )

        spd_raw = raw_get("speed")
        speed = (
            round(_coerce_float(spd_raw, _DEF_SPEED, 0.25, 4.0), 4)
            if spd_raw is not None
            else _DEF_SPEED
        )

        rg_raw = raw_get("replay_gain")
        replay_gain = rg_raw if type(rg_raw) is bool else _coerce_bool(rg_raw, _DEF_REPLAY_GAIN)

        art_raw = raw_get("show_art")
        show_art = art_raw if type(art_raw) is bool else _coerce_bool(art_raw, _DEF_SHOW_ART)

        mpris_raw = raw_get("mpris_enabled")
        mpris_enabled = (
            mpris_raw if type(mpris_raw) is bool else _coerce_bool(mpris_raw, _DEF_MPRIS_ENABLED)
        )

        res_raw = raw_get("resume_enabled")
        resume_enabled = (
            res_raw if type(res_raw) is bool else _coerce_bool(res_raw, _DEF_RESUME_ENABLED)
        )

        tick_raw = raw_get("tick_ms")
        tick_ms = _coerce_int(tick_raw, _DEF_TICK_MS, 20, 1000) if tick_raw is not None else _DEF_TICK_MS

        seek_raw = raw_get("seek_step_secs")
        seek_step_secs = (
            round(_coerce_float(seek_raw, _DEF_SEEK_STEP_SECS, 0.5, 300.0), 2)
            if seek_raw is not None
            else _DEF_SEEK_STEP_SECS
        )

        big_seek_raw = raw_get("big_seek_secs")
        big_seek_secs = (
            round(_coerce_float(big_seek_raw, _DEF_BIG_SEEK_SECS, 1.0, 3600.0), 2)
            if big_seek_raw is not None
            else _DEF_BIG_SEEK_SECS
        )

        exts_raw = raw_get("supported_exts")
        supported_exts = _coerce_exts(exts_raw) if exts_raw is not None else DEFAULT_SUPPORTED_EXTS

        mdir_raw = raw_get("music_dir")
        music_dir = _coerce_str(mdir_raw, _DEF_MUSIC_DIR) if mdir_raw is not None else _DEF_MUSIC_DIR

        dfmt_raw = raw_get("download_format")
        download_format = (
            _coerce_download_format(dfmt_raw, _DEF_DOWNLOAD_FORMAT)
            if dfmt_raw is not None
            else _DEF_DOWNLOAD_FORMAT
        )

        dqual_raw = raw_get("download_quality")
        download_quality = (
            _coerce_download_quality(dqual_raw, _DEF_DOWNLOAD_QUALITY)
            if dqual_raw is not None
            else _DEF_DOWNLOAD_QUALITY
        )

        dwork_raw = raw_get("download_workers")
        download_workers = (
            _coerce_int(dwork_raw, DEFAULT_DOWNLOAD_WORKERS, 1, MAX_DOWNLOAD_WORKERS)
            if dwork_raw is not None
            else DEFAULT_DOWNLOAD_WORKERS
        )

        cid_raw = raw_get("spotify_client_id")
        spotify_client_id = _coerce_str(cid_raw, "") if cid_raw is not None else ""

        csec_raw = raw_get("spotify_client_secret")
        spotify_client_secret = _coerce_str(csec_raw, "") if csec_raw is not None else ""

        cfb_raw = raw_get("ytdlp_cookies_from_browser")
        ytdlp_cookies_from_browser = (
            _coerce_str(cfb_raw, "") if cfb_raw is not None else ""
        )

        cf_raw = raw_get("ytdlp_cookies_file")
        ytdlp_cookies_file = _coerce_str(cf_raw, "") if cf_raw is not None else ""

        return AppConfig(
            theme=theme,
            view_mode=view_mode,
            visualizer=visualizer,
            volume=volume,
            speed=speed,
            replay_gain=replay_gain,
            eq_preset=eq_preset,
            eq_bands=eq_bands,
            show_art=show_art,
            mpris_enabled=mpris_enabled,
            resume_enabled=resume_enabled,
            tick_ms=tick_ms,
            seek_step_secs=seek_step_secs,
            big_seek_secs=big_seek_secs,
            supported_exts=supported_exts,
            music_dir=music_dir,
            download_format=download_format,
            download_quality=download_quality,
            download_workers=download_workers,
            spotify_client_id=spotify_client_id,
            spotify_client_secret=spotify_client_secret,
            ytdlp_cookies_from_browser=ytdlp_cookies_from_browser,
            ytdlp_cookies_file=ytdlp_cookies_file,
        )

    @staticmethod
    def to_dict(config: AppConfig) -> dict[str, Any]:
        """Validate and serialize ``AppConfig`` directly to a JSON-ready dict."""
        theme_raw = config.theme
        theme = (
            theme_raw.strip()
            if (type(theme_raw) is str or isinstance(theme_raw, str)) and theme_raw.strip()
            else _DEF_THEME
        )

        vm_raw = config.view_mode
        if type(vm_raw) is str or isinstance(vm_raw, str):
            vm_norm = vm_raw.strip().lower()
            view_mode = vm_norm if vm_norm in _VALID_VIEW_MODES else _DEF_VIEW_MODE
        else:
            view_mode = _DEF_VIEW_MODE

        vis_raw = config.visualizer
        if type(vis_raw) is str or isinstance(vis_raw, str):
            vis_norm = vis_raw.strip().lower()
            visualizer = vis_norm if vis_norm in _VALID_VISUALIZERS else _DEF_VISUALIZER
        else:
            visualizer = _DEF_VISUALIZER

        eq_preset_raw = config.eq_preset
        if type(eq_preset_raw) is str or isinstance(eq_preset_raw, str):
            eq_norm = eq_preset_raw.strip().lower()
            eq_preset = eq_norm if eq_norm else _DEF_EQ_PRESET
        else:
            eq_preset = _DEF_EQ_PRESET

        exts_list = _coerce_exts_list(config.supported_exts)
        if exts_list is None:
            exts_list = list(DEFAULT_SUPPORTED_EXTS)

        return {
            "theme": theme,
            "view_mode": view_mode,
            "visualizer": visualizer,
            "volume": round(_coerce_float(config.volume, _DEF_VOLUME, 0.0, 2.0), 4),
            "speed": round(_coerce_float(config.speed, _DEF_SPEED, 0.25, 4.0), 4),
            "replay_gain": _coerce_bool(config.replay_gain, _DEF_REPLAY_GAIN),
            "eq_preset": eq_preset,
            "eq_bands": _coerce_eq_bands(config.eq_bands),
            "show_art": _coerce_bool(config.show_art, _DEF_SHOW_ART),
            "mpris_enabled": _coerce_bool(config.mpris_enabled, _DEF_MPRIS_ENABLED),
            "resume_enabled": _coerce_bool(config.resume_enabled, _DEF_RESUME_ENABLED),
            "tick_ms": _coerce_int(config.tick_ms, _DEF_TICK_MS, 20, 1000),
            "seek_step_secs": round(
                _coerce_float(config.seek_step_secs, _DEF_SEEK_STEP_SECS, 0.5, 300.0),
                2,
            ),
            "big_seek_secs": round(
                _coerce_float(config.big_seek_secs, _DEF_BIG_SEEK_SECS, 1.0, 3600.0),
                2,
            ),
            "supported_exts": exts_list,
            "music_dir": _coerce_str(config.music_dir, _DEF_MUSIC_DIR),
            "download_format": _coerce_download_format(
                config.download_format, _DEF_DOWNLOAD_FORMAT
            ),
            "download_quality": _coerce_download_quality(
                config.download_quality, _DEF_DOWNLOAD_QUALITY
            ),
            "download_workers": _coerce_int(
                config.download_workers,
                DEFAULT_DOWNLOAD_WORKERS,
                1,
                MAX_DOWNLOAD_WORKERS,
            ),
            "spotify_client_id": _coerce_str(config.spotify_client_id, ""),
            "spotify_client_secret": _coerce_str(config.spotify_client_secret, ""),
            "ytdlp_cookies_from_browser": _coerce_str(
                getattr(config, "ytdlp_cookies_from_browser", ""), ""
            ),
            "ytdlp_cookies_file": _coerce_str(
                getattr(config, "ytdlp_cookies_file", ""), ""
            ),
        }

    def load(self) -> AppConfig:
        """Load config from ``config.toml`` (if present) overlaid with ``config.json``."""
        toml_bytes = _read_bytes_safe(self.paths.config_toml_file)
        json_bytes = _read_bytes_safe(self.paths.config_file)
        if toml_bytes is None and json_bytes is None:
            self._load_cache = None
            return AppConfig()

        cache = self._load_cache
        if cache is not None and cache[0] == toml_bytes and cache[1] == json_bytes:
            return _clone_app_config(cache[2])

        toml_data = _decode_toml_bytes_safe(toml_bytes) if toml_bytes is not None else None
        json_data = _decode_json_bytes_safe(json_bytes) if json_bytes is not None else None
        has_json = isinstance(json_data, dict) and bool(json_data)
        has_toml = bool(toml_data)

        if has_toml and has_json:
            assert toml_data is not None and isinstance(json_data, dict)
            # toml_data was freshly decoded above; overlay in-place without extra copy
            toml_data.update(json_data)
            cfg = self.validate(toml_data)
        elif has_json:
            cfg = self.validate(json_data)
        elif has_toml:
            cfg = self.validate(toml_data)
        else:
            cfg = AppConfig()

        self._load_cache = (toml_bytes, json_bytes, _clone_app_config(cfg))
        return cfg

    def save(self, config: AppConfig) -> Path:
        """Atomically persist ``config`` to ``config.json`` (skipping I/O if unchanged)."""
        payload = self.to_dict(config)
        payload_bytes = _encode_json_bytes(payload)
        cfg_file = self.paths.config_file
        _atomic_write_bytes(cfg_file, payload_bytes)
        return cfg_file


def _normalize_repeat(val: Any) -> str:
    if isinstance(val, RepeatMode):
        return val.value
    if type(val) is str or isinstance(val, str):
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
        raw_sa = self.saved_at
        if type(raw_sa) is float:
            saved_at = raw_sa if (math.isfinite(raw_sa) and raw_sa > 0.0) else time.time()
        elif type(raw_sa) is int:
            saved_at = float(raw_sa) if raw_sa > 0 else time.time()
        elif isinstance(raw_sa, (int, float)) and not isinstance(raw_sa, bool):
            sa_f = float(raw_sa)
            saved_at = sa_f if (math.isfinite(sa_f) and sa_f > 0.0) else time.time()
        else:
            saved_at = time.time()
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
        data_get = data.get
        raw_paths = data_get("playlist_paths")
        if type(raw_paths) is list or isinstance(raw_paths, list):
            playlist_paths = [p for p in raw_paths if isinstance(p, str) and p]
        else:
            playlist_paths = []
        pos_raw = data_get("position_ns", 0)
        if type(pos_raw) is int:
            position_ns = pos_raw if pos_raw > 0 else 0
        elif isinstance(pos_raw, int) and not isinstance(pos_raw, bool):
            position_ns = max(0, int(pos_raw))
        else:
            position_ns = 0
        repeat = _normalize_repeat(data_get("repeat", "off"))
        theme_raw = data_get("theme", "catppuccin")
        theme = (
            theme_raw.strip()
            if (type(theme_raw) is str or isinstance(theme_raw, str)) and theme_raw.strip()
            else "catppuccin"
        )
        eq_raw = data_get("eq_preset", "flat")
        eq_preset = (
            eq_raw.strip()
            if (type(eq_raw) is str or isinstance(eq_raw, str)) and eq_raw.strip()
            else "flat"
        )
        tp_raw = data_get("track_path", "")
        track_path = tp_raw if (type(tp_raw) is str or isinstance(tp_raw, str)) else ""
        saved_raw = data_get("saved_at", 0.0)
        if type(saved_raw) is float:
            saved_at = saved_raw if math.isfinite(saved_raw) else 0.0
        elif type(saved_raw) is int:
            saved_at = float(saved_raw)
        elif isinstance(saved_raw, (int, float)) and not isinstance(saved_raw, bool):
            sf = float(saved_raw)
            saved_at = sf if math.isfinite(sf) else 0.0
        else:
            saved_at = 0.0
        return cls(
            track_path=track_path,
            position_ns=position_ns,
            playlist_paths=playlist_paths,
            volume=round(_coerce_float(data_get("volume"), 1.0, 0.0, 2.0), 4),
            speed=round(_coerce_float(data_get("speed"), 1.0, 0.25, 4.0), 4),
            shuffle=_coerce_bool(data_get("shuffle"), False),
            repeat=repeat,
            eq_preset=eq_preset,
            eq_bands=_coerce_eq_bands(data_get("eq_bands")),
            theme=theme,
            saved_at=saved_at,
        )


def _clone_session_data(sd: SessionData) -> SessionData:
    return SessionData(
        track_path=sd.track_path,
        position_ns=sd.position_ns,
        playlist_paths=list(sd.playlist_paths),
        volume=sd.volume,
        speed=sd.speed,
        shuffle=sd.shuffle,
        repeat=sd.repeat,
        eq_preset=sd.eq_preset,
        eq_bands=list(sd.eq_bands),
        theme=sd.theme,
        saved_at=sd.saved_at,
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
        # Bytes-verified caches avoid redundant JSON parsing while staying 100%
        # coherent with external file modifications or deletions.
        self._session_cache: tuple[bytes, SessionData, bool] | None = None
        self._favorites_cache: tuple[bytes, frozenset[str]] | None = None
        self._play_counts_cache: tuple[bytes, dict[str, int]] | None = None
        self._bookmarks_cache: tuple[bytes, tuple[tuple[str, str, str, int, float, str], ...]] | None = None
        self._history_cache: tuple[bytes, int, tuple[str, ...], bool] | None = None

    # ---- Last session -----------------------------------------------------

    def _decode_session_cached(self, raw_bytes: bytes) -> SessionData | None:
        cache = self._session_cache
        if cache is not None and cache[0] == raw_bytes:
            return cache[1]
        raw = _decode_json_bytes_safe(raw_bytes)
        if not isinstance(raw, dict):
            return None
        parsed = SessionData.from_dict(raw)
        self._session_cache = (raw_bytes, parsed, False)
        return parsed

    def load_session(self) -> SessionData | None:
        with self._lock:
            raw_bytes = _read_bytes_safe(self.paths.session_file)
            if raw_bytes is None:
                self._session_cache = None
                return None
            parsed = self._decode_session_cached(raw_bytes)
            return _clone_session_data(parsed) if parsed is not None else None

    def save_session(self, session: SessionData | Mapping[str, Any]) -> None:
        with self._lock:
            if isinstance(session, SessionData):
                data = session
                raw_sa = session.saved_at
            else:
                data = SessionData.from_dict(session)
                raw_sa = session.get("saved_at", 0.0) if isinstance(session, Mapping) else 0.0

            if type(raw_sa) is float:
                explicit_ts = math.isfinite(raw_sa) and raw_sa > 0.0
            elif type(raw_sa) is int:
                explicit_ts = raw_sa > 0
            elif isinstance(raw_sa, (int, float)) and not isinstance(raw_sa, bool):
                sf = float(raw_sa)
                explicit_ts = math.isfinite(sf) and sf > 0.0
            else:
                explicit_ts = False

            pos = 0 if isinstance(data.position_ns, bool) else max(0, int(data.position_ns))
            vol = round(_coerce_float(data.volume, 1.0, 0.0, 2.0), 4)
            spd = round(_coerce_float(data.speed, 1.0, 0.25, 4.0), 4)
            shuf = bool(data.shuffle)
            rep = _normalize_repeat(data.repeat)
            eq_p = data.eq_preset or "flat"
            eq_b = _coerce_eq_bands(data.eq_bands)
            thm = data.theme or "catppuccin"
            p_paths = list(data.playlist_paths)
            tp = data.track_path

            sess_file = self.paths.session_file
            if explicit_ts:
                saved_at = float(raw_sa)
            else:
                existing_bytes = _read_bytes_safe(sess_file)
                existing = (
                    self._decode_session_cached(existing_bytes)
                    if existing_bytes is not None
                    else None
                )
                if (
                    existing is not None
                    and existing.saved_at > 0.0
                    and existing.track_path == tp
                    and existing.position_ns == pos
                    and existing.playlist_paths == p_paths
                    and existing.volume == vol
                    and existing.speed == spd
                    and existing.shuffle == shuf
                    and existing.repeat == rep
                    and existing.eq_preset == eq_p
                    and existing.eq_bands == eq_b
                    and existing.theme == thm
                ):
                    saved_at = existing.saved_at
                    cache = self._session_cache
                    if cache is not None and cache[0] == existing_bytes and cache[2]:
                        return
                else:
                    saved_at = time.time()

            payload = {
                "track_path": tp,
                "position_ns": pos,
                "playlist_paths": p_paths,
                "volume": vol,
                "speed": spd,
                "shuffle": shuf,
                "repeat": rep,
                "eq_preset": eq_p,
                "eq_bands": eq_b,
                "theme": thm,
                "saved_at": saved_at,
            }
            payload_bytes = _encode_json_bytes(payload)
            _atomic_write_bytes(sess_file, payload_bytes)
            self._session_cache = (payload_bytes, SessionData.from_dict(payload), True)

    # ---- Favorites --------------------------------------------------------

    def load_favorites(self) -> set[str]:
        with self._lock:
            raw_bytes = _read_bytes_safe(self.paths.favorites_file)
            if raw_bytes is None:
                self._favorites_cache = None
                return set()
            cache = self._favorites_cache
            if cache is not None and cache[0] == raw_bytes:
                return set(cache[1])
            raw = _decode_json_bytes_safe(raw_bytes)
            if not isinstance(raw, list):
                return set()
            fset = frozenset(item for item in raw if isinstance(item, str) and item)
            self._favorites_cache = (raw_bytes, fset)
            return set(fset)

    def save_favorites(self, favorites: Iterable[str]) -> None:
        with self._lock:
            if isinstance(favorites, (set, frozenset)):
                items = sorted(p for p in favorites if isinstance(p, str) and p)
            else:
                items = sorted({p for p in favorites if isinstance(p, str) and p})
            payload_bytes = _encode_json_bytes(items)
            _atomic_write_bytes(self.paths.favorites_file, payload_bytes)
            self._favorites_cache = (payload_bytes, frozenset(items))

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
            items = sorted(favs)
            payload_bytes = _encode_json_bytes(items)
            _atomic_write_bytes(self.paths.favorites_file, payload_bytes)
            self._favorites_cache = (payload_bytes, frozenset(items))
            return is_fav

    # ---- Play counts ------------------------------------------------------

    def load_play_counts(self) -> dict[str, int]:
        with self._lock:
            raw_bytes = _read_bytes_safe(self.paths.play_counts_file)
            if raw_bytes is None:
                self._play_counts_cache = None
                return {}
            cache = self._play_counts_cache
            if cache is not None and cache[0] == raw_bytes:
                return cache[1].copy()
            raw = _decode_json_bytes_safe(raw_bytes)
            if not isinstance(raw, dict):
                return {}
            out: dict[str, int] = {}
            for k, v in raw.items():
                if (
                    (type(k) is str or isinstance(k, str))
                    and k
                    and (type(v) is int or (isinstance(v, int) and not isinstance(v, bool)))
                    and v >= 0
                ):
                    out[k] = v
            self._play_counts_cache = (raw_bytes, out)
            return out.copy()

    def save_play_counts(self, counts: Mapping[str, int]) -> None:
        with self._lock:
            clean: dict[str, int] = {}
            for k, v in counts.items():
                if type(k) is str:
                    if not k:
                        continue
                elif not isinstance(k, str) or not k:
                    continue
                if type(v) is int:
                    if v >= 0:
                        clean[k] = v
                elif isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    clean[k] = int(v)
            payload_bytes = _encode_json_bytes(clean)
            _atomic_write_bytes(self.paths.play_counts_file, payload_bytes)
            self._play_counts_cache = (payload_bytes, clean)

    def increment_play_count(self, path: str) -> int:
        if not isinstance(path, str) or not path:
            raise ValueError("track path must be a non-empty string")
        with self._lock:
            counts = self.load_play_counts()
            new_val = counts.get(path, 0) + 1
            counts[path] = new_val
            payload_bytes = _encode_json_bytes(counts)
            _atomic_write_bytes(self.paths.play_counts_file, payload_bytes)
            self._play_counts_cache = (payload_bytes, counts)
            return new_val

    # ---- Bookmarks --------------------------------------------------------

    def load_bookmarks(self) -> dict[str, Bookmark]:
        with self._lock:
            raw_bytes = _read_bytes_safe(self.paths.bookmarks_file)
            if raw_bytes is None:
                self._bookmarks_cache = None
                return {}
            cache = self._bookmarks_cache
            if cache is not None and cache[0] == raw_bytes:
                return {
                    key: Bookmark(name=nm, track_path=tp, position_ns=pos, created_at=ts, note=nt)
                    for key, nm, tp, pos, ts, nt in cache[1]
                }
            raw = _decode_json_bytes_safe(raw_bytes)
            if not isinstance(raw, dict):
                return {}
            out: dict[str, Bookmark] = {}
            rows: list[tuple[str, str, str, int, float, str]] = []
            for key, item in raw.items():
                if not isinstance(key, str) or not key or not isinstance(item, dict):
                    continue
                try:
                    entry = item if "name" in item else {**item, "name": key}
                    bm = Bookmark.from_dict(entry)
                    out[key] = bm
                    rows.append((key, bm.name, bm.track_path, bm.position_ns, bm.created_at, bm.note))
                except (KeyError, ValueError, TypeError):
                    continue
            self._bookmarks_cache = (raw_bytes, tuple(rows))
            return out

    def save_bookmarks(self, bookmarks: Mapping[str, Bookmark]) -> None:
        with self._lock:
            payload: dict[str, dict[str, Any]] = {}
            rows: list[tuple[str, str, str, int, float, str]] = []
            for name, bm in bookmarks.items():
                if isinstance(name, str) and name and isinstance(bm, Bookmark):
                    d = bm.to_dict()
                    payload[name] = d
                    rows.append(
                        (
                            name,
                            str(d["name"]),
                            str(d["track_path"]),
                            int(d["position_ns"]),
                            float(d["created_at"]),
                            "" if d.get("note") is None else str(d["note"]),
                        )
                    )
            payload_bytes = _encode_json_bytes(payload)
            _atomic_write_bytes(self.paths.bookmarks_file, payload_bytes)
            self._bookmarks_cache = (payload_bytes, tuple(rows))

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
            raw_bytes = _read_bytes_safe(self.paths.history_file)
            if raw_bytes is None:
                self._history_cache = None
                return []
            limit = self.max_history
            cache = self._history_cache
            if cache is not None and cache[0] == raw_bytes and cache[1] == limit:
                return list(cache[2])
            raw = _decode_json_bytes_safe(raw_bytes)
            if not isinstance(raw, list):
                return []
            cleaned = [item for item in raw if isinstance(item, str) and item.strip()]
            trimmed = cleaned[-limit:]
            self._history_cache = (raw_bytes, limit, tuple(trimmed), False)
            return trimmed

    def save_history(self, history: Sequence[str]) -> None:
        with self._lock:
            limit = self.max_history
            cleaned = [item for item in history if isinstance(item, str) and item.strip()]
            trimmed = cleaned[-limit:]
            payload_bytes = _encode_json_bytes(trimmed)
            _atomic_write_bytes(self.paths.history_file, payload_bytes)
            self._history_cache = (payload_bytes, limit, tuple(trimmed), True)

    def append_history(self, cmd: str) -> list[str]:
        c = cmd.strip()
        with self._lock:
            history = self.load_history()
            if not c:
                return history
            if history and history[-1] == c:
                cache = self._history_cache
                if cache is not None and cache[3] and cache[1] == self.max_history:
                    return history
            else:
                history.append(c)
                if len(history) > self.max_history:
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

_SELECT_META_BY_PATH_SQL = f"SELECT {_SELECT_META_COLS} FROM track_metadata WHERE path = ?"
_SELECT_META_COVER_BY_PATH_SQL = (
    f"SELECT {_SELECT_META_COLS}, cover_blob FROM track_metadata WHERE path = ?"
)
_SELECT_COVER_BY_PATH_SQL = "SELECT mtime, file_size, cover_blob FROM track_metadata WHERE path = ?"
_SELECT_META_IN_PREFIX = f"SELECT {_SELECT_META_COLS} FROM track_metadata WHERE path IN ("
_DELETE_IN_PREFIX = "DELETE FROM track_metadata WHERE path IN ("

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
    sq = _get_sqlite3()
    if not isinstance(exc, sq.OperationalError):
        return False
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _is_corrupt_db_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _CORRUPT_MARKERS)


def _run_with_lock_retry(fn: Any) -> Any:
    sq = _get_sqlite3()
    delay = 0.01
    for attempt in range(_LOCK_RETRY_ATTEMPTS):
        try:
            return fn()
        except sq.OperationalError as exc:
            if not _is_locked_error(exc) or attempt == _LOCK_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(delay + _get_random().uniform(0.0, delay))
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
        _get_sqlite3()
        path_cls = _get_path_cls()
        if db_path is not None:
            self._is_memory = str(db_path) == ":memory:"
            self.db_path: Path = (
                (db_path if isinstance(db_path, path_cls) else path_cls(db_path))
                if not self._is_memory
                else path_cls(":memory:")
            )
        else:
            p = paths if paths is not None else XdgPaths()
            self._is_memory = False
            self.db_path = p.metadata_db

        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._open()

    def _open(self) -> None:
        sq = _get_sqlite3()
        with self._lock:
            if not self._is_memory:
                parent_str = os.path.dirname(os.fspath(self.db_path))
                if parent_str and not os.path.isdir(parent_str):
                    os.makedirs(parent_str, exist_ok=True)
            try:
                self._conn = _run_with_lock_retry(self._connect_and_init)
            except sq.DatabaseError as exc:
                # Only destroy & recreate the cache file on genuine corruption,
                # NEVER on transient lock / permission / IO errors.
                if self._is_memory or not _is_corrupt_db_error(exc):
                    raise
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except sq.Error:
                        pass
                    self._conn = None
                db_str = os.fspath(self.db_path)
                for suffix in ("", "-wal", "-shm"):
                    try:
                        os.unlink(db_str + suffix)
                    except OSError:
                        pass
                self._conn = _run_with_lock_retry(self._connect_and_init)

    def _connect_and_init(self) -> sqlite3.Connection:
        sq = _get_sqlite3()
        target = ":memory:" if self._is_memory else os.fspath(self.db_path)
        conn = sq.connect(target, check_same_thread=False, timeout=10.0)
        try:
            # Set busy_timeout FIRST before any write-locking PRAGMA or DDL.
            conn.execute("PRAGMA busy_timeout=10000;")
            if not self._is_memory:
                cur_mode = conn.execute("PRAGMA journal_mode;").fetchone()
                if not cur_mode or str(cur_mode[0]).lower() != "wal":
                    conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            needs_schema = True
            if not self._is_memory:
                cnt_row = conn.execute(
                    "SELECT COUNT(*) FROM sqlite_master "
                    "WHERE (type='table' AND name='track_metadata') "
                    "   OR (type='index' AND name='idx_track_metadata_updated')"
                ).fetchone()
                needs_schema = not cnt_row or cnt_row[0] < 2
            if needs_schema:
                with conn:
                    for stmt in _SCHEMA_STATEMENTS:
                        conn.execute(stmt)
            return conn
        except Exception:
            try:
                conn.close()
            except sq.Error:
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
        sq = _get_sqlite3()
        with self._lock:
            conn = self._require_conn()
            try:
                row = conn.execute(_SELECT_META_BY_PATH_SQL, (path,)).fetchone()
            except sq.OperationalError as exc:
                if not _is_locked_error(exc):
                    raise
                row = _run_with_lock_retry(
                    lambda: conn.execute(_SELECT_META_BY_PATH_SQL, (path,)).fetchone()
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
        sq = _get_sqlite3()
        with self._lock:
            conn = self._require_conn()
            try:
                row = conn.execute(_SELECT_META_COVER_BY_PATH_SQL, (path,)).fetchone()
            except sq.OperationalError as exc:
                if not _is_locked_error(exc):
                    raise
                row = _run_with_lock_retry(
                    lambda: conn.execute(_SELECT_META_COVER_BY_PATH_SQL, (path,)).fetchone()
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
        sq = _get_sqlite3()
        with self._lock:
            conn = self._require_conn()
            try:
                row = conn.execute(_SELECT_COVER_BY_PATH_SQL, (path,)).fetchone()
            except sq.OperationalError as exc:
                if not _is_locked_error(exc):
                    raise
                row = _run_with_lock_retry(
                    lambda: conn.execute(_SELECT_COVER_BY_PATH_SQL, (path,)).fetchone()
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
        sq = _get_sqlite3()
        blob_val = (
            None
            if cover_blob is None
            else (cover_blob if type(cover_blob) is bytes else sq.Binary(cover_blob))
        )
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
            blob_val,
            time.time(),
        )
        with self._lock:
            conn = self._require_conn()
            try:
                with conn:
                    conn.execute(_UPSERT_SQL, params)
            except sq.OperationalError as exc:
                if not _is_locked_error(exc):
                    raise

                def _do_put() -> None:
                    with conn:
                        conn.execute(_UPSERT_SQL, params)

                _run_with_lock_retry(_do_put)

    def get_many(self, keys: Iterable[tuple[str, float, int]]) -> dict[str, TrackMetadata]:
        """Batch lookup for ``(path, mtime, file_size)`` tuples."""
        isfinite = math.isfinite
        key_map: dict[str, tuple[float, int]] = {}
        for p, mt, sz in keys:
            mt_f = mt if type(mt) is float else float(mt)
            if isfinite(mt_f):
                key_map[p] = (mt_f, sz if type(sz) is int else int(sz))
        if not key_map:
            return {}

        paths = list(key_map)
        n_paths = len(paths)
        result: dict[str, TrackMetadata] = {}
        key_map_get = key_map.get
        meta_cls = TrackMetadata
        sq = _get_sqlite3()
        with self._lock:
            conn = self._require_conn()
            for i in range(0, n_paths, _SQLITE_CHUNK_SIZE):
                chunk = paths[i : i + _SQLITE_CHUNK_SIZE]
                clen = len(chunk)
                if clen == 1:
                    sql = _SELECT_META_BY_PATH_SQL
                else:
                    sql = f"{_SELECT_META_IN_PREFIX}{_PLACEHOLDERS_STR[: 2 * clen - 1]})"
                try:
                    rows = conn.execute(sql, chunk).fetchall()
                except sq.OperationalError as exc:
                    if not _is_locked_error(exc):
                        raise
                    rows = _run_with_lock_retry(
                        lambda s=sql, c=chunk: conn.execute(s, c).fetchall()
                    )
                for row in rows:
                    p = row[0] if type(row[0]) is str else str(row[0])
                    expected = key_map_get(p)
                    if expected is None:
                        continue
                    exp_mtime, exp_size = expected
                    row_mt = row[1] if type(row[1]) is float else float(row[1])
                    row_sz = row[2] if type(row[2]) is int else int(row[2])
                    if row_sz == exp_size and isfinite(row_mt) and abs(row_mt - exp_mtime) <= 1e-6:
                        result[p] = meta_cls(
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
                            mtime=row_mt,
                            file_size=row_sz,
                            discovered=True,
                        )
        return result

    def put_many(
        self,
        items: Iterable[tuple[str, TrackMetadata] | tuple[str, TrackMetadata, bytes | None]],
    ) -> int:
        """Batch insert/update metadata rows in a single transaction.

        Each item may be ``(path, meta)`` or ``(path, meta, cover_blob)``.
        """
        sq = _get_sqlite3()
        sq_binary = sq.Binary
        isfinite = math.isfinite
        now = time.time()
        rows: list[tuple[Any, ...]] = []
        append = rows.append
        for item in items:
            ilen = len(item)
            if ilen == 2:
                path, meta = item
                cover_blob: bytes | None = None
            elif ilen == 3:
                path, meta, cover_blob = item
            else:
                raise ValueError("put_many items must be 2-tuples or 3-tuples")
            mt = meta.mtime if type(meta.mtime) is float else float(meta.mtime)
            if not isfinite(mt):
                raise ValueError(f"mtime must be finite, got {meta.mtime!r}")
            blob_val = (
                None
                if cover_blob is None
                else (cover_blob if type(cover_blob) is bytes else sq_binary(cover_blob))
            )
            append(
                (
                    path,
                    mt,
                    meta.file_size if type(meta.file_size) is int else int(meta.file_size),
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
                    blob_val,
                    now,
                )
            )
        if not rows:
            return 0
        with self._lock:
            conn = self._require_conn()
            try:
                with conn:
                    conn.executemany(_UPSERT_SQL, rows)
            except sq.OperationalError as exc:
                if not _is_locked_error(exc):
                    raise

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
                            clen = len(chunk)
                            cur = conn.execute(
                                f"{_DELETE_IN_PREFIX}{_PLACEHOLDERS_STR[: 2 * clen - 1]})",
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
        sq = _get_sqlite3()
        with self._lock:
            conn = self._require_conn()
            try:
                row = conn.execute("SELECT COUNT(*) FROM track_metadata").fetchone()
            except sq.OperationalError as exc:
                if not _is_locked_error(exc):
                    raise
                row = _run_with_lock_retry(
                    lambda: conn.execute("SELECT COUNT(*) FROM track_metadata").fetchone()
                )
            return int(row[0]) if row else 0

    def clear(self) -> None:
        sq = _get_sqlite3()
        with self._lock:
            conn = self._require_conn()
            try:
                with conn:
                    conn.execute("DELETE FROM track_metadata")
            except sq.OperationalError as exc:
                if not _is_locked_error(exc):
                    raise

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
