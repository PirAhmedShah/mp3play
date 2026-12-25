"""MPRIS2 D-Bus media-player service and OS process-title updater for mp3play.

Exposes ``org.mpris.MediaPlayer2`` and ``org.mpris.MediaPlayer2.Player`` over the
user session bus via GLib/Gio (``Gio.DBusConnection.register_object_with_closures2``
for zero deprecation warnings on PyGObject 3.56.2 / Python 3.14).

Degrades silently to a no-op (``available = False``) when disabled or when no
session D-Bus daemon is reachable (headless / SSH / CI environments).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any

_UNSET = object()

# Lazily loaded on first live D-Bus / GLib.Variant use (saves ~28ms+ on import
# and allows ArtCache / ProcessTitleUpdater / --no-mpris without PyGObject).
Gio: Any = _UNSET
GLib: Any = _UNSET
_setproctitle: Any = _UNSET
_urllib_quote: Any = None

from .models import PlaybackStatus, PlayerSnapshot, RepeatMode, Track

__all__ = [
    "MPRIS_OBJECT_PATH",
    "MPRIS_IFACE",
    "MPRIS_PLAYER_IFACE",
    "PROPERTIES_IFACE",
    "MPRIS_BUS_NAME_PREFIX",
    "MPRIS_NO_TRACK_ID",
    "MPRIS_MIN_RATE",
    "MPRIS_MAX_RATE",
    "repeat_to_loop_status",
    "loop_status_to_repeat",
    "playback_status_to_mpris",
    "track_id_for_path",
    "MprisState",
    "MprisCallbacks",
    "ArtCache",
    "MprisService",
    "ProcessTitleUpdater",
]

MPRIS_OBJECT_PATH: str = "/org/mpris/MediaPlayer2"
MPRIS_IFACE: str = "org.mpris.MediaPlayer2"
MPRIS_PLAYER_IFACE: str = "org.mpris.MediaPlayer2.Player"
PROPERTIES_IFACE: str = "org.freedesktop.DBus.Properties"
MPRIS_BUS_NAME_PREFIX: str = "org.mpris.MediaPlayer2.mp3play"
MPRIS_NO_TRACK_ID: str = "/org/mpris/MediaPlayer2/TrackList/NoTrack"

MPRIS_MIN_RATE: float = 0.25
MPRIS_MAX_RATE: float = 4.0
_MIN_VOLUME: float = 0.0
_MAX_VOLUME: float = 2.0
_INT64_MAX: int = (1 << 63) - 1

_SUPPORTED_URI_SCHEMES: tuple[str, ...] = ("file",)
_SUPPORTED_MIME_TYPES: tuple[str, ...] = (
    "audio/mpeg",
    "audio/flac",
    "audio/ogg",
    "audio/opus",
    "audio/mp4",
    "audio/wav",
    "audio/x-wav",
    "audio/aac",
    "audio/x-ms-wma",
    "audio/webm",
    "audio/aiff",
)

_MPRIS_INTROSPECTION_XML: str = """
<node>
  <interface name="org.mpris.MediaPlayer2">
    <method name="Raise"/>
    <method name="Quit"/>
    <property name="CanQuit" type="b" access="read"/>
    <property name="Fullscreen" type="b" access="readwrite"/>
    <property name="CanSetFullscreen" type="b" access="read"/>
    <property name="CanRaise" type="b" access="read"/>
    <property name="HasTrackList" type="b" access="read"/>
    <property name="Identity" type="s" access="read"/>
    <property name="DesktopEntry" type="s" access="read"/>
    <property name="SupportedUriSchemes" type="as" access="read"/>
    <property name="SupportedMimeTypes" type="as" access="read"/>
  </interface>
  <interface name="org.mpris.MediaPlayer2.Player">
    <method name="Next"/>
    <method name="Previous"/>
    <method name="Pause"/>
    <method name="PlayPause"/>
    <method name="Stop"/>
    <method name="Play"/>
    <method name="Seek">
      <arg name="Offset" type="x" direction="in"/>
    </method>
    <method name="SetPosition">
      <arg name="TrackId" type="o" direction="in"/>
      <arg name="Position" type="x" direction="in"/>
    </method>
    <method name="OpenUri">
      <arg name="Uri" type="s" direction="in"/>
    </method>
    <signal name="Seeked">
      <arg name="Position" type="x"/>
    </signal>
    <property name="PlaybackStatus" type="s" access="read"/>
    <property name="LoopStatus" type="s" access="readwrite"/>
    <property name="Rate" type="d" access="readwrite"/>
    <property name="Shuffle" type="b" access="readwrite"/>
    <property name="Metadata" type="a{sv}" access="read"/>
    <property name="Volume" type="d" access="readwrite"/>
    <property name="Position" type="x" access="read"/>
    <property name="MinimumRate" type="d" access="read"/>
    <property name="MaximumRate" type="d" access="read"/>
    <property name="CanGoNext" type="b" access="read"/>
    <property name="CanGoPrevious" type="b" access="read"/>
    <property name="CanPlay" type="b" access="read"/>
    <property name="CanPause" type="b" access="read"/>
    <property name="CanSeek" type="b" access="read"/>
    <property name="CanControl" type="b" access="read"/>
  </interface>
</node>
"""

_INIT_LOCK = threading.Lock()
_NODE_INFO: Any = None
_NODE_INFO_GIO: Any = None
_ROOT_IFACE_INFO: Any = None
_PLAYER_IFACE_INFO: Any = None

_IS_POSIX: bool = os.name == "posix"
_URI_SAFE_CHARS: str = "!$&'()*+,-./:=@~"
_NEG_INF: float = float("-inf")
_DYNAMIC_PLAYER_PROPS: frozenset[str] = frozenset(
    (
        "PlaybackStatus",
        "LoopStatus",
        "Rate",
        "Shuffle",
        "Metadata",
        "Volume",
        "Position",
        "CanGoNext",
        "CanGoPrevious",
        "CanPlay",
        "CanPause",
        "CanSeek",
    )
)
_NO_TRACK_META_KEY: tuple[str] = (MPRIS_NO_TRACK_ID,)

_WHITESPACE_RE = re.compile(r"[\x00-\x1f\x7f]+")

_STATUS_TO_MPRIS: dict[str, str] = {
    "playing": "Playing",
    "paused": "Paused",
    "buffering": "Paused",
}
_REPEAT_STR_TO_LOOP: dict[str, str] = {
    "track": "Track",
    "one": "Track",
    "single": "Track",
    "playlist": "Playlist",
    "all": "Playlist",
    "on": "Playlist",
}
_STATUS_STR_TO_SYMBOL: dict[str, str] = {
    "playing": PlaybackStatus.PLAYING.symbol,
    "paused": PlaybackStatus.PAUSED.symbol,
    "buffering": PlaybackStatus.BUFFERING.symbol,
}


def _load_gi() -> tuple[Any, Any]:
    """Lazily import ``gi.repository.Gio`` and ``GLib`` on first D-Bus use."""
    global Gio, GLib
    gio_mod = Gio
    glib_mod = GLib
    if gio_mod is None or glib_mod is None:
        return None, None
    if gio_mod is not _UNSET and glib_mod is not _UNSET:
        return gio_mod, glib_mod
    with _INIT_LOCK:
        gio_mod = Gio
        glib_mod = GLib
        if gio_mod is None or glib_mod is None:
            return None, None
        if gio_mod is _UNSET or glib_mod is _UNSET:
            try:
                import gi

                gi.require_version("Gio", "2.0")
                gi.require_version("GLib", "2.0")
                from gi.repository import Gio as _Gio, GLib as _GLib
            except Exception:  # pragma: no cover - headless / missing PyGObject fallback
                if Gio is _UNSET:
                    Gio = None
                if GLib is _UNSET:
                    GLib = None
                return None, None
            if Gio is _UNSET:
                Gio = _Gio
            if GLib is _UNSET:
                GLib = _GLib
        return Gio, GLib


def _glib_error_types() -> tuple[type[BaseException], ...]:
    glib_mod = GLib
    if glib_mod is not None and glib_mod is not _UNSET:
        err = getattr(glib_mod, "Error", None)
        if isinstance(err, type) and issubclass(err, BaseException):
            return (err,)
    return ()


def _get_iface_infos() -> tuple[Any, Any]:
    """Lazily parse MPRIS2 introspection XML on first D-Bus registration."""
    global _NODE_INFO, _NODE_INFO_GIO, _ROOT_IFACE_INFO, _PLAYER_IFACE_INFO
    gio_mod, _glib_mod = _load_gi()
    if gio_mod is None:
        raise RuntimeError("Gio is unavailable")
    if _ROOT_IFACE_INFO is not None and _PLAYER_IFACE_INFO is not None and _NODE_INFO_GIO is gio_mod:
        return _ROOT_IFACE_INFO, _PLAYER_IFACE_INFO
    with _INIT_LOCK:
        if (
            _ROOT_IFACE_INFO is None
            or _PLAYER_IFACE_INFO is None
            or _NODE_INFO_GIO is not gio_mod
        ):
            node_info = gio_mod.DBusNodeInfo.new_for_xml(_MPRIS_INTROSPECTION_XML)
            _NODE_INFO = node_info
            _NODE_INFO_GIO = gio_mod
            _ROOT_IFACE_INFO = node_info.lookup_interface(MPRIS_IFACE)
            _PLAYER_IFACE_INFO = node_info.lookup_interface(MPRIS_PLAYER_IFACE)
        return _ROOT_IFACE_INFO, _PLAYER_IFACE_INFO


class _VariantCache:
    """Reusable immutable ``GLib.Variant`` singletons to avoid repeated GI allocations."""

    __slots__ = (
        "true",
        "false",
        "min_rate",
        "max_rate",
        "rate_1",
        "vol_0",
        "vol_1",
        "int64_zero",
        "playback",
        "loop",
        "no_track_id",
        "empty_meta_dict",
        "empty_meta",
        "uri_schemes",
        "mime_types",
    )

    def __init__(self, glib_mod: Any) -> None:
        variant = glib_mod.Variant
        self.true = variant("b", True)
        self.false = variant("b", False)
        self.min_rate = variant("d", MPRIS_MIN_RATE)
        self.max_rate = variant("d", MPRIS_MAX_RATE)
        self.rate_1 = variant("d", 1.0)
        self.vol_0 = variant("d", 0.0)
        self.vol_1 = variant("d", 1.0)
        self.int64_zero = variant("x", 0)
        self.playback = {
            "Playing": variant("s", "Playing"),
            "Paused": variant("s", "Paused"),
            "Stopped": variant("s", "Stopped"),
        }
        self.loop = {
            "None": variant("s", "None"),
            "Track": variant("s", "Track"),
            "Playlist": variant("s", "Playlist"),
        }
        self.no_track_id = variant("o", MPRIS_NO_TRACK_ID)
        self.empty_meta_dict = {"mpris:trackid": self.no_track_id}
        self.empty_meta = variant("a{sv}", self.empty_meta_dict)
        self.uri_schemes = variant("as", list(_SUPPORTED_URI_SCHEMES))
        self.mime_types = variant("as", list(_SUPPORTED_MIME_TYPES))


_VARIANT_CACHE: _VariantCache | None = None
_VARIANT_CACHE_GLIB: Any = None


def _get_variant_cache() -> _VariantCache | None:
    global _VARIANT_CACHE, _VARIANT_CACHE_GLIB
    _gio_mod, glib_mod = _load_gi()
    if glib_mod is None:
        return None
    cache = _VARIANT_CACHE
    if cache is not None and _VARIANT_CACHE_GLIB is glib_mod:
        return cache
    with _INIT_LOCK:
        if _VARIANT_CACHE is None or _VARIANT_CACHE_GLIB is not glib_mod:
            _VARIANT_CACHE = _VariantCache(glib_mod)
            _VARIANT_CACHE_GLIB = glib_mod
        return _VARIANT_CACHE


def _fast_abspath(path: str) -> str:
    if (
        _IS_POSIX
        and path
        and path[0] == "/"
        and "//" not in path
        and "/." not in path
        and not path.endswith("/")
    ):
        return path
    return os.path.abspath(path)


@lru_cache(maxsize=256)
def _abspath_to_file_uri(abs_path: str) -> str | None:
    """Convert an absolute path to a ``file://`` URI matching ``GLib.filename_to_uri``."""
    global _urllib_quote
    if not abs_path or "\x00" in abs_path or (_IS_POSIX and abs_path[0] != "/"):
        return None
    glib_mod = GLib
    if glib_mod is not None and glib_mod is not _UNSET:
        try:
            return glib_mod.filename_to_uri(abs_path, None)
        except _glib_error_types():
            return None
    if _urllib_quote is None:
        from urllib.parse import quote as _quote

        _urllib_quote = _quote
    return "file://" + _urllib_quote(
        abs_path.encode("utf-8", "surrogateescape"),
        safe=_URI_SAFE_CHARS,
    )


@lru_cache(maxsize=256)
def _track_id_for_abspath(abs_path: str) -> str:
    digest = hashlib.sha1(abs_path.encode("utf-8", "surrogateescape")).hexdigest()[:24]
    return f"/org/mpris/MediaPlayer2/mp3play/track/{digest}"


def repeat_to_loop_status(mode: RepeatMode | str) -> str:
    """Convert :class:`RepeatMode` (or string) to MPRIS2 ``LoopStatus``."""
    if isinstance(mode, RepeatMode):
        if mode is RepeatMode.ONE:
            return "Track"
        if mode is RepeatMode.ALL:
            return "Playlist"
        return "None"
    return _REPEAT_STR_TO_LOOP.get(str(mode).strip().lower(), "None")


def loop_status_to_repeat(status: str) -> RepeatMode:
    """Convert MPRIS2 ``LoopStatus`` (``None``/``Track``/``Playlist``) to :class:`RepeatMode`."""
    if status == "None":
        return RepeatMode.OFF
    if status == "Track":
        return RepeatMode.ONE
    if status == "Playlist":
        return RepeatMode.ALL
    raise ValueError(f"Invalid MPRIS LoopStatus: {status!r}")


def playback_status_to_mpris(status: PlaybackStatus | str) -> str:
    """Convert :class:`PlaybackStatus` to MPRIS2 ``PlaybackStatus`` string."""
    if isinstance(status, PlaybackStatus):
        if status is PlaybackStatus.PLAYING:
            return "Playing"
        if status is PlaybackStatus.PAUSED or status is PlaybackStatus.BUFFERING:
            return "Paused"
        return "Stopped"
    return _STATUS_TO_MPRIS.get(str(status).strip().lower(), "Stopped")


def track_id_for_path(path: str | None) -> str:
    """Return a valid MPRIS2 D-Bus object path for ``path`` (or ``NoTrack``)."""
    if not path:
        return MPRIS_NO_TRACK_ID
    return _track_id_for_abspath(_fast_abspath(path))


def _ns_to_us(ns: int | None) -> int:
    if ns is None or isinstance(ns, bool):
        return 0
    val = int(ns) // 1000
    if val < 0:
        return 0
    return min(_INT64_MAX, val)


def _detect_image_ext(data: bytes, mime: str = "") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    m = mime.strip().lower()
    if "png" in m:
        return ".png"
    if "jpeg" in m or "jpg" in m:
        return ".jpg"
    if "webp" in m:
        return ".webp"
    if "gif" in m:
        return ".gif"
    return ".img"


@dataclass(slots=True)
class MprisState:
    """Normalized player state exposed over MPRIS2 properties."""

    status: PlaybackStatus = PlaybackStatus.STOPPED
    track: Track | None = None
    track_id: str | None = None
    title: str = ""
    artist: str = ""
    album: str = ""
    album_artist: str = ""
    genre: str = ""
    track_number: int | None = None
    disc_number: int | None = None
    path: str = ""
    position_ns: int = 0
    duration_ns: int | None = None
    volume: float = 1.0
    rate: float = 1.0
    shuffle: bool = False
    repeat: RepeatMode = RepeatMode.OFF
    cover_bytes: bytes | None = None
    cover_mime: str = ""
    can_go_next: bool = False
    can_go_previous: bool = False
    can_play: bool = False
    can_pause: bool = False
    can_seek: bool = False


@dataclass(slots=True)
class MprisCallbacks:
    """Controller callbacks bound to :class:`MprisService`.

    Timestamp conventions:
      - ``seek_relative(offset_ns: int)`` receives a signed nanosecond delta.
      - ``set_position(position_ns: int)`` receives a non-negative nanosecond position.
      - ``set_loop_status(mode: RepeatMode)`` receives a validated :class:`RepeatMode`.
    """

    play: Callable[[], None] | None = None
    pause: Callable[[], None] | None = None
    play_pause: Callable[[], None] | None = None
    stop: Callable[[], None] | None = None
    next: Callable[[], None] | None = None
    previous: Callable[[], None] | None = None
    seek_relative: Callable[[int], None] | None = None
    set_position: Callable[[int], None] | None = None
    quit: Callable[[], None] | None = None
    get_state: Callable[[], MprisState | PlayerSnapshot | Mapping[str, Any] | None] | None = None
    set_volume: Callable[[float], None] | None = None
    set_shuffle: Callable[[bool], None] | None = None
    set_loop_status: Callable[[RepeatMode], None] | None = None
    set_rate: Callable[[float], None] | None = None


class ArtCache:
    """Bounded temporary directory storing cover art as content-hashed ``file://`` URIs."""

    def __init__(
        self,
        *,
        max_files: int = 16,
        max_bytes: int = 16 * 1024 * 1024,
        base_dir: str | Path | None = None,
    ) -> None:
        self._max_files: int = max(1, int(max_files))
        self._max_bytes: int = max(1024, int(max_bytes))
        self._base_dir: Path | None = Path(base_dir) if base_dir is not None else None
        self._dir: Path | None = None
        # digest -> (path, size, path_str, file_uri)
        self._entries: OrderedDict[str, tuple[Path, int, str, str]] = OrderedDict()
        self._total_bytes: int = 0
        self._closed: bool = False
        self._lock = threading.Lock()
        # Fast-path identity cache for the single most recent immutable ``bytes`` cover.
        self._last_put_bytes: bytes | None = None
        self._last_put_digest: str = ""

    @property
    def directory(self) -> Path | None:
        """Current cache directory path, or ``None`` if not yet created / cleaned up."""
        return self._dir

    @property
    def count(self) -> int:
        """Number of cached art files currently tracked."""
        return len(self._entries)

    @property
    def closed(self) -> bool:
        """``True`` after :meth:`close` has been called."""
        return self._closed

    def _ensure_dir(self) -> Path:
        if self._dir is not None and self._dir.is_dir():
            return self._dir

        prefix = f"mp3play-art-{os.getpid()}-"
        candidates: list[Path | None] = []
        if self._base_dir is not None:
            candidates.append(self._base_dir)
        else:
            runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "").strip()
            if runtime_dir and os.path.isdir(runtime_dir) and os.access(runtime_dir, os.W_OK):
                candidates.append(Path(runtime_dir))
            candidates.append(None)

        last_err: OSError | None = None
        for parent in candidates:
            try:
                if parent is not None:
                    parent.mkdir(parents=True, exist_ok=True)
                    created = Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent)))
                else:
                    created = Path(tempfile.mkdtemp(prefix=prefix))
                try:
                    os.chmod(created, 0o700)
                except OSError:
                    pass
                self._dir = created
                return created
            except OSError as exc:
                last_err = exc
        raise OSError(f"Unable to create MPRIS art cache directory: {last_err}")

    def _evict_oldest(self) -> None:
        if not self._entries:
            return
        old_key, (old_path, old_size, _old_str, _old_uri) = self._entries.popitem(last=False)
        self._total_bytes = max(0, self._total_bytes - old_size)
        if old_key == self._last_put_digest:
            self._last_put_bytes = None
            self._last_put_digest = ""
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _put_with_path(
        self, cover_bytes: bytes | None, mime: str = ""
    ) -> tuple[str | None, str | None]:
        """Internal put returning ``(file_uri, file_path_str)`` for fast existence checks."""
        if self._closed or not cover_bytes:
            return None, None
        is_immutable_bytes = type(cover_bytes) is bytes
        data = cover_bytes if is_immutable_bytes else bytes(cover_bytes)
        size = len(data)
        if not size or size > self._max_bytes:
            return None, None

        with self._lock:
            if self._closed:
                return None, None

            # Fast path: identical immutable bytes object avoids re-hashing large covers.
            if is_immutable_bytes and data is self._last_put_bytes:
                digest = self._last_put_digest
            else:
                digest = hashlib.sha256(data).hexdigest()[:24]

            existing = self._entries.get(digest)
            if existing is not None:
                _existing_path, _sz, path_str, uri = existing
                if os.path.isfile(path_str):
                    self._entries.move_to_end(digest)
                    if is_immutable_bytes:
                        self._last_put_bytes = data
                        self._last_put_digest = digest
                    return uri, path_str
                # Recreate if externally removed
                self._entries.pop(digest, None)
                self._total_bytes = max(0, self._total_bytes - _sz)

            try:
                cache_dir = self._ensure_dir()
                ext = _detect_image_ext(data, mime)
                target = cache_dir / f"{digest}{ext}"
                tmp_path = cache_dir / f".{digest}.tmp"
                tmp_path.write_bytes(data)
                os.replace(tmp_path, target)
            except OSError:
                return None, None

            path_str = str(target)
            uri = _abspath_to_file_uri(_fast_abspath(path_str))
            if not uri:
                return None, None

            self._entries[digest] = (target, size, path_str, uri)
            self._total_bytes += size
            if is_immutable_bytes:
                self._last_put_bytes = data
                self._last_put_digest = digest

            while len(self._entries) > self._max_files or (
                len(self._entries) > 1 and self._total_bytes > self._max_bytes
            ):
                self._evict_oldest()

            return uri, path_str

    def put(self, cover_bytes: bytes | None, mime: str = "") -> str | None:
        """Write ``cover_bytes`` to a content-hashed file and return its ``file://`` URI."""
        uri, _path_str = self._put_with_path(cover_bytes, mime)
        return uri

    def close(self) -> None:
        """Remove all cached art files and delete the temporary directory (idempotent)."""
        with self._lock:
            self._closed = True
            self._entries.clear()
            self._total_bytes = 0
            self._last_put_bytes = None
            self._last_put_digest = ""
            cache_dir = self._dir
            self._dir = None
        if cache_dir is not None:
            shutil.rmtree(cache_dir, ignore_errors=True)


_EMPTY_STATE = MprisState()


def _normalize_state(raw: MprisState | PlayerSnapshot | Mapping[str, Any] | None) -> MprisState:
    if raw is None:
        return MprisState()
    if isinstance(raw, MprisState):
        return raw
    if isinstance(raw, PlayerSnapshot):
        track = raw.track
        dur = raw.duration_ns
        if dur is None and track is not None:
            dur = track.meta.duration_ns
        has_tracks = raw.total_tracks > 0 or track is not None
        vol = 0.0 if raw.audio.muted else float(raw.audio.volume)
        return MprisState(
            status=raw.status,
            track=track,
            path=track.path if track is not None else "",
            title=track.display_title if track is not None else "",
            artist=track.display_artist if track is not None else "",
            album=track.meta.album if track is not None else "",
            album_artist=track.meta.album_artist if track is not None else "",
            genre=track.meta.genre if track is not None else "",
            track_number=track.meta.track_number if track is not None else None,
            disc_number=track.meta.disc_number if track is not None else None,
            position_ns=max(0, int(raw.position_ns)),
            duration_ns=dur,
            volume=max(_MIN_VOLUME, min(_MAX_VOLUME, vol)),
            rate=max(MPRIS_MIN_RATE, min(MPRIS_MAX_RATE, float(raw.audio.speed))),
            shuffle=bool(raw.shuffle),
            repeat=raw.repeat,
            cover_bytes=raw.cover_bytes,
            cover_mime=track.meta.cover_mime if track is not None else "",
            can_go_next=has_tracks,
            can_go_previous=has_tracks,
            can_play=has_tracks,
            can_pause=has_tracks,
            can_seek=track is not None,
        )

    if isinstance(raw, Mapping):
        track = raw.get("track") if isinstance(raw.get("track"), Track) else None
        raw_status = raw.get("status", raw.get("playback_status", PlaybackStatus.STOPPED))
        if isinstance(raw_status, PlaybackStatus):
            status = raw_status
        else:
            st_l = str(raw_status).strip().lower()
            if st_l == "playing":
                status = PlaybackStatus.PLAYING
            elif st_l == "paused":
                status = PlaybackStatus.PAUSED
            elif st_l == "buffering":
                status = PlaybackStatus.BUFFERING
            else:
                status = PlaybackStatus.STOPPED

        path = str(raw.get("path") or (track.path if track is not None else ""))
        title = str(raw.get("title") or (track.display_title if track is not None else ""))
        artist = str(raw.get("artist") or (track.display_artist if track is not None else ""))
        album = str(raw.get("album") or (track.meta.album if track is not None else ""))
        album_artist = str(
            raw.get("album_artist") or (track.meta.album_artist if track is not None else "")
        )
        genre = str(raw.get("genre") or (track.meta.genre if track is not None else ""))
        track_number = raw.get("track_number", track.meta.track_number if track else None)
        disc_number = raw.get("disc_number", track.meta.disc_number if track else None)

        if "position_ns" in raw and raw["position_ns"] is not None:
            pos_ns = max(0, int(raw["position_ns"]))
        elif "position_us" in raw and raw["position_us"] is not None:
            pos_ns = max(0, int(raw["position_us"]) * 1000)
        else:
            pos_ns = 0

        if "duration_ns" in raw:
            dur_ns = None if raw["duration_ns"] is None else max(0, int(raw["duration_ns"]))
        elif "length_us" in raw and raw["length_us"] is not None:
            dur_ns = max(0, int(raw["length_us"]) * 1000)
        elif track is not None:
            dur_ns = track.meta.duration_ns
        else:
            dur_ns = None

        muted = bool(raw.get("muted", False))
        vol = 0.0 if muted else float(raw.get("volume", 1.0))
        rate = float(raw.get("rate", raw.get("speed", 1.0)))

        raw_repeat = raw.get("repeat", raw.get("loop_status", RepeatMode.OFF))
        if isinstance(raw_repeat, RepeatMode):
            repeat = raw_repeat
        else:
            repeat = loop_status_to_repeat(repeat_to_loop_status(str(raw_repeat)))

        has_track = bool(path or title or track is not None)
        return MprisState(
            status=status,
            track=track,
            track_id=str(raw["track_id"]) if raw.get("track_id") else None,
            path=path,
            title=title,
            artist=artist,
            album=album,
            album_artist=album_artist,
            genre=genre,
            track_number=int(track_number) if track_number is not None else None,
            disc_number=int(disc_number) if disc_number is not None else None,
            position_ns=pos_ns,
            duration_ns=dur_ns,
            volume=max(_MIN_VOLUME, min(_MAX_VOLUME, vol)),
            rate=max(MPRIS_MIN_RATE, min(MPRIS_MAX_RATE, rate)),
            shuffle=bool(raw.get("shuffle", False)),
            repeat=repeat,
            cover_bytes=raw.get("cover_bytes"),
            cover_mime=str(raw.get("cover_mime") or (track.meta.cover_mime if track else "")),
            can_go_next=bool(raw.get("can_go_next", has_track)),
            can_go_previous=bool(raw.get("can_go_previous", has_track)),
            can_play=bool(raw.get("can_play", has_track)),
            can_pause=bool(raw.get("can_pause", has_track)),
            can_seek=bool(raw.get("can_seek", has_track)),
        )

    return MprisState()


class MprisService:
    """MPRIS2 D-Bus server exposing ``org.mpris.MediaPlayer2`` and ``.Player``."""

    def __init__(
        self,
        callbacks: MprisCallbacks | None = None,
        *,
        enabled: bool = True,
        identity: str = "mp3play",
        desktop_entry: str = "mp3play",
        bus_name_suffix: str = "mp3play",
        connection: Any = None,
        art_cache: ArtCache | None = None,
        art_max_files: int = 16,
        notify_throttle_ms: float = 50.0,
        seek_throttle_ms: float = 50.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._callbacks: MprisCallbacks = callbacks if callbacks is not None else MprisCallbacks()
        self._identity: str = identity
        self._desktop_entry: str = desktop_entry
        self._primary_bus_name: str = f"org.mpris.MediaPlayer2.{bus_name_suffix}"
        self._fallback_bus_name: str = f"{self._primary_bus_name}.instance{os.getpid()}"
        self._art_cache: ArtCache = (
            art_cache if art_cache is not None else ArtCache(max_files=art_max_files)
        )
        self._notify_throttle_s: float = max(0.0, float(notify_throttle_ms)) / 1000.0
        self._seek_throttle_s: float = max(0.0, float(seek_throttle_ms)) / 1000.0
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic

        self._lock = threading.RLock()
        self._conn: Any = None
        self._reg_ids: list[int] = []
        self._own_id: int = 0
        self._bus_name: str | None = None
        self._name_acquired: bool = False
        self._using_fallback: bool = False
        self._available: bool = False
        self._closed: bool = False

        # Last-emitted raw property values & per-property throttle state.
        self._notify_seq: int = 0
        self._last_emitted_props: dict[str, Any] = {}
        self._last_prop_emit_ts: dict[str, float] = {}
        self._pending_throttled_props: dict[str, float] = {}
        self._prop_timer_id: int = 0

        # Seeked signal throttle state.
        self._last_seek_emit_ts: float = _NEG_INF
        self._pending_seek_us: int | None = None
        self._seek_timer_id: int = 0

        # Cached immutable GLib.Variant objects (cleared on close).
        self._root_props: dict[str, Any] | None = None
        self._cached_vol_val: float | None = None
        self._cached_vol_var: Any = None
        self._cached_rate_val: float | None = None
        self._cached_rate_var: Any = None

        # Metadata & cover-art fast-path cache (cleared on close).
        self._cached_cover_bytes: bytes | None = None
        self._cached_cover_mime: str = ""
        self._cached_art_uri: str | None = None
        self._cached_art_path: str | None = None
        self._cached_full_meta_key: tuple[Any, ...] | None = None
        self._cached_meta_dict: dict[str, Any] | None = None
        self._cached_meta_variant: Any = None

        if not enabled:
            return

        gio_mod, glib_mod = _load_gi()
        if gio_mod is None or glib_mod is None:
            return

        if connection is not None:
            conn = connection
        else:
            try:
                conn = gio_mod.bus_get_sync(gio_mod.BusType.SESSION, None)
            except _glib_error_types():
                return

        if conn is None or conn.is_closed():
            return

        try:
            root_iface_info, player_iface_info = _get_iface_infos()
        except Exception:
            return

        self._conn = conn
        try:
            root_id = conn.register_object_with_closures2(
                MPRIS_OBJECT_PATH,
                root_iface_info,
                self._on_method_call,
                self._on_get_prop,
                self._on_set_prop,
            )
            if root_id:
                self._reg_ids.append(root_id)
            player_id = conn.register_object_with_closures2(
                MPRIS_OBJECT_PATH,
                player_iface_info,
                self._on_method_call,
                self._on_get_prop,
                self._on_set_prop,
            )
            if player_id:
                self._reg_ids.append(player_id)
        except _glib_error_types():
            self._unregister_all()
            self._conn = None
            return

        self._bus_name = self._primary_bus_name
        self._own_id = gio_mod.bus_own_name_on_connection(
            conn,
            self._primary_bus_name,
            gio_mod.BusNameOwnerFlags.NONE,
            self._on_name_acquired,
            self._on_name_lost,
        )
        self._available = True

    def __enter__(self) -> MprisService:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def available(self) -> bool:
        """``True`` when successfully registered on the session D-Bus."""
        return self._available and not self._closed

    @property
    def closed(self) -> bool:
        """``True`` after :meth:`close` has been called."""
        return self._closed

    @property
    def bus_name(self) -> str | None:
        """Requested or owned MPRIS2 well-known bus name, or ``None`` when unavailable."""
        return self._bus_name

    @property
    def name_acquired(self) -> bool:
        """``True`` once D-Bus has confirmed ownership of :attr:`bus_name`."""
        return self._name_acquired

    @property
    def art_cache(self) -> ArtCache:
        """Underlying bounded cover-art temp-file cache."""
        return self._art_cache

    @property
    def callbacks(self) -> MprisCallbacks:
        """Bound controller callbacks."""
        return self._callbacks

    def cache_art(self, cover_bytes: bytes | None, mime: str = "") -> str | None:
        """Store ``cover_bytes`` in the bounded art cache and return a ``file://`` URI."""
        return self._art_cache.put(cover_bytes, mime)

    # ------------------------------------------------------------------
    # Bus ownership callbacks
    # ------------------------------------------------------------------

    def _on_name_acquired(self, _conn: Any, name: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._bus_name = name
            self._name_acquired = True

    def _on_name_lost(self, conn: Any, name: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._name_acquired = False
            if (
                not self._using_fallback
                and name == self._primary_bus_name
                and conn is not None
                and not conn.is_closed()
                and Gio is not None
                and Gio is not _UNSET
            ):
                self._using_fallback = True
                old_id = self._own_id
                self._own_id = 0
                if old_id:
                    try:
                        Gio.bus_unown_name(old_id)
                    except Exception:
                        pass
                self._bus_name = self._fallback_bus_name
                self._own_id = Gio.bus_own_name_on_connection(
                    conn,
                    self._fallback_bus_name,
                    Gio.BusNameOwnerFlags.NONE,
                    self._on_name_acquired,
                    self._on_name_lost,
                )

    # ------------------------------------------------------------------
    # State, Variant caching & Metadata construction
    # ------------------------------------------------------------------

    def _init_root_props(self) -> dict[str, Any]:
        vc = _get_variant_cache()
        if vc is None or GLib is None:
            return {}
        props = {
            "CanQuit": vc.true,
            "Fullscreen": vc.false,
            "CanSetFullscreen": vc.false,
            "CanRaise": vc.false,
            "HasTrackList": vc.false,
            "Identity": GLib.Variant("s", self._identity),
            "DesktopEntry": GLib.Variant("s", self._desktop_entry),
            "SupportedUriSchemes": vc.uri_schemes,
            "SupportedMimeTypes": vc.mime_types,
        }
        self._root_props = props
        return props

    def _volume_variant(self, vol: float, vc: _VariantCache) -> Any:
        if vol == 0.0:
            return vc.vol_0
        if vol == 1.0:
            return vc.vol_1
        if self._cached_vol_val == vol and self._cached_vol_var is not None:
            return self._cached_vol_var
        var = GLib.Variant("d", vol)
        self._cached_vol_val = vol
        self._cached_vol_var = var
        return var

    def _rate_variant(self, rate: float, vc: _VariantCache) -> Any:
        if rate == 1.0:
            return vc.rate_1
        if rate == MPRIS_MIN_RATE:
            return vc.min_rate
        if rate == MPRIS_MAX_RATE:
            return vc.max_rate
        if self._cached_rate_val == rate and self._cached_rate_var is not None:
            return self._cached_rate_var
        var = GLib.Variant("d", rate)
        self._cached_rate_val = rate
        self._cached_rate_var = var
        return var

    def _fetch_raw_state(self) -> MprisState | PlayerSnapshot | Mapping[str, Any]:
        getter = self._callbacks.get_state
        if getter is None:
            return _EMPTY_STATE
        try:
            raw = getter()
        except Exception:
            return _EMPTY_STATE
        if raw is None:
            return _EMPTY_STATE
        return raw

    def _current_state(self) -> MprisState:
        getter = self._callbacks.get_state
        if getter is None:
            return MprisState()
        try:
            raw = getter()
        except Exception:
            return MprisState()
        return _normalize_state(raw)

    def _resolve_track_id(self, state: MprisState) -> str:
        if state.track_id and state.track_id.startswith("/"):
            return state.track_id
        if state.path:
            return track_id_for_path(state.path)
        if state.track is not None and state.track.path:
            return track_id_for_path(state.track.path)
        return MPRIS_NO_TRACK_ID

    def _resolve_art_uri_locked(
        self,
        cover_bytes: bytes | None,
        cover_mime: str,
        *,
        verify_art_file: bool,
    ) -> str | None:
        if not cover_bytes:
            return None
        cache = self._art_cache
        use_fast = isinstance(cache, ArtCache) and "put" not in cache.__dict__
        is_immutable_bytes = type(cover_bytes) is bytes

        if (
            use_fast
            and is_immutable_bytes
            and cover_bytes is self._cached_cover_bytes
            and cover_mime == self._cached_cover_mime
        ):
            if cache.closed:
                self._cached_cover_bytes = None
                self._cached_cover_mime = ""
                self._cached_art_uri = None
                self._cached_art_path = None
                return None
            if not verify_art_file:
                return self._cached_art_uri
            art_path = self._cached_art_path
            if self._cached_art_uri is None or (art_path is not None and os.path.isfile(art_path)):
                return self._cached_art_uri

        if use_fast:
            art_uri, art_path = cache._put_with_path(cover_bytes, cover_mime)
        else:
            art_uri = cache.put(cover_bytes, cover_mime)
            art_path = None

        if use_fast and is_immutable_bytes:
            self._cached_cover_bytes = cover_bytes
            self._cached_cover_mime = cover_mime
            self._cached_art_uri = art_uri
            self._cached_art_path = art_path
        else:
            self._cached_cover_bytes = None
            self._cached_cover_mime = ""
            self._cached_art_uri = None
            self._cached_art_path = None

        return art_uri

    def _extract_meta_key_locked(
        self,
        raw: MprisState | PlayerSnapshot | Mapping[str, Any],
        *,
        verify_art_file: bool,
    ) -> tuple[Any, ...]:
        if isinstance(raw, PlayerSnapshot):
            track = raw.track
            if track is None:
                return _NO_TRACK_META_KEY
            meta = track.meta
            path = track.path
            title = track.display_title
            track_id = track_id_for_path(path) if path else MPRIS_NO_TRACK_ID
            if track_id == MPRIS_NO_TRACK_ID and not title:
                return _NO_TRACK_META_KEY
            dur_ns = raw.duration_ns if raw.duration_ns is not None else meta.duration_ns
            dur_us = (
                _ns_to_us(dur_ns)
                if (dur_ns is not None and not isinstance(dur_ns, bool) and dur_ns >= 0)
                else None
            )
            art_uri = self._resolve_art_uri_locked(
                raw.cover_bytes, meta.cover_mime, verify_art_file=verify_art_file
            )
            abs_path = _fast_abspath(path) if path else ""
            tn = meta.track_number
            tn_val = int(tn) if (tn is not None and not isinstance(tn, bool) and tn > 0) else None
            dn = meta.disc_number
            dn_val = int(dn) if (dn is not None and not isinstance(dn, bool) and dn > 0) else None
            return (
                track_id,
                dur_us,
                art_uri,
                abs_path,
                title,
                track.display_artist,
                meta.album,
                meta.album_artist,
                meta.genre,
                tn_val,
                dn_val,
            )

        state = raw if isinstance(raw, MprisState) else _normalize_state(raw)
        track_id = self._resolve_track_id(state)
        if track_id == MPRIS_NO_TRACK_ID and not state.title:
            return _NO_TRACK_META_KEY
        dur_ns = state.duration_ns
        dur_us = (
            _ns_to_us(dur_ns)
            if (dur_ns is not None and not isinstance(dur_ns, bool) and dur_ns >= 0)
            else None
        )
        art_uri = self._resolve_art_uri_locked(
            state.cover_bytes, state.cover_mime, verify_art_file=verify_art_file
        )
        abs_path = _fast_abspath(state.path) if state.path else ""
        tn = state.track_number
        tn_val = int(tn) if (tn is not None and not isinstance(tn, bool) and tn > 0) else None
        dn = state.disc_number
        dn_val = int(dn) if (dn is not None and not isinstance(dn, bool) and dn > 0) else None
        return (
            track_id,
            dur_us,
            art_uri,
            abs_path,
            state.title,
            state.artist,
            state.album,
            state.album_artist,
            state.genre,
            tn_val,
            dn_val,
        )

    def _ensure_meta_dict_locked(
        self, full_meta_key: tuple[Any, ...], vc: _VariantCache
    ) -> dict[str, Any]:
        if full_meta_key == _NO_TRACK_META_KEY:
            return vc.empty_meta_dict
        if full_meta_key == self._cached_full_meta_key and self._cached_meta_dict is not None:
            return self._cached_meta_dict

        (
            track_id,
            dur_us,
            art_uri,
            abs_path,
            title,
            artist,
            album,
            album_artist,
            genre,
            tn_val,
            dn_val,
        ) = full_meta_key

        variant = GLib.Variant
        meta: dict[str, Any] = {
            "mpris:trackid": vc.no_track_id if track_id == MPRIS_NO_TRACK_ID else variant("o", track_id),
        }
        if dur_us is not None:
            meta["mpris:length"] = vc.int64_zero if dur_us == 0 else variant("x", dur_us)
        if art_uri:
            meta["mpris:artUrl"] = variant("s", art_uri)
        if abs_path:
            file_uri = _abspath_to_file_uri(abs_path)
            if file_uri:
                meta["xesam:url"] = variant("s", file_uri)
        if title:
            meta["xesam:title"] = variant("s", title)
        if artist:
            meta["xesam:artist"] = variant("as", [artist])
        if album:
            meta["xesam:album"] = variant("s", album)
        if album_artist:
            meta["xesam:albumArtist"] = variant("as", [album_artist])
        if genre:
            meta["xesam:genre"] = variant("as", [genre])
        if tn_val is not None:
            meta["xesam:trackNumber"] = variant("i", tn_val)
        if dn_val is not None:
            meta["xesam:discNumber"] = variant("i", dn_val)

        self._cached_full_meta_key = full_meta_key
        self._cached_meta_dict = meta
        self._cached_meta_variant = None
        return meta

    def _ensure_meta_variant_locked(
        self, full_meta_key: tuple[Any, ...], vc: _VariantCache
    ) -> Any:
        if full_meta_key == _NO_TRACK_META_KEY:
            return vc.empty_meta
        if full_meta_key == self._cached_full_meta_key and self._cached_meta_variant is not None:
            return self._cached_meta_variant
        meta_dict = self._ensure_meta_dict_locked(full_meta_key, vc)
        var = GLib.Variant("a{sv}", meta_dict)
        self._cached_meta_variant = var
        return var

    def build_metadata_dict(self, state: MprisState) -> dict[str, Any]:
        """Build an MPRIS2 ``a{sv}`` metadata mapping with strictly typed ``GLib.Variant``s."""
        vc = _get_variant_cache()
        if vc is None:
            return {}
        with self._lock:
            full_meta_key = self._extract_meta_key_locked(state, verify_art_file=True)
            return dict(self._ensure_meta_dict_locked(full_meta_key, vc))

    def _build_player_properties(self, state: MprisState) -> dict[str, Any]:
        vc = _get_variant_cache()
        if vc is None:
            return {}
        with self._lock:
            full_meta_key = self._extract_meta_key_locked(state, verify_art_file=True)
            meta_var = self._ensure_meta_variant_locked(full_meta_key, vc)
            return {
                "PlaybackStatus": vc.playback[playback_status_to_mpris(state.status)],
                "LoopStatus": vc.loop[repeat_to_loop_status(state.repeat)],
                "Rate": self._rate_variant(float(state.rate), vc),
                "Shuffle": vc.true if state.shuffle else vc.false,
                "Metadata": meta_var,
                "Volume": self._volume_variant(float(state.volume), vc),
                "CanGoNext": vc.true if state.can_go_next else vc.false,
                "CanGoPrevious": vc.true if state.can_go_previous else vc.false,
                "CanPlay": vc.true if state.can_play else vc.false,
                "CanPause": vc.true if state.can_pause else vc.false,
                "CanSeek": vc.true if state.can_seek else vc.false,
            }

    # ------------------------------------------------------------------
    # Gio.DBusConnection callbacks (exact register_object_with_closures2 signatures)
    # ------------------------------------------------------------------

    def _on_method_call(
        self,
        _conn: Any,
        _sender: str,
        _path: str,
        iface: str,
        method: str,
        params: Any,
        invocation: Any,
    ) -> None:
        try:
            cb = self._callbacks

            if iface == MPRIS_IFACE:
                if method == "Quit":
                    if cb.quit is not None:
                        cb.quit()
                    invocation.return_value(None)
                    return
                if method == "Raise":
                    invocation.return_value(None)
                    return
                invocation.return_dbus_error(
                    "org.freedesktop.DBus.Error.UnknownMethod",
                    f"Unknown method {iface}.{method}",
                )
                return

            if iface == MPRIS_PLAYER_IFACE:
                if method == "Play":
                    if cb.play is not None:
                        cb.play()
                elif method == "Pause":
                    if cb.pause is not None:
                        cb.pause()
                elif method == "PlayPause":
                    if cb.play_pause is not None:
                        cb.play_pause()
                elif method == "Stop":
                    if cb.stop is not None:
                        cb.stop()
                elif method == "Next":
                    if cb.next is not None:
                        cb.next()
                elif method == "Previous":
                    if cb.previous is not None:
                        cb.previous()
                elif method == "Seek":
                    if params is not None and cb.seek_relative is not None:
                        args = params.unpack()
                        if args:
                            offset_us = int(args[0])
                            cb.seek_relative(offset_us * 1000)
                elif method == "SetPosition":
                    if params is not None and cb.set_position is not None:
                        args = params.unpack()
                        if len(args) >= 2:
                            req_track_id = str(args[0])
                            pos_us = int(args[1])
                            if pos_us >= 0:
                                state = self._current_state()
                                cur_track_id = self._resolve_track_id(state)
                                # MPRIS2 spec: ignore mismatched track id, negative pos, or pos > length
                                if (
                                    req_track_id == cur_track_id
                                    and cur_track_id != MPRIS_NO_TRACK_ID
                                    and (
                                        state.duration_ns is None
                                        or pos_us <= _ns_to_us(state.duration_ns)
                                    )
                                ):
                                    cb.set_position(pos_us * 1000)
                elif method == "OpenUri":
                    pass
                else:
                    invocation.return_dbus_error(
                        "org.freedesktop.DBus.Error.UnknownMethod",
                        f"Unknown method {iface}.{method}",
                    )
                    return

                invocation.return_value(None)
                return

            invocation.return_dbus_error(
                "org.freedesktop.DBus.Error.UnknownInterface",
                f"Unknown interface {iface}",
            )
        except Exception as exc:
            invocation.return_dbus_error(
                "org.freedesktop.DBus.Error.Failed",
                str(exc),
            )

    def _on_get_prop(
        self,
        _conn: Any,
        _sender: str,
        _path: str,
        iface: str,
        prop: str,
    ) -> Any:
        if iface == MPRIS_IFACE:
            root_props = self._root_props
            if root_props is None:
                root_props = self._init_root_props()
            return root_props.get(prop)

        if iface == MPRIS_PLAYER_IFACE:
            vc = _get_variant_cache()
            if vc is None:
                return None

            # Constant properties require zero state snapshots or allocations.
            if prop == "MinimumRate":
                return vc.min_rate
            if prop == "MaximumRate":
                return vc.max_rate
            if prop == "CanControl":
                return vc.true
            if prop not in _DYNAMIC_PLAYER_PROPS:
                return None

            raw = self._fetch_raw_state()

            if prop == "Metadata":
                with self._lock:
                    full_meta_key = self._extract_meta_key_locked(raw, verify_art_file=True)
                    return self._ensure_meta_variant_locked(full_meta_key, vc)

            if isinstance(raw, PlayerSnapshot):
                if prop == "Position":
                    pos_us = _ns_to_us(raw.position_ns)
                    return vc.int64_zero if pos_us == 0 else GLib.Variant("x", pos_us)
                if prop == "PlaybackStatus":
                    return vc.playback[playback_status_to_mpris(raw.status)]
                if prop == "LoopStatus":
                    return vc.loop[repeat_to_loop_status(raw.repeat)]
                if prop == "Rate":
                    rate = float(raw.audio.speed)
                    if rate < MPRIS_MIN_RATE:
                        rate = MPRIS_MIN_RATE
                    elif rate > MPRIS_MAX_RATE:
                        rate = MPRIS_MAX_RATE
                    with self._lock:
                        return self._rate_variant(rate, vc)
                if prop == "Shuffle":
                    return vc.true if raw.shuffle else vc.false
                if prop == "Volume":
                    if raw.audio.muted:
                        return vc.vol_0
                    vol = float(raw.audio.volume)
                    if vol < _MIN_VOLUME:
                        vol = _MIN_VOLUME
                    elif vol > _MAX_VOLUME:
                        vol = _MAX_VOLUME
                    with self._lock:
                        return self._volume_variant(vol, vc)
                if prop == "CanSeek":
                    return vc.true if raw.track is not None else vc.false
                # CanGoNext / CanGoPrevious / CanPlay / CanPause
                has_tracks = raw.total_tracks > 0 or raw.track is not None
                return vc.true if has_tracks else vc.false

            state = raw if isinstance(raw, MprisState) else _normalize_state(raw)
            if prop == "Position":
                pos_us = _ns_to_us(state.position_ns)
                return vc.int64_zero if pos_us == 0 else GLib.Variant("x", pos_us)
            if prop == "PlaybackStatus":
                return vc.playback[playback_status_to_mpris(state.status)]
            if prop == "LoopStatus":
                return vc.loop[repeat_to_loop_status(state.repeat)]
            if prop == "Rate":
                with self._lock:
                    return self._rate_variant(float(state.rate), vc)
            if prop == "Shuffle":
                return vc.true if state.shuffle else vc.false
            if prop == "Volume":
                with self._lock:
                    return self._volume_variant(float(state.volume), vc)
            if prop == "CanGoNext":
                return vc.true if state.can_go_next else vc.false
            if prop == "CanGoPrevious":
                return vc.true if state.can_go_previous else vc.false
            if prop == "CanPlay":
                return vc.true if state.can_play else vc.false
            if prop == "CanPause":
                return vc.true if state.can_pause else vc.false
            if prop == "CanSeek":
                return vc.true if state.can_seek else vc.false
            return None

        return None

    def _on_set_prop(
        self,
        _conn: Any,
        _sender: str,
        _path: str,
        iface: str,
        prop: str,
        value: Any,
    ) -> bool:
        if iface != MPRIS_PLAYER_IFACE:
            return False

        raw = value.unpack()
        cb = self._callbacks

        if prop == "Volume":
            try:
                vol = float(raw)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(vol):
                return False
            clamped = max(_MIN_VOLUME, min(_MAX_VOLUME, vol))
            seq_before = self._notify_seq
            if cb.set_volume is not None:
                cb.set_volume(clamped)
            if self._notify_seq == seq_before:
                self.notify_state_changed()
            return True

        if prop == "Shuffle":
            seq_before = self._notify_seq
            if cb.set_shuffle is not None:
                cb.set_shuffle(bool(raw))
            if self._notify_seq == seq_before:
                self.notify_state_changed()
            return True

        if prop == "LoopStatus":
            try:
                mode = loop_status_to_repeat(str(raw))
            except ValueError:
                return False
            seq_before = self._notify_seq
            if cb.set_loop_status is not None:
                cb.set_loop_status(mode)
            if self._notify_seq == seq_before:
                self.notify_state_changed()
            return True

        if prop == "Rate":
            try:
                rate = float(raw)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(rate) or rate < 0.0:
                return False
            if rate == 0.0:
                seq_before = self._notify_seq
                if cb.pause is not None:
                    cb.pause()
                if self._notify_seq == seq_before:
                    self.notify_state_changed()
                return True
            clamped = max(MPRIS_MIN_RATE, min(MPRIS_MAX_RATE, rate))
            seq_before = self._notify_seq
            if cb.set_rate is not None:
                cb.set_rate(clamped)
            if self._notify_seq == seq_before:
                self.notify_state_changed()
            return True

        return False

    # ------------------------------------------------------------------
    # Throttle timers, signal emission & shutdown
    # ------------------------------------------------------------------

    def _cancel_prop_timer_locked(self) -> None:
        tid = self._prop_timer_id
        if tid:
            self._prop_timer_id = 0
            if GLib is not None and GLib is not _UNSET:
                try:
                    GLib.source_remove(tid)
                except Exception:
                    pass

    def _cancel_seek_timer_locked(self) -> None:
        tid = self._seek_timer_id
        if tid:
            self._seek_timer_id = 0
            if GLib is not None and GLib is not _UNSET:
                try:
                    GLib.source_remove(tid)
                except Exception:
                    pass

    def _schedule_prop_timer_locked(self, delay_ms: int) -> None:
        if self._prop_timer_id or self._closed or GLib is None or GLib is _UNSET:
            return
        try:
            self._prop_timer_id = int(
                GLib.timeout_add(max(1, int(delay_ms)), self._on_prop_throttle_timeout)
            )
        except Exception:
            self._prop_timer_id = 0

    def _schedule_seek_timer_locked(self, delay_ms: int) -> None:
        if self._seek_timer_id or self._closed or GLib is None or GLib is _UNSET:
            return
        try:
            self._seek_timer_id = int(
                GLib.timeout_add(max(1, int(delay_ms)), self._on_seek_throttle_timeout)
            )
        except Exception:
            self._seek_timer_id = 0

    def _flush_pending_props_locked(self) -> bool:
        if self._closed or not self._available or not self._pending_throttled_props:
            self._pending_throttled_props.clear()
            return False
        vc = _get_variant_cache()
        if vc is None:
            self._pending_throttled_props.clear()
            return False

        last = self._last_emitted_props
        changed: dict[str, Any] = {}
        new_emitted: dict[str, float] = {}
        for key, val in self._pending_throttled_props.items():
            prev = last.get(key)
            if prev != val and not (
                isinstance(prev, float) and math.isnan(prev) and math.isnan(val)
            ):
                changed[key] = (
                    self._volume_variant(val, vc) if key == "Volume" else self._rate_variant(val, vc)
                )
                new_emitted[key] = val
        self._pending_throttled_props.clear()

        if not changed:
            return False
        if self.emit_properties_changed(changed, interface=MPRIS_PLAYER_IFACE):
            now = self._clock()
            last.update(new_emitted)
            for key in new_emitted:
                self._last_prop_emit_ts[key] = now
            return True
        return False

    def _on_prop_throttle_timeout(self) -> bool:
        with self._lock:
            self._prop_timer_id = 0
            self._flush_pending_props_locked()
        return False

    def _emit_seeked_now(self, pos_us: int) -> bool:
        conn = self._conn
        if (
            not self.available
            or conn is None
            or conn.is_closed()
            or GLib is None
            or GLib is _UNSET
        ):
            return False
        try:
            conn.emit_signal(
                None,
                MPRIS_OBJECT_PATH,
                MPRIS_PLAYER_IFACE,
                "Seeked",
                GLib.Variant("(x)", (pos_us,)),
            )
            return True
        except _glib_error_types():
            return False

    def _flush_pending_seek_locked(self) -> bool:
        if self._closed or not self._available or self._pending_seek_us is None:
            self._pending_seek_us = None
            return False
        pos_us = self._pending_seek_us
        self._pending_seek_us = None
        if self._emit_seeked_now(pos_us):
            self._last_seek_emit_ts = self._clock()
            return True
        return False

    def _on_seek_throttle_timeout(self) -> bool:
        with self._lock:
            self._seek_timer_id = 0
            self._flush_pending_seek_locked()
        return False

    def flush(self) -> bool:
        """Immediately emit any coalesced throttled property or seek signals."""
        if not self.available:
            return False
        with self._lock:
            if self._closed:
                return False
            self._cancel_prop_timer_locked()
            self._cancel_seek_timer_locked()
            emitted_props = self._flush_pending_props_locked()
            emitted_seek = self._flush_pending_seek_locked()
            return emitted_props or emitted_seek

    def emit_properties_changed(
        self,
        changed: Mapping[str, Any],
        invalidated: Sequence[str] = (),
        *,
        interface: str = MPRIS_PLAYER_IFACE,
    ) -> bool:
        """Emit ``org.freedesktop.DBus.Properties.PropertiesChanged``."""
        conn = self._conn
        if (
            not self.available
            or conn is None
            or conn.is_closed()
            or GLib is None
            or GLib is _UNSET
        ):
            return False
        if not changed and not invalidated:
            return False
        changed_dict = changed if type(changed) is dict else dict(changed)
        invalidated_list = (
            invalidated
            if type(invalidated) is list
            else ([] if not invalidated else list(invalidated))
        )
        try:
            conn.emit_signal(
                None,
                MPRIS_OBJECT_PATH,
                PROPERTIES_IFACE,
                "PropertiesChanged",
                GLib.Variant(
                    "(sa{sv}as)",
                    (interface, changed_dict, invalidated_list),
                ),
            )
            return True
        except _glib_error_types():
            return False

    def notify_state_changed(
        self,
        state: MprisState | PlayerSnapshot | Mapping[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Diff current player properties against the last broadcast and emit changes.

        Unchanged states emit zero D-Bus traffic and skip ``GLib.Variant`` / metadata
        reconstruction. Rapid bursts affecting only ``Volume`` or ``Rate`` are
        leading+trailing-edge throttled; discrete state or metadata changes emit
        immediately and flush any pending throttled properties in the same signal.
        """
        if not self.available:
            return False
        self._notify_seq += 1
        vc = _get_variant_cache()
        if vc is None:
            return False

        raw = state if state is not None else self._fetch_raw_state()

        # Extract scalar fields without allocating an intermediate MprisState for PlayerSnapshot.
        if isinstance(raw, PlayerSnapshot):
            track = raw.track
            audio = raw.audio
            status_str = playback_status_to_mpris(raw.status)
            loop_str = repeat_to_loop_status(raw.repeat)
            rate = float(audio.speed)
            if rate < MPRIS_MIN_RATE:
                rate = MPRIS_MIN_RATE
            elif rate > MPRIS_MAX_RATE:
                rate = MPRIS_MAX_RATE
            shuffle = bool(raw.shuffle)
            if audio.muted:
                volume = 0.0
            else:
                volume = float(audio.volume)
                if volume < _MIN_VOLUME:
                    volume = _MIN_VOLUME
                elif volume > _MAX_VOLUME:
                    volume = _MAX_VOLUME
            has_tracks = raw.total_tracks > 0 or track is not None
            can_go_next = has_tracks
            can_go_previous = has_tracks
            can_play = has_tracks
            can_pause = has_tracks
            can_seek = track is not None
            meta_src: MprisState | PlayerSnapshot = raw
        else:
            norm = raw if isinstance(raw, MprisState) else _normalize_state(raw)
            status_str = playback_status_to_mpris(norm.status)
            loop_str = repeat_to_loop_status(norm.repeat)
            rate = float(norm.rate)
            shuffle = bool(norm.shuffle)
            volume = float(norm.volume)
            can_go_next = bool(norm.can_go_next)
            can_go_previous = bool(norm.can_go_previous)
            can_play = bool(norm.can_play)
            can_pause = bool(norm.can_pause)
            can_seek = bool(norm.can_seek)
            meta_src = norm

        with self._lock:
            if self._closed or not self._available:
                return False

            full_meta_key = self._extract_meta_key_locked(meta_src, verify_art_file=force)
            last = self._last_emitted_props

            if force:
                self._cancel_prop_timer_locked()
                self._pending_throttled_props.clear()
                meta_var = self._ensure_meta_variant_locked(full_meta_key, vc)
                changed: dict[str, Any] = {
                    "PlaybackStatus": vc.playback[status_str],
                    "LoopStatus": vc.loop[loop_str],
                    "Rate": self._rate_variant(rate, vc),
                    "Shuffle": vc.true if shuffle else vc.false,
                    "Metadata": meta_var,
                    "Volume": self._volume_variant(volume, vc),
                    "CanGoNext": vc.true if can_go_next else vc.false,
                    "CanGoPrevious": vc.true if can_go_previous else vc.false,
                    "CanPlay": vc.true if can_play else vc.false,
                    "CanPause": vc.true if can_pause else vc.false,
                    "CanSeek": vc.true if can_seek else vc.false,
                }
                if self.emit_properties_changed(changed, interface=MPRIS_PLAYER_IFACE):
                    now = self._clock()
                    last["PlaybackStatus"] = status_str
                    last["LoopStatus"] = loop_str
                    last["Rate"] = rate
                    last["Shuffle"] = shuffle
                    last["Metadata"] = full_meta_key
                    last["Volume"] = volume
                    last["CanGoNext"] = can_go_next
                    last["CanGoPrevious"] = can_go_previous
                    last["CanPlay"] = can_play
                    last["CanPause"] = can_pause
                    last["CanSeek"] = can_seek
                    self._last_prop_emit_ts["Volume"] = now
                    self._last_prop_emit_ts["Rate"] = now
                    return True
                return False

            changed = {}
            new_emitted: dict[str, Any] = {}
            discrete_changed = False

            if last.get("PlaybackStatus") != status_str:
                changed["PlaybackStatus"] = vc.playback[status_str]
                new_emitted["PlaybackStatus"] = status_str
                discrete_changed = True
            if last.get("LoopStatus") != loop_str:
                changed["LoopStatus"] = vc.loop[loop_str]
                new_emitted["LoopStatus"] = loop_str
                discrete_changed = True
            if last.get("Shuffle") != shuffle:
                changed["Shuffle"] = vc.true if shuffle else vc.false
                new_emitted["Shuffle"] = shuffle
                discrete_changed = True
            if last.get("CanGoNext") != can_go_next:
                changed["CanGoNext"] = vc.true if can_go_next else vc.false
                new_emitted["CanGoNext"] = can_go_next
                discrete_changed = True
            if last.get("CanGoPrevious") != can_go_previous:
                changed["CanGoPrevious"] = vc.true if can_go_previous else vc.false
                new_emitted["CanGoPrevious"] = can_go_previous
                discrete_changed = True
            if last.get("CanPlay") != can_play:
                changed["CanPlay"] = vc.true if can_play else vc.false
                new_emitted["CanPlay"] = can_play
                discrete_changed = True
            if last.get("CanPause") != can_pause:
                changed["CanPause"] = vc.true if can_pause else vc.false
                new_emitted["CanPause"] = can_pause
                discrete_changed = True
            if last.get("CanSeek") != can_seek:
                changed["CanSeek"] = vc.true if can_seek else vc.false
                new_emitted["CanSeek"] = can_seek
                discrete_changed = True
            if last.get("Metadata") != full_meta_key:
                changed["Metadata"] = self._ensure_meta_variant_locked(full_meta_key, vc)
                new_emitted["Metadata"] = full_meta_key
                discrete_changed = True

            prev_vol = last.get("Volume")
            vol_changed = prev_vol != volume and not (
                isinstance(prev_vol, float) and math.isnan(prev_vol) and math.isnan(volume)
            )
            prev_rate = last.get("Rate")
            rate_changed = prev_rate != rate and not (
                isinstance(prev_rate, float) and math.isnan(prev_rate) and math.isnan(rate)
            )

            if not discrete_changed and not vol_changed and not rate_changed:
                if self._pending_throttled_props:
                    self._pending_throttled_props.clear()
                    self._cancel_prop_timer_locked()
                return False

            throttled_emitted: list[str] = []
            if discrete_changed:
                self._cancel_prop_timer_locked()
                self._pending_throttled_props.clear()
                if vol_changed:
                    changed["Volume"] = self._volume_variant(volume, vc)
                    new_emitted["Volume"] = volume
                    throttled_emitted.append("Volume")
                if rate_changed:
                    changed["Rate"] = self._rate_variant(rate, vc)
                    new_emitted["Rate"] = rate
                    throttled_emitted.append("Rate")
                now = self._clock() if throttled_emitted else 0.0
            else:
                if not vol_changed:
                    self._pending_throttled_props.pop("Volume", None)
                if not rate_changed:
                    self._pending_throttled_props.pop("Rate", None)

                now = self._clock()
                throttle_s = self._notify_throttle_s
                min_rem_s: float | None = None

                if vol_changed:
                    elapsed = now - self._last_prop_emit_ts.get("Volume", _NEG_INF)
                    if throttle_s <= 0.0 or elapsed >= throttle_s:
                        changed["Volume"] = self._volume_variant(volume, vc)
                        new_emitted["Volume"] = volume
                        self._pending_throttled_props.pop("Volume", None)
                        throttled_emitted.append("Volume")
                    else:
                        self._pending_throttled_props["Volume"] = volume
                        min_rem_s = throttle_s - elapsed

                if rate_changed:
                    elapsed = now - self._last_prop_emit_ts.get("Rate", _NEG_INF)
                    if throttle_s <= 0.0 or elapsed >= throttle_s:
                        changed["Rate"] = self._rate_variant(rate, vc)
                        new_emitted["Rate"] = rate
                        self._pending_throttled_props.pop("Rate", None)
                        throttled_emitted.append("Rate")
                    else:
                        self._pending_throttled_props["Rate"] = rate
                        rem = throttle_s - elapsed
                        min_rem_s = rem if min_rem_s is None else min(min_rem_s, rem)

                # Piggyback any other pending throttled property onto an outgoing signal.
                if changed and self._pending_throttled_props:
                    for pk, pv in self._pending_throttled_props.items():
                        if last.get(pk) != pv:
                            changed[pk] = (
                                self._volume_variant(pv, vc)
                                if pk == "Volume"
                                else self._rate_variant(pv, vc)
                            )
                            new_emitted[pk] = pv
                            throttled_emitted.append(pk)
                    self._pending_throttled_props.clear()
                    self._cancel_prop_timer_locked()
                    min_rem_s = None

                if not self._pending_throttled_props:
                    self._cancel_prop_timer_locked()
                elif self._prop_timer_id == 0 and min_rem_s is not None:
                    self._schedule_prop_timer_locked(max(1, int(math.ceil(min_rem_s * 1000.0))))

                if not changed:
                    return False

            if self.emit_properties_changed(changed, interface=MPRIS_PLAYER_IFACE):
                last.update(new_emitted)
                for key in throttled_emitted:
                    self._last_prop_emit_ts[key] = now
                return True
            return False

    def emit_seeked(self, position_ns: int, *, force: bool = False) -> bool:
        """Emit ``org.mpris.MediaPlayer2.Player.Seeked`` with ``position_ns`` in µs.

        Rapid seek bursts are leading+trailing-edge throttled unless ``force=True``.
        """
        if not self.available or self._conn is None or self._conn.is_closed():
            return False
        pos_us = _ns_to_us(position_ns)
        with self._lock:
            if self._closed or not self._available:
                return False
            now = self._clock()
            throttle_s = self._seek_throttle_s
            if not force and throttle_s > 0.0:
                elapsed = now - self._last_seek_emit_ts
                if elapsed < throttle_s:
                    self._pending_seek_us = pos_us
                    if self._seek_timer_id == 0:
                        rem_ms = max(1, int(math.ceil((throttle_s - elapsed) * 1000.0)))
                        self._schedule_seek_timer_locked(rem_ms)
                    return False

            self._cancel_seek_timer_locked()
            self._pending_seek_us = None
            if self._emit_seeked_now(pos_us):
                self._last_seek_emit_ts = now
                return True
            return False

    def _unregister_all(self) -> None:
        conn = self._conn
        reg_ids = self._reg_ids
        self._reg_ids = []
        if conn is not None and not conn.is_closed():
            for reg_id in reg_ids:
                if reg_id:
                    try:
                        conn.unregister_object(reg_id)
                    except Exception:
                        pass

    def close(self) -> None:
        """Unregister D-Bus interfaces, cancel timers, release bus name, and clean up art."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._available = False
            self._name_acquired = False

            self._cancel_prop_timer_locked()
            self._cancel_seek_timer_locked()
            self._pending_throttled_props.clear()
            self._pending_seek_us = None

            self._unregister_all()

            own_id = self._own_id
            self._own_id = 0
            if own_id and Gio is not None and Gio is not _UNSET:
                try:
                    Gio.bus_unown_name(own_id)
                except Exception:
                    pass

            self._conn = None
            self._last_emitted_props.clear()
            self._last_prop_emit_ts.clear()
            self._root_props = None
            self._cached_vol_val = None
            self._cached_vol_var = None
            self._cached_rate_val = None
            self._cached_rate_var = None
            self._cached_cover_bytes = None
            self._cached_cover_mime = ""
            self._cached_art_uri = None
            self._cached_art_path = None
            self._cached_full_meta_key = None
            self._cached_meta_dict = None
            self._cached_meta_variant = None

        self._art_cache.close()


class ProcessTitleUpdater:
    """Updates the OS process title via ``setproctitle`` and restores it on :meth:`close`."""

    def __init__(
        self,
        *,
        app_name: str = "mp3play",
        enabled: bool = True,
        max_length: int = 160,
        backend: Any = _UNSET,
    ) -> None:
        self._app_name: str = app_name.strip() or "mp3play"
        self._max_length: int = max(16, int(max_length))
        if backend is _UNSET:
            global _setproctitle
            if _setproctitle is _UNSET:
                try:
                    import setproctitle as _spt

                    _setproctitle = _spt
                except ImportError:  # pragma: no cover - optional runtime dep
                    _setproctitle = None
            self._backend: Any = _setproctitle
        else:
            self._backend = backend
        self._enabled: bool = bool(enabled) and (
            self._backend is not None
            and hasattr(self._backend, "setproctitle")
            and hasattr(self._backend, "getproctitle")
        )
        self._original_title: str | None = None
        self._current_title: str | None = None
        self._closed: bool = False
        self._last_title_key: tuple[str, str, str] | None = None
        self._last_formatted_title: str | None = None

        if self._enabled:
            try:
                self._original_title = str(self._backend.getproctitle())
                self._current_title = self._original_title
            except Exception:
                self._enabled = False

    def __enter__(self) -> ProcessTitleUpdater:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def available(self) -> bool:
        """``True`` when ``setproctitle`` is enabled and operational."""
        return self._enabled and not self._closed

    @property
    def original_title(self) -> str | None:
        """Original OS process title captured at initialization."""
        return self._original_title

    @property
    def current_title(self) -> str | None:
        """Most recently applied OS process title."""
        return self._current_title

    @staticmethod
    def _status_symbol(status: PlaybackStatus | str) -> str:
        if isinstance(status, PlaybackStatus):
            return status.symbol
        return _STATUS_STR_TO_SYMBOL.get(
            str(status).strip().lower(), PlaybackStatus.STOPPED.symbol
        )

    def format_title(
        self,
        status: PlaybackStatus | str,
        artist: str = "",
        title: str = "",
        *,
        track: Track | None = None,
    ) -> str:
        """Format a compact process title such as ``mp3play: ▶ Artist - Title``."""
        symbol = self._status_symbol(status)

        if track is not None:
            if not artist:
                artist = track.display_artist
            if not title:
                title = track.display_title

        key = (symbol, artist, title)
        if key == self._last_title_key and self._last_formatted_title is not None:
            return self._last_formatted_title

        clean_artist = _WHITESPACE_RE.sub(" ", artist).strip() if artist else ""
        clean_title = _WHITESPACE_RE.sub(" ", title).strip() if title else ""

        if clean_artist and clean_title:
            raw = f"{self._app_name}: {symbol} {clean_artist} - {clean_title}"
        elif clean_title:
            raw = f"{self._app_name}: {symbol} {clean_title}"
        else:
            raw = f"{self._app_name}: {symbol}"

        if len(raw) > self._max_length:
            formatted = raw[: self._max_length - 1].rstrip() + "…"
        else:
            formatted = raw

        self._last_title_key = key
        self._last_formatted_title = formatted
        return formatted

    def update(
        self,
        status: PlaybackStatus | str,
        artist: str = "",
        title: str = "",
        *,
        track: Track | None = None,
    ) -> str:
        """Format and apply the OS process title (no-op if disabled or unchanged)."""
        formatted = self.format_title(status, artist, title, track=track)
        if not self.available:
            return formatted
        if formatted == self._current_title:
            return formatted
        try:
            self._backend.setproctitle(formatted)
            self._current_title = formatted
        except Exception:
            pass
        return formatted

    def update_from_snapshot(self, snapshot: PlayerSnapshot) -> str:
        """Update the OS process title directly from a :class:`PlayerSnapshot`."""
        return self.update(snapshot.status, track=snapshot.track)

    def restore(self) -> None:
        """Restore the original process title if it was changed."""
        if not self._enabled or self._original_title is None:
            return
        if self._current_title == self._original_title:
            return
        try:
            self._backend.setproctitle(self._original_title)
            self._current_title = self._original_title
        except Exception:
            pass

    def close(self) -> None:
        """Restore the original process title and disable further updates (idempotent)."""
        if self._closed:
            return
        self.restore()
        self._last_title_key = None
        self._last_formatted_title = None
        self._closed = True
