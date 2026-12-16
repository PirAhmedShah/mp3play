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
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

try:
    import setproctitle as _setproctitle
except ImportError:  # pragma: no cover - optional runtime dep
    _setproctitle = None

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

_NODE_INFO: Gio.DBusNodeInfo = Gio.DBusNodeInfo.new_for_xml(_MPRIS_INTROSPECTION_XML)
_ROOT_IFACE_INFO: Gio.DBusInterfaceInfo = _NODE_INFO.lookup_interface(MPRIS_IFACE)
_PLAYER_IFACE_INFO: Gio.DBusInterfaceInfo = _NODE_INFO.lookup_interface(MPRIS_PLAYER_IFACE)

_WHITESPACE_RE = re.compile(r"[\x00-\x1f\x7f]+")
_UNSET = object()


def repeat_to_loop_status(mode: RepeatMode | str) -> str:
    """Convert :class:`RepeatMode` (or string) to MPRIS2 ``LoopStatus``."""
    if isinstance(mode, RepeatMode):
        if mode is RepeatMode.ONE:
            return "Track"
        if mode is RepeatMode.ALL:
            return "Playlist"
        return "None"
    norm = str(mode).strip().lower()
    if norm in ("track", "one", "single"):
        return "Track"
    if norm in ("playlist", "all", "on"):
        return "Playlist"
    return "None"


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
        if status in (PlaybackStatus.PAUSED, PlaybackStatus.BUFFERING):
            return "Paused"
        return "Stopped"
    norm = str(status).strip().lower()
    if norm == "playing":
        return "Playing"
    if norm in ("paused", "buffering"):
        return "Paused"
    return "Stopped"


def track_id_for_path(path: str | None) -> str:
    """Return a valid MPRIS2 D-Bus object path for ``path`` (or ``NoTrack``)."""
    if not path:
        return MPRIS_NO_TRACK_ID
    digest = hashlib.sha1(os.path.abspath(path).encode("utf-8", "surrogateescape")).hexdigest()[:24]
    return f"/org/mpris/MediaPlayer2/mp3play/track/{digest}"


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
        self._entries: OrderedDict[str, tuple[Path, int]] = OrderedDict()
        self._total_bytes: int = 0
        self._closed: bool = False

    @property
    def directory(self) -> Path | None:
        """Current cache directory path, or ``None`` if not yet created / cleaned up."""
        return self._dir

    @property
    def count(self) -> int:
        """Number of cached art files currently tracked."""
        return len(self._entries)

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
        _key, (old_path, old_size) = self._entries.popitem(last=False)
        self._total_bytes = max(0, self._total_bytes - old_size)
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass

    def put(self, cover_bytes: bytes | None, mime: str = "") -> str | None:
        """Write ``cover_bytes`` to a content-hashed file and return its ``file://`` URI."""
        if self._closed or not cover_bytes:
            return None
        data = bytes(cover_bytes)
        if not data or len(data) > self._max_bytes:
            return None

        digest = hashlib.sha256(data).hexdigest()[:24]
        existing = self._entries.get(digest)
        if existing is not None:
            existing_path, _sz = existing
            if existing_path.is_file():
                self._entries.move_to_end(digest)
                return GLib.filename_to_uri(str(existing_path), None)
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
            return None

        size = len(data)
        self._entries[digest] = (target, size)
        self._total_bytes += size

        while len(self._entries) > self._max_files or (
            len(self._entries) > 1 and self._total_bytes > self._max_bytes
        ):
            self._evict_oldest()

        return GLib.filename_to_uri(str(target), None)

    def close(self) -> None:
        """Remove all cached art files and delete the temporary directory (idempotent)."""
        self._closed = True
        self._entries.clear()
        self._total_bytes = 0
        cache_dir = self._dir
        self._dir = None
        if cache_dir is not None:
            shutil.rmtree(cache_dir, ignore_errors=True)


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
        connection: Gio.DBusConnection | None = None,
        art_cache: ArtCache | None = None,
        art_max_files: int = 16,
    ) -> None:
        self._callbacks: MprisCallbacks = callbacks if callbacks is not None else MprisCallbacks()
        self._identity: str = identity
        self._desktop_entry: str = desktop_entry
        self._primary_bus_name: str = f"org.mpris.MediaPlayer2.{bus_name_suffix}"
        self._fallback_bus_name: str = f"{self._primary_bus_name}.instance{os.getpid()}"
        self._art_cache: ArtCache = (
            art_cache if art_cache is not None else ArtCache(max_files=art_max_files)
        )

        self._conn: Gio.DBusConnection | None = None
        self._reg_ids: list[int] = []
        self._own_id: int = 0
        self._bus_name: str | None = None
        self._name_acquired: bool = False
        self._using_fallback: bool = False
        self._available: bool = False
        self._closed: bool = False
        self._last_emitted_props: dict[str, Any] = {}

        if not enabled:
            return

        if connection is not None:
            conn = connection
        else:
            try:
                conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            except GLib.Error:
                return

        if conn is None or conn.is_closed():
            return

        self._conn = conn
        try:
            root_id = conn.register_object_with_closures2(
                MPRIS_OBJECT_PATH,
                _ROOT_IFACE_INFO,
                self._on_method_call,
                self._on_get_prop,
                self._on_set_prop,
            )
            player_id = conn.register_object_with_closures2(
                MPRIS_OBJECT_PATH,
                _PLAYER_IFACE_INFO,
                self._on_method_call,
                self._on_get_prop,
                self._on_set_prop,
            )
        except GLib.Error:
            self._unregister_all()
            self._conn = None
            return

        self._reg_ids = [root_id, player_id]
        self._bus_name = self._primary_bus_name
        self._own_id = Gio.bus_own_name_on_connection(
            conn,
            self._primary_bus_name,
            Gio.BusNameOwnerFlags.NONE,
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

    def _on_name_acquired(self, _conn: Gio.DBusConnection, name: str) -> None:
        if self._closed:
            return
        self._bus_name = name
        self._name_acquired = True

    def _on_name_lost(self, conn: Gio.DBusConnection | None, name: str) -> None:
        if self._closed:
            return
        self._name_acquired = False
        if (
            not self._using_fallback
            and name == self._primary_bus_name
            and conn is not None
            and not conn.is_closed()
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
    # State & Metadata construction
    # ------------------------------------------------------------------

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

    def build_metadata_dict(self, state: MprisState) -> dict[str, GLib.Variant]:
        """Build an MPRIS2 ``a{sv}`` metadata mapping with strictly typed ``GLib.Variant``s."""
        track_id = self._resolve_track_id(state)
        meta: dict[str, GLib.Variant] = {
            "mpris:trackid": GLib.Variant("o", track_id),
        }
        if track_id == MPRIS_NO_TRACK_ID and not state.title:
            return meta

        if state.duration_ns is not None and state.duration_ns >= 0:
            meta["mpris:length"] = GLib.Variant("x", _ns_to_us(state.duration_ns))

        if state.cover_bytes:
            art_uri = self._art_cache.put(state.cover_bytes, state.cover_mime)
            if art_uri:
                meta["mpris:artUrl"] = GLib.Variant("s", art_uri)

        if state.path:
            try:
                abs_path = os.path.abspath(state.path)
                meta["xesam:url"] = GLib.Variant("s", GLib.filename_to_uri(abs_path, None))
            except GLib.Error:
                pass

        if state.title:
            meta["xesam:title"] = GLib.Variant("s", state.title)
        if state.artist:
            meta["xesam:artist"] = GLib.Variant("as", [state.artist])
        if state.album:
            meta["xesam:album"] = GLib.Variant("s", state.album)
        if state.album_artist:
            meta["xesam:albumArtist"] = GLib.Variant("as", [state.album_artist])
        if state.genre:
            meta["xesam:genre"] = GLib.Variant("as", [state.genre])
        if state.track_number is not None and state.track_number > 0:
            meta["xesam:trackNumber"] = GLib.Variant("i", int(state.track_number))
        if state.disc_number is not None and state.disc_number > 0:
            meta["xesam:discNumber"] = GLib.Variant("i", int(state.disc_number))

        return meta

    def _build_player_properties(self, state: MprisState) -> dict[str, GLib.Variant]:
        return {
            "PlaybackStatus": GLib.Variant("s", playback_status_to_mpris(state.status)),
            "LoopStatus": GLib.Variant("s", repeat_to_loop_status(state.repeat)),
            "Rate": GLib.Variant("d", float(state.rate)),
            "Shuffle": GLib.Variant("b", bool(state.shuffle)),
            "Metadata": GLib.Variant("a{sv}", self.build_metadata_dict(state)),
            "Volume": GLib.Variant("d", float(state.volume)),
            "CanGoNext": GLib.Variant("b", bool(state.can_go_next)),
            "CanGoPrevious": GLib.Variant("b", bool(state.can_go_previous)),
            "CanPlay": GLib.Variant("b", bool(state.can_play)),
            "CanPause": GLib.Variant("b", bool(state.can_pause)),
            "CanSeek": GLib.Variant("b", bool(state.can_seek)),
        }

    # ------------------------------------------------------------------
    # Gio.DBusConnection callbacks (exact register_object_with_closures2 signatures)
    # ------------------------------------------------------------------

    def _on_method_call(
        self,
        _conn: Gio.DBusConnection,
        _sender: str,
        _path: str,
        iface: str,
        method: str,
        params: GLib.Variant,
        invocation: Gio.DBusMethodInvocation,
    ) -> None:
        try:
            args = params.unpack() if params is not None else ()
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
                    if args and cb.seek_relative is not None:
                        offset_us = int(args[0])
                        cb.seek_relative(offset_us * 1000)
                elif method == "SetPosition":
                    if len(args) >= 2 and cb.set_position is not None:
                        req_track_id = str(args[0])
                        pos_us = int(args[1])
                        state = self._current_state()
                        cur_track_id = self._resolve_track_id(state)
                        # MPRIS2 spec: ignore mismatched track id, negative pos, or pos > length
                        if (
                            req_track_id == cur_track_id
                            and cur_track_id != MPRIS_NO_TRACK_ID
                            and pos_us >= 0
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
        _conn: Gio.DBusConnection,
        _sender: str,
        _path: str,
        iface: str,
        prop: str,
    ) -> GLib.Variant | None:
        if iface == MPRIS_IFACE:
            if prop == "CanQuit":
                return GLib.Variant("b", True)
            if prop == "Fullscreen":
                return GLib.Variant("b", False)
            if prop == "CanSetFullscreen":
                return GLib.Variant("b", False)
            if prop == "CanRaise":
                return GLib.Variant("b", False)
            if prop == "HasTrackList":
                return GLib.Variant("b", False)
            if prop == "Identity":
                return GLib.Variant("s", self._identity)
            if prop == "DesktopEntry":
                return GLib.Variant("s", self._desktop_entry)
            if prop == "SupportedUriSchemes":
                return GLib.Variant("as", list(_SUPPORTED_URI_SCHEMES))
            if prop == "SupportedMimeTypes":
                return GLib.Variant("as", list(_SUPPORTED_MIME_TYPES))
            return None

        if iface == MPRIS_PLAYER_IFACE:
            state = self._current_state()
            if prop == "PlaybackStatus":
                return GLib.Variant("s", playback_status_to_mpris(state.status))
            if prop == "LoopStatus":
                return GLib.Variant("s", repeat_to_loop_status(state.repeat))
            if prop == "Rate":
                return GLib.Variant("d", float(state.rate))
            if prop == "Shuffle":
                return GLib.Variant("b", bool(state.shuffle))
            if prop == "Metadata":
                return GLib.Variant("a{sv}", self.build_metadata_dict(state))
            if prop == "Volume":
                return GLib.Variant("d", float(state.volume))
            if prop == "Position":
                return GLib.Variant("x", _ns_to_us(state.position_ns))
            if prop == "MinimumRate":
                return GLib.Variant("d", MPRIS_MIN_RATE)
            if prop == "MaximumRate":
                return GLib.Variant("d", MPRIS_MAX_RATE)
            if prop == "CanGoNext":
                return GLib.Variant("b", bool(state.can_go_next))
            if prop == "CanGoPrevious":
                return GLib.Variant("b", bool(state.can_go_previous))
            if prop == "CanPlay":
                return GLib.Variant("b", bool(state.can_play))
            if prop == "CanPause":
                return GLib.Variant("b", bool(state.can_pause))
            if prop == "CanSeek":
                return GLib.Variant("b", bool(state.can_seek))
            if prop == "CanControl":
                return GLib.Variant("b", True)
            return None

        return None

    def _on_set_prop(
        self,
        _conn: Gio.DBusConnection,
        _sender: str,
        _path: str,
        iface: str,
        prop: str,
        value: GLib.Variant,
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
            if cb.set_volume is not None:
                cb.set_volume(clamped)
            self.notify_state_changed()
            return True

        if prop == "Shuffle":
            if cb.set_shuffle is not None:
                cb.set_shuffle(bool(raw))
            self.notify_state_changed()
            return True

        if prop == "LoopStatus":
            try:
                mode = loop_status_to_repeat(str(raw))
            except ValueError:
                return False
            if cb.set_loop_status is not None:
                cb.set_loop_status(mode)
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
                if cb.pause is not None:
                    cb.pause()
                self.notify_state_changed()
                return True
            clamped = max(MPRIS_MIN_RATE, min(MPRIS_MAX_RATE, rate))
            if cb.set_rate is not None:
                cb.set_rate(clamped)
            self.notify_state_changed()
            return True

        return False

    # ------------------------------------------------------------------
    # Signal emission & shutdown
    # ------------------------------------------------------------------

    def emit_properties_changed(
        self,
        changed: Mapping[str, GLib.Variant],
        invalidated: Sequence[str] = (),
        *,
        interface: str = MPRIS_PLAYER_IFACE,
    ) -> bool:
        """Emit ``org.freedesktop.DBus.Properties.PropertiesChanged``."""
        if not self.available or self._conn is None or self._conn.is_closed():
            return False
        if not changed and not invalidated:
            return False
        try:
            self._conn.emit_signal(
                None,
                MPRIS_OBJECT_PATH,
                PROPERTIES_IFACE,
                "PropertiesChanged",
                GLib.Variant(
                    "(sa{sv}as)",
                    (interface, dict(changed), list(invalidated)),
                ),
            )
            return True
        except GLib.Error:
            return False

    def notify_state_changed(
        self,
        state: MprisState | PlayerSnapshot | Mapping[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Diff current player properties against the last broadcast and emit changes."""
        if not self.available:
            return False
        norm = _normalize_state(state) if state is not None else self._current_state()
        props = self._build_player_properties(norm)
        changed: dict[str, GLib.Variant] = {}
        for key, variant in props.items():
            unpacked = variant.unpack()
            if force or self._last_emitted_props.get(key) != unpacked:
                changed[key] = variant
                self._last_emitted_props[key] = unpacked
        if not changed:
            return False
        return self.emit_properties_changed(changed, interface=MPRIS_PLAYER_IFACE)

    def emit_seeked(self, position_ns: int) -> bool:
        """Emit ``org.mpris.MediaPlayer2.Player.Seeked`` with ``position_ns`` in µs."""
        if not self.available or self._conn is None or self._conn.is_closed():
            return False
        pos_us = _ns_to_us(position_ns)
        try:
            self._conn.emit_signal(
                None,
                MPRIS_OBJECT_PATH,
                MPRIS_PLAYER_IFACE,
                "Seeked",
                GLib.Variant("(x)", (pos_us,)),
            )
            return True
        except GLib.Error:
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
        """Unregister D-Bus interfaces, release bus name, and remove cached art (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._available = False
        self._name_acquired = False

        self._unregister_all()

        own_id = self._own_id
        self._own_id = 0
        if own_id:
            try:
                Gio.bus_unown_name(own_id)
            except Exception:
                pass

        self._conn = None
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
        self._backend: Any = _setproctitle if backend is _UNSET else backend
        self._enabled: bool = bool(enabled) and (
            self._backend is not None
            and hasattr(self._backend, "setproctitle")
            and hasattr(self._backend, "getproctitle")
        )
        self._original_title: str | None = None
        self._current_title: str | None = None
        self._closed: bool = False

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

    def format_title(
        self,
        status: PlaybackStatus | str,
        artist: str = "",
        title: str = "",
        *,
        track: Track | None = None,
    ) -> str:
        """Format a compact process title such as ``mp3play: ▶ Artist - Title``."""
        if isinstance(status, PlaybackStatus):
            symbol = status.symbol
        else:
            st = str(status).strip().lower()
            if st == "playing":
                symbol = PlaybackStatus.PLAYING.symbol
            elif st == "paused":
                symbol = PlaybackStatus.PAUSED.symbol
            elif st == "buffering":
                symbol = PlaybackStatus.BUFFERING.symbol
            else:
                symbol = PlaybackStatus.STOPPED.symbol

        if track is not None:
            if not artist:
                artist = track.display_artist
            if not title:
                title = track.display_title

        clean_artist = _WHITESPACE_RE.sub(" ", artist).strip()
        clean_title = _WHITESPACE_RE.sub(" ", title).strip()

        if clean_artist and clean_title:
            raw = f"{self._app_name}: {symbol} {clean_artist} - {clean_title}"
        elif clean_title:
            raw = f"{self._app_name}: {symbol} {clean_title}"
        else:
            raw = f"{self._app_name}: {symbol}"

        if len(raw) > self._max_length:
            return raw[: self._max_length - 1].rstrip() + "…"
        return raw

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
        self._closed = True
