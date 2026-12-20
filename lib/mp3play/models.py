"""Shared data models, enums, and immutable UI snapshots for mp3play."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import os
import time
from typing import Any

__all__ = [
    "EQ_BAND_COUNT",
    "EQ_BAND_FREQS",
    "EQ_BAND_LABELS",
    "EQ_MIN_DB",
    "EQ_MAX_DB",
    "DEFAULT_SUPPORTED_EXTS",
    "RepeatMode",
    "PlayerMode",
    "ViewMode",
    "VisualizerStyle",
    "PlaybackStatus",
    "SortKey",
    "TrackMetadata",
    "Track",
    "LoopPoints",
    "Bookmark",
    "EqPreset",
    "BUILTIN_EQ_PRESETS",
    "AudioSettings",
    "SleepTimerState",
    "StatusMessage",
    "AppConfig",
    "PlayerSnapshot",
]

EQ_BAND_COUNT: int = 10
EQ_MIN_DB: float = -24.0
EQ_MAX_DB: float = 12.0
# Exact center frequencies (Hz) of GStreamer's equalizer-10bands element.
EQ_BAND_FREQS: tuple[int, ...] = (
    29,
    59,
    119,
    237,
    474,
    947,
    1889,
    3770,
    7523,
    15011,
)
EQ_BAND_LABELS: tuple[str, ...] = (
    "29Hz",
    "59Hz",
    "119Hz",
    "237Hz",
    "474Hz",
    "947Hz",
    "1.9k",
    "3.8k",
    "7.5k",
    "15k",
)

DEFAULT_SUPPORTED_EXTS: tuple[str, ...] = (
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".wav",
    ".aac",
    ".wma",
    ".webm",
    ".aiff",
)


def _clamp_eq_db(val: float) -> float:
    if isinstance(val, bool):
        raise ValueError(f"EQ gain must be a finite number, got bool: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"EQ gain must be finite, got {val!r}")
    clamped = round(max(EQ_MIN_DB, min(EQ_MAX_DB, f)), 2)
    return 0.0 if clamped == 0.0 else clamped


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


class RepeatMode(Enum):
    """Playlist / track repeat modes."""

    OFF = "off"
    ALL = "all"
    ONE = "one"

    def next_mode(self) -> RepeatMode:
        """Cycle OFF -> ALL -> ONE -> OFF."""
        order = (RepeatMode.OFF, RepeatMode.ALL, RepeatMode.ONE)
        return order[(order.index(self) + 1) % len(order)]

    @property
    def symbol(self) -> str:
        """Compact terminal indicator symbol."""
        if self is RepeatMode.ALL:
            return "↻"
        if self is RepeatMode.ONE:
            return "↻1"
        return ""


class PlayerMode(Enum):
    """Modal interaction states for the TUI."""

    NORMAL = "normal"
    MENU = "menu"
    SEARCH = "search"
    PLAYLIST = "playlist"
    HELP = "help"
    EQ = "eq"
    SPOTIFY = "spotify"


class ViewMode(Enum):
    """Layout density modes."""

    COMPACT = "compact"
    DASHBOARD = "dashboard"

    def toggle(self) -> ViewMode:
        """Switch between COMPACT and DASHBOARD views."""
        return ViewMode.COMPACT if self is ViewMode.DASHBOARD else ViewMode.DASHBOARD


class VisualizerStyle(Enum):
    """Spectrum analyzer rendering styles."""

    BARS = "bars"
    MIRROR = "mirror"
    PEAKS = "peaks"
    WAVE = "wave"
    OFF = "off"

    def next_style(self) -> VisualizerStyle:
        """Cycle BARS -> MIRROR -> PEAKS -> WAVE -> OFF -> BARS."""
        order = (
            VisualizerStyle.BARS,
            VisualizerStyle.MIRROR,
            VisualizerStyle.PEAKS,
            VisualizerStyle.WAVE,
            VisualizerStyle.OFF,
        )
        return order[(order.index(self) + 1) % len(order)]


class PlaybackStatus(Enum):
    """Audio engine transport status."""

    STOPPED = "stopped"
    PLAYING = "playing"
    PAUSED = "paused"
    BUFFERING = "buffering"

    @property
    def symbol(self) -> str:
        if self is PlaybackStatus.PLAYING:
            return "▶"
        if self is PlaybackStatus.PAUSED:
            return "⏸"
        if self is PlaybackStatus.BUFFERING:
            return "◌"
        return "■"


class SortKey(Enum):
    """Supported playlist sorting criteria."""

    NAME = "name"
    TITLE = "title"
    ARTIST = "artist"
    ALBUM = "album"
    DURATION = "duration"
    TRACK_NUM = "track_num"
    YEAR = "year"
    PATH = "path"
    MODIFIED = "modified"
    RANDOM = "random"


@dataclass(slots=True)
class TrackMetadata:
    """Audio tag and stream metadata extracted from a media file."""

    title: str = ""
    artist: str = ""
    album: str = ""
    album_artist: str = ""
    genre: str = ""
    year: str = ""
    track_number: int | None = None
    disc_number: int | None = None
    duration_ns: int | None = None
    bitrate: int | None = None  # kbps
    sample_rate: int | None = None  # Hz
    channels: int | None = None
    codec: str = ""
    has_cover: bool = False
    cover_mime: str = ""
    mtime: float = 0.0
    file_size: int = 0
    discovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "artist": self.artist,
            "album": self.album,
            "album_artist": self.album_artist,
            "genre": self.genre,
            "year": self.year,
            "track_number": self.track_number,
            "disc_number": self.disc_number,
            "duration_ns": self.duration_ns,
            "bitrate": self.bitrate,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "codec": self.codec,
            "has_cover": self.has_cover,
            "cover_mime": self.cover_mime,
            "mtime": self.mtime,
            "file_size": self.file_size,
            "discovered": self.discovered,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackMetadata:
        return cls(
            title="" if data.get("title") is None else str(data["title"]),
            artist="" if data.get("artist") is None else str(data["artist"]),
            album="" if data.get("album") is None else str(data["album"]),
            album_artist="" if data.get("album_artist") is None else str(data["album_artist"]),
            genre="" if data.get("genre") is None else str(data["genre"]),
            year="" if data.get("year") is None else str(data["year"]),
            track_number=_opt_int(data.get("track_number")),
            disc_number=_opt_int(data.get("disc_number")),
            duration_ns=_opt_int(data.get("duration_ns")),
            bitrate=_opt_int(data.get("bitrate")),
            sample_rate=_opt_int(data.get("sample_rate")),
            channels=_opt_int(data.get("channels")),
            codec="" if data.get("codec") is None else str(data["codec"]),
            has_cover=bool(data.get("has_cover", False)),
            cover_mime="" if data.get("cover_mime") is None else str(data["cover_mime"]),
            mtime=_finite_float(data.get("mtime"), 0.0),
            file_size=max(0, _opt_int(data.get("file_size")) or 0),
            discovered=bool(data.get("discovered", False)),
        )


@dataclass(slots=True)
class Track:
    """Playlist item representing an audio file and its state."""

    path: str
    meta: TrackMetadata = field(default_factory=TrackMetadata)
    favorite: bool = False
    play_count: int = 0

    @property
    def filename(self) -> str:
        return os.path.basename(self.path)

    @property
    def stem(self) -> str:
        return os.path.splitext(self.filename)[0]

    @property
    def ext(self) -> str:
        return os.path.splitext(self.filename)[1].lower()

    @property
    def display_title(self) -> str:
        title = self.meta.title.strip()
        return title if title else self.stem

    @property
    def display_artist(self) -> str:
        artist = self.meta.artist.strip()
        if artist:
            return artist
        return self.meta.album_artist.strip()

    @property
    def display_label(self) -> str:
        artist = self.display_artist
        title = self.display_title
        return f"{artist} — {title}" if artist else title


@dataclass(slots=True)
class LoopPoints:
    """A-B section loop state (timestamps in nanoseconds)."""

    start_ns: int | None = None
    end_ns: int | None = None

    @property
    def has_a(self) -> bool:
        return self.start_ns is not None

    @property
    def has_b(self) -> bool:
        return self.end_ns is not None

    @property
    def active(self) -> bool:
        return (
            self.start_ns is not None
            and self.end_ns is not None
            and self.end_ns > self.start_ns
        )

    def set_a(self, ns: int) -> None:
        self.start_ns = max(0, int(ns))
        if self.end_ns is not None and self.end_ns < self.start_ns:
            self.start_ns, self.end_ns = self.end_ns, self.start_ns

    def set_b(self, ns: int) -> None:
        self.end_ns = max(0, int(ns))
        if self.start_ns is not None and self.end_ns < self.start_ns:
            self.start_ns, self.end_ns = self.end_ns, self.start_ns

    def clear(self) -> None:
        self.start_ns = None
        self.end_ns = None

    def copy(self) -> LoopPoints:
        return LoopPoints(start_ns=self.start_ns, end_ns=self.end_ns)


@dataclass(slots=True)
class Bookmark:
    """Named timestamp bookmark inside a specific track."""

    name: str
    track_path: str
    position_ns: int
    created_at: float = field(default_factory=time.time)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        created = _finite_float(self.created_at, time.time())
        pos = self.position_ns
        if isinstance(pos, bool):
            pos = 0
        return {
            "name": self.name,
            "track_path": self.track_path,
            "position_ns": max(0, int(pos)),
            "created_at": created,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Bookmark:
        raw_pos = data["position_ns"]
        if isinstance(raw_pos, bool):
            raise ValueError("bookmark position_ns cannot be a bool")
        pos_ns = max(0, int(raw_pos))

        raw_created = data.get("created_at")
        if raw_created is None:
            created_at = time.time()
        elif isinstance(raw_created, bool):
            raise ValueError("bookmark created_at cannot be a bool")
        else:
            created_at = float(raw_created)
            if not math.isfinite(created_at):
                raise ValueError("bookmark created_at must be finite")

        return cls(
            name=str(data["name"]),
            track_path=str(data["track_path"]),
            position_ns=pos_ns,
            created_at=created_at,
            note="" if data.get("note") is None else str(data["note"]),
        )


@dataclass(frozen=True, slots=True)
class EqPreset:
    """Immutable 10-band equalizer preset (values in dB, clamped -24..+12)."""

    name: str
    bands: tuple[float, ...]
    preamp: float = 0.0

    def __post_init__(self) -> None:
        if len(self.bands) != EQ_BAND_COUNT:
            raise ValueError(
                f"EqPreset requires exactly {EQ_BAND_COUNT} bands, got {len(self.bands)}"
            )
        clamped_bands = tuple(_clamp_eq_db(b) for b in self.bands)
        object.__setattr__(self, "bands", clamped_bands)
        object.__setattr__(self, "preamp", _clamp_eq_db(self.preamp))


BUILTIN_EQ_PRESETS: dict[str, EqPreset] = {
    "flat": EqPreset("flat", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    "bass": EqPreset("bass", (6.0, 5.0, 4.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)),
    "treble": EqPreset("treble", (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.5, 4.0, 5.0, 6.0)),
    "rock": EqPreset("rock", (4.5, 3.5, 2.0, -1.0, -2.0, -1.0, 1.5, 3.0, 4.0, 4.5)),
    "pop": EqPreset("pop", (-1.0, 1.5, 3.5, 4.0, 2.5, 0.0, -1.0, -1.0, 1.0, 2.0)),
    "jazz": EqPreset("jazz", (3.0, 2.0, 1.0, 1.5, -1.0, -1.0, 0.0, 1.5, 2.5, 3.0)),
    "classical": EqPreset("classical", (4.0, 3.0, 2.0, 1.0, -1.0, -1.0, 0.0, 2.0, 3.0, 4.0)),
    "vocal": EqPreset("vocal", (-2.5, -2.0, -1.0, 1.5, 3.5, 4.0, 3.0, 1.0, -1.0, -2.0)),
    "electronic": EqPreset("electronic", (5.0, 4.5, 2.0, 0.0, -1.5, 1.0, 2.0, 3.0, 4.5, 5.0)),
    "acoustic": EqPreset("acoustic", (3.0, 2.5, 1.5, 1.0, 1.5, 1.0, 2.0, 2.5, 2.0, 1.0)),
    "podcast": EqPreset("podcast", (-4.0, -3.0, -1.0, 1.5, 3.5, 4.0, 3.0, 1.5, -1.0, -3.0)),
    "night": EqPreset("night", (-4.0, -3.0, -1.0, 1.0, 2.0, 2.0, 1.0, -1.0, -2.5, -4.0)),
}


@dataclass(slots=True)
class AudioSettings:
    """Mutable audio DSP / mixer parameters."""

    volume: float = 1.0
    muted: bool = False
    pre_mute_volume: float = 1.0
    speed: float = 1.0
    balance: float = 0.0
    replay_gain: bool = True
    eq_enabled: bool = True
    eq_preset: str = "flat"
    eq_bands: list[float] = field(default_factory=lambda: [0.0] * EQ_BAND_COUNT)
    crossfade_ms: int = 0

    @property
    def effective_volume(self) -> float:
        return 0.0 if self.muted else self.volume

    def copy(self) -> AudioSettings:
        return AudioSettings(
            volume=self.volume,
            muted=self.muted,
            pre_mute_volume=self.pre_mute_volume,
            speed=self.speed,
            balance=self.balance,
            replay_gain=self.replay_gain,
            eq_enabled=self.eq_enabled,
            eq_preset=self.eq_preset,
            eq_bands=list(self.eq_bands),
            crossfade_ms=self.crossfade_ms,
        )


@dataclass(slots=True)
class SleepTimerState:
    """Sleep timer configuration and countdown state."""

    active: bool = False
    mode: str = "time"  # "time" or "tracks"
    end_monotonic: float = 0.0
    remaining_tracks: int = 0
    action: str = "pause"  # "pause" or "quit"
    fade_out_secs: float = 5.0

    def remaining_seconds(self, now: float | None = None) -> float:
        if not self.active or self.mode != "time":
            return 0.0
        cur = time.monotonic() if now is None else now
        return max(0.0, self.end_monotonic - cur)

    def copy(self) -> SleepTimerState:
        return SleepTimerState(
            active=self.active,
            mode=self.mode,
            end_monotonic=self.end_monotonic,
            remaining_tracks=self.remaining_tracks,
            action=self.action,
            fade_out_secs=self.fade_out_secs,
        )


@dataclass(slots=True)
class StatusMessage:
    """Transient status bar feedback message."""

    text: str = ""
    level: str = "info"  # "ok", "err", "info", "warn"
    until: float = 0.0

    def is_visible(self, now: float | None = None) -> bool:
        if not self.text:
            return False
        cur = time.monotonic() if now is None else now
        return cur < self.until

    def copy(self) -> StatusMessage:
        return StatusMessage(text=self.text, level=self.level, until=self.until)


@dataclass(slots=True)
class AppConfig:
    """Persistent user preferences loaded from config.json / config.toml."""

    theme: str = "catppuccin"
    view_mode: str = "dashboard"
    visualizer: str = "bars"
    volume: float = 1.0
    speed: float = 1.0
    replay_gain: bool = True
    eq_preset: str = "flat"
    eq_bands: list[float] = field(default_factory=lambda: [0.0] * EQ_BAND_COUNT)
    show_art: bool = True
    mpris_enabled: bool = True
    resume_enabled: bool = True
    tick_ms: int = 80
    seek_step_secs: float = 5.0
    big_seek_secs: float = 30.0
    supported_exts: tuple[str, ...] = DEFAULT_SUPPORTED_EXTS
    music_dir: str = "~/Music"
    download_format: str = "mp3"
    download_quality: str = "320"
    spotify_client_id: str = ""
    spotify_client_secret: str = ""


@dataclass(frozen=True, slots=True)
class PlayerSnapshot:
    """Read-only immutable state snapshot passed from Controller to UI renderer."""

    track: Track | None = None
    next_track: Track | None = None
    track_index: int = 0
    total_tracks: int = 0
    position_ns: int = 0
    duration_ns: int | None = None
    status: PlaybackStatus = PlaybackStatus.STOPPED
    mode: PlayerMode = PlayerMode.NORMAL
    view_mode: ViewMode = ViewMode.DASHBOARD
    repeat: RepeatMode = RepeatMode.OFF
    shuffle: bool = False
    audio: AudioSettings = field(default_factory=AudioSettings)
    loop: LoopPoints = field(default_factory=LoopPoints)
    timer: SleepTimerState = field(default_factory=SleepTimerState)
    queue_len: int = 0
    spectrum_bars: tuple[float, ...] = ()
    spectrum_peaks: tuple[float, ...] = ()
    vu_level: float = 0.0
    visualizer: VisualizerStyle = VisualizerStyle.BARS
    input_buffer: str = ""
    cursor_pos: int = 0
    completion_hint: str = ""
    message: StatusMessage = field(default_factory=StatusMessage)
    playlist_items: list[tuple[int, Track, bool]] = field(default_factory=list)
    playlist_scroll: int = 0
    playlist_cursor: int = 0
    search_query: str = ""
    search_matches: list[int] = field(default_factory=list)
    cover_bytes: bytes | None = None
    theme_name: str = "catppuccin"
    show_art: bool = True
    eq_selected_band: int = 0
    spotify_phase: str = "input"
