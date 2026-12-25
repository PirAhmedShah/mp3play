"""Fast hybrid audio metadata and cover-art extraction for mp3play.

Combines pure-Python binary header parsers (ID3v2.3/v2.4 + ID3v1 + MPEG frame
headers, FLAC metadata blocks, Ogg Vorbis / Opus headers) with optional
``mutagen`` acceleration and a warning-free GStreamer ``GstPbutils.Discoverer``
fallback (both synchronous and asynchronous) backed by ``MetadataCache``.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import os
import re
import struct
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gi.repository import GLib, Gst, GstPbutils, GstTag
else:
    GLib: Any = None
    Gst: Any = None
    GstPbutils: Any = None
    GstTag: Any = None

_mutagen: Any = None
_MUTAGEN_LOADED: bool = False
_url_quote: Any = None

from .config import MetadataCache  # noqa: E402
from .models import Track, TrackMetadata  # noqa: E402
from .parsers import GST_SECOND  # noqa: E402

__all__ = [
    "HAS_MUTAGEN",
    "DEFAULT_DISCOVER_TIMEOUT_NS",
    "path_to_uri",
    "extract_cover_art_from_tags",
    "parse_id3v2",
    "parse_flac",
    "parse_ogg",
    "MetadataExtractor",
    "MetadataManager",
]

DEFAULT_DISCOVER_TIMEOUT_NS: int = 5 * GST_SECOND
_MAX_MP3_VBR_WALK_BYTES: int = 512 * 1024  # Walk frames for small headerless VBR MP3s
_MAX_MP3_SYNC_SCAN_BYTES: int = 16 * 1024
_MAX_ID3_BUFFERED_BYTES: int = 64 * 1024  # Read small ID3v2 tags in one syscall
_MAX_OGG_TAIL_SCAN_BYTES: int = 65536
_MAX_COVER_BYTES: int = 20 * 1024 * 1024  # 20 MiB sanity cap against corrupt headers
_CLOCK_TIME_MAX: int = (1 << 63) - 1
_IS_POSIX: bool = os.name == "posix"
# Exact safe ASCII character set matching GLib.filename_to_uri() on POSIX.
_URI_SAFE_CHARS: str = "/!$&'()*+,-.:=@~"

_GST_INIT_LOCK = threading.Lock()
_GST_LOADED = False
_GST_INITIALIZED = False


def _fast_abspath(path: str | os.PathLike[str]) -> str:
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
    return os.path.abspath(raw)


def _load_gst() -> None:
    """Lazily import PyGObject GStreamer bindings on first use."""
    global _GST_LOADED, GLib, Gst, GstPbutils, GstTag
    if _GST_LOADED:
        return
    with _GST_INIT_LOCK:
        if not _GST_LOADED:
            import gi

            gi.require_version("Gst", "1.0")
            gi.require_version("GstPbutils", "1.0")
            gi.require_version("GstTag", "1.0")
            from gi.repository import (
                GLib as _GLib,
                Gst as _Gst,
                GstPbutils as _GstPbutils,
                GstTag as _GstTag,
            )

            GLib = _GLib
            Gst = _Gst
            GstPbutils = _GstPbutils
            GstTag = _GstTag
            _GST_LOADED = True


def _ensure_gst_init() -> None:
    global _GST_INITIALIZED
    if _GST_INITIALIZED:
        return
    _load_gst()
    with _GST_INIT_LOCK:
        if not _GST_INITIALIZED:
            Gst.init(None)
            _GST_INITIALIZED = True


def _ensure_mutagen() -> bool:
    """Lazily probe optional ``mutagen`` dependency on first need."""
    global _mutagen, _MUTAGEN_LOADED
    if "HAS_MUTAGEN" in globals():
        return bool(globals()["HAS_MUTAGEN"]) and _mutagen is not None
    if not _MUTAGEN_LOADED:
        with _GST_INIT_LOCK:
            if not _MUTAGEN_LOADED:
                try:
                    import mutagen as _m  # type: ignore[import-not-found]

                    _mutagen = _m
                    globals()["HAS_MUTAGEN"] = True
                except ImportError:
                    _mutagen = None
                    globals()["HAS_MUTAGEN"] = False
                _MUTAGEN_LOADED = True
    return bool(globals().get("HAS_MUTAGEN", False)) and _mutagen is not None


def __getattr__(name: str) -> Any:
    if name == "HAS_MUTAGEN":
        _ensure_mutagen()
        return globals()["HAS_MUTAGEN"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _copy_metadata(meta: TrackMetadata) -> TrackMetadata:
    """Fast slot-wise copy of ``TrackMetadata`` without dict round-trip overhead."""
    return TrackMetadata(
        title=meta.title,
        artist=meta.artist,
        album=meta.album,
        album_artist=meta.album_artist,
        genre=meta.genre,
        year=meta.year,
        track_number=meta.track_number,
        disc_number=meta.disc_number,
        duration_ns=meta.duration_ns,
        bitrate=meta.bitrate,
        sample_rate=meta.sample_rate,
        channels=meta.channels,
        codec=meta.codec,
        has_cover=meta.has_cover,
        cover_mime=meta.cover_mime,
        mtime=meta.mtime,
        file_size=meta.file_size,
        discovered=meta.discovered,
    )


def path_to_uri(path: str) -> str:
    """Convert a local filesystem path to a properly percent-encoded ``file://`` URI."""
    abs_path = _fast_abspath(path)
    if _IS_POSIX:
        global _url_quote
        if _url_quote is None:
            from urllib.parse import quote as _quote

            _url_quote = _quote
        return "file://" + _url_quote(abs_path, safe=_URI_SAFE_CHARS)
    _load_gst()
    return GLib.filename_to_uri(abs_path, None)


# ---- Standard ID3v1 / Winamp genre table ---------------------------------

_ID3V1_GENRES: tuple[str, ...] = (
    "Blues", "Classic Rock", "Country", "Dance", "Disco", "Funk", "Grunge",
    "Hip-Hop", "Jazz", "Metal", "New Age", "Oldies", "Other", "Pop", "R&B",
    "Rap", "Reggae", "Rock", "Techno", "Industrial", "Alternative", "Ska",
    "Death Metal", "Pranks", "Soundtrack", "Euro-Techno", "Ambient", "Trip-Hop",
    "Vocal", "Jazz+Funk", "Fusion", "Trance", "Classical", "Instrumental",
    "Acid", "House", "Game", "Sound Clip", "Gospel", "Noise", "Alt. Rock",
    "Bass", "Soul", "Punk", "Space", "Meditative", "Instrumental Pop",
    "Instrumental Rock", "Ethnic", "Gothic", "Darkwave", "Techno-Industrial",
    "Electronic", "Pop-Folk", "Eurodance", "Dream", "Southern Rock", "Comedy",
    "Cult", "Gangsta Rap", "Top 40", "Christian Rap", "Pop/Funk", "Jungle",
    "Native American", "Cabaret", "New Wave", "Psychedelic", "Rave",
    "Showtunes", "Trailer", "Lo-Fi", "Tribal", "Acid Punk", "Acid Jazz",
    "Polka", "Retro", "Musical", "Rock & Roll", "Hard Rock", "Folk",
    "Folk-Rock", "National Folk", "Swing", "Fast-Fusion", "Bebop", "Latin",
    "Revival", "Celtic", "Bluegrass", "Avantgarde", "Gothic Rock",
    "Progressive Rock", "Psychedelic Rock", "Symphonic Rock", "Slow Rock",
    "Big Band", "Chorus", "Easy Listening", "Acoustic", "Humour", "Speech",
    "Chanson", "Opera", "Chamber Music", "Sonata", "Symphony", "Booty Bass",
    "Primus", "Porn Groove", "Satire", "Slow Jam", "Club", "Tango", "Samba",
    "Folklore", "Ballad", "Power Ballad", "Rhythmic Soul", "Freestyle", "Duet",
    "Punk Rock", "Drum Solo", "A Cappella", "Euro-House", "Dance Hall", "Goa",
    "Drum & Bass", "Club-House", "Hardcore", "Terror", "Indie", "BritPop",
    "Negerpunk", "Polsk Punk", "Beat", "Christian Gangsta Rap", "Heavy Metal",
    "Black Metal", "Crossover", "Contemporary Christian", "Christian Rock",
    "Merengue", "Salsa", "Thrash Metal", "Anime", "JPop", "Synthpop",
)

_TCON_REF_RE = re.compile(r"^\((\d+|RX|CR)\)(.*)$")

# ---- MPEG audio frame lookup tables --------------------------------------

# Bitrate tables in kbps keyed by (version_group, layer):
# version_group: 1 for MPEG1, 2 for MPEG2/2.5; layer: 1, 2, 3
_MPEG_BITRATES: dict[tuple[int, int], tuple[int, ...]] = {
    (1, 1): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0),
    (1, 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0),
    (1, 3): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0),
    (2, 1): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0),
    (2, 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0),
    (2, 3): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0),
}

# Sample rate tables keyed by version_id (0=MPEG2.5, 2=MPEG2, 3=MPEG1)
_MPEG_SAMPLE_RATES: dict[int, tuple[int, ...]] = {
    3: (44100, 48000, 32000, 0),
    2: (22050, 24000, 16000, 0),
    0: (11025, 12000, 8000, 0),
}

_MPEG_LAYER_NAMES: dict[int, str] = {1: "Layer 1", 2: "Layer 2", 3: "Layer 3 (MP3)"}
_MPEG_VERSION_NAMES: dict[int, str] = {3: "MPEG-1", 2: "MPEG-2", 0: "MPEG-2.5"}


# ---- Shared binary parsing helpers ---------------------------------------

def _parse_int_prefix(val: str) -> int | None:
    """Parse leading positive integer from strings like ``'3/12'`` or ``'04'``."""
    s = val.strip()
    if not s:
        return None
    head = s.split("/", 1)[0].strip()
    if head.isdigit():
        num = int(head)
        return num if num > 0 else None
    return None


def _normalize_genre(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    if s.startswith("(("):
        return s[1:]
    m = _TCON_REF_RE.match(s)
    if m:
        ref, tail = m.group(1), m.group(2).strip()
        if ref == "RX":
            resolved = "Remix"
        elif ref == "CR":
            resolved = "Cover"
        else:
            idx = int(ref)
            resolved = _ID3V1_GENRES[idx] if 0 <= idx < len(_ID3V1_GENRES) else ""
        if tail:
            if tail.startswith("(") and _TCON_REF_RE.match(tail):
                tail_norm = _normalize_genre(tail)
                if resolved and tail_norm and tail_norm != resolved:
                    return f"{resolved}, {tail_norm}"
                return resolved or tail_norm
            return tail
        return resolved if resolved else s
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < len(_ID3V1_GENRES):
            return _ID3V1_GENRES[idx]
    return s


def _sniff_image_mime(data: bytes) -> str:
    if len(data) >= 8 and data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 3 and data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 6 and (data.startswith(b"GIF87a") or data.startswith(b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if len(data) >= 2 and data[:2] == b"BM":
        return "image/bmp"
    return ""


def _normalize_mime(mime: str, data: bytes = b"") -> str:
    m = mime.strip().lower()
    if m in ("image/jpg", "jpg", "jpeg"):
        return "image/jpeg"
    if m == "png":
        return "image/png"
    if m in ("", "image/", "-->"):
        return _sniff_image_mime(data)
    return m


def _compute_bitrate_kbps(file_size: int, duration_ns: int | None) -> int | None:
    if duration_ns is None or duration_ns <= 0 or file_size <= 0:
        return None
    duration_sec = duration_ns / GST_SECOND
    if duration_sec <= 0.0:
        return None
    return max(1, int(file_size * 8 / duration_sec / 1000))


def _decode_synchsafe(raw: bytes) -> int | None:
    if len(raw) != 4:
        return None
    b0, b1, b2, b3 = raw
    if (b0 | b1 | b2 | b3) & 0x80:
        return None
    return (b0 << 21) | (b1 << 14) | (b2 << 7) | b3


def _decode_id3_text(encoding: int, payload: bytes) -> str:
    if not payload:
        return ""
    if encoding == 0:  # ISO-8859-1
        text = payload.decode("latin-1", errors="replace")
    elif encoding == 1:  # UTF-16 with BOM
        if len(payload) >= 2 and payload[:2] == b"\xff\xfe":
            even = payload[2 : len(payload) - ((len(payload) - 2) % 2)]
            text = even.decode("utf-16-le", errors="replace")
        elif len(payload) >= 2 and payload[:2] == b"\xfe\xff":
            even = payload[2 : len(payload) - ((len(payload) - 2) % 2)]
            text = even.decode("utf-16-be", errors="replace")
        else:
            even = payload[: len(payload) - (len(payload) % 2)]
            text = even.decode("utf-16-le", errors="replace")
        text = text.replace("\ufeff", "")
    elif encoding == 2:  # UTF-16BE without BOM
        even = payload[: len(payload) - (len(payload) % 2)]
        text = even.decode("utf-16-be", errors="replace")
    elif encoding == 3:  # UTF-8
        text = payload.decode("utf-8", errors="replace")
    else:
        text = payload.decode("latin-1", errors="replace")

    parts = [p.strip() for p in text.split("\x00") if p.strip()]
    return ", ".join(parts) if parts else ""


def _parse_apic_payload(payload: bytes) -> tuple[int, str, bytes] | None:
    """Parse an ID3v2 APIC frame body into ``(pic_type, mime, image_bytes)``."""
    if len(payload) < 4:
        return None
    encoding = payload[0]
    mime_end = payload.find(b"\x00", 1)
    if mime_end < 0 or mime_end + 1 >= len(payload):
        return None
    raw_mime = payload[1:mime_end].decode("latin-1", errors="replace")
    pic_type = payload[mime_end + 1]
    desc_start = mime_end + 2
    if desc_start >= len(payload):
        return None

    if encoding in (1, 2):
        # UTF-16 double-null terminator aligned to 2-byte boundary from desc_start
        img_start = -1
        for i in range(desc_start, len(payload) - 1, 2):
            if payload[i] == 0 and payload[i + 1] == 0:
                img_start = i + 2
                break
        if img_start < 0:
            return None
    else:
        desc_end = payload.find(b"\x00", desc_start)
        if desc_end < 0:
            return None
        img_start = desc_end + 1

    img_data = payload[img_start:]
    if not img_data or raw_mime.strip() == "-->":
        return None
    mime = _normalize_mime(raw_mime, img_data)
    return (pic_type, mime, img_data)


def _decode_mpeg_header_at(
    buf: bytes, off: int
) -> tuple[int, int, int, int, int, int, int] | None:
    """Decode a 4-byte MPEG audio frame header at ``buf[off:off+4]`` without slicing."""
    if off + 4 > len(buf):
        return None
    b0 = buf[off]
    b1 = buf[off + 1]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    version_id = (b1 >> 3) & 0x03
    layer_bits = (b1 >> 1) & 0x03
    if version_id == 1 or layer_bits == 0:
        return None
    b2 = buf[off + 2]
    b3 = buf[off + 3]
    layer = 4 - layer_bits  # 1, 2, or 3
    version_group = 1 if version_id == 3 else 2

    br_idx = (b2 >> 4) & 0x0F
    sr_idx = (b2 >> 2) & 0x03
    padding = (b2 >> 1) & 0x01
    if br_idx == 0 or br_idx == 15 or sr_idx == 3:
        return None

    bitrate_kbps = _MPEG_BITRATES[(version_group, layer)][br_idx]
    sample_rate = _MPEG_SAMPLE_RATES[version_id][sr_idx]
    if bitrate_kbps <= 0 or sample_rate <= 0:
        return None

    channels = 1 if ((b3 >> 6) & 0x03) == 3 else 2

    if layer == 3:
        if version_id == 3:
            samples_per_frame = 1152
            frame_len = (144000 * bitrate_kbps) // sample_rate + padding
        else:
            samples_per_frame = 576
            frame_len = (72000 * bitrate_kbps) // sample_rate + padding
    elif layer == 2:
        samples_per_frame = 1152
        frame_len = (144000 * bitrate_kbps) // sample_rate + padding
    else:  # layer == 1
        samples_per_frame = 384
        frame_len = ((12000 * bitrate_kbps) // sample_rate + padding) * 4

    if frame_len < 4:
        return None
    return (version_id, layer, bitrate_kbps, sample_rate, channels, samples_per_frame, frame_len)


def _decode_mpeg_header(hdr: bytes) -> tuple[int, int, int, int, int, int, int] | None:
    """Decode a 4-byte MPEG audio frame header.

    Returns ``(version_id, layer, bitrate_kbps, sample_rate, channels, samples_per_frame, frame_len)``
    or ``None`` if invalid.
    """
    return _decode_mpeg_header_at(hdr, 0)


def _parse_mp3_audio_info(
    fh: Any,
    audio_start: int,
    file_size: int,
    has_id3v1: bool,
) -> dict[str, Any] | None:
    """Inspect MPEG frames starting at ``audio_start`` for stream metrics & duration."""
    audio_end = max(audio_start, file_size - (128 if has_id3v1 else 0))
    audio_size = audio_end - audio_start
    if audio_size < 4:
        return None

    fh.seek(audio_start)
    scan_buf = fh.read(min(_MAX_MP3_SYNC_SCAN_BYTES, audio_size))
    scan_len = len(scan_buf)
    if scan_len < 4:
        return None

    first_offset = -1
    local_first = -1
    first_hdr: tuple[int, int, int, int, int, int, int] | None = None
    limit = scan_len - 3
    scan_find = scan_buf.find

    i = scan_find(b"\xff", 0, limit)
    while i >= 0:
        if (scan_buf[i + 1] & 0xE0) == 0xE0:
            decoded = _decode_mpeg_header_at(scan_buf, i)
            if decoded is not None:
                ver_id, layer, _br, sr, _ch, _spf, flen = decoded
                next_local = i + flen
                next_pos = audio_start + next_local
                valid = False
                if next_local + 4 <= scan_len:
                    nxt = _decode_mpeg_header_at(scan_buf, next_local)
                    if nxt is not None and nxt[0] == ver_id and nxt[1] == layer and nxt[3] == sr:
                        valid = True
                elif next_pos + 4 <= audio_end:
                    fh.seek(next_pos)
                    nxt = _decode_mpeg_header_at(fh.read(4), 0)
                    if nxt is not None and nxt[0] == ver_id and nxt[1] == layer and nxt[3] == sr:
                        valid = True
                elif next_pos == audio_end:
                    valid = True
                if valid:
                    local_first = i
                    first_offset = audio_start + i
                    first_hdr = decoded
                    break
        i = scan_find(b"\xff", i + 1, limit)

    if first_hdr is None or first_offset < 0:
        return None

    ver_id, layer, first_br, sample_rate, channels, spf, first_flen = first_hdr
    codec = f"{_MPEG_VERSION_NAMES.get(ver_id, 'MPEG')} {_MPEG_LAYER_NAMES.get(layer, '')}".strip()

    # Check for Xing / Info / VBRI header inside first frame (reusing scan_buf when possible)
    want = min(first_flen, 256)
    if local_first + want <= scan_len:
        first_frame = scan_buf[local_first : local_first + want]
    else:
        fh.seek(first_offset)
        first_frame = fh.read(want)
    if layer == 3 and len(first_frame) >= 4:
        has_crc = (first_frame[1] & 0x01) == 0
        if ver_id == 3:  # MPEG-1
            side_info = 17 if channels == 1 else 32
        else:  # MPEG-2 / 2.5
            side_info = 9 if channels == 1 else 17
        xing_candidates = (4 + 2 + side_info, 4 + side_info) if has_crc else (4 + side_info,)
        for xing_pos in xing_candidates:
            if xing_pos + 8 <= len(first_frame) and first_frame[xing_pos : xing_pos + 4] in (
                b"Xing",
                b"Info",
            ):
                xflags = struct.unpack_from(">I", first_frame, xing_pos + 4)[0]
                cursor = xing_pos + 8
                total_frames: int | None = None
                total_bytes: int | None = None
                if xflags & 0x01 and cursor + 4 <= len(first_frame):
                    total_frames = struct.unpack_from(">I", first_frame, cursor)[0]
                    cursor += 4
                if xflags & 0x02 and cursor + 4 <= len(first_frame):
                    total_bytes = struct.unpack_from(">I", first_frame, cursor)[0]
                    cursor += 4
                if total_frames and total_frames > 0:
                    dur_ns = (total_frames * spf * GST_SECOND) // sample_rate
                    byte_count = total_bytes if total_bytes and total_bytes > 0 else (audio_end - first_offset)
                    avg_br = _compute_bitrate_kbps(byte_count, dur_ns) or first_br
                    return {
                        "sample_rate": sample_rate,
                        "channels": channels,
                        "bitrate": avg_br,
                        "duration_ns": dur_ns,
                        "codec": codec,
                    }
        vbri_pos = 4 + 32
        if vbri_pos + 18 <= len(first_frame) and first_frame[vbri_pos : vbri_pos + 4] == b"VBRI":
            total_bytes = struct.unpack_from(">I", first_frame, vbri_pos + 10)[0]
            total_frames = struct.unpack_from(">I", first_frame, vbri_pos + 14)[0]
            if total_frames > 0:
                dur_ns = (total_frames * spf * GST_SECOND) // sample_rate
                byte_count = total_bytes if total_bytes > 0 else (audio_end - first_offset)
                avg_br = _compute_bitrate_kbps(byte_count, dur_ns) or first_br
                return {
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "bitrate": avg_br,
                    "duration_ns": dur_ns,
                    "codec": codec,
                }

    # No Xing/Info/VBRI header: inspect consecutive frames (reusing scan_buf!) to detect CBR vs VBR
    is_vbr = False
    pos = first_offset + first_flen
    local_pos = local_first + first_flen
    checked = 1
    while checked < 24 and pos + 4 <= audio_end:
        if local_pos + 4 <= scan_len:
            nxt = _decode_mpeg_header_at(scan_buf, local_pos)
        else:
            fh.seek(pos)
            nxt = _decode_mpeg_header_at(fh.read(4), 0)
        if nxt is None or nxt[0] != ver_id or nxt[1] != layer or nxt[3] != sample_rate:
            break
        if nxt[2] != first_br:
            is_vbr = True
            break
        flen_n = nxt[6]
        pos += flen_n
        local_pos += flen_n
        checked += 1

    eff_audio_size = audio_end - first_offset
    if not is_vbr:
        # CBR duration is exact from audio byte count
        dur_ns = int((eff_audio_size * 8.0 / (first_br * 1000.0)) * GST_SECOND)
        return {
            "sample_rate": sample_rate,
            "channels": channels,
            "bitrate": first_br,
            "duration_ns": dur_ns if dur_ns > 0 else None,
            "codec": codec,
        }

    # Headerless VBR: exact frame walk for small files; defer huge files to Discoverer
    if eff_audio_size <= _MAX_MP3_VBR_WALK_BYTES:
        if local_first + eff_audio_size <= scan_len:
            blob = scan_buf[local_first : local_first + eff_audio_size]
        else:
            fh.seek(first_offset)
            blob = fh.read(eff_audio_size)
        p = 0
        blob_len = len(blob)
        frame_count = 0
        total_samples = 0
        while p + 4 <= blob_len:
            h = _decode_mpeg_header_at(blob, p)
            if h is None:
                break
            frame_count += 1
            total_samples += h[5]
            p += h[6]
        if frame_count > 0 and total_samples > 0:
            dur_ns = (total_samples * GST_SECOND) // sample_rate
            avg_br = _compute_bitrate_kbps(eff_audio_size, dur_ns) or first_br
            return {
                "sample_rate": sample_rate,
                "channels": channels,
                "bitrate": avg_br,
                "duration_ns": dur_ns,
                "codec": codec,
            }

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "bitrate": first_br,
        "duration_ns": None,
        "codec": codec,
    }


def _read_id3v1(fh: Any, file_size: int) -> dict[str, Any] | None:
    if file_size < 128:
        return None
    fh.seek(file_size - 128)
    tail = fh.read(128)
    if len(tail) != 128 or tail[:3] != b"TAG":
        return None
    title = tail[3:33].split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
    artist = tail[33:63].split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
    album = tail[63:93].split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
    year = tail[93:97].split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
    track_num: int | None = None
    if tail[125] == 0 and tail[126] != 0:
        track_num = tail[126]
    genre_idx = tail[127]
    genre = _ID3V1_GENRES[genre_idx] if genre_idx < len(_ID3V1_GENRES) else ""
    return {
        "title": title,
        "artist": artist,
        "album": album,
        "year": year,
        "track_number": track_num,
        "genre": genre,
    }


@dataclass(slots=True)
class _FastParseResult:
    meta: TrackMetadata
    cover_bytes: bytes = b""
    cover_mime: str = ""
    complete: bool = True  # False -> caller should fall back to GstPbutils.Discoverer


_ID3_TEXT_FRAMES: frozenset[str] = frozenset(
    {"TIT2", "TPE1", "TALB", "TPE2", "TCON", "TDRC", "TYER", "TRCK", "TPOS"}
)
_ID3_TEXT_FRAMES_BYTES: frozenset[bytes] = frozenset(
    {b"TIT2", b"TPE1", b"TALB", b"TPE2", b"TCON", b"TDRC", b"TYER", b"TRCK", b"TPOS"}
)


def _apply_id3_text_frame(fid: bytes, raw_body: bytes, meta: TrackMetadata) -> None:
    if not raw_body:
        return
    val = _decode_id3_text(raw_body[0], raw_body[1:])
    if not val:
        return
    if fid == b"TIT2":
        if not meta.title:
            meta.title = val
    elif fid == b"TPE1":
        if not meta.artist:
            meta.artist = val
    elif fid == b"TALB":
        if not meta.album:
            meta.album = val
    elif fid == b"TPE2":
        if not meta.album_artist:
            meta.album_artist = val
    elif fid == b"TCON":
        if not meta.genre:
            meta.genre = _normalize_genre(val)
    elif fid == b"TDRC":
        meta.year = val
    elif fid == b"TYER":
        if not meta.year:
            meta.year = val
    elif fid == b"TRCK":
        if meta.track_number is None:
            meta.track_number = _parse_int_prefix(val)
    elif fid == b"TPOS":
        if meta.disc_number is None:
            meta.disc_number = _parse_int_prefix(val)


def _parse_mp3_internal(
    path: str,
    *,
    extract_cover: bool = False,
    stat_res: os.stat_result | None = None,
) -> _FastParseResult | None:
    try:
        st = stat_res if stat_res is not None else os.stat(path)
    except OSError:
        return None

    file_size = st.st_size
    if file_size < 10:
        return None

    meta = TrackMetadata(mtime=st.st_mtime, file_size=file_size)
    cover_bytes = b""
    cover_mime = ""
    best_cover_is_front = False
    audio_start = 0

    try:
        with open(path, "rb") as fh:
            hdr = fh.read(10)
            if len(hdr) < 10:
                return None

            if hdr[:3] == b"ID3":
                major = hdr[3]
                flags = hdr[5]
                # Fall back to GstPbutils on ID3v2.2, unknown versions, or unsynchronization (0x80)
                if major not in (3, 4) or (flags & 0x80):
                    return None
                tag_size = _decode_synchsafe(hdr[6:10])
                if tag_size is None or 10 + tag_size > file_size:
                    return None
                tag_end = 10 + tag_size
                has_footer = major == 4 and bool(flags & 0x10)
                audio_start = tag_end + (10 if has_footer else 0)

                if tag_size <= _MAX_ID3_BUFFERED_BYTES:
                    # Fast in-memory parse: one read() for the whole ID3v2 tag
                    tag_buf = fh.read(tag_size)
                    if len(tag_buf) < tag_size:
                        return None
                    pos = 0
                    if flags & 0x40:
                        if pos + 4 > tag_size:
                            return None
                        if major == 3:
                            ext_size = struct.unpack_from(">I", tag_buf, pos)[0]
                            pos += 4 + ext_size
                            if pos > tag_size:
                                return None
                        else:
                            ext_size = _decode_synchsafe(tag_buf[pos : pos + 4])
                            if ext_size is None or ext_size < 6 or pos + ext_size > tag_size:
                                return None
                            pos += ext_size

                    unpack_u32 = struct.unpack_from
                    text_frames = _ID3_TEXT_FRAMES_BYTES
                    while pos + 10 <= tag_size:
                        b0 = tag_buf[pos]
                        if b0 == 0:
                            break
                        b1 = tag_buf[pos + 1]
                        b2 = tag_buf[pos + 2]
                        b3 = tag_buf[pos + 3]
                        if not (
                            (48 <= b0 <= 57 or 65 <= b0 <= 90)
                            and (48 <= b1 <= 57 or 65 <= b1 <= 90)
                            and (48 <= b2 <= 57 or 65 <= b2 <= 90)
                            and (48 <= b3 <= 57 or 65 <= b3 <= 90)
                        ):
                            break
                        fid_bytes = tag_buf[pos : pos + 4]
                        if major == 4:
                            s0, s1, s2, s3 = (
                                tag_buf[pos + 4],
                                tag_buf[pos + 5],
                                tag_buf[pos + 6],
                                tag_buf[pos + 7],
                            )
                            if (s0 | s1 | s2 | s3) & 0x80:
                                return None
                            fsize = (s0 << 21) | (s1 << 14) | (s2 << 7) | s3
                        else:
                            fsize = unpack_u32(">I", tag_buf, pos + 4)[0]
                        fflags = (tag_buf[pos + 8] << 8) | tag_buf[pos + 9]
                        body_start = pos + 10
                        frame_end = body_start + fsize
                        if fsize <= 0 or frame_end > tag_size:
                            break

                        if fflags:
                            if major == 3:
                                if fflags & 0x00C0:
                                    if fid_bytes in text_frames or (extract_cover and fid_bytes == b"APIC"):
                                        return None
                                    pos = frame_end
                                    continue
                                if fflags & 0x0020:
                                    if fsize < 1:
                                        pos = frame_end
                                        continue
                                    body_start += 1
                                    fsize -= 1
                            else:
                                if fflags & 0x000E:
                                    if fid_bytes in text_frames or (extract_cover and fid_bytes == b"APIC"):
                                        return None
                                    pos = frame_end
                                    continue
                                if fflags & 0x0040:
                                    if fsize < 1:
                                        pos = frame_end
                                        continue
                                    body_start += 1
                                    fsize -= 1
                                if fflags & 0x0001:
                                    if fsize < 4:
                                        pos = frame_end
                                        continue
                                    body_start += 4
                                    fsize -= 4

                        if fid_bytes in text_frames:
                            if fsize <= 65536:
                                _apply_id3_text_frame(
                                    fid_bytes, tag_buf[body_start:frame_end], meta
                                )
                        elif fid_bytes == b"APIC":
                            if extract_cover and not best_cover_is_front and fsize <= _MAX_COVER_BYTES:
                                parsed_apic = _parse_apic_payload(tag_buf[body_start:frame_end])
                                if parsed_apic is not None:
                                    meta.has_cover = True
                                    pic_type, mime, img_bytes = parsed_apic
                                    if pic_type == 3 or not cover_bytes:
                                        cover_bytes = img_bytes
                                        cover_mime = mime
                                        meta.cover_mime = mime
                                        if pic_type == 3:
                                            best_cover_is_front = True
                            else:
                                peek_end = min(frame_end, body_start + 64)
                                if peek_end - body_start >= 4:
                                    z = tag_buf.find(b"\x00", body_start + 1, peek_end)
                                    raw_m = (
                                        tag_buf[body_start + 1 : z]
                                        .decode("latin-1", errors="replace")
                                        .strip()
                                        if z >= body_start + 1
                                        else ""
                                    )
                                    if raw_m != "-->":
                                        meta.has_cover = True
                                        if not meta.cover_mime and raw_m:
                                            meta.cover_mime = _normalize_mime(raw_m)
                        pos = frame_end
                else:
                    # Streaming path for large ID3v2 tags (skips big embedded covers without reading)
                    if flags & 0x40:
                        ext_raw = fh.read(4)
                        if len(ext_raw) < 4:
                            return None
                        if major == 3:
                            ext_size = struct.unpack(">I", ext_raw)[0]
                            if fh.tell() + ext_size > tag_end:
                                return None
                            fh.seek(ext_size, os.SEEK_CUR)
                        else:
                            ext_size = _decode_synchsafe(ext_raw)
                            if ext_size is None or ext_size < 6 or fh.tell() + (ext_size - 4) > tag_end:
                                return None
                            fh.seek(ext_size - 4, os.SEEK_CUR)

                    text_frames = _ID3_TEXT_FRAMES_BYTES
                    while fh.tell() + 10 <= tag_end:
                        fhdr = fh.read(10)
                        if len(fhdr) < 10 or fhdr[0] == 0:
                            break
                        fid_bytes = fhdr[:4]
                        if not all(48 <= b <= 57 or 65 <= b <= 90 for b in fid_bytes):
                            break
                        if major == 4:
                            fsize = _decode_synchsafe(fhdr[4:8])
                            if fsize is None:
                                return None
                        else:
                            fsize = struct.unpack(">I", fhdr[4:8])[0]
                        fflags = struct.unpack(">H", fhdr[8:10])[0]
                        frame_end = fh.tell() + fsize
                        if fsize <= 0 or frame_end > tag_end:
                            break

                        if major == 3:
                            if fflags & 0x00C0:
                                if fid_bytes in text_frames or (extract_cover and fid_bytes == b"APIC"):
                                    return None
                                fh.seek(frame_end)
                                continue
                            if fflags & 0x0020:
                                if fsize < 1:
                                    fh.seek(frame_end)
                                    continue
                                fh.seek(1, os.SEEK_CUR)
                                fsize -= 1
                        if major == 4:
                            if fflags & 0x000E:
                                if fid_bytes in text_frames or (extract_cover and fid_bytes == b"APIC"):
                                    return None
                                fh.seek(frame_end)
                                continue
                            if fflags & 0x0040:
                                if fsize < 1:
                                    fh.seek(frame_end)
                                    continue
                                fh.seek(1, os.SEEK_CUR)
                                fsize -= 1
                            if fflags & 0x0001:
                                if fsize < 4:
                                    fh.seek(frame_end)
                                    continue
                                fh.seek(4, os.SEEK_CUR)
                                fsize -= 4

                        if fid_bytes in text_frames:
                            if fsize > 65536:
                                fh.seek(frame_end)
                                continue
                            raw_body = fh.read(fsize)
                            _apply_id3_text_frame(fid_bytes, raw_body, meta)
                        elif fid_bytes == b"APIC":
                            if extract_cover and not best_cover_is_front and fsize <= _MAX_COVER_BYTES:
                                parsed_apic = _parse_apic_payload(fh.read(fsize))
                                if parsed_apic is not None:
                                    meta.has_cover = True
                                    pic_type, mime, img_bytes = parsed_apic
                                    if pic_type == 3 or not cover_bytes:
                                        cover_bytes = img_bytes
                                        cover_mime = mime
                                        meta.cover_mime = mime
                                        if pic_type == 3:
                                            best_cover_is_front = True
                            else:
                                peek = fh.read(min(fsize, 64))
                                if len(peek) >= 4:
                                    z = peek.find(b"\x00", 1)
                                    raw_m = (
                                        peek[1:z].decode("latin-1", errors="replace").strip()
                                        if z >= 1
                                        else ""
                                    )
                                    if raw_m != "-->":
                                        meta.has_cover = True
                                        if not meta.cover_mime and raw_m:
                                            meta.cover_mime = _normalize_mime(raw_m)
                            fh.seek(frame_end)
                        else:
                            fh.seek(frame_end)

            id3v1 = _read_id3v1(fh, file_size)
            has_id3v1 = id3v1 is not None
            if id3v1 is not None:
                if not meta.title:
                    meta.title = id3v1["title"]
                if not meta.artist:
                    meta.artist = id3v1["artist"]
                if not meta.album:
                    meta.album = id3v1["album"]
                if not meta.year:
                    meta.year = id3v1["year"]
                if meta.track_number is None:
                    meta.track_number = id3v1["track_number"]
                if not meta.genre:
                    meta.genre = id3v1["genre"]

            audio_info = _parse_mp3_audio_info(fh, audio_start, file_size, has_id3v1)
            if audio_info is None:
                return None

            meta.sample_rate = audio_info["sample_rate"]
            meta.channels = audio_info["channels"]
            meta.bitrate = audio_info["bitrate"]
            meta.duration_ns = audio_info["duration_ns"]
            meta.codec = audio_info["codec"]
            if meta.bitrate is None and meta.duration_ns:
                meta.bitrate = _compute_bitrate_kbps(file_size, meta.duration_ns)
            complete = meta.duration_ns is not None and meta.duration_ns > 0
            meta.discovered = complete
            return _FastParseResult(
                meta=meta,
                cover_bytes=cover_bytes,
                cover_mime=cover_mime or meta.cover_mime,
                complete=complete,
            )
    except OSError:
        return None


def parse_id3v2(path: str, *, extract_cover: bool = False) -> tuple[TrackMetadata, tuple[bytes, str]] | None:
    """Fast pure-Python MP3 (ID3v2.3/v2.4 + ID3v1 + MPEG header) parser.

    Returns ``(TrackMetadata, (cover_bytes, cover_mime))`` or ``None`` if the file
    should fall back to ``GstPbutils.Discoverer`` (e.g. unsync flag, ID3v2.2,
    non-MP3, or corrupt header).
    """
    res = _parse_mp3_internal(path, extract_cover=extract_cover)
    if res is None:
        return None
    return (res.meta, (res.cover_bytes, res.cover_mime))


# ---- Vorbis Comment & FLAC Picture helpers -------------------------------

def _parse_flac_picture_block(data: bytes) -> tuple[int, str, bytes] | None:
    """Parse a binary FLAC METADATA_BLOCK_PICTURE payload into ``(pic_type, mime, bytes)``."""
    if len(data) < 32:
        return None
    offset = 0
    pic_type, mime_len = struct.unpack_from(">II", data, offset)
    offset += 8
    if offset + mime_len + 4 > len(data):
        return None
    raw_mime = data[offset : offset + mime_len].decode("latin-1", errors="replace")
    if raw_mime.strip() == "-->":
        return None
    offset += mime_len
    desc_len = struct.unpack_from(">I", data, offset)[0]
    offset += 4 + desc_len + 16  # skip description + width/height/depth/colors
    if offset + 4 > len(data):
        return None
    img_len = struct.unpack_from(">I", data, offset)[0]
    offset += 4
    if img_len == 0 or offset + img_len > len(data):
        return None
    img_bytes = data[offset : offset + img_len]
    mime = _normalize_mime(raw_mime, img_bytes)
    return (pic_type, mime, img_bytes)


def _apply_vorbis_comments(
    buf: bytes,
    meta: TrackMetadata,
    *,
    extract_cover: bool = False,
) -> tuple[bytes, str]:
    """Parse a Vorbis Comment block into ``meta`` and optionally extract embedded cover."""
    cover_bytes = b""
    cover_mime = ""
    best_is_front = False

    if len(buf) < 8:
        return (cover_bytes, cover_mime)

    offset = 0
    vendor_len = struct.unpack_from("<I", buf, offset)[0]
    offset += 4 + vendor_len
    if offset + 4 > len(buf):
        return (cover_bytes, cover_mime)
    count = struct.unpack_from("<I", buf, offset)[0]
    offset += 4

    for _ in range(min(count, 4096)):
        if offset + 4 > len(buf):
            break
        clen = struct.unpack_from("<I", buf, offset)[0]
        offset += 4
        if offset + clen > len(buf):
            break
        raw_entry = buf[offset : offset + clen]
        offset += clen
        eq = raw_entry.find(b"=")
        if eq <= 0:
            continue
        key = raw_entry[:eq].decode("ascii", errors="ignore").strip().upper()
        if key == "METADATA_BLOCK_PICTURE":
            meta.has_cover = True
            if extract_cover and not best_is_front and clen <= _MAX_COVER_BYTES * 2:
                try:
                    decoded = base64.b64decode(raw_entry[eq + 1 :], validate=False)
                except Exception:
                    continue
                pic = _parse_flac_picture_block(decoded)
                if pic is not None:
                    pic_type, mime, img_bytes = pic
                    if pic_type == 3 or not cover_bytes:
                        cover_bytes = img_bytes
                        cover_mime = mime
                        meta.cover_mime = mime
                        if pic_type == 3:
                            best_is_front = True
            continue

        val = raw_entry[eq + 1 :].decode("utf-8", errors="replace").strip()
        if not val:
            continue
        if key == "TITLE" and not meta.title:
            meta.title = val
        elif key == "ARTIST" and not meta.artist:
            meta.artist = val
        elif key == "ALBUM" and not meta.album:
            meta.album = val
        elif key in ("ALBUMARTIST", "ALBUM ARTIST", "ALBUM_ARTIST") and not meta.album_artist:
            meta.album_artist = val
        elif key == "GENRE" and not meta.genre:
            meta.genre = val
        elif key == "DATE":
            meta.year = val
        elif key == "YEAR" and not meta.year:
            meta.year = val
        elif key in ("TRACKNUMBER", "TRACK") and meta.track_number is None:
            meta.track_number = _parse_int_prefix(val)
        elif key in ("DISCNUMBER", "DISC") and meta.disc_number is None:
            meta.disc_number = _parse_int_prefix(val)

    return (cover_bytes, cover_mime)


def _parse_flac_internal(
    path: str,
    *,
    extract_cover: bool = False,
    stat_res: os.stat_result | None = None,
) -> _FastParseResult | None:
    try:
        st = stat_res if stat_res is not None else os.stat(path)
    except OSError:
        return None

    file_size = st.st_size
    if file_size < 42:
        return None

    meta = TrackMetadata(mtime=st.st_mtime, file_size=file_size, codec="Free Lossless Audio Codec (FLAC)")
    cover_bytes = b""
    cover_mime = ""
    best_is_front = False
    saw_streaminfo = False

    try:
        with open(path, "rb") as fh:
            magic = fh.read(4)
            # Skip occasional prepended ID3v2 header before fLaC marker
            if magic[:3] == b"ID3":
                rest = fh.read(6)
                if len(rest) < 6:
                    return None
                tag_size = _decode_synchsafe(rest[2:6])
                has_footer = magic[3] == 4 and bool(rest[1] & 0x10)
                total_id3 = (10 + tag_size + (10 if has_footer else 0)) if tag_size is not None else -1
                if tag_size is None or total_id3 + 4 > file_size:
                    return None
                fh.seek(total_id3)
                magic = fh.read(4)

            if magic != b"fLaC":
                return None

            while True:
                bhdr = fh.read(4)
                if len(bhdr) < 4:
                    break
                is_last = bool(bhdr[0] & 0x80)
                btype = bhdr[0] & 0x7F
                blen = (bhdr[1] << 16) | (bhdr[2] << 8) | bhdr[3]
                block_end = fh.tell() + blen
                if block_end > file_size:
                    return None

                if btype == 0 and blen >= 34:  # STREAMINFO
                    sinfo = fh.read(34)
                    if len(sinfo) < 34:
                        return None
                    packed = struct.unpack_from(">Q", sinfo, 10)[0]
                    sr = (packed >> 44) & 0xFFFFF
                    channels = ((packed >> 41) & 0x07) + 1
                    total_samples = packed & 0xFFFFFFFFF
                    if sr > 0:
                        meta.sample_rate = sr
                        meta.channels = channels
                        if total_samples > 0:
                            meta.duration_ns = (total_samples * GST_SECOND) // sr
                            meta.bitrate = _compute_bitrate_kbps(file_size, meta.duration_ns)
                    saw_streaminfo = True
                    fh.seek(block_end)
                elif btype == 4 and blen <= _MAX_COVER_BYTES * 2:  # VORBIS_COMMENT
                    vc_bytes = fh.read(blen)
                    c_bytes, c_mime = _apply_vorbis_comments(
                        vc_bytes, meta, extract_cover=extract_cover
                    )
                    if c_bytes and not cover_bytes:
                        cover_bytes = c_bytes
                        cover_mime = c_mime
                elif btype == 6:  # PICTURE
                    if extract_cover and not best_is_front and blen <= _MAX_COVER_BYTES:
                        pic = _parse_flac_picture_block(fh.read(blen))
                        if pic is not None:
                            meta.has_cover = True
                            pic_type, mime, img_bytes = pic
                            if pic_type == 3 or not cover_bytes:
                                cover_bytes = img_bytes
                                cover_mime = mime
                                meta.cover_mime = mime
                                if pic_type == 3:
                                    best_is_front = True
                    else:
                        if blen >= 32:
                            peek = fh.read(min(blen, 80))
                            raw_m = ""
                            if len(peek) >= 8:
                                mlen = struct.unpack_from(">I", peek, 4)[0]
                                if 0 < mlen <= len(peek) - 8:
                                    raw_m = peek[8 : 8 + mlen].decode("latin-1", errors="replace").strip()
                            if raw_m != "-->":
                                meta.has_cover = True
                                if not meta.cover_mime and raw_m:
                                    meta.cover_mime = _normalize_mime(raw_m)
                    fh.seek(block_end)
                else:
                    fh.seek(block_end)

                if is_last:
                    break

            if not saw_streaminfo:
                return None

            complete = meta.duration_ns is not None and meta.duration_ns > 0
            meta.discovered = complete
            return _FastParseResult(
                meta=meta,
                cover_bytes=cover_bytes,
                cover_mime=cover_mime or meta.cover_mime,
                complete=complete,
            )
    except OSError:
        return None


def parse_flac(path: str, *, extract_cover: bool = False) -> tuple[TrackMetadata, tuple[bytes, str]] | None:
    """Fast pure-Python FLAC metadata block parser (STREAMINFO, VORBIS_COMMENT, PICTURE)."""
    res = _parse_flac_internal(path, extract_cover=extract_cover)
    if res is None:
        return None
    return (res.meta, (res.cover_bytes, res.cover_mime))


# ---- Pure-Python Ogg Vorbis / Opus parser --------------------------------

def _read_ogg_packets(fh: Any, max_packets: int = 2) -> tuple[int, list[bytes]] | None:
    """Read the first ``max_packets`` packets from an Ogg bitstream.

    Returns ``(stream_serial, packets)`` or ``None`` if not a valid Ogg file.
    """
    packets: list[bytes] = []
    current_buf = bytearray()
    target_serial: int | None = None
    pages_read = 0

    while len(packets) < max_packets and pages_read < 64:
        hdr = fh.read(27)
        if len(hdr) < 27 or hdr[:4] != b"OggS" or hdr[4] != 0:
            break
        pages_read += 1
        serial = struct.unpack_from("<I", hdr, 14)[0]
        num_segs = hdr[26]
        seg_table = fh.read(num_segs)
        if len(seg_table) < num_segs:
            break
        body_len = sum(seg_table)
        if target_serial is None:
            target_serial = serial
        elif serial != target_serial:
            fh.seek(body_len, os.SEEK_CUR)
            continue

        body = fh.read(body_len)
        if len(body) < body_len:
            break

        pos = 0
        for lace in seg_table:
            current_buf.extend(body[pos : pos + lace])
            pos += lace
            if lace < 255:
                packets.append(bytes(current_buf))
                current_buf.clear()
                if len(packets) >= max_packets:
                    break

    if target_serial is None or not packets:
        return None
    return (target_serial, packets)


def _find_last_ogg_granule(fh: Any, file_size: int, serial: int) -> int | None:
    """Scan tail of Ogg file backwards for the final granule position of ``serial``."""
    tail_start = max(0, file_size - _MAX_OGG_TAIL_SCAN_BYTES)
    fh.seek(tail_start)
    tail = fh.read(file_size - tail_start)
    pos = len(tail)
    while True:
        idx = tail.rfind(b"OggS", 0, pos)
        if idx < 0:
            return None
        if idx + 27 <= len(tail) and tail[idx + 4] == 0 and (tail[idx + 5] & 0xF8) == 0:
            num_segs = tail[idx + 26]
            if idx + 27 + num_segs <= len(tail):
                page_serial = struct.unpack_from("<I", tail, idx + 14)[0]
                granule = struct.unpack_from("<q", tail, idx + 6)[0]
                if page_serial == serial and granule >= 0:
                    return granule
        pos = idx


def _parse_ogg_internal(
    path: str,
    *,
    extract_cover: bool = False,
    stat_res: os.stat_result | None = None,
) -> _FastParseResult | None:
    try:
        st = stat_res if stat_res is not None else os.stat(path)
    except OSError:
        return None

    file_size = st.st_size
    if file_size < 47:
        return None

    meta = TrackMetadata(mtime=st.st_mtime, file_size=file_size)
    cover_bytes = b""
    cover_mime = ""

    try:
        with open(path, "rb") as fh:
            parsed = _read_ogg_packets(fh, max_packets=2)
            if parsed is None:
                return None
            serial, packets = parsed
            pkt0 = packets[0]

            is_vorbis = len(pkt0) >= 30 and pkt0[:7] == b"\x01vorbis"
            is_opus = len(pkt0) >= 19 and pkt0[:8] == b"OpusHead"
            if not is_vorbis and not is_opus:
                return None

            pre_skip = 0
            if is_vorbis:
                meta.codec = "Vorbis"
                meta.channels = pkt0[11]
                sr = struct.unpack_from("<I", pkt0, 12)[0]
                if sr > 0:
                    meta.sample_rate = sr
                br_nom = struct.unpack_from("<i", pkt0, 20)[0]
                if br_nom > 0:
                    meta.bitrate = max(1, round(br_nom / 1000))
                if len(packets) >= 2 and packets[1].startswith(b"\x03vorbis"):
                    cover_bytes, cover_mime = _apply_vorbis_comments(
                        packets[1][7:], meta, extract_cover=extract_cover
                    )
            else:  # Opus
                meta.codec = "Opus"
                meta.channels = pkt0[9]
                pre_skip = struct.unpack_from("<H", pkt0, 10)[0]
                # Opus always decodes on a 48 kHz clock
                meta.sample_rate = 48000
                if len(packets) >= 2 and packets[1].startswith(b"OpusTags"):
                    cover_bytes, cover_mime = _apply_vorbis_comments(
                        packets[1][8:], meta, extract_cover=extract_cover
                    )

            granule = _find_last_ogg_granule(fh, file_size, serial)
            if granule is not None and granule > 0:
                if is_vorbis and meta.sample_rate:
                    meta.duration_ns = (granule * GST_SECOND) // meta.sample_rate
                elif is_opus:
                    samples = max(0, granule - pre_skip)
                    if samples > 0:
                        meta.duration_ns = (samples * GST_SECOND) // 48000

            if not meta.bitrate and meta.duration_ns:
                meta.bitrate = _compute_bitrate_kbps(file_size, meta.duration_ns)

            complete = meta.duration_ns is not None and meta.duration_ns > 0
            meta.discovered = complete
            return _FastParseResult(
                meta=meta,
                cover_bytes=cover_bytes,
                cover_mime=cover_mime or meta.cover_mime,
                complete=complete,
            )
    except OSError:
        return None


def parse_ogg(path: str, *, extract_cover: bool = False) -> tuple[TrackMetadata, tuple[bytes, str]] | None:
    """Fast pure-Python Ogg Vorbis / Opus parser (ID + Comment headers + tail granule duration)."""
    res = _parse_ogg_internal(path, extract_cover=extract_cover)
    if res is None:
        return None
    return (res.meta, (res.cover_bytes, res.cover_mime))


# ---- Optional mutagen acceleration ---------------------------------------

def _parse_with_mutagen(
    path: str,
    *,
    extract_cover: bool = False,
    stat_res: os.stat_result | None = None,
) -> _FastParseResult | None:
    if not _ensure_mutagen():
        return None
    try:
        st = stat_res if stat_res is not None else os.stat(path)
        audio = _mutagen.File(path, easy=True)
        if audio is None or getattr(audio, "info", None) is None:
            return None
        info = audio.info
        meta = TrackMetadata(mtime=st.st_mtime, file_size=st.st_size)
        dur = getattr(info, "length", None)
        if isinstance(dur, (int, float)) and dur > 0:
            meta.duration_ns = int(dur * GST_SECOND)
        sr = getattr(info, "sample_rate", None)
        if isinstance(sr, int) and sr > 0:
            meta.sample_rate = sr
        ch = getattr(info, "channels", None)
        if isinstance(ch, int) and ch > 0:
            meta.channels = ch
        br = getattr(info, "bitrate", None)
        if isinstance(br, (int, float)) and br > 0:
            meta.bitrate = max(1, round(br / 1000)) if br >= 1000 else int(br)
        elif meta.duration_ns:
            meta.bitrate = _compute_bitrate_kbps(st.st_size, meta.duration_ns)
        meta.codec = type(audio).__name__

        def _first(key: str) -> str:
            vals = audio.get(key)
            if isinstance(vals, (list, tuple)) and vals:
                return str(vals[0]).strip()
            if isinstance(vals, str):
                return vals.strip()
            return ""

        meta.title = _first("title")
        meta.artist = _first("artist")
        meta.album = _first("album")
        meta.album_artist = _first("albumartist")
        meta.genre = _first("genre")
        meta.year = _first("date")
        meta.track_number = _parse_int_prefix(_first("tracknumber"))
        meta.disc_number = _parse_int_prefix(_first("discnumber"))

        cover_bytes = b""
        cover_mime = ""
        raw_audio = _mutagen.File(path, easy=False)
        if raw_audio is not None:
            raw_tags = getattr(raw_audio, "tags", None)
            pictures = getattr(raw_audio, "pictures", None)
            if raw_tags and hasattr(raw_tags, "getall"):
                apics = raw_tags.getall("APIC")
                valid_apics = [
                    a for a in apics if getattr(a, "data", None) and getattr(a, "mime", "").strip() != "-->"
                ]
                if valid_apics:
                    chosen = next((a for a in valid_apics if getattr(a, "type", None) == 3), valid_apics[0])
                    meta.has_cover = True
                    raw_m = getattr(chosen, "mime", "")
                    if extract_cover:
                        cover_bytes = bytes(chosen.data)
                        cover_mime = _normalize_mime(raw_m, cover_bytes)
                        meta.cover_mime = cover_mime
                    else:
                        meta.cover_mime = _normalize_mime(raw_m)
            elif raw_tags and "covr" in raw_tags and raw_tags["covr"]:
                meta.has_cover = True
                if extract_cover:
                    cov = raw_tags["covr"][0]
                    cover_bytes = bytes(cov)
                    cover_mime = _sniff_image_mime(cover_bytes)
                    meta.cover_mime = cover_mime
            elif pictures:
                valid_pics = [
                    p for p in pictures if getattr(p, "data", None) and getattr(p, "mime", "").strip() != "-->"
                ]
                if valid_pics:
                    chosen = next((p for p in valid_pics if getattr(p, "type", None) == 3), valid_pics[0])
                    meta.has_cover = True
                    raw_m = getattr(chosen, "mime", "")
                    if extract_cover:
                        cover_bytes = bytes(chosen.data)
                        cover_mime = _normalize_mime(raw_m, cover_bytes)
                        meta.cover_mime = cover_mime
                    else:
                        meta.cover_mime = _normalize_mime(raw_m)

        complete = meta.duration_ns is not None and meta.duration_ns > 0
        meta.discovered = complete
        return _FastParseResult(meta=meta, cover_bytes=cover_bytes, cover_mime=cover_mime, complete=complete)
    except Exception:
        return None


# ---- Warning-free GStreamer tag & cover-art extraction -------------------

def _merge_discoverer_tags(info: GstPbutils.DiscovererInfo) -> Gst.TagList:
    """Merge container and primary audio stream tags without deprecated ``info.get_tags()``."""
    merged = Gst.TagList.new_empty()
    stream_info = info.get_stream_info()
    if stream_info is not None:
        container_tags = stream_info.get_tags()
        if container_tags is not None:
            res = merged.merge(container_tags, Gst.TagMergeMode.KEEP)
            if res is not None:
                merged = res

    audio_streams = info.get_audio_streams()
    if audio_streams:
        audio_tags = audio_streams[0].get_tags()
        if audio_tags is not None:
            res = merged.merge(audio_tags, Gst.TagMergeMode.REPLACE)
            if res is not None:
                merged = res
    return merged


def _get_tag_str(tags: Gst.TagList, name: str) -> str:
    ok, val = tags.get_string(name)
    return val.strip() if ok and isinstance(val, str) else ""


def _get_tag_uint(tags: Gst.TagList, name: str) -> int | None:
    ok, val = tags.get_uint(name)
    return int(val) if ok and val > 0 else None


def _get_tag_year(tags: Gst.TagList) -> str:
    ok_dt, dt = tags.get_date_time(Gst.TAG_DATE_TIME)
    if ok_dt and dt is not None:
        iso = dt.to_iso8601_string()
        if iso:
            return iso.strip()
    ok_d, gdate = tags.get_date(Gst.TAG_DATE)
    if ok_d and gdate is not None and gdate.valid():
        year = gdate.get_year()
        if year > 0:
            return f"{year:04d}"
    return ""


def _sample_mime_and_type(sample: Gst.Sample) -> tuple[str, Any]:
    mime = ""
    caps = sample.get_caps()
    if caps is not None and caps.get_size() > 0:
        s0 = caps.get_structure(0)
        if s0 is not None:
            mime = s0.get_name() or ""
    img_type = None
    info_s = sample.get_info()
    if info_s is not None and info_s.has_field("image-type"):
        img_type = info_s.get_value("image-type")
    return (mime, img_type)


def extract_cover_art_from_tags(tags: Gst.TagList | None) -> tuple[bytes, str]:
    """Leak-free extraction of embedded cover art from a ``Gst.TagList``.

    Prefers ``GstTag.TagImageType.FRONT_COVER`` and falls back to the first valid
    image in ``Gst.TAG_IMAGE`` or ``Gst.TAG_PREVIEW_IMAGE``. Uses
    ``Gst.Buffer.extract_dup`` so no mapped GstBuffer references can leak.
    """
    if tags is None:
        return (b"", "")
    _ensure_gst_init()

    fallback_sample: tuple[Gst.Sample, str] | None = None

    for tag_name in (Gst.TAG_IMAGE, Gst.TAG_PREVIEW_IMAGE):
        count = tags.get_tag_size(tag_name)
        for i in range(count):
            ok, sample = tags.get_sample_index(tag_name, i)
            if not ok or sample is None:
                continue
            buf = sample.get_buffer()
            if buf is None or buf.get_size() == 0 or buf.get_size() > _MAX_COVER_BYTES:
                continue
            mime, img_type = _sample_mime_and_type(sample)
            if img_type == GstTag.TagImageType.FRONT_COVER:
                data = buf.extract_dup(0, buf.get_size())
                if data:
                    return (bytes(data), _normalize_mime(mime, data))
            if fallback_sample is None:
                fallback_sample = (sample, mime)

    if fallback_sample is not None:
        sample, mime = fallback_sample
        buf = sample.get_buffer()
        if buf is not None and buf.get_size() > 0:
            data = buf.extract_dup(0, buf.get_size())
            if data:
                return (bytes(data), _normalize_mime(mime, data))

    return (b"", "")


def _detect_cover_presence_in_tags(tags: Gst.TagList) -> tuple[bool, str]:
    for tag_name in (Gst.TAG_IMAGE, Gst.TAG_PREVIEW_IMAGE):
        count = tags.get_tag_size(tag_name)
        found_valid = False
        first_mime = ""
        for i in range(count):
            ok, sample = tags.get_sample_index(tag_name, i)
            if not ok or sample is None:
                continue
            buf = sample.get_buffer()
            if buf is None or buf.get_size() == 0 or buf.get_size() > _MAX_COVER_BYTES:
                continue
            found_valid = True
            mime, img_type = _sample_mime_and_type(sample)
            norm = _normalize_mime(mime)
            if img_type == GstTag.TagImageType.FRONT_COVER:
                return (True, norm)
            if not first_mime:
                first_mime = norm
        if found_valid:
            return (True, first_mime)
    return (False, "")


def _meta_from_discoverer_info(
    info: GstPbutils.DiscovererInfo,
    *,
    mtime: float,
    file_size: int,
    extract_cover: bool = False,
) -> tuple[TrackMetadata, tuple[bytes, str]]:
    tags = _merge_discoverer_tags(info)
    audio_streams = info.get_audio_streams()
    primary = audio_streams[0] if audio_streams else None

    dur_raw = info.get_duration()
    duration_ns = int(dur_raw) if (dur_raw != Gst.CLOCK_TIME_NONE and 0 < dur_raw <= _CLOCK_TIME_MAX) else None

    sample_rate: int | None = None
    channels: int | None = None
    bitrate_bps: int = 0

    if primary is not None:
        sr = primary.get_sample_rate()
        if sr and sr > 0:
            sample_rate = int(sr)
        ch = primary.get_channels()
        if ch and ch > 0:
            channels = int(ch)
        br = primary.get_bitrate()
        if br and br > 0:
            bitrate_bps = int(br)

    if bitrate_bps <= 0:
        bitrate_bps = _get_tag_uint(tags, Gst.TAG_BITRATE) or _get_tag_uint(tags, Gst.TAG_NOMINAL_BITRATE) or 0

    bitrate_kbps: int | None = None
    if bitrate_bps > 0:
        bitrate_kbps = max(1, round(bitrate_bps / 1000)) if bitrate_bps >= 1000 else int(bitrate_bps)
    elif duration_ns is not None and duration_ns > 0 and file_size > 0:
        bitrate_kbps = _compute_bitrate_kbps(file_size, duration_ns)

    cover_pair = (b"", "")
    if extract_cover:
        cover_pair = extract_cover_art_from_tags(tags)
        has_cover = bool(cover_pair[0])
        cover_mime = cover_pair[1]
    else:
        has_cover, cover_mime = _detect_cover_presence_in_tags(tags)

    meta = TrackMetadata(
        title=_get_tag_str(tags, Gst.TAG_TITLE),
        artist=_get_tag_str(tags, Gst.TAG_ARTIST),
        album=_get_tag_str(tags, Gst.TAG_ALBUM),
        album_artist=_get_tag_str(tags, Gst.TAG_ALBUM_ARTIST),
        genre=_get_tag_str(tags, Gst.TAG_GENRE),
        year=_get_tag_year(tags),
        track_number=_get_tag_uint(tags, Gst.TAG_TRACK_NUMBER),
        disc_number=_get_tag_uint(tags, Gst.TAG_ALBUM_VOLUME_NUMBER),
        duration_ns=duration_ns,
        bitrate=bitrate_kbps,
        sample_rate=sample_rate,
        channels=channels,
        codec=_get_tag_str(tags, Gst.TAG_AUDIO_CODEC),
        has_cover=has_cover,
        cover_mime=cover_mime,
        mtime=mtime,
        file_size=file_size,
        discovered=True,
    )
    return (meta, cover_pair)


def _merge_metadata(fast: TrackMetadata, gst_meta: TrackMetadata) -> TrackMetadata:
    """Combine partial fast-parsed tags with GStreamer Discoverer stream info."""
    return TrackMetadata(
        title=gst_meta.title or fast.title,
        artist=gst_meta.artist or fast.artist,
        album=gst_meta.album or fast.album,
        album_artist=gst_meta.album_artist or fast.album_artist,
        genre=gst_meta.genre or fast.genre,
        year=gst_meta.year or fast.year,
        track_number=gst_meta.track_number if gst_meta.track_number is not None else fast.track_number,
        disc_number=gst_meta.disc_number if gst_meta.disc_number is not None else fast.disc_number,
        duration_ns=gst_meta.duration_ns if gst_meta.duration_ns is not None else fast.duration_ns,
        bitrate=gst_meta.bitrate if gst_meta.bitrate is not None else fast.bitrate,
        sample_rate=gst_meta.sample_rate if gst_meta.sample_rate is not None else fast.sample_rate,
        channels=gst_meta.channels if gst_meta.channels is not None else fast.channels,
        codec=gst_meta.codec or fast.codec,
        has_cover=gst_meta.has_cover or fast.has_cover,
        cover_mime=gst_meta.cover_mime or fast.cover_mime,
        mtime=gst_meta.mtime or fast.mtime,
        file_size=gst_meta.file_size or fast.file_size,
        discovered=gst_meta.discovered or fast.discovered,
    )


# ---- MetadataExtractor ---------------------------------------------------

class MetadataExtractor:
    """Hybrid metadata and cover-art extractor (fast binary parsers + GstPbutils fallback)."""

    def __init__(
        self,
        timeout_ns: int = DEFAULT_DISCOVER_TIMEOUT_NS,
        *,
        use_mutagen: bool = True,
    ) -> None:
        self.timeout_ns = max(GST_SECOND // 10, int(timeout_ns))
        self.use_mutagen = bool(use_mutagen)
        self._tls = threading.local()

    def _get_sync_discoverer(self) -> GstPbutils.Discoverer:
        _ensure_gst_init()
        disc = getattr(self._tls, "discoverer", None)
        if disc is None:
            disc = GstPbutils.Discoverer.new(self.timeout_ns)
            self._tls.discoverer = disc
        return disc

    def _fast_parse(
        self,
        path: str,
        *,
        extract_cover: bool = False,
        stat_res: os.stat_result | None = None,
    ) -> _FastParseResult | None:
        ext = os.path.splitext(path)[1].lower()
        res: _FastParseResult | None = None
        if ext == ".mp3":
            res = _parse_mp3_internal(path, extract_cover=extract_cover, stat_res=stat_res)
        elif ext == ".flac":
            res = _parse_flac_internal(path, extract_cover=extract_cover, stat_res=stat_res)
        elif ext in (".ogg", ".oga", ".opus"):
            res = _parse_ogg_internal(path, extract_cover=extract_cover, stat_res=stat_res)

        if res is None and self.use_mutagen and _ensure_mutagen():
            res = _parse_with_mutagen(path, extract_cover=extract_cover, stat_res=stat_res)
        return res

    def extract_fast(self, path: str, *, require_duration: bool = True) -> TrackMetadata | None:
        """Attempt pure-Python binary extraction; returns ``None`` if fallback is needed."""
        res = self._fast_parse(path, extract_cover=False)
        if res is None:
            return None
        if require_duration and not res.complete:
            return None
        return res.meta

    def extract_cover_fast(self, path: str) -> tuple[bytes, str]:
        """Fast pure-Python embedded cover art extraction for MP3/FLAC/OGG/Opus."""
        res = self._fast_parse(path, extract_cover=True)
        if res is None or not res.cover_bytes:
            return (b"", "")
        return (res.cover_bytes, res.cover_mime)

    def discover_sync(
        self,
        path: str,
        *,
        extract_cover: bool = False,
    ) -> tuple[TrackMetadata | None, tuple[bytes, str]]:
        """Run synchronous ``GstPbutils.Discoverer`` on ``path`` without deprecation warnings."""
        abs_path = _fast_abspath(path)
        try:
            st = os.stat(abs_path)
        except OSError:
            return (None, (b"", ""))

        _load_gst()
        try:
            uri = path_to_uri(abs_path)
            disc = self._get_sync_discoverer()
            info = disc.discover_uri(uri)
        except GLib.Error:
            return (None, (b"", ""))
        except Exception:
            return (None, (b"", ""))

        if info is None or info.get_result() != GstPbutils.DiscovererResult.OK:
            return (None, (b"", ""))
        if not info.get_audio_streams():
            return (None, (b"", ""))

        return _meta_from_discoverer_info(
            info,
            mtime=st.st_mtime,
            file_size=st.st_size,
            extract_cover=extract_cover,
        )

    def extract(self, path: str, *, allow_gstreamer: bool = True) -> TrackMetadata:
        """Extract metadata via fast binary parsers with GStreamer Discoverer fallback.

        Never raises on corrupt or unreadable audio files; returns a minimal
        ``TrackMetadata`` with ``discovered=False`` when extraction fails.
        """
        abs_path = _fast_abspath(path)
        try:
            st = os.stat(abs_path)
        except OSError:
            return TrackMetadata(discovered=False)

        fast_res = self._fast_parse(abs_path, extract_cover=False, stat_res=st)
        if fast_res is not None and fast_res.complete:
            return fast_res.meta

        if allow_gstreamer:
            gst_meta, _ = self.discover_sync(abs_path, extract_cover=False)
            if gst_meta is not None:
                return _merge_metadata(fast_res.meta, gst_meta) if fast_res is not None else gst_meta

        if fast_res is not None:
            return fast_res.meta
        return TrackMetadata(mtime=st.st_mtime, file_size=st.st_size, discovered=False)

    def extract_cover(self, path: str, *, allow_gstreamer: bool = True) -> tuple[bytes, str]:
        """Extract embedded cover art bytes and MIME type (fast binary first, Discoverer fallback)."""
        abs_path = _fast_abspath(path)
        try:
            st = os.stat(abs_path)
        except OSError:
            return (b"", "")

        fast_res = self._fast_parse(abs_path, extract_cover=True, stat_res=st)
        if fast_res is not None:
            if fast_res.cover_bytes:
                return (fast_res.cover_bytes, fast_res.cover_mime)
            # If the fast parser fully parsed a supported container and saw no cover frame,
            # skip spawning GStreamer Discoverer unnecessarily.
            if fast_res.complete and not fast_res.meta.has_cover:
                return (b"", "")

        if allow_gstreamer:
            _, cover_pair = self.discover_sync(abs_path, extract_cover=True)
            return cover_pair
        return (b"", "")


# ---- MetadataManager (caching + async GstPbutils.Discoverer queue) -------

@dataclass
class _AsyncBatch:
    remaining: int
    on_track_updated: Callable[[Track], None] | None
    on_finished: Callable[[], None] | None
    finished_called: bool = False


class MetadataManager:
    """High-level metadata coordinator with SQLite caching, cover LRU, and async discovery."""

    def __init__(
        self,
        cache: MetadataCache | None = None,
        extractor: MetadataExtractor | None = None,
        *,
        cover_cache_size: int = 16,
        cover_cache_max_bytes: int = 8 * 1024 * 1024,
        timeout_ns: int = DEFAULT_DISCOVER_TIMEOUT_NS,
    ) -> None:
        self.cache = cache
        self.extractor = extractor if extractor is not None else MetadataExtractor(timeout_ns=timeout_ns)
        self._cover_cache_size = max(1, int(cover_cache_size))
        self._cover_cache_max_bytes = max(0, int(cover_cache_max_bytes))
        self._timeout_ns = max(GST_SECOND // 10, int(timeout_ns))

        # In-memory LRU keyed by (abs_path, mtime, file_size) -> (cover_bytes, mime)
        self._cover_lock = threading.RLock()
        self._cover_lru: OrderedDict[tuple[str, float, int], tuple[bytes, str]] = OrderedDict()
        self._cover_lru_bytes: int = 0

        # Async discovery worker state (dedicated GLib.MainContext + GstPbutils.Discoverer)
        self._async_lock = threading.RLock()
        self._worker_thread: threading.Thread | None = None
        self._worker_ctx: GLib.MainContext | None = None
        self._worker_loop: GLib.MainLoop | None = None
        self._worker_ready = threading.Event()
        self._discoverer: GstPbutils.Discoverer | None = None
        self._stopping = False
        self._pending_uris: dict[str, list[tuple[_AsyncBatch, Track, str, float, int]]] = {}
        self._active_batches: set[int] = set()

    # ---- Synchronous & batch cache operations -----------------------------

    def get_metadata(
        self,
        path: str,
        *,
        use_cache: bool = True,
        allow_gstreamer: bool = True,
    ) -> TrackMetadata:
        """Read-through cached metadata lookup for a single file."""
        abs_path = _fast_abspath(path)
        try:
            st = os.stat(abs_path)
        except OSError:
            return TrackMetadata(discovered=False)

        if use_cache and self.cache is not None:
            cached = self.cache.get(abs_path, st.st_mtime, st.st_size)
            if cached is not None:
                return cached

        meta = self.extractor.extract(abs_path, allow_gstreamer=allow_gstreamer)
        if use_cache and self.cache is not None and meta.discovered:
            try:
                self.cache.put(abs_path, meta)
            except Exception:
                pass
        return meta

    def hydrate_tracks(self, tracks: Sequence[Track]) -> list[Track]:
        """Batch-populate ``Track.meta`` from SQLite cache; returns remaining cache misses."""
        if not tracks:
            return []
        if self.cache is None:
            return [t for t in tracks if not t.meta.discovered]

        stat_keys: list[tuple[str, float, int]] = []
        path_map: list[tuple[Track, str, float, int]] = []
        misses: list[Track] = []

        for track in tracks:
            if track.meta.discovered:
                continue
            abs_path = _fast_abspath(track.path)
            try:
                st = os.stat(abs_path)
            except OSError:
                misses.append(track)
                continue
            stat_keys.append((abs_path, st.st_mtime, st.st_size))
            path_map.append((track, abs_path, st.st_mtime, st.st_size))

        cached_map = self.cache.get_many(stat_keys) if stat_keys else {}
        for track, abs_path, _mt, _sz in path_map:
            hit = cached_map.get(abs_path)
            if hit is not None:
                track.meta = hit
            else:
                misses.append(track)
        return misses

    def discover_sync(
        self,
        tracks: Sequence[Track],
        *,
        on_track_updated: Callable[[Track], None] | None = None,
        use_cache: bool = True,
        allow_gstreamer: bool = True,
    ) -> int:
        """Synchronously hydrate and discover metadata for all ``tracks``."""
        if not tracks:
            return 0
        already_discovered = {id(t) for t in tracks if t.meta.discovered}
        pending = self.hydrate_tracks(tracks) if use_cache else list(tracks)
        updated = 0
        if use_cache:
            pending_ids = {id(t) for t in pending}
            for tr in tracks:
                if id(tr) not in pending_ids and id(tr) not in already_discovered and tr.meta.discovered:
                    updated += 1
                    if on_track_updated is not None:
                        self._safe_callback(on_track_updated, tr)

        to_store: list[tuple[str, TrackMetadata]] = []
        for tr in pending:
            abs_path = _fast_abspath(tr.path)
            meta = self.extractor.extract(abs_path, allow_gstreamer=allow_gstreamer)
            tr.meta = meta
            if meta.discovered:
                updated += 1
                to_store.append((abs_path, meta))
            if on_track_updated is not None:
                self._safe_callback(on_track_updated, tr)

        if use_cache and self.cache is not None and to_store:
            try:
                self.cache.put_many(to_store)
            except Exception:
                pass
        return updated

    # ---- Cover art retrieval with SQLite + memory LRU caching -------------

    def _lru_get(self, key: tuple[str, float, int]) -> tuple[bytes, str] | None:
        with self._cover_lock:
            val = self._cover_lru.get(key)
            if val is not None:
                self._cover_lru.move_to_end(key)
            return val

    def _lru_put(self, key: tuple[str, float, int], value: tuple[bytes, str]) -> None:
        entry_size = len(value[0])
        with self._cover_lock:
            if entry_size > 0 and self._cover_cache_max_bytes > 0 and entry_size > self._cover_cache_max_bytes:
                return
            old = self._cover_lru.pop(key, None)
            if old is not None:
                self._cover_lru_bytes -= len(old[0])
            self._cover_lru[key] = value
            self._cover_lru_bytes += entry_size
            self._cover_lru.move_to_end(key)
            while (
                len(self._cover_lru) > self._cover_cache_size
                or (self._cover_cache_max_bytes > 0 and self._cover_lru_bytes > self._cover_cache_max_bytes)
            ):
                _k, evicted = self._cover_lru.popitem(last=False)
                self._cover_lru_bytes -= len(evicted[0])

    def get_cover_art(
        self,
        track_path: str,
        *,
        allow_gstreamer: bool = True,
    ) -> tuple[bytes, str]:
        """Fetch embedded cover art ``(bytes, mime)`` with memory LRU and SQLite cache.

        Caches both positive hits and empty sentinels for coverless tracks so
        repeated UI renders never re-probe the filesystem or GStreamer.
        """
        abs_path = _fast_abspath(track_path)
        try:
            st = os.stat(abs_path)
        except OSError:
            return (b"", "")

        key = (abs_path, st.st_mtime, st.st_size)
        mem_hit = self._lru_get(key)
        if mem_hit is not None:
            return mem_hit

        cached_meta: TrackMetadata | None = None
        if self.cache is not None:
            try:
                row = self.cache.get_with_cover(abs_path, st.st_mtime, st.st_size)
            except Exception:
                row = None
            if row is not None:
                cached_meta, blob = row
                if blob:
                    mime = cached_meta.cover_mime or _sniff_image_mime(blob)
                    result = (blob, mime)
                    self._lru_put(key, result)
                    return result
                if not cached_meta.has_cover:
                    # Cached row already proves this file has no cover art
                    sentinel = (b"", "")
                    self._lru_put(key, sentinel)
                    return sentinel

        # Extract via fast binary parser first, then Discoverer fallback
        fast_res = self.extractor._fast_parse(abs_path, extract_cover=True, stat_res=st)
        cover_bytes = b""
        cover_mime = ""
        meta_to_save: TrackMetadata | None = cached_meta

        if fast_res is not None:
            if fast_res.cover_bytes:
                cover_bytes = fast_res.cover_bytes
                cover_mime = fast_res.cover_mime
                if meta_to_save is None and fast_res.complete:
                    meta_to_save = fast_res.meta
            elif not (fast_res.complete and not fast_res.meta.has_cover):
                if allow_gstreamer:
                    gst_meta, gst_cover = self.extractor.discover_sync(abs_path, extract_cover=True)
                    cover_bytes, cover_mime = gst_cover
                    if meta_to_save is None and gst_meta is not None:
                        meta_to_save = _merge_metadata(fast_res.meta, gst_meta)
        elif allow_gstreamer:
            gst_meta, gst_cover = self.extractor.discover_sync(abs_path, extract_cover=True)
            cover_bytes, cover_mime = gst_cover
            if meta_to_save is None and gst_meta is not None:
                meta_to_save = gst_meta

        result = (cover_bytes, cover_mime) if cover_bytes else (b"", "")
        authoritative = bool(cover_bytes) or allow_gstreamer or (fast_res is not None and fast_res.complete)
        if authoritative:
            self._lru_put(key, result)

        # Write back to SQLite cache without clobbering existing tags
        if self.cache is not None and authoritative:
            if meta_to_save is None:
                meta_to_save = self.extractor.extract(abs_path, allow_gstreamer=allow_gstreamer)
            if meta_to_save.discovered:
                meta_to_save.has_cover = bool(cover_bytes)
                meta_to_save.cover_mime = cover_mime if cover_bytes else ""
                try:
                    self.cache.put(
                        abs_path,
                        meta_to_save,
                        cover_blob=cover_bytes if cover_bytes else None,
                    )
                except Exception:
                    pass

        return result

    # ---- Live GStreamer TAG bus message updates ---------------------------

    def apply_live_tags(
        self,
        track: Track,
        tags: Mapping[str, Any] | Gst.TagList,
    ) -> bool:
        """Apply live tags from a GStreamer ``TAG`` bus message to ``track.meta``.

        Persists changes to ``MetadataCache`` when configured. Returns ``True``
        if any metadata field on ``track`` changed.
        """
        tag_dict: dict[str, Any]
        if isinstance(tags, Mapping):
            tag_dict = dict(tags)
        else:
            _load_gst()
            if isinstance(tags, Gst.TagList):
                tag_dict = {}
                for key, gst_key in (
                    ("title", Gst.TAG_TITLE),
                    ("artist", Gst.TAG_ARTIST),
                    ("album", Gst.TAG_ALBUM),
                    ("album_artist", Gst.TAG_ALBUM_ARTIST),
                    ("genre", Gst.TAG_GENRE),
                    ("codec", Gst.TAG_AUDIO_CODEC),
                ):
                    s = _get_tag_str(tags, gst_key)
                    if s:
                        tag_dict[key] = s
                if "codec" not in tag_dict:
                    fallback_codec = _get_tag_str(tags, Gst.TAG_CODEC)
                    if fallback_codec:
                        tag_dict["codec"] = fallback_codec
                yr = _get_tag_year(tags)
                if yr:
                    tag_dict["year"] = yr
                tn = _get_tag_uint(tags, Gst.TAG_TRACK_NUMBER)
                if tn is not None:
                    tag_dict["track_number"] = tn
                dn = _get_tag_uint(tags, Gst.TAG_ALBUM_VOLUME_NUMBER)
                if dn is not None:
                    tag_dict["disc_number"] = dn
                br = _get_tag_uint(tags, Gst.TAG_BITRATE) or _get_tag_uint(tags, Gst.TAG_NOMINAL_BITRATE)
                if br is not None:
                    tag_dict["bitrate_bps"] = br
                cov_bytes, cov_mime = extract_cover_art_from_tags(tags)
                if cov_bytes:
                    tag_dict["cover_bytes"] = cov_bytes
                    tag_dict["cover_mime"] = cov_mime
            else:
                return False

        meta = track.meta
        changed = False

        def _set_str(attr: str, *keys: str) -> None:
            nonlocal changed
            for k in keys:
                val = tag_dict.get(k)
                if isinstance(val, str):
                    cleaned = val.strip()
                    if cleaned:
                        if getattr(meta, attr) != cleaned:
                            setattr(meta, attr, cleaned)
                            changed = True
                        return

        _set_str("title", "title")
        _set_str("artist", "artist")
        _set_str("album", "album")
        _set_str("album_artist", "album_artist", "album-artist")
        _set_str("genre", "genre")
        _set_str("year", "year", "date", "datetime")
        _set_str("codec", "codec", "audio_codec", "audio-codec")

        def _set_pos_int(attr: str, *keys: str) -> None:
            nonlocal changed
            for k in keys:
                val = tag_dict.get(k)
                if val is None or isinstance(val, bool):
                    continue
                try:
                    ival = int(val)
                except (TypeError, ValueError):
                    continue
                if ival > 0:
                    if getattr(meta, attr) != ival:
                        setattr(meta, attr, ival)
                        changed = True
                    return

        _set_pos_int("track_number", "track_number", "track-number")
        _set_pos_int("disc_number", "disc_number", "album-disc-number", "album-volume-number")
        _set_pos_int("sample_rate", "sample_rate", "sample-rate")
        _set_pos_int("channels", "channels")
        _set_pos_int("duration_ns", "duration_ns")

        # Bitrate: support explicit bps/kbps keys as well as generic "bitrate" / "nominal-bitrate"
        br_kbps: int | None = None
        if "bitrate_kbps" in tag_dict and not isinstance(tag_dict["bitrate_kbps"], bool):
            try:
                v = int(tag_dict["bitrate_kbps"])
                if v > 0:
                    br_kbps = v
            except (TypeError, ValueError):
                pass
        elif "bitrate_bps" in tag_dict and not isinstance(tag_dict["bitrate_bps"], bool):
            try:
                v = int(tag_dict["bitrate_bps"])
                if v > 0:
                    br_kbps = max(1, round(v / 1000))
            except (TypeError, ValueError):
                pass
        else:
            for k in ("bitrate", "nominal-bitrate", "nominal_bitrate"):
                raw = tag_dict.get(k)
                if raw is None or isinstance(raw, bool):
                    continue
                try:
                    v = int(raw)
                except (TypeError, ValueError):
                    continue
                if v > 0:
                    # GStreamer bus TAG messages report bits/sec (>= 8000 for real audio)
                    br_kbps = max(1, round(v / 1000)) if v >= 8000 else v
                    break

        if br_kbps is not None and meta.bitrate != br_kbps:
            meta.bitrate = br_kbps
            changed = True

        cover_blob: bytes | None = None
        raw_cover = tag_dict.get("cover_bytes")
        if isinstance(raw_cover, (bytes, bytearray)) and len(raw_cover) > 0:
            cover_blob = bytes(raw_cover)
            raw_mime = tag_dict.get("cover_mime")
            mime = _normalize_mime(raw_mime if isinstance(raw_mime, str) else "", cover_blob)
            if not meta.has_cover or meta.cover_mime != mime:
                meta.has_cover = True
                meta.cover_mime = mime
                changed = True

        if changed or cover_blob is not None:
            abs_path = _fast_abspath(track.path)
            if meta.mtime == 0.0 and meta.file_size == 0:
                try:
                    st = os.stat(abs_path)
                    meta.mtime = st.st_mtime
                    meta.file_size = st.st_size
                except OSError:
                    pass
            if changed:
                meta.discovered = True
            if cover_blob is not None and (meta.mtime > 0.0 or meta.file_size > 0):
                self._lru_put((abs_path, meta.mtime, meta.file_size), (cover_blob, meta.cover_mime))
            if self.cache is not None and (meta.mtime > 0.0 or meta.file_size > 0):
                try:
                    self.cache.put(abs_path, meta, cover_blob=cover_blob)
                except Exception:
                    pass

        return changed

    # ---- Asynchronous background discovery via GstPbutils.Discoverer ------

    @staticmethod
    def _post_to_context(ctx: GLib.MainContext, fn: Callable[[], bool]) -> None:
        """Schedule ``fn`` to run once on ``ctx`` (PyGObject-safe replacement for ``ctx.invoke``)."""
        _load_gst()
        src = GLib.Idle()
        src.set_callback(fn)
        src.attach(ctx)

    @staticmethod
    def _safe_callback(cb: Callable[..., Any] | None, *args: Any) -> None:
        if cb is None:
            return
        try:
            cb(*args)
        except Exception:
            pass

    def _ensure_worker_started(self) -> GLib.MainContext:
        _load_gst()
        with self._async_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive() and not self._stopping:
                assert self._worker_ctx is not None
                return self._worker_ctx

            self._stopping = False
            self._worker_ready.clear()
            ctx = GLib.MainContext.new()
            loop = GLib.MainLoop.new(ctx, False)
            self._worker_ctx = ctx
            self._worker_loop = loop
            t = threading.Thread(
                target=self._worker_main,
                args=(ctx, loop),
                name="mp3play-metadata-discoverer",
                daemon=True,
            )
            self._worker_thread = t
            t.start()

        self._worker_ready.wait(timeout=5.0)
        return ctx

    def _worker_main(self, ctx: GLib.MainContext, loop: GLib.MainLoop) -> None:
        _ensure_gst_init()
        ctx.push_thread_default()
        disc: GstPbutils.Discoverer | None = None
        try:
            disc = GstPbutils.Discoverer.new(self._timeout_ns)
            disc.connect("discovered", self._on_gst_discovered)
            disc.connect("finished", self._on_gst_finished)
            disc.start()
            with self._async_lock:
                self._discoverer = disc
                should_run = not self._stopping
            self._worker_ready.set()
            if should_run:
                loop.run()
        finally:
            if disc is not None:
                try:
                    disc.stop()
                except Exception:
                    pass
            with self._async_lock:
                if self._discoverer is disc:
                    self._discoverer = None
                    self._pending_uris.clear()
            ctx.pop_thread_default()

    def _decrement_batch(self, batch: _AsyncBatch) -> None:
        fire = False
        with self._async_lock:
            batch.remaining -= 1
            if batch.remaining <= 0 and not batch.finished_called:
                batch.finished_called = True
                self._active_batches.discard(id(batch))
                fire = True
        if fire:
            self._safe_callback(batch.on_finished)

    def _on_gst_discovered(
        self,
        _discoverer: GstPbutils.Discoverer,
        info: GstPbutils.DiscovererInfo,
        error: GLib.Error | None,
    ) -> None:
        uri = info.get_uri() if info is not None else ""
        with self._async_lock:
            entries = self._pending_uris.pop(uri, [])
        if not entries:
            return

        ok = (
            error is None
            and info is not None
            and info.get_result() == GstPbutils.DiscovererResult.OK
            and bool(info.get_audio_streams())
        )

        # Build metadata once per URI (entries share the same file)
        _, _, abs_path, mtime, file_size = entries[0]
        cover_blob: bytes | None = None
        if ok:
            meta, cover_pair = _meta_from_discoverer_info(
                info,
                mtime=mtime,
                file_size=file_size,
                extract_cover=True,
            )
            if cover_pair[0]:
                cover_blob = cover_pair[0]
                self._lru_put((abs_path, mtime, file_size), cover_pair)
            else:
                self._lru_put((abs_path, mtime, file_size), (b"", ""))
            if self.cache is not None:
                try:
                    self.cache.put(abs_path, meta, cover_blob=cover_blob)
                except Exception:
                    pass
        else:
            meta = TrackMetadata(mtime=mtime, file_size=file_size, discovered=False)

        for batch, track, _p, _mt, _sz in entries:
            # Copy metadata per Track instance so tracks never alias mutable slots
            track.meta = _copy_metadata(meta)
            self._safe_callback(batch.on_track_updated, track)
            self._decrement_batch(batch)

    def _on_gst_finished(self, _discoverer: GstPbutils.Discoverer) -> None:
        # GStreamer emits `discovered` for every URI accepted by `discover_uri_async`
        # (including errors/timeouts). Do not blindly wipe `_pending_uris` here because
        # an overlapping batch may have queued fresh URIs before a prior batch's
        # `finished` signal is dispatched on the MainContext.
        return

    def discover_async(
        self,
        tracks: Sequence[Track],
        on_track_updated: Callable[[Track], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        *,
        use_fast: bool = True,
        force: bool = False,
    ) -> int:
        """Queue ``tracks`` for non-blocking background metadata discovery.

        Pipeline per track:
          1. Batch read-through lookup in ``MetadataCache`` (SQLite).
          2. Fast pure-Python binary parser (ID3v2/FLAC/OGG/Opus) when ``use_fast=True``.
          3. ``GstPbutils.Discoverer.discover_uri_async()`` fallback with SQLite write-back.

        Returns the number of tracks accepted into the discovery batch.
        """
        track_list = list(tracks)
        if not track_list:
            self._safe_callback(on_finished)
            return 0

        ctx = self._ensure_worker_started()
        batch = _AsyncBatch(
            remaining=len(track_list),
            on_track_updated=on_track_updated,
            on_finished=on_finished,
        )
        with self._async_lock:
            self._active_batches.add(id(batch))

        def _process_batch() -> bool:
            if self._stopping:
                for _ in track_list:
                    self._decrement_batch(batch)
                return False

            # Step 1: stat & batch SQLite cache lookup
            stat_keys: list[tuple[str, float, int]] = []
            track_infos: list[tuple[Track, str, os.stat_result | None]] = []
            for tr in track_list:
                abs_path = _fast_abspath(tr.path)
                try:
                    st: os.stat_result | None = os.stat(abs_path)
                except OSError:
                    st = None
                track_infos.append((tr, abs_path, st))
                if st is not None and not force and not tr.meta.discovered:
                    stat_keys.append((abs_path, st.st_mtime, st.st_size))

            cached_map: dict[str, TrackMetadata] = {}
            if self.cache is not None and stat_keys and not force:
                try:
                    cached_map = self.cache.get_many(stat_keys)
                except Exception:
                    cached_map = {}

            fast_store: list[tuple[str, TrackMetadata]] = []
            to_discover: list[tuple[Track, str, float, int]] = []

            for tr, abs_path, st in track_infos:
                if self._stopping:
                    self._decrement_batch(batch)
                    continue
                if st is None:
                    tr.meta = TrackMetadata(discovered=False)
                    self._safe_callback(batch.on_track_updated, tr)
                    self._decrement_batch(batch)
                    continue
                if not force and tr.meta.discovered:
                    self._decrement_batch(batch)
                    continue
                hit = cached_map.get(abs_path)
                if hit is not None:
                    tr.meta = _copy_metadata(hit)
                    self._safe_callback(batch.on_track_updated, tr)
                    self._decrement_batch(batch)
                    continue

                if use_fast:
                    fast_res = self.extractor._fast_parse(abs_path, extract_cover=False, stat_res=st)
                    if fast_res is not None and fast_res.complete:
                        tr.meta = fast_res.meta
                        fast_store.append((abs_path, fast_res.meta))
                        self._safe_callback(batch.on_track_updated, tr)
                        self._decrement_batch(batch)
                        continue

                to_discover.append((tr, abs_path, st.st_mtime, st.st_size))

            if self.cache is not None and fast_store:
                try:
                    self.cache.put_many(fast_store)
                except Exception:
                    pass

            # Step 3: queue remaining tracks onto GstPbutils.Discoverer
            disc = self._discoverer
            for tr, abs_path, mtime, file_size in to_discover:
                if self._stopping or disc is None:
                    self._decrement_batch(batch)
                    continue
                try:
                    uri = path_to_uri(abs_path)
                except Exception:
                    tr.meta = TrackMetadata(mtime=mtime, file_size=file_size, discovered=False)
                    self._safe_callback(batch.on_track_updated, tr)
                    self._decrement_batch(batch)
                    continue

                with self._async_lock:
                    already_inflight = uri in self._pending_uris
                    self._pending_uris.setdefault(uri, []).append((batch, tr, abs_path, mtime, file_size))

                if not already_inflight:
                    queued = disc.discover_uri_async(uri)
                    if not queued:
                        with self._async_lock:
                            failed = self._pending_uris.pop(uri, [])
                        for f_batch, f_tr, _p, f_mt, f_sz in failed:
                            f_tr.meta = TrackMetadata(mtime=f_mt, file_size=f_sz, discovered=False)
                            self._safe_callback(f_batch.on_track_updated, f_tr)
                            self._decrement_batch(f_batch)

            return False

        self._post_to_context(ctx, _process_batch)
        return len(track_list)

    def stop(self, timeout: float = 3.0) -> None:
        """Cleanly stop the background ``GstPbutils.Discoverer`` and worker thread."""
        with self._async_lock:
            self._stopping = True
            ctx = self._worker_ctx
            loop = self._worker_loop
            thread = self._worker_thread

        if ctx is not None and loop is not None:
            def _shutdown() -> bool:
                loop.quit()
                return False

            try:
                self._post_to_context(ctx, _shutdown)
            except Exception:
                try:
                    loop.quit()
                except Exception:
                    pass

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.1, float(timeout)))

        with self._async_lock:
            self._worker_thread = None
            self._worker_ctx = None
            self._worker_loop = None
            self._discoverer = None
            self._pending_uris.clear()
            self._active_batches.clear()

    def close(self, *, close_cache: bool = False) -> None:
        """Stop background discovery and clear memory caches."""
        self.stop()
        with self._cover_lock:
            self._cover_lru.clear()
            self._cover_lru_bytes = 0
        if close_cache and self.cache is not None:
            self.cache.close()

    def __enter__(self) -> MetadataManager:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
