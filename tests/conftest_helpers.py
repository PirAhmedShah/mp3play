"""Reusable audio-fixture generators for mp3play test suites.

Uses GStreamer (audiotestsrc + encoders/muxers) and Pillow to synthesize
real, playable audio files with embedded metadata tags and APIC cover art.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import io
import math
from pathlib import Path
import threading
from typing import Any

from PIL import Image
import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstTag", "1.0")
from gi.repository import GObject, Gst, GstTag  # noqa: E402

__all__ = [
    "make_cover_png",
    "create_test_audio",
    "create_test_library",
]

_GST_INIT_LOCK = threading.Lock()
_GST_INITIALIZED = False


def _ensure_gst_init() -> None:
    global _GST_INITIALIZED
    if _GST_INITIALIZED:
        return
    with _GST_INIT_LOCK:
        if not _GST_INITIALIZED:
            Gst.init(None)
            _GST_INITIALIZED = True


def make_cover_png(
    rgb: tuple[int, int, int],
    size: tuple[int, int] = (64, 64),
) -> bytes:
    """Create a valid PNG image in memory filled with ``rgb``."""
    w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"cover size must be positive, got {size!r}")
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    img = Image.new("RGB", (w, h), (r, g, b))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_taglist(
    tags: Mapping[str, Any] | None,
    cover_rgb: tuple[int, int, int] | None,
    fmt: str,
) -> Gst.TagList | None:
    has_tags = bool(tags)
    has_cover = cover_rgb is not None and fmt == "mp3"
    if not has_tags and not has_cover:
        return None

    tl = Gst.TagList.new_empty()
    if tags:
        str_map = {
            "title": Gst.TAG_TITLE,
            "artist": Gst.TAG_ARTIST,
            "album": Gst.TAG_ALBUM,
            "album_artist": Gst.TAG_ALBUM_ARTIST,
            "genre": Gst.TAG_GENRE,
        }
        for key, gst_tag in str_map.items():
            val = tags.get(key)
            if val is not None and str(val):
                tl.add_value(Gst.TagMergeMode.REPLACE, gst_tag, str(val))

        track_val = tags.get("track_number", tags.get("track"))
        if track_val is not None:
            tl.add_value(
                Gst.TagMergeMode.REPLACE,
                Gst.TAG_TRACK_NUMBER,
                GObject.Value(GObject.TYPE_UINT, max(1, int(track_val))),
            )

        disc_val = tags.get("disc_number", tags.get("disc"))
        if disc_val is not None:
            tl.add_value(
                Gst.TagMergeMode.REPLACE,
                Gst.TAG_ALBUM_VOLUME_NUMBER,
                GObject.Value(GObject.TYPE_UINT, max(1, int(disc_val))),
            )

        year_val = tags.get("year", tags.get("date"))
        if year_val is not None and str(year_val).strip():
            year_digits = str(year_val).strip()[:4]
            if year_digits.isdigit():
                dt = Gst.DateTime.new_y(int(year_digits))
                tl.add_value(
                    Gst.TagMergeMode.REPLACE,
                    Gst.TAG_DATE_TIME,
                    GObject.Value(Gst.DateTime, dt),
                )

    if has_cover and cover_rgb is not None:
        png_bytes = make_cover_png(cover_rgb)
        sample = GstTag.tag_image_data_to_image_sample(
            png_bytes, GstTag.TagImageType.FRONT_COVER
        )
        if sample is None:
            raise RuntimeError("Failed to build GstTag image sample for cover art")
        tl.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_IMAGE, sample)

    return tl


def create_test_audio(
    path: str | Path,
    duration_secs: float = 1.0,
    freq: float = 440.0,
    fmt: str = "mp3",
    tags: Mapping[str, Any] | None = None,
    cover_rgb: tuple[int, int, int] | None = None,
) -> Path:
    """Generate a valid playable audio file using GStreamer.

    Supported formats: ``"mp3"``, ``"flac"``, ``"ogg"``, ``"wav"``, ``"opus"``.
    For ``"mp3"``, writes ID3v2 tags and optional embedded PNG APIC cover art.
    For ``"flac"``, ``"ogg"``, and ``"opus"``, writes Vorbis/FLAC metadata tags.
    """
    _ensure_gst_init()

    fmt_clean = fmt.strip().lstrip(".").lower()

    if isinstance(duration_secs, bool) or not math.isfinite(float(duration_secs)) or float(duration_secs) <= 0:
        raise ValueError(f"duration_secs must be a positive finite number, got {duration_secs!r}")
    if isinstance(freq, bool) or not math.isfinite(float(freq)) or float(freq) < 0:
        raise ValueError(f"freq must be a non-negative finite number, got {freq!r}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sample_rate = 48000 if fmt_clean == "opus" else 44100
    samples_per_buf = 1024
    num_buffers = max(1, math.ceil(float(duration_secs) * sample_rate / samples_per_buf))

    pipeline = Gst.Pipeline.new(f"mp3play-testgen-{fmt_clean}")
    src = Gst.ElementFactory.make("audiotestsrc", "src")
    caps_filter = Gst.ElementFactory.make("capsfilter", "caps")
    conv = Gst.ElementFactory.make("audioconvert", "conv")
    sink = Gst.ElementFactory.make("filesink", "sink")
    if not all((pipeline, src, caps_filter, conv, sink)):
        raise RuntimeError("Missing core GStreamer elements for test audio generation")

    src.set_property("wave", 0)  # sine
    src.set_property("freq", float(freq))
    src.set_property("volume", 0.5)
    src.set_property("samplesperbuffer", samples_per_buf)
    src.set_property("num-buffers", num_buffers)
    caps_filter.set_property(
        "caps",
        Gst.Caps.from_string(f"audio/x-raw,rate={sample_rate},channels=2"),
    )
    sink.set_property("location", str(out_path))

    chain: list[Gst.Element] = [src, caps_filter, conv]

    if fmt_clean == "mp3":
        enc = Gst.ElementFactory.make("lamemp3enc", "enc")
        mux = Gst.ElementFactory.make("id3mux", "mux") or Gst.ElementFactory.make("id3v2mux", "mux")
        if not enc or not mux:
            raise RuntimeError("Missing GStreamer MP3 elements (lamemp3enc / id3mux|id3v2mux)")
        chain.extend([enc, mux])
    elif fmt_clean == "flac":
        enc = Gst.ElementFactory.make("flacenc", "enc")
        if not enc:
            raise RuntimeError("Missing GStreamer FLAC encoder (flacenc)")
        enc.set_property("quality", 0)  # fastest compression for tests
        chain.append(enc)
    elif fmt_clean == "ogg":
        enc = Gst.ElementFactory.make("vorbisenc", "enc")
        mux = Gst.ElementFactory.make("oggmux", "mux")
        if not enc or not mux:
            raise RuntimeError("Missing GStreamer Ogg/Vorbis elements (vorbisenc / oggmux)")
        chain.extend([enc, mux])
    elif fmt_clean == "opus":
        enc = Gst.ElementFactory.make("opusenc", "enc")
        mux = Gst.ElementFactory.make("oggmux", "mux")
        if not enc or not mux:
            raise RuntimeError("Missing GStreamer Opus elements (opusenc / oggmux)")
        chain.extend([enc, mux])
    elif fmt_clean == "wav":
        enc = Gst.ElementFactory.make("wavenc", "enc")
        if not enc:
            raise RuntimeError("Missing GStreamer WAV encoder (wavenc)")
        chain.append(enc)
    else:
        raise ValueError(
            f"Unsupported audio format {fmt!r}; expected one of mp3, flac, ogg, opus, wav"
        )

    chain.append(sink)

    for elem in chain:
        pipeline.add(elem)
    for a, b in zip(chain, chain[1:]):
        if not a.link(b):
            raise RuntimeError(f"Failed to link {a.get_name()} -> {b.get_name()} for {fmt_clean}")

    taglist = _build_taglist(tags, cover_rgb, fmt_clean)
    if taglist is not None and fmt_clean != "wav":
        sent = [False]

        def _inject_tags(pad: Gst.Pad, _info: Gst.PadProbeInfo) -> Gst.PadProbeReturn:
            if not sent[0]:
                sent[0] = True
                pad.push_event(Gst.Event.new_tag(taglist))
            return Gst.PadProbeReturn.REMOVE

        conv.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, _inject_tags)

    bus = pipeline.get_bus()
    succeeded = False
    try:
        ret = pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError(f"GStreamer failed to start pipeline for {out_path}")
        msg = bus.timed_pop_filtered(
            10 * Gst.SECOND,
            Gst.MessageType.EOS | Gst.MessageType.ERROR,
        )
        if msg is None:
            raise TimeoutError(f"Timed out generating test audio: {out_path}")
        if msg.type == Gst.MessageType.ERROR:
            err, debug = msg.parse_error()
            raise RuntimeError(f"GStreamer error generating {out_path}: {err.message} ({debug})")
        succeeded = True
    finally:
        pipeline.set_state(Gst.State.NULL)
        if not succeeded:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Generated audio file is missing or empty: {out_path}")

    return out_path


_LIBRARY_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "rel_dir": "Artist Alpha/Neon Horizons",
        "stem": "01_sunrise_overture",
        "fmt": "mp3",
        "duration": 0.4,
        "freq": 261.63,
        "cover_rgb": (243, 139, 168),
        "tags": {
            "title": "Sunrise Overture",
            "artist": "Artist Alpha",
            "album": "Neon Horizons",
            "album_artist": "Artist Alpha",
            "genre": "Electronic",
            "year": "2023",
            "track_number": 1,
            "disc_number": 1,
        },
    },
    {
        "rel_dir": "Artist Alpha/Neon Horizons",
        "stem": "02_midnight_drive",
        "fmt": "mp3",
        "duration": 0.5,
        "freq": 329.63,
        "cover_rgb": (137, 180, 250),
        "tags": {
            "title": "Midnight Drive",
            "artist": "Artist Alpha",
            "album": "Neon Horizons",
            "album_artist": "Artist Alpha",
            "genre": "Synthwave",
            "year": "2023",
            "track_number": 2,
            "disc_number": 1,
        },
    },
    {
        "rel_dir": "Artist Beta/Acoustic Sessions",
        "stem": "01_rainy_cafe",
        "fmt": "mp3",
        "duration": 0.45,
        "freq": 392.0,
        "cover_rgb": (166, 227, 161),
        "tags": {
            "title": "Rainy Café",
            "artist": "Artist Beta",
            "album": "Acoustic Sessions",
            "album_artist": "Artist Beta",
            "genre": "Acoustic",
            "year": "2021",
            "track_number": 1,
            "disc_number": 1,
        },
    },
    {
        "rel_dir": "Artist Beta/Acoustic Sessions",
        "stem": "02_velvet_jazz",
        "fmt": "flac",
        "duration": 0.35,
        "freq": 440.0,
        "cover_rgb": None,
        "tags": {
            "title": "Velvet Jazz",
            "artist": "Artist Beta",
            "album": "Acoustic Sessions",
            "album_artist": "Artist Beta",
            "genre": "Jazz",
            "year": "2021",
            "track_number": 2,
            "disc_number": 1,
        },
    },
    {
        "rel_dir": "Singles",
        "stem": "05_aurora_drift",
        "fmt": "ogg",
        "duration": 0.4,
        "freq": 523.25,
        "cover_rgb": None,
        "tags": {
            "title": "Aurora Drift",
            "artist": "Gamma Collective",
            "album": "Polar Singles",
            "album_artist": "Gamma Collective",
            "genre": "Ambient",
            "year": "2024",
            "track_number": 5,
            "disc_number": 1,
        },
    },
)


def create_test_library(
    tmp_dir: str | Path,
    count: int = 5,
    *,
    formats: Sequence[str] | None = None,
) -> list[Path]:
    """Create a multi-track nested test library with varied tags and cover art.

    Designed for fast test execution (<0.5s for ``count=5``).
    Pass ``formats=("mp3",)`` to force a specific format sequence.
    """
    root = Path(tmp_dir)
    root.mkdir(parents=True, exist_ok=True)
    if count <= 0:
        return []

    created: list[Path] = []
    for i in range(count):
        base = _LIBRARY_PRESETS[i % len(_LIBRARY_PRESETS)]
        fmt = (
            formats[i % len(formats)].lstrip(".").lower()
            if formats
            else str(base["fmt"])
        )
        cycle = i // len(_LIBRARY_PRESETS)
        suffix = f"_{cycle + 1}" if cycle > 0 else ""
        stem = f"{base['stem']}{suffix}"
        out_path = root / str(base["rel_dir"]) / f"{stem}.{fmt}"

        tags = dict(base["tags"])
        if cycle > 0:
            tags["title"] = f"{tags['title']} ({cycle + 1})"
            tags["track_number"] = int(tags["track_number"]) + cycle * len(_LIBRARY_PRESETS)

        cover_rgb = base["cover_rgb"] if fmt == "mp3" else None
        if fmt == "mp3" and cover_rgb is None:
            cover_rgb = (203, 166, 247)

        created.append(
            create_test_audio(
                out_path,
                duration_secs=float(base["duration"]),
                freq=float(base["freq"]) + cycle * 20.0,
                fmt=fmt,
                tags=tags,
                cover_rgb=cover_rgb,
            )
        )
    return created
