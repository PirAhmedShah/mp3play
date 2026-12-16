"""Comprehensive unit tests for mp3play.metadata and mp3play.playlist."""

from __future__ import annotations

import base64
from pathlib import Path
import os
import struct
import tempfile
import threading
import time
import unittest
from unittest import mock
import warnings

from PIL import Image
import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstTag", "1.0")
from gi.repository import GObject, Gst, GstTag  # noqa: E402

from mp3play.config import MetadataCache
from mp3play.metadata import (
    MetadataExtractor,
    MetadataManager,
    extract_cover_art_from_tags,
    parse_flac,
    parse_id3v2,
    parse_ogg,
    path_to_uri,
)
from mp3play.models import RepeatMode, SortKey, Track, TrackMetadata
from mp3play.parsers import GST_SECOND
from mp3play.playlist import (
    Playlist,
    collect_paths,
    export_m3u8,
    export_pls,
    fuzzy_score,
    load_m3u,
    load_pls,
)
from tests.conftest_helpers import create_test_audio, create_test_library, make_cover_png


# ---- Binary fixture builders for pure-Python parser edge-case tests ------


def _synchsafe(n: int) -> bytes:
    return bytes(
        (
            (n >> 21) & 0x7F,
            (n >> 14) & 0x7F,
            (n >> 7) & 0x7F,
            n & 0x7F,
        )
    )


def _mpeg1_l3_frame(bitrate_kbps: int = 128, *, crc: bool = False, payload: bytes = b"") -> bytes:
    """Build a syntactically valid MPEG-1 Layer 3 stereo 44.1 kHz frame."""
    br_table = {
        32: 1, 40: 2, 48: 3, 56: 4, 64: 5, 80: 6, 96: 7,
        112: 8, 128: 9, 160: 10, 192: 11, 224: 12, 256: 13, 320: 14,
    }
    br_idx = br_table[bitrate_kbps]
    # MPEG1 (11), Layer3 (01), protection_bit (0 if crc else 1)
    b0 = 0xFF
    b1 = 0xFA if crc else 0xFB
    # br_idx (4 bits), sr=44100 (00), padding=0, private=0
    b2 = (br_idx << 4)
    # stereo (00), mode_ext=00, copyright=0, orig=1, emphasis=00
    b3 = 0x04
    frame_len = (144 * bitrate_kbps * 1000) // 44100
    hdr = bytes((b0, b1, b2, b3))
    body = payload[: frame_len - 4].ljust(frame_len - 4, b"\x00")
    return hdr + body


def _make_id3_frame(
    fid: str,
    body: bytes,
    *,
    major: int = 4,
    flags: int = 0,
) -> bytes:
    size_bytes = _synchsafe(len(body)) if major == 4 else struct.pack(">I", len(body))
    return fid.encode("ascii") + size_bytes + struct.pack(">H", flags) + body


def _make_apic_body(
    mime: str,
    pic_type: int,
    img_bytes: bytes,
    *,
    encoding: int = 3,
    desc: str = "",
) -> bytes:
    if encoding == 1:
        desc_bytes = b"\xff\xfe" + desc.encode("utf-16-le") + b"\x00\x00"
    elif encoding == 2:
        desc_bytes = desc.encode("utf-16-be") + b"\x00\x00"
    elif encoding == 3:
        desc_bytes = desc.encode("utf-8") + b"\x00"
    else:
        desc_bytes = desc.encode("latin-1") + b"\x00"
    return (
        bytes((encoding,))
        + mime.encode("latin-1")
        + b"\x00"
        + bytes((pic_type,))
        + desc_bytes
        + img_bytes
    )


def _make_flac_picture_payload(pic_type: int, mime: str, img_bytes: bytes, desc: str = "") -> bytes:
    mime_b = mime.encode("latin-1")
    desc_b = desc.encode("utf-8")
    return (
        struct.pack(">II", pic_type, len(mime_b))
        + mime_b
        + struct.pack(">I", len(desc_b))
        + desc_b
        + struct.pack(">IIII", 16, 16, 24, 0)
        + struct.pack(">I", len(img_bytes))
        + img_bytes
    )


def _make_vorbis_comment_block(vendor: str, comments: list[tuple[str, str]]) -> bytes:
    vb = vendor.encode("utf-8")
    parts = [struct.pack("<I", len(vb)), vb, struct.pack("<I", len(comments))]
    for k, v in comments:
        entry = f"{k}={v}".encode("utf-8")
        parts.append(struct.pack("<I", len(entry)))
        parts.append(entry)
    return b"".join(parts)


def _make_ogg_page(
    packet: bytes,
    *,
    serial: int,
    seq: int,
    granule: int,
    header_type: int = 0,
) -> bytes:
    # Split packet into Ogg lacing segments (max 255 bytes each; exact multiple needs trailing 0)
    segs: list[int] = []
    rem = len(packet)
    while rem >= 255:
        segs.append(255)
        rem -= 255
    segs.append(rem)
    assert len(segs) <= 255
    hdr = struct.pack(
        "<4sBBqIIIB",
        b"OggS",
        0,
        header_type,
        granule,
        serial,
        seq,
        0,  # CRC unused by our fast parser
        len(segs),
    )
    return hdr + bytes(segs) + packet


# ---- Part 1: Metadata Tests ----------------------------------------------


class TestFastParsersVsDiscoverer(unittest.TestCase):
    """Compare pure-Python fast binary parsers against GstPbutils.Discoverer on real audio."""

    _tmp: tempfile.TemporaryDirectory[str]
    _root: Path
    _files: dict[str, Path]
    _tags: dict[str, object]
    _cover_rgb: tuple[int, int, int]

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="mp3play_meta_test_")
        cls._root = Path(cls._tmp.name)
        cls._cover_rgb = (42, 180, 210)
        cls._tags = {
            "title": "Neon Skyline",
            "artist": "Synth Pioneer",
            "album": "Midnight Circuit",
            "album_artist": "Synth Collective",
            "genre": "Electronic",
            "year": "2024",
            "track_number": 3,
            "disc_number": 2,
        }
        cls._files = {}
        for fmt in ("mp3", "flac", "ogg", "opus", "wav"):
            p = cls._root / f"fixture.{fmt}"
            create_test_audio(
                p,
                duration_secs=0.5,
                freq=440.0,
                fmt=fmt,
                tags=cls._tags,
                cover_rgb=cls._cover_rgb if fmt == "mp3" else None,
            )
            cls._files[fmt] = p

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_mp3_fast_vs_discoverer_and_cover_art(self) -> None:
        mp3_path = str(self._files["mp3"])
        ext = MetadataExtractor()

        parsed = parse_id3v2(mp3_path, extract_cover=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        fast_meta, (fast_cov, fast_mime) = parsed

        disc_meta, (disc_cov, disc_mime) = ext.discover_sync(mp3_path, extract_cover=True)
        self.assertIsNotNone(disc_meta)
        assert disc_meta is not None

        for attr in ("title", "artist", "album", "album_artist", "genre", "year", "track_number", "disc_number"):
            self.assertEqual(getattr(fast_meta, attr), getattr(disc_meta, attr), f"mismatch on {attr}")
            self.assertEqual(getattr(fast_meta, attr), self._tags[attr])

        self.assertEqual(fast_meta.sample_rate, 44100)
        self.assertEqual(disc_meta.sample_rate, 44100)
        self.assertEqual(fast_meta.channels, 2)
        self.assertEqual(disc_meta.channels, 2)
        self.assertIsNotNone(fast_meta.duration_ns)
        self.assertIsNotNone(disc_meta.duration_ns)
        assert fast_meta.duration_ns is not None and disc_meta.duration_ns is not None
        self.assertAlmostEqual(fast_meta.duration_ns / GST_SECOND, disc_meta.duration_ns / GST_SECOND, delta=0.05)
        self.assertTrue(fast_meta.has_cover)
        self.assertTrue(disc_meta.has_cover)
        self.assertEqual(fast_mime, "image/png")
        self.assertEqual(disc_mime, "image/png")
        self.assertGreater(len(fast_cov), 0)
        self.assertEqual(fast_cov, disc_cov)

        # Decode extracted PNG via Pillow and check pixel color
        with Image.open(os.path.join(self._root, "check_cov.png")) if False else Image.open(
            __import__("io").BytesIO(fast_cov)
        ) as img:
            self.assertEqual(img.size, (64, 64))
            self.assertEqual(img.getpixel((10, 10)), self._cover_rgb)

    def test_flac_fast_vs_discoverer_and_bitrate_fallback(self) -> None:
        flac_path = self._files["flac"]
        ext = MetadataExtractor()

        parsed = parse_flac(str(flac_path), extract_cover=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        fast_meta, (fast_cov, _) = parsed

        disc_meta, (disc_cov, _) = ext.discover_sync(str(flac_path), extract_cover=True)
        self.assertIsNotNone(disc_meta)
        assert disc_meta is not None

        for attr in (
            "title", "artist", "album", "album_artist", "genre", "year",
            "track_number", "disc_number", "sample_rate", "channels", "duration_ns", "bitrate",
        ):
            self.assertEqual(getattr(fast_meta, attr), getattr(disc_meta, attr), f"FLAC mismatch on {attr}")

        # Verify Discoverer bitrate fallback formula when stream bitrate is 0
        assert disc_meta.duration_ns is not None
        expected_br = int(flac_path.stat().st_size * 8 / (disc_meta.duration_ns / GST_SECOND) / 1000)
        self.assertEqual(disc_meta.bitrate, expected_br)
        self.assertEqual(fast_cov, b"")
        self.assertEqual(disc_cov, b"")

    def test_ogg_vorbis_fast_vs_discoverer(self) -> None:
        ogg_path = str(self._files["ogg"])
        ext = MetadataExtractor()

        parsed = parse_ogg(ogg_path, extract_cover=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        fast_meta, _ = parsed

        disc_meta, _ = ext.discover_sync(ogg_path, extract_cover=True)
        self.assertIsNotNone(disc_meta)
        assert disc_meta is not None

        for attr in (
            "title", "artist", "album", "album_artist", "genre", "year",
            "track_number", "disc_number", "sample_rate", "channels", "duration_ns", "bitrate",
        ):
            self.assertEqual(getattr(fast_meta, attr), getattr(disc_meta, attr), f"OGG mismatch on {attr}")

    def test_opus_fast_vs_discoverer_and_bitrate_fallback(self) -> None:
        opus_path = self._files["opus"]
        ext = MetadataExtractor()

        parsed = parse_ogg(str(opus_path), extract_cover=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        fast_meta, _ = parsed

        disc_meta, _ = ext.discover_sync(str(opus_path), extract_cover=True)
        self.assertIsNotNone(disc_meta)
        assert disc_meta is not None

        for attr in (
            "title", "artist", "album", "album_artist", "genre", "year",
            "track_number", "disc_number", "sample_rate", "channels", "duration_ns", "bitrate",
        ):
            self.assertEqual(getattr(fast_meta, attr), getattr(disc_meta, attr), f"Opus mismatch on {attr}")

        self.assertEqual(fast_meta.sample_rate, 48000)
        assert disc_meta.duration_ns is not None
        expected_br = int(opus_path.stat().st_size * 8 / (disc_meta.duration_ns / GST_SECOND) / 1000)
        self.assertEqual(disc_meta.bitrate, expected_br)

    def test_wav_falls_back_to_discoverer(self) -> None:
        wav_path = str(self._files["wav"])
        ext = MetadataExtractor(use_mutagen=False)

        self.assertIsNone(ext.extract_fast(wav_path))
        meta = ext.extract(wav_path, allow_gstreamer=True)
        self.assertTrue(meta.discovered)
        self.assertEqual(meta.sample_rate, 44100)
        self.assertEqual(meta.channels, 2)
        self.assertIsNotNone(meta.duration_ns)
        assert meta.duration_ns is not None
        self.assertAlmostEqual(meta.duration_ns / GST_SECOND, 0.5, delta=0.1)
        self.assertIsNotNone(meta.bitrate)
        self.assertGreater(meta.bitrate or 0, 1000)

    def test_no_deprecation_warnings_from_metadata_module(self) -> None:
        ext = MetadataExtractor()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for fmt in ("mp3", "flac", "ogg", "opus", "wav"):
                meta, _ = ext.discover_sync(str(self._files[fmt]), extract_cover=True)
                self.assertIsNotNone(meta)
        own_warnings = [
            w for w in caught if "mp3play/metadata.py" in (w.filename or "").replace("\\", "/")
        ]
        self.assertEqual(own_warnings, [], f"Unexpected warnings from metadata.py: {own_warnings}")

    def test_extract_cover_art_from_tags_priority_and_preview(self) -> None:
        Gst.init(None)
        self.assertEqual(extract_cover_art_from_tags(None), (b"", ""))
        self.assertEqual(extract_cover_art_from_tags(Gst.TagList.new_empty()), (b"", ""))

        other_png = make_cover_png((10, 20, 30), size=(16, 16))
        front_png = make_cover_png((200, 100, 50), size=(32, 32))

        tl = Gst.TagList.new_empty()
        s_other = GstTag.tag_image_data_to_image_sample(other_png, GstTag.TagImageType.BACK_COVER)
        s_front = GstTag.tag_image_data_to_image_sample(front_png, GstTag.TagImageType.FRONT_COVER)
        self.assertIsNotNone(s_other)
        self.assertIsNotNone(s_front)
        tl.add_value(Gst.TagMergeMode.APPEND, Gst.TAG_IMAGE, s_other)
        tl.add_value(Gst.TagMergeMode.APPEND, Gst.TAG_IMAGE, s_front)

        # Must prefer FRONT_COVER even when added second
        data, mime = extract_cover_art_from_tags(tl)
        self.assertEqual(data, front_png)
        self.assertEqual(mime, "image/png")

        # Fallback to preview image when TAG_IMAGE absent
        tl_preview = Gst.TagList.new_empty()
        tl_preview.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_PREVIEW_IMAGE, s_other)
        data2, mime2 = extract_cover_art_from_tags(tl_preview)
        self.assertEqual(data2, other_png)
        self.assertEqual(mime2, "image/png")

    def test_path_to_uri_special_chars(self) -> None:
        uri = path_to_uri("/tmp/Rainy Café #1 [50%]?.mp3")
        self.assertTrue(uri.startswith("file:///"))
        self.assertIn("%20", uri)
        self.assertIn("%23", uri)
        self.assertIn("%25", uri)
        self.assertIn("%3F", uri)
        self.assertIn("Caf%C3%A9", uri)


class TestBinaryParserEdgeCases(unittest.TestCase):
    """Test synthetic binary fixtures for ID3v2.4/v2.3/v2.2/ID3v1, VBR, FLAC, OGG, and corrupt inputs."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mp3play_bin_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_id3v24_utf8_dli_grouping_footer_and_apic_priority(self) -> None:
        other_png = make_cover_png((1, 2, 3), size=(8, 8))
        front_png = make_cover_png((250, 240, 230), size=(12, 12))

        frames = b"".join(
            [
                _make_id3_frame("TIT2", b"\x03Starlight Drift", major=4),
                # Grouping flag (0x0040) + 1-byte group id before text payload
                _make_id3_frame("TPE1", b"\x07\x03Lunar Echo", major=4, flags=0x0040),
                # Data Length Indicator (0x0001) + 4-byte synchsafe DLI
                _make_id3_frame("TALB", _synchsafe(12) + b"\x03Orbital Tape", major=4, flags=0x0001),
                _make_id3_frame("TPE2", b"\x03Lunar Collective", major=4),
                _make_id3_frame("TCON", b"\x03(17)(32)", major=4),
                _make_id3_frame("TDRC", b"\x032025-07-19", major=4),
                _make_id3_frame("TRCK", b"\x0304/12", major=4),
                _make_id3_frame("TPOS", b"\x032/3", major=4),
                # External URL link APIC must be ignored
                _make_id3_frame("APIC", _make_apic_body("-->", 3, b"http://example.com/a.jpg"), major=4),
                # Non-front APIC followed by FRONT_COVER APIC
                _make_id3_frame("APIC", _make_apic_body("image/png", 4, other_png), major=4),
                _make_id3_frame("APIC", _make_apic_body("image/png", 3, front_png, encoding=1, desc="Front"), major=4),
            ]
        )
        # ID3v2.4 header with footer flag (0x10) + 10-byte footer
        id3_hdr = b"ID3\x04\x00\x10" + _synchsafe(len(frames))
        id3_ftr = b"3DI\x04\x00\x10" + _synchsafe(len(frames))
        audio = _mpeg1_l3_frame(128) * 10

        p = self.root / "v24.mp3"
        p.write_bytes(id3_hdr + frames + id3_ftr + audio)

        # Fast scan without cover extraction
        parsed_fast = parse_id3v2(str(p), extract_cover=False)
        self.assertIsNotNone(parsed_fast)
        assert parsed_fast is not None
        meta_f, (cov_f, _) = parsed_fast
        self.assertEqual(cov_f, b"")
        self.assertTrue(meta_f.has_cover)
        self.assertEqual(meta_f.cover_mime, "image/png")

        # Full scan with cover extraction
        parsed = parse_id3v2(str(p), extract_cover=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        meta, (cov, mime) = parsed
        self.assertEqual(meta.title, "Starlight Drift")
        self.assertEqual(meta.artist, "Lunar Echo")
        self.assertEqual(meta.album, "Orbital Tape")
        self.assertEqual(meta.album_artist, "Lunar Collective")
        self.assertEqual(meta.genre, "Rock, Classical")
        self.assertEqual(meta.year, "2025-07-19")
        self.assertEqual(meta.track_number, 4)
        self.assertEqual(meta.disc_number, 2)
        self.assertEqual(meta.bitrate, 128)
        self.assertEqual(meta.sample_rate, 44100)
        self.assertEqual(meta.channels, 2)
        self.assertTrue(meta.discovered)
        self.assertEqual(cov, front_png)
        self.assertEqual(mime, "image/png")

    def test_id3v23_utf16_tyer_genres_and_external_apic_only(self) -> None:
        title_u16 = b"\x01\xff\xfe" + "Café".encode("utf-16-le")
        artist_u16be = b"\x01\xfe\xff" + "Björk".encode("utf-16-be")
        frames = b"".join(
            [
                _make_id3_frame("TIT2", title_u16, major=3),
                _make_id3_frame("TPE1", artist_u16be, major=3),
                _make_id3_frame("TYER", b"\x001999", major=3),
                _make_id3_frame("TCON", b"\x00(RX)", major=3),
                _make_id3_frame("APIC", _make_apic_body("-->", 3, b"https://cdn/cover.png", encoding=0), major=3),
            ]
        )
        id3_hdr = b"ID3\x03\x00\x00" + _synchsafe(len(frames))
        p = self.root / "v23.mp3"
        p.write_bytes(id3_hdr + frames + _mpeg1_l3_frame(192) * 5)

        parsed = parse_id3v2(str(p), extract_cover=False)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        meta, _ = parsed
        self.assertEqual(meta.title, "Café")
        self.assertEqual(meta.artist, "Björk")
        self.assertEqual(meta.year, "1999")
        self.assertEqual(meta.genre, "Remix")
        self.assertFalse(meta.has_cover)

        parsed_cov = parse_id3v2(str(p), extract_cover=True)
        self.assertIsNotNone(parsed_cov)
        assert parsed_cov is not None
        meta2, (cov, mime) = parsed_cov
        self.assertFalse(meta2.has_cover)
        self.assertEqual((cov, mime), (b"", ""))

    def test_id3v2_unsync_and_v22_trigger_fallback(self) -> None:
        # Unsync flag 0x80
        p_unsync = self.root / "unsync.mp3"
        p_unsync.write_bytes(b"ID3\x04\x00\x80" + _synchsafe(0) + _mpeg1_l3_frame(128) * 3)
        self.assertIsNone(parse_id3v2(str(p_unsync)))

        # ID3v2.2
        p_v22 = self.root / "v22.mp3"
        p_v22.write_bytes(b"ID3\x02\x00\x00" + _synchsafe(0) + _mpeg1_l3_frame(128) * 3)
        self.assertIsNone(parse_id3v2(str(p_v22)))

    def test_id3v1_only_and_vbr_xing_crc_vbri_and_headerless_vbr(self) -> None:
        # 1) ID3v1.1 only MP3
        audio = _mpeg1_l3_frame(128) * 8
        tag_v1 = (
            b"TAG"
            + b"Old School".ljust(30, b"\x00")
            + b"Retro Band".ljust(30, b"\x00")
            + b"Cassette".ljust(30, b"\x00")
            + b"1988"
            + b"comment".ljust(28, b"\x00")
            + bytes((0, 7, 17))  # track=7, genre=17 (Rock)
        )
        p_v1 = self.root / "v1only.mp3"
        p_v1.write_bytes(audio + tag_v1)
        res_v1 = parse_id3v2(str(p_v1))
        self.assertIsNotNone(res_v1)
        assert res_v1 is not None
        m1, _ = res_v1
        self.assertEqual(m1.title, "Old School")
        self.assertEqual(m1.artist, "Retro Band")
        self.assertEqual(m1.album, "Cassette")
        self.assertEqual(m1.year, "1988")
        self.assertEqual(m1.track_number, 7)
        self.assertEqual(m1.genre, "Rock")
        self.assertEqual(m1.bitrate, 128)

        # 2) Xing header inside CRC-protected MPEG-1 Layer 3 stereo frame (2-byte CRC + 32-byte side info)
        xing_payload = b"\x00" * (2 + 32) + b"Xing" + struct.pack(">III", 0x03, 100, 41700)
        p_xing = self.root / "xing_crc.mp3"
        p_xing.write_bytes(_mpeg1_l3_frame(128, crc=True, payload=xing_payload) + _mpeg1_l3_frame(192))
        res_xing = parse_id3v2(str(p_xing))
        self.assertIsNotNone(res_xing)
        assert res_xing is not None
        mx, _ = res_xing
        expected_dur_ns = (100 * 1152 * GST_SECOND) // 44100
        self.assertEqual(mx.duration_ns, expected_dur_ns)

        # 3) VBRI header at offset 4 + 32
        vbri_payload = b"\x00" * 32 + b"VBRI" + struct.pack(">HHHII", 1, 0, 100, 60000, 200)
        p_vbri = self.root / "vbri.mp3"
        p_vbri.write_bytes(_mpeg1_l3_frame(128, payload=vbri_payload) + _mpeg1_l3_frame(160))
        res_vbri = parse_id3v2(str(p_vbri))
        self.assertIsNotNone(res_vbri)
        assert res_vbri is not None
        mv, _ = res_vbri
        self.assertEqual(mv.duration_ns, (200 * 1152 * GST_SECOND) // 44100)

        # 4) Small headerless VBR MP3 (mixed bitrates -> exact frame walk)
        vbr_frames = b"".join(
            _mpeg1_l3_frame(128 if i % 2 == 0 else 192) for i in range(10)
        )
        p_hvbr = self.root / "headerless_vbr.mp3"
        p_hvbr.write_bytes(vbr_frames)
        res_hvbr = parse_id3v2(str(p_hvbr))
        self.assertIsNotNone(res_hvbr)
        assert res_hvbr is not None
        mh, _ = res_hvbr
        self.assertEqual(mh.duration_ns, (10 * 1152 * GST_SECOND) // 44100)
        self.assertTrue(mh.discovered)

    def test_flac_prepended_id3_and_picture_block(self) -> None:
        front_png = make_cover_png((99, 88, 77), size=(16, 16))
        back_png = make_cover_png((11, 22, 33), size=(16, 16))

        # Prepended ID3v2.4 header with footer
        id3 = b"ID3\x04\x00\x10" + _synchsafe(0) + b"3DI\x04\x00\x10" + _synchsafe(0)

        # STREAMINFO: 44100 Hz, 2 ch, 16 bps, 88200 samples (2.0s)
        sr = 44100
        ch = 2
        bps = 16
        total_samples = 88200
        packed = (sr << 44) | ((ch - 1) << 41) | ((bps - 1) << 36) | total_samples
        sinfo_body = struct.pack(">HH", 4096, 4096) + b"\x00" * 6 + struct.pack(">Q", packed) + b"\x00" * 16
        assert len(sinfo_body) == 34

        vc_body = _make_vorbis_comment_block(
            "mp3play-test",
            [
                ("TITLE", "Lossless Dream"),
                ("ARTIST", "Flac Artist"),
                ("ALBUM_ARTIST", "Flac Ensemble"),
                ("DATE", "2022"),
                ("TRACKNUMBER", "7/10"),
                ("DISCNUMBER", "1/2"),
            ],
        )
        pic_url = _make_flac_picture_payload(3, "-->", b"https://example.com/cover.png")
        pic_back = _make_flac_picture_payload(4, "image/png", back_png)
        pic_front = _make_flac_picture_payload(3, "image/png", front_png)

        def _blk(btype: int, body: bytes, last: bool = False) -> bytes:
            b0 = btype | (0x80 if last else 0)
            return bytes((b0, (len(body) >> 16) & 0xFF, (len(body) >> 8) & 0xFF, len(body) & 0xFF)) + body

        blob = (
            id3
            + b"fLaC"
            + _blk(0, sinfo_body)
            + _blk(4, vc_body)
            + _blk(6, pic_url)
            + _blk(6, pic_back)
            + _blk(6, pic_front, last=True)
            + b"\xff\xf8" * 100
        )
        p = self.root / "tagged.flac"
        p.write_bytes(blob)

        parsed = parse_flac(str(p), extract_cover=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        meta, (cov, mime) = parsed
        self.assertEqual(meta.title, "Lossless Dream")
        self.assertEqual(meta.artist, "Flac Artist")
        self.assertEqual(meta.album_artist, "Flac Ensemble")
        self.assertEqual(meta.year, "2022")
        self.assertEqual(meta.track_number, 7)
        self.assertEqual(meta.disc_number, 1)
        self.assertEqual(meta.sample_rate, 44100)
        self.assertEqual(meta.channels, 2)
        self.assertEqual(meta.duration_ns, 2 * GST_SECOND)
        self.assertTrue(meta.has_cover)
        self.assertEqual(cov, front_png)
        self.assertEqual(mime, "image/png")

    def test_ogg_vorbis_embedded_metadata_block_picture(self) -> None:
        cov_png = make_cover_png((12, 34, 56), size=(16, 16))
        pic_b64 = base64.b64encode(_make_flac_picture_payload(3, "image/png", cov_png)).decode("ascii")

        # Vorbis identification packet (30 bytes)
        id_pkt = (
            b"\x01vorbis"
            + struct.pack("<IBIiiiBB", 0, 2, 44100, 0, 128000, 0, 0xB8, 1)
        )
        vc_pkt = b"\x03vorbis" + _make_vorbis_comment_block(
            "mp3play",
            [
                ("TITLE", "Ogg Art Track"),
                ("ARTIST", "Vorbis Dev"),
                ("METADATA_BLOCK_PICTURE", pic_b64),
            ],
        ) + b"\x01"

        serial = 0x12345678
        p1 = _make_ogg_page(id_pkt, serial=serial, seq=0, granule=0, header_type=0x02)
        p2 = _make_ogg_page(vc_pkt, serial=serial, seq=1, granule=0, header_type=0x00)
        p3 = _make_ogg_page(b"\x00" * 32, serial=serial, seq=2, granule=44100 * 3, header_type=0x04)

        p = self.root / "with_art.ogg"
        p.write_bytes(p1 + p2 + p3)

        parsed = parse_ogg(str(p), extract_cover=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        meta, (cov, mime) = parsed
        self.assertEqual(meta.title, "Ogg Art Track")
        self.assertEqual(meta.artist, "Vorbis Dev")
        self.assertEqual(meta.duration_ns, 3 * GST_SECOND)
        self.assertEqual(meta.bitrate, 128)
        self.assertTrue(meta.has_cover)
        self.assertEqual(cov, cov_png)
        self.assertEqual(mime, "image/png")

    def test_corrupt_empty_and_missing_files_resilience(self) -> None:
        ext = MetadataExtractor()
        mgr = MetadataManager(extractor=ext)
        try:
            cases = {
                "empty.mp3": b"",
                "empty.flac": b"",
                "empty.ogg": b"",
                "empty.wav": b"",
                "garbage.mp3": os.urandom(256),
                "trunc_id3.mp3": b"ID3\x04\x00\x00\x00\x00\x05\x00TIT2",
                "trunc_flac.flac": b"fLaC\x80\x00\x00\x22short",
                "trunc_ogg.ogg": b"OggS\x00\x02short",
                "bad_wav.wav": b"RIFF\x10\x00\x00\x00WAVEgarbage",
            }
            for name, payload in cases.items():
                p = self.root / name
                p.write_bytes(payload)
                self.assertIsNone(parse_id3v2(str(p)))
                self.assertIsNone(parse_flac(str(p)))
                self.assertIsNone(parse_ogg(str(p)))
                meta = ext.extract(str(p), allow_gstreamer=True)
                self.assertFalse(meta.discovered, f"{name} should not report discovered=True")
                self.assertEqual(ext.extract_cover(str(p)), (b"", ""))
                self.assertEqual(mgr.get_cover_art(str(p)), (b"", ""))

            missing = str(self.root / "does_not_exist.mp3")
            self.assertFalse(ext.extract(missing).discovered)
            self.assertFalse(mgr.get_metadata(missing).discovered)
            self.assertEqual(mgr.get_cover_art(missing), (b"", ""))
        finally:
            mgr.close()


class TestMetadataManagerCacheAsyncAndLiveTags(unittest.TestCase):
    """Test SQLite MetadataCache integration, mtime invalidation, async discovery, and live tags."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mp3play_mgr_test_")
        self.root = Path(self._tmp.name)
        self.cache = MetadataCache(self.root / "meta.sqlite3")
        self.mgr = MetadataManager(cache=self.cache, cover_cache_size=2)

    def tearDown(self) -> None:
        self.mgr.close(close_cache=True)
        self._tmp.cleanup()

    def test_sqlite_cache_read_through_and_mtime_invalidation(self) -> None:
        mp3 = create_test_audio(
            self.root / "cached.mp3",
            duration_secs=0.4,
            fmt="mp3",
            tags={"title": "Original Title", "artist": "Cache Artist"},
            cover_rgb=(100, 150, 200),
        )

        # Cold miss -> extracts & stores in SQLite
        meta1 = self.mgr.get_metadata(str(mp3))
        self.assertTrue(meta1.discovered)
        self.assertEqual(meta1.title, "Original Title")
        self.assertEqual(self.cache.count(), 1)

        # Warm hit -> must NOT call extractor.extract
        with mock.patch.object(
            self.mgr.extractor, "extract", side_effect=AssertionError("should have hit cache")
        ):
            meta2 = self.mgr.get_metadata(str(mp3))
        self.assertEqual(meta2.title, "Original Title")
        self.assertEqual(meta2.artist, "Cache Artist")

        # Touch mtime -> invalidates SQLite cache entry -> re-extracts
        st = mp3.stat()
        os.utime(mp3, (st.st_atime, st.st_mtime + 10.0))
        with mock.patch.object(
            self.mgr.extractor, "extract", wraps=self.mgr.extractor.extract
        ) as spy:
            meta3 = self.mgr.get_metadata(str(mp3))
            self.assertEqual(spy.call_count, 1)
        self.assertTrue(meta3.discovered)

        # Rewrite file with new tags -> invalidates and updates cache
        create_test_audio(
            mp3,
            duration_secs=0.45,
            fmt="mp3",
            tags={"title": "Updated Title", "artist": "New Artist"},
            cover_rgb=(200, 50, 50),
        )
        st2 = mp3.stat()
        os.utime(mp3, (st2.st_atime, st2.st_mtime + 20.0))
        meta4 = self.mgr.get_metadata(str(mp3))
        self.assertEqual(meta4.title, "Updated Title")
        self.assertEqual(meta4.artist, "New Artist")

    def test_hydrate_tracks_and_discover_sync(self) -> None:
        paths = create_test_library(self.root / "lib", count=4)
        tracks1 = [Track(str(p)) for p in paths]
        seen1: list[str] = []
        updated1 = self.mgr.discover_sync(tracks1, on_track_updated=lambda t: seen1.append(t.filename))
        self.assertEqual(updated1, 4)
        self.assertEqual(len(seen1), 4)
        self.assertTrue(all(t.meta.discovered for t in tracks1))

        # Calling discover_sync again on already-discovered tracks should be a no-op
        seen_again: list[str] = []
        updated_again = self.mgr.discover_sync(tracks1, on_track_updated=lambda t: seen_again.append(t.filename))
        self.assertEqual(updated_again, 0)
        self.assertEqual(seen_again, [])

        # Fresh Track objects should hydrate purely from SQLite cache
        tracks2 = [Track(str(p)) for p in paths]
        seen2: list[str] = []
        with mock.patch.object(
            self.mgr.extractor, "extract", side_effect=AssertionError("expected cache hydration")
        ):
            updated2 = self.mgr.discover_sync(tracks2, on_track_updated=lambda t: seen2.append(t.filename))
        self.assertEqual(updated2, 4)
        self.assertEqual(len(seen2), 4)
        self.assertTrue(all(t.meta.discovered for t in tracks2))

    def test_cover_art_lru_sqlite_and_non_poisoning(self) -> None:
        mp3_a = create_test_audio(self.root / "a.mp3", duration_secs=0.35, fmt="mp3", tags={"title": "A"}, cover_rgb=(10, 20, 30))
        mp3_b = create_test_audio(self.root / "b.mp3", duration_secs=0.35, fmt="mp3", tags={"title": "B"}, cover_rgb=(40, 50, 60))
        mp3_c = create_test_audio(self.root / "c.mp3", duration_secs=0.35, fmt="mp3", tags={"title": "C"}, cover_rgb=(70, 80, 90))
        flac = create_test_audio(self.root / "no_art.flac", duration_secs=0.35, fmt="flac", tags={"title": "NoArt"})
        wav = create_test_audio(self.root / "tone.wav", duration_secs=0.35, fmt="wav")

        # Extract cover & write through to SQLite
        cov_a, mime_a = self.mgr.get_cover_art(str(mp3_a))
        self.assertTrue(cov_a.startswith(b"\x89PNG"))
        self.assertEqual(mime_a, "image/png")

        # Fresh manager sharing the same SQLite cache must read cover from DB without parsing file
        mgr2 = MetadataManager(cache=self.cache)
        try:
            with mock.patch.object(
                mgr2.extractor, "_fast_parse", side_effect=AssertionError("expected SQLite cover hit")
            ):
                cov_a2, mime_a2 = mgr2.get_cover_art(str(mp3_a))
            self.assertEqual(cov_a2, cov_a)
            self.assertEqual(mime_a2, "image/png")
        finally:
            mgr2.close()

        # Coverless FLAC caches negative sentinel
        self.assertEqual(self.mgr.get_cover_art(str(flac)), (b"", ""))
        with mock.patch.object(
            self.mgr.extractor, "_fast_parse", side_effect=AssertionError("expected LRU negative sentinel")
        ):
            self.assertEqual(self.mgr.get_cover_art(str(flac)), (b"", ""))

        # Exercise LRU eviction (cover_cache_size=2)
        cov_b, _ = self.mgr.get_cover_art(str(mp3_b))
        cov_c, _ = self.mgr.get_cover_art(str(mp3_c))
        self.assertGreater(len(cov_b), 0)
        self.assertGreater(len(cov_c), 0)
        self.assertLessEqual(len(self.mgr._cover_lru), 2)

        # allow_gstreamer=False on WAV must NOT poison LRU/SQLite cache
        self.assertEqual(self.mgr.get_cover_art(str(wav), allow_gstreamer=False), (b"", ""))
        self.assertIsNone(self.cache.get(os.path.abspath(str(wav)), wav.stat().st_mtime, wav.stat().st_size))

    def test_discover_async_overlapping_batches_corrupt_and_restart(self) -> None:
        mp3 = create_test_audio(
            self.root / "Rainy Café #1 [50%].mp3",
            duration_secs=0.4,
            fmt="mp3",
            tags={"title": "Async Café", "artist": "Async Artist"},
            cover_rgb=(200, 120, 40),
        )
        flac = create_test_audio(self.root / "async.flac", duration_secs=0.35, fmt="flac", tags={"title": "Async FLAC"})
        wav1 = create_test_audio(self.root / "async1.wav", duration_secs=0.35, fmt="wav")
        wav2 = create_test_audio(self.root / "async2.wav", duration_secs=0.35, fmt="wav")
        corrupt = self.root / "corrupt.wav"
        corrupt.write_bytes(b"RIFFbadWAVEdata")
        empty = self.root / "empty.mp3"
        empty.write_bytes(b"")
        missing = self.root / "missing.mp3"

        # Empty input calls on_finished immediately
        empty_done = threading.Event()
        self.assertEqual(self.mgr.discover_async([], on_finished=empty_done.set), 0)
        self.assertTrue(empty_done.is_set())

        # Batch 1: hybrid mode (fast MP3/FLAC + GStreamer WAV + corrupt + empty + missing + duplicate)
        t_mp3 = Track(str(mp3))
        t_mp3_dup = Track(str(mp3))
        t_flac = Track(str(flac))
        t_wav1 = Track(str(wav1))
        t_corrupt = Track(str(corrupt))
        t_empty = Track(str(empty))
        t_missing = Track(str(missing))

        done1 = threading.Event()
        updated1: list[Track] = []
        count1 = self.mgr.discover_async(
            [t_mp3, t_mp3_dup, t_flac, t_wav1, t_corrupt, t_empty, t_missing],
            on_track_updated=updated1.append,
            on_finished=done1.set,
            use_fast=True,
        )
        self.assertEqual(count1, 7)

        # Batch 2: overlapping pure-GStreamer async batch (`use_fast=False`)
        t_wav2 = Track(str(wav2))
        t_mp3_gst = Track(str(mp3))
        done2 = threading.Event()
        updated2: list[Track] = []
        count2 = self.mgr.discover_async(
            [t_wav2, t_mp3_gst],
            on_track_updated=updated2.append,
            on_finished=done2.set,
            use_fast=False,
            force=True,
        )
        self.assertEqual(count2, 2)

        self.assertTrue(done1.wait(timeout=10.0), "async batch 1 timed out")
        self.assertTrue(done2.wait(timeout=10.0), "async batch 2 timed out")

        self.assertTrue(t_mp3.meta.discovered)
        self.assertEqual(t_mp3.meta.title, "Async Café")
        self.assertTrue(t_mp3_dup.meta.discovered)
        self.assertIsNot(t_mp3.meta, t_mp3_dup.meta)  # no aliased mutable metadata
        self.assertTrue(t_flac.meta.discovered)
        self.assertEqual(t_flac.meta.title, "Async FLAC")
        self.assertTrue(t_wav1.meta.discovered)
        self.assertTrue(t_wav2.meta.discovered)
        self.assertTrue(t_mp3_gst.meta.discovered)
        self.assertTrue(t_mp3_gst.meta.has_cover)
        self.assertFalse(t_corrupt.meta.discovered)
        self.assertFalse(t_empty.meta.discovered)
        self.assertFalse(t_missing.meta.discovered)

        # Clean stop + restartability check
        self.mgr.stop()
        t_wav_restart = Track(str(wav1))
        done3 = threading.Event()
        self.mgr.discover_async([t_wav_restart], on_finished=done3.set, use_fast=False)
        self.assertTrue(done3.wait(timeout=10.0), "restarted async worker timed out")
        self.assertTrue(t_wav_restart.meta.discovered)

    def test_apply_live_tags_dict_and_gst_taglist(self) -> None:
        wav = create_test_audio(self.root / "live.wav", duration_secs=0.35, fmt="wav")
        tr = Track(str(wav))

        # 1) Dict tags matching AudioEngine format + fallback keys when primary is empty/zero
        changed = self.mgr.apply_live_tags(
            tr,
            {
                "title": "Live Stream Track",
                "artist": "Live DJ",
                "album": "Radio Session",
                "album-artist": "Station Collective",
                "genre": "House",
                "year": "",
                "date": "2025",
                "track_number": 0,
                "track-number": 9,
                "album-volume-number": 2,
                "bitrate": 320,  # kbps as emitted by AudioEngine
                "sample_rate": 48000,
                "channels": 2,
                "codec": "MPEG-1 Layer 3",
            },
        )
        self.assertTrue(changed)
        self.assertEqual(tr.meta.title, "Live Stream Track")
        self.assertEqual(tr.meta.artist, "Live DJ")
        self.assertEqual(tr.meta.album, "Radio Session")
        self.assertEqual(tr.meta.album_artist, "Station Collective")
        self.assertEqual(tr.meta.genre, "House")
        self.assertEqual(tr.meta.year, "2025")
        self.assertEqual(tr.meta.track_number, 9)
        self.assertEqual(tr.meta.disc_number, 2)
        self.assertEqual(tr.meta.bitrate, 320)
        self.assertEqual(tr.meta.sample_rate, 48000)
        self.assertEqual(tr.meta.channels, 2)
        self.assertTrue(tr.meta.discovered)

        # Idempotent repeat returns False
        self.assertFalse(self.mgr.apply_live_tags(tr, {"title": "Live Stream Track", "bitrate": 320}))

        # Persisted to SQLite cache
        st = wav.stat()
        cached = self.cache.get(os.path.abspath(str(wav)), st.st_mtime, st.st_size)
        self.assertIsNotNone(cached)
        assert cached is not None
        self.assertEqual(cached.title, "Live Stream Track")

        # 2) Gst.TagList input with bps bitrate & embedded cover sample
        Gst.init(None)
        png = make_cover_png((10, 200, 100), size=(24, 24))
        tl = Gst.TagList.new_empty()
        tl.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_TITLE, "Updated From GstTagList")
        tl.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_BITRATE, GObject.Value(GObject.TYPE_UINT, 192000))
        sample = GstTag.tag_image_data_to_image_sample(png, GstTag.TagImageType.FRONT_COVER)
        self.assertIsNotNone(sample)
        tl.add_value(Gst.TagMergeMode.REPLACE, Gst.TAG_IMAGE, sample)

        self.assertTrue(self.mgr.apply_live_tags(tr, tl))
        self.assertEqual(tr.meta.title, "Updated From GstTagList")
        self.assertEqual(tr.meta.bitrate, 192)
        self.assertTrue(tr.meta.has_cover)
        self.assertEqual(tr.meta.cover_mime, "image/png")

        # Cover blob should now be served directly from LRU / SQLite cache
        cov, mime = self.mgr.get_cover_art(str(wav), allow_gstreamer=False)
        self.assertEqual(cov, png)
        self.assertEqual(mime, "image/png")


# ---- Part 2: Playlist & Discovery Tests ----------------------------------


class TestCollectPathsAndPlaylistIO(unittest.TestCase):
    """Test collect_paths, M3U/M3U8/PLS import & export, and edge cases."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mp3play_io_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_collect_paths_direct_dir_recursive_tilde_and_warnings(self) -> None:
        d = self.root / "music"
        sub_b = d / "b_dir"
        sub_a = d / "a_dir"
        sub_a.mkdir(parents=True)
        sub_b.mkdir(parents=True)

        f_root_2 = d / "02_beta.mp3"
        f_root_1 = d / "01_alpha.flac"
        f_txt = d / "readme.txt"
        f_sub_a = sub_a / "song_a.ogg"
        f_sub_b = sub_b / "song_b.mp3"
        f_custom = self.root / "direct.custom"
        for f in (f_root_2, f_root_1, f_txt, f_sub_a, f_sub_b, f_custom):
            f.write_bytes(b"data")

        # Non-recursive lexicographic order, skipping .txt
        warnings_seen: list[str] = []
        non_rec = collect_paths([d], recursive=False, warn_cb=warnings_seen.append)
        self.assertEqual(non_rec, [str(f_root_1.resolve()), str(f_root_2.resolve())])
        self.assertEqual(warnings_seen, [])

        # Recursive deterministic lexicographic walk
        rec = collect_paths([d], recursive=True, warn_cb=warnings_seen.append)
        self.assertEqual(
            rec,
            [
                str(f_root_1.resolve()),
                str(f_root_2.resolve()),
                str(f_sub_a.resolve()),
                str(f_sub_b.resolve()),
            ],
        )

        # Direct file accepted regardless of extension + missing path warns + deduplicates
        missing = self.root / "nope.mp3"
        mixed = collect_paths([f_custom, f_root_1, f_root_1, missing], warn_cb=warnings_seen.append)
        self.assertEqual(mixed, [str(f_custom.resolve()), str(f_root_1.resolve())])
        self.assertEqual(len(warnings_seen), 1)
        self.assertIn("skipping", warnings_seen[0])
        self.assertIn("nope.mp3", warnings_seen[0])

        # Tilde expansion
        with mock.patch.dict(os.environ, {"HOME": str(self.root)}):
            tilde_res = collect_paths(["~/music/01_alpha.flac"], warn_cb=warnings_seen.append)
        self.assertEqual(tilde_res, [str(f_root_1.resolve())])

    def test_m3u8_and_pls_export_import_roundtrip_and_uris(self) -> None:
        songs_dir = self.root / "songs"
        songs_dir.mkdir()
        p1 = songs_dir / "01 sunrise.mp3"
        p2 = songs_dir / "02 rainy café.flac"
        p3 = songs_dir / "03 finale.ogg"
        for p in (p1, p2, p3):
            p.write_bytes(b"audio")

        tracks = [
            Track(str(p1), TrackMetadata(title="Sunrise", artist="Alpha", duration_ns=125 * GST_SECOND)),
            Track(str(p2), TrackMetadata(title="Rainy Café", artist="Beta", duration_ns=200 * GST_SECOND)),
            Track(str(p3), TrackMetadata(title="Finale", artist="", duration_ns=None)),
        ]

        # M3U8 absolute round-trip
        m3u_abs = self.root / "playlists" / "abs.m3u8"
        self.assertEqual(export_m3u8(m3u_abs, tracks, relative=False), 3)
        text_abs = m3u_abs.read_text(encoding="utf-8")
        self.assertTrue(text_abs.startswith("#EXTM3U\n"))
        self.assertIn("#EXTINF:125,Alpha - Sunrise", text_abs)
        self.assertIn("#EXTINF:-1,Finale", text_abs)
        self.assertEqual(load_m3u(m3u_abs), [str(p1.resolve()), str(p2.resolve()), str(p3.resolve())])

        # M3U8 relative round-trip
        m3u_rel = self.root / "playlists" / "rel.m3u8"
        self.assertEqual(export_m3u8(m3u_rel, tracks, relative=True), 3)
        self.assertIn("../songs/01 sunrise.mp3", m3u_rel.read_text(encoding="utf-8"))
        self.assertEqual(load_m3u(m3u_rel), [str(p1.resolve()), str(p2.resolve()), str(p3.resolve())])

        # M3U with BOM, comments, blank lines, and file:// percent-encoded URI
        m3u_uri = self.root / "uri.m3u"
        m3u_uri.write_bytes(
            b"\xef\xbb\xbf#EXTM3U\n\n# comment\n"
            + (path_to_uri(str(p2)) + "\n").encode("utf-8")
            + b"songs/01 sunrise.mp3\n"
        )
        self.assertEqual(load_m3u(m3u_uri), [str(p2.resolve()), str(p1.resolve())])

        # PLS absolute & relative round-trip
        pls_abs = self.root / "playlists" / "list.pls"
        self.assertEqual(export_pls(pls_abs, tracks), 3)
        pls_text = pls_abs.read_text(encoding="utf-8")
        self.assertIn("[playlist]", pls_text)
        self.assertIn("NumberOfEntries=3", pls_text)
        self.assertIn("Version=2", pls_text)
        self.assertEqual(load_pls(pls_abs), [str(p1.resolve()), str(p2.resolve()), str(p3.resolve())])

        pls_rel = self.root / "playlists" / "rel.pls"
        self.assertEqual(export_pls(pls_rel, tracks, relative=True), 3)
        self.assertEqual(load_pls(pls_rel), [str(p1.resolve()), str(p2.resolve()), str(p3.resolve())])

        # PLS numeric entry sorting (File1, File2, File10 out of order)
        pls_unordered = self.root / "unordered.pls"
        pls_unordered.write_text(
            "[playlist]\n"
            f"File10={p3}\n"
            f"file2 = {p2}\n"
            f"File1={p1}\n"
            "NumberOfEntries=3\n"
            "Version=2\n",
            encoding="utf-8",
        )
        self.assertEqual(load_pls(pls_unordered), [str(p1.resolve()), str(p2.resolve()), str(p3.resolve())])

    def test_collect_paths_expands_playlists_and_prevents_cycles(self) -> None:
        s1 = self.root / "one.mp3"
        s2 = self.root / "two.mp3"
        s1.write_bytes(b"a")
        s2.write_bytes(b"b")

        pl_a = self.root / "a.m3u8"
        pl_b = self.root / "b.pls"
        pl_a.write_text(f"#EXTM3U\n{s1}\n{pl_b}\nmissing_entry.mp3\n", encoding="utf-8")
        pl_b.write_text(f"[playlist]\nFile1={s2}\nFile2={pl_a}\nNumberOfEntries=2\n", encoding="utf-8")

        warns: list[str] = []
        found = collect_paths([pl_a], warn_cb=warns.append)
        self.assertEqual(found, [str(s1.resolve()), str(s2.resolve())])
        self.assertEqual(len(warns), 1)
        self.assertIn("missing_entry.mp3", warns[0])


class TestFuzzySearch(unittest.TestCase):
    """Test fuzzy_score scoring hierarchy and edge cases."""

    def test_fuzzy_score_hierarchy_and_edge_cases(self) -> None:
        self.assertEqual(fuzzy_score("", "anything"), 0.0)
        self.assertEqual(fuzzy_score("   ", "anything"), 0.0)
        self.assertEqual(fuzzy_score("query", ""), 0.0)
        self.assertEqual(fuzzy_score("xyz", "abcdef"), 0.0)

        exact = fuzzy_score("Sunrise", "sunrise")
        prefix = fuzzy_score("sun", "sunrise overture")
        word_boundary = fuzzy_score("overture", "sunrise overture")
        mid_word = fuzzy_score("rise", "sunrise overture")
        subseq = fuzzy_score("snrs", "sunrise overture")

        self.assertEqual(exact, 100.0)
        self.assertGreater(exact, prefix)
        self.assertGreater(prefix, word_boundary)
        self.assertGreater(word_boundary, mid_word)
        self.assertGreater(mid_word, subseq)
        self.assertGreater(subseq, 0.0)

        # Multi-token: all tokens must match; in-order beats out-of-order
        in_order = fuzzy_score("alpha neon", "Artist Alpha - Neon Horizons")
        out_of_order = fuzzy_score("neon alpha", "Artist Alpha - Neon Horizons")
        self.assertGreater(in_order, out_of_order)
        self.assertGreater(out_of_order, 0.0)
        self.assertEqual(fuzzy_score("alpha nonexistent", "Artist Alpha - Neon Horizons"), 0.0)


class TestPlaylistCore(unittest.TestCase):
    """Test Playlist navigation, repeat, shuffle, Up-Next queue, concurrency, search, sort, filter, mutations."""

    def _make_sample_tracks(self) -> list[Track]:
        return [
            Track(
                "/music/artist_a/01_sunrise.mp3",
                TrackMetadata(
                    title="Sunrise Overture",
                    artist="Alpha",
                    album="Neon Horizons",
                    genre="Electronic",
                    year="2023",
                    track_number=1,
                    disc_number=1,
                    duration_ns=180 * GST_SECOND,
                    mtime=1000.0,
                ),
                favorite=True,
            ),
            Track(
                "/music/artist_a/02_midnight.mp3",
                TrackMetadata(
                    title="Midnight Drive",
                    artist="Alpha",
                    album="Neon Horizons",
                    genre="Synthwave",
                    year="2023",
                    track_number=2,
                    disc_number=1,
                    duration_ns=240 * GST_SECOND,
                    mtime=3000.0,
                ),
                favorite=False,
            ),
            Track(
                "/music/artist_b/01_rainy.flac",
                TrackMetadata(
                    title="Rainy Café",
                    artist="Beta",
                    album="Acoustic Sessions",
                    genre="Acoustic",
                    year="2021",
                    track_number=1,
                    disc_number=2,
                    duration_ns=150 * GST_SECOND,
                    mtime=2000.0,
                ),
                favorite=True,
            ),
            Track(
                "/music/artist_b/02_velvet.flac",
                TrackMetadata(
                    title="Velvet Jazz",
                    artist="Beta",
                    album="Acoustic Sessions",
                    genre="Jazz",
                    year="2021",
                    track_number=2,
                    disc_number=2,
                    duration_ns=300 * GST_SECOND,
                    mtime=4000.0,
                ),
                favorite=False,
            ),
            Track(
                "/music/singles/05_aurora.ogg",
                TrackMetadata(
                    title="Aurora Drift",
                    artist="Gamma",
                    album="Polar Singles",
                    genre="Ambient",
                    year="2024",
                    track_number=5,
                    disc_number=1,
                    duration_ns=210 * GST_SECOND,
                    mtime=5000.0,
                ),
                favorite=False,
            ),
        ]

    def test_empty_playlist_safety(self) -> None:
        pl = Playlist()
        self.assertTrue(pl.is_empty)
        self.assertEqual(len(pl), 0)
        self.assertEqual(pl.total, 0)
        self.assertEqual(pl.total_all, 0)
        self.assertIsNone(pl.current())
        self.assertIsNone(pl.peek_next())
        self.assertIsNone(pl.advance())
        self.assertEqual(pl.step(1), (0, None))
        self.assertIsNone(pl.prev_index())
        self.assertIsNone(pl.pop_history())
        self.assertIsNone(pl.search_next("abc"))
        self.assertEqual(pl.search_all("abc"), [])
        self.assertEqual(pl.get_window(0, 10), [])
        self.assertEqual(pl.deduplicate(), 0)
        self.assertEqual(pl.clear_queue(), 0)
        self.assertEqual(pl.queued_tracks(), [])
        pl.sort(SortKey.TITLE)
        with self.assertRaises(IndexError):
            pl.jump(0)
        with self.assertRaises(IndexError):
            pl.remove_at(0)
        with self.assertRaises(IndexError):
            pl.move(0, 0)
        with self.assertRaises(IndexError):
            pl.enqueue(0)
        with self.assertRaises(IndexError):
            pl.dequeue(0)

    def test_navigation_repeat_off_all_one_step_prev_jump(self) -> None:
        tracks = self._make_sample_tracks()
        pl = Playlist(tracks, repeat=RepeatMode.OFF)

        self.assertEqual(pl.current(), tracks[0])
        self.assertIsNone(pl.prev_index())

        # Walk through all 5 tracks with RepeatMode.OFF
        for expected_idx in range(1, 5):
            self.assertEqual(pl.peek_next(), tracks[expected_idx])
            self.assertEqual(pl.advance(), tracks[expected_idx])
            self.assertEqual(pl.current_index, expected_idx)
        self.assertIsNone(pl.peek_next())
        self.assertIsNone(pl.advance())
        self.assertEqual(pl.current_index, 4)

        # step() clamps on OFF
        self.assertEqual(pl.step(+1), (4, tracks[4]))
        self.assertEqual(pl.step(-1, 2), (2, tracks[2]))
        self.assertEqual(pl.step(-1, 10), (0, tracks[0]))
        self.assertEqual(pl.step(0), (0, tracks[0]))

        # RepeatMode.ALL wraps forward and prev_index wraps backward
        self.assertEqual(pl.set_repeat(), RepeatMode.ALL)
        self.assertEqual(pl.prev_index(), 4)
        pl.jump(4)
        self.assertEqual(pl.peek_next(), tracks[0])
        self.assertEqual(pl.advance(), tracks[0])
        self.assertEqual(pl.current_index, 0)
        pl.jump(4)
        self.assertEqual(pl.step(+1), (0, tracks[0]))

        # RepeatMode.ONE repeats current indefinitely
        self.assertEqual(pl.set_repeat(), RepeatMode.ONE)
        pl.jump(2)
        for _ in range(3):
            self.assertEqual(pl.peek_next(), tracks[2])
            self.assertEqual(pl.advance(), tracks[2])
            self.assertEqual(pl.current_index, 2)

        # Cycle back to OFF
        self.assertEqual(pl.set_repeat(), RepeatMode.OFF)
        self.assertEqual(pl.set_repeat(True), RepeatMode.ALL)
        self.assertEqual(pl.set_repeat("one"), RepeatMode.ONE)
        self.assertEqual(pl.set_repeat(False), RepeatMode.OFF)

        # History & bounds checks
        self.assertIsNotNone(pl.pop_history())
        with self.assertRaises(IndexError):
            pl.jump(-1)
        with self.assertRaises(IndexError):
            pl.jump(5)

    def test_shuffle_preserves_played_prefix(self) -> None:
        tracks = [Track(f"/music/t{i:02d}.mp3") for i in range(12)]
        pl = Playlist(tracks, shuffle=False, seed=42)
        pl.jump(4)
        played_prefix = list(pl.order[:5])
        current_before = pl.current()

        # Enable shuffle: order[:pos+1] MUST stay identical; rest is shuffled
        self.assertTrue(pl.set_shuffle(True))
        self.assertEqual(pl.order[:5], played_prefix)
        self.assertEqual(pl.current(), current_before)
        self.assertEqual(sorted(pl.order[5:]), list(range(5, 12)))
        self.assertNotEqual(pl.order[5:], list(range(5, 12)))

        # Disable shuffle: order[:pos+1] STILL preserved; rest returns sorted ascending
        self.assertFalse(pl.set_shuffle(False))
        self.assertEqual(pl.order[:5], played_prefix)
        self.assertEqual(pl.order[5:], list(range(5, 12)))

        # Shuffle with active filter preserves both filtered and unfiltered prefix
        pl.apply_filter("t0")
        vis_prefix = list(pl.order[: pl.pos + 1])
        pl.set_shuffle(True)
        self.assertEqual(pl.order[: pl.pos + 1], vis_prefix)

    def test_up_next_queue_priority_over_normal_and_repeat_one(self) -> None:
        tracks = self._make_sample_tracks()
        pl = Playlist(tracks, repeat=RepeatMode.ONE)

        # Enqueue track 3, then enqueue_next track 4 (should play 4 then 3!)
        self.assertEqual(pl.enqueue(3), tracks[3])
        self.assertEqual(pl.enqueue_next(4), tracks[4])
        self.assertEqual(pl.enqueue(tracks[1]), tracks[1])
        self.assertEqual(pl.queue_len, 3)
        self.assertEqual(pl.queued_tracks(), [tracks[4], tracks[3], tracks[1]])

        # Dequeue middle item (tracks[3])
        self.assertEqual(pl.dequeue(1), tracks[3])
        self.assertEqual(pl.queued_tracks(), [tracks[4], tracks[1]])

        # Queue overrides RepeatMode.ONE
        self.assertEqual(pl.peek_next(), tracks[4])
        self.assertEqual(pl.advance(), tracks[4])
        self.assertEqual(pl.peek_next(), tracks[1])
        self.assertEqual(pl.advance(), tracks[1])
        self.assertEqual(pl.queue_len, 0)

        # Now RepeatMode.ONE resumes on tracks[1]
        self.assertEqual(pl.peek_next(), tracks[1])
        self.assertEqual(pl.advance(), tracks[1])

        # clear_queue returns removed count
        pl.enqueue(0)
        pl.enqueue(2)
        self.assertEqual(pl.clear_queue(), 2)
        self.assertEqual(pl.queue_len, 0)

        # Queued track excluded by active filter still plays via override
        pl.apply_filter("Alpha")
        self.assertEqual(pl.total, 2)
        pl.enqueue(4, by_track_index=True)  # Gamma (not in Alpha filter)
        self.assertEqual(pl.peek_next(), tracks[4])
        self.assertEqual(pl.advance(), tracks[4])
        self.assertEqual(pl.current(), tracks[4])
        # RepeatMode.ONE on override track keeps repeating override track
        self.assertEqual(pl.peek_next(), tracks[4])
        self.assertEqual(pl.advance(), tracks[4])
        # Clearing filter syncs pos to tracks[4]
        pl.clear_filter()
        self.assertEqual(pl.current(), tracks[4])
        self.assertEqual(pl.current_index, 4)

    def test_commit_gapless_advance_shuffle_wrap_and_mutation(self) -> None:
        tracks = self._make_sample_tracks()
        pl = Playlist(tracks, shuffle=True, repeat=RepeatMode.ALL, seed=7)

        # Move to last track and peek next (wrap around)
        pl.jump(len(tracks) - 1)
        preloaded = pl.peek_next()
        self.assertIsNotNone(preloaded)
        assert preloaded is not None
        committed = pl.commit_gapless_advance(expected_path=preloaded.path)
        self.assertEqual(committed, preloaded)
        self.assertEqual(pl.current(), preloaded)
        self.assertEqual(pl.current_index, 0)

        # Mutate playlist between peek and commit -> commit still aligns to preloaded track
        preloaded2 = pl.peek_next()
        assert preloaded2 is not None
        pl.sort(SortKey.YEAR, reverse=True)
        committed2 = pl.commit_gapless_advance(expected_path=preloaded2.path)
        self.assertEqual(committed2, preloaded2)
        self.assertEqual(pl.current(), preloaded2)

    def test_multithreaded_peek_next_advance_safety(self) -> None:
        tracks = [Track(f"/music/mt_{i:03d}.mp3", TrackMetadata(title=f"Track {i}")) for i in range(40)]
        pl = Playlist(tracks, shuffle=True, repeat=RepeatMode.ALL, seed=123)
        errors: list[BaseException] = []
        stop_ev = threading.Event()

        def _peeker() -> None:
            try:
                for _ in range(300):
                    nxt = pl.peek_next()
                    cur = pl.current()
                    win = pl.get_window(0, 10)
                    if cur is None or nxt is None or not win:
                        raise AssertionError("unexpected None/empty during RepeatMode.ALL")
            except BaseException as exc:
                errors.append(exc)

        def _advancer() -> None:
            try:
                for i in range(250):
                    tr = pl.advance()
                    if tr is None:
                        raise AssertionError("advance returned None under RepeatMode.ALL")
                    if i % 25 == 0:
                        pl.enqueue(i % pl.total)
            except BaseException as exc:
                errors.append(exc)

        def _mutator() -> None:
            try:
                for i in range(100):
                    if stop_ev.is_set():
                        break
                    pl.set_shuffle(i % 2 == 0)
                    pl.search_all("Track 1", limit=5)
                    pl.sort(SortKey.TITLE if i % 2 == 0 else SortKey.NAME)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_peeker),
            threading.Thread(target=_peeker),
            threading.Thread(target=_advancer),
            threading.Thread(target=_mutator),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            self.assertFalse(t.is_alive())
        stop_ev.set()

        self.assertEqual(errors, [], f"Concurrent errors: {errors}")
        self.assertEqual(pl.total, 40)
        self.assertTrue(0 <= pl.current_index < pl.total)

    def test_search_next_and_search_all(self) -> None:
        tracks = self._make_sample_tracks()
        pl = Playlist(tracks)

        # Cyclic exact search starting after current (pos=0 -> finds pos=1 "Alpha", not pos=0)
        self.assertEqual(pl.search_next("alpha", start_after_current=True), 1)
        # start_after_current=False matches current track
        self.assertEqual(pl.search_next("alpha", start_after_current=False), 0)
        # Wraps around from pos=4 back to pos=0
        pl.jump(4)
        self.assertEqual(pl.search_next("sunrise"), 0)
        # Fuzzy fallback when no exact substring matches
        self.assertEqual(pl.search_next("snrs ovrtr"), 0)
        self.assertIsNone(pl.search_next("zzzzzz"))

        # search_all ranked by score & respects limit
        results = pl.search_all("alpha", limit=10)
        self.assertEqual([idx for idx, _, _ in results], [0, 1])
        self.assertGreaterEqual(results[0][2], results[1][2])
        self.assertEqual(len(pl.search_all("alpha", limit=1)), 1)
        self.assertEqual(pl.search_all("alpha", limit=0), [])

    def test_sort_all_sort_keys_and_preserves_current(self) -> None:
        tracks = self._make_sample_tracks()
        pl = Playlist(tracks, seed=99)
        pl.jump(2)  # Rainy Café
        anchor = pl.current()
        self.assertEqual(anchor, tracks[2])

        expectations: list[tuple[SortKey, list[str]]] = [
            (SortKey.NAME, ["01_rainy.flac", "01_sunrise.mp3", "02_midnight.mp3", "02_velvet.flac", "05_aurora.ogg"]),
            (SortKey.TITLE, ["Aurora Drift", "Midnight Drive", "Rainy Café", "Sunrise Overture", "Velvet Jazz"]),
            (SortKey.ARTIST, ["Sunrise Overture", "Midnight Drive", "Rainy Café", "Velvet Jazz", "Aurora Drift"]),
            (SortKey.ALBUM, ["Rainy Café", "Velvet Jazz", "Sunrise Overture", "Midnight Drive", "Aurora Drift"]),
            (SortKey.DURATION, ["Rainy Café", "Sunrise Overture", "Aurora Drift", "Midnight Drive", "Velvet Jazz"]),
            (SortKey.TRACK_NUM, ["Sunrise Overture", "Midnight Drive", "Aurora Drift", "Rainy Café", "Velvet Jazz"]),
            (SortKey.YEAR, ["Rainy Café", "Velvet Jazz", "Sunrise Overture", "Midnight Drive", "Aurora Drift"]),
            (SortKey.PATH, ["01_sunrise.mp3", "02_midnight.mp3", "01_rainy.flac", "02_velvet.flac", "05_aurora.ogg"]),
            (SortKey.MODIFIED, ["Sunrise Overture", "Rainy Café", "Midnight Drive", "Velvet Jazz", "Aurora Drift"]),
        ]

        for skey, expected_asc in expectations:
            pl.sort(skey, reverse=False)
            self.assertEqual(pl.current(), anchor, f"current lost on asc sort {skey}")
            if skey in (SortKey.NAME, SortKey.PATH):
                got = [pl.tracks[i].filename for i in pl.order]
            else:
                got = [pl.tracks[i].display_title for i in pl.order]
            self.assertEqual(got, expected_asc, f"asc mismatch for {skey}")

            pl.sort(skey, reverse=True)
            self.assertEqual(pl.current(), anchor, f"current lost on desc sort {skey}")
            if skey in (SortKey.NAME, SortKey.PATH):
                got_rev = [pl.tracks[i].filename for i in pl.order]
            else:
                got_rev = [pl.tracks[i].display_title for i in pl.order]
            self.assertEqual(got_rev, list(reversed(expected_asc)), f"desc mismatch for {skey}")

        # SortKey.RANDOM keeps all tracks & preserves current
        pl.sort(SortKey.RANDOM)
        self.assertEqual(pl.current(), anchor)
        self.assertEqual(sorted(pl.order), list(range(len(tracks))))

        # Sorting while filtered into <= 1 visible track still sorts unfiltered_order
        pl.apply_filter("Aurora")
        self.assertEqual(pl.total, 1)
        pl.sort(SortKey.DURATION, reverse=False)
        pl.clear_filter()
        self.assertEqual(
            [pl.tracks[i].display_title for i in pl.order],
            ["Rainy Café", "Sunrise Overture", "Aurora Drift", "Midnight Drive", "Velvet Jazz"],
        )

    def test_filter_clear_filter_and_favorites(self) -> None:
        tracks = self._make_sample_tracks()
        pl = Playlist(tracks)
        pl.jump(2)  # Rainy Café (Beta, favorite=True)

        # Filter to Beta -> preserves current track (index 0 in filtered view)
        self.assertEqual(pl.apply_filter("Beta"), 2)
        self.assertTrue(pl.is_filtered)
        self.assertEqual(pl.total, 2)
        self.assertEqual(pl.total_all, 5)
        self.assertEqual(pl.current(), tracks[2])
        self.assertEqual(pl.current_index, 0)

        # Switch filter directly to Alpha without clearing first
        self.assertEqual(pl.apply_filter("Alpha"), 2)
        self.assertEqual([pl.tracks[i].display_title for i in pl.order], ["Sunrise Overture", "Midnight Drive"])

        # Zero-match filter
        self.assertEqual(pl.apply_filter("no_such_track_xyz"), 0)
        self.assertTrue(pl.is_filtered)
        self.assertIsNone(pl.current())

        # Empty filter clears filter
        self.assertEqual(pl.apply_filter("   "), 5)
        self.assertFalse(pl.is_filtered)

        # Favorites filter
        pl.jump(2)
        self.assertEqual(pl.filter_favorites(), 2)
        self.assertEqual([pl.tracks[i].display_title for i in pl.order], ["Sunrise Overture", "Rainy Café"])
        self.assertEqual(pl.current(), tracks[2])
        self.assertEqual(pl.current_index, 1)

        # clear_filter restores all 5 and keeps current on tracks[2]
        self.assertEqual(pl.clear_filter(), 5)
        self.assertFalse(pl.is_filtered)
        self.assertEqual(pl.current(), tracks[2])
        self.assertEqual(pl.current_index, 2)

    def test_live_add_remove_move_dedupe_and_window(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mp3play_live_") as tmp:
            t1 = Path(tmp) / "a.mp3"
            t2 = Path(tmp) / "b.mp3"
            t3 = Path(tmp) / "c.mp3"
            for p in (t1, t2, t3):
                p.write_bytes(b"mp3")

            pl = Playlist([str(t1), str(t2)])
            pl.jump(1)  # b.mp3
            self.assertEqual(pl.current().filename, "b.mp3")  # type: ignore[union-attr]

            # add_paths live
            added = pl.add_paths([t3])
            self.assertEqual(len(added), 1)
            self.assertEqual(pl.total, 3)

            # Enqueue c.mp3 (idx 2), verify get_window marks queued
            pl.enqueue(2)
            win = pl.get_window(0, 5)
            self.assertEqual(
                [(idx, tr.filename, q) for idx, tr, q in win],
                [(0, "a.mp3", False), (1, "b.mp3", False), (2, "c.mp3", True)],
            )
            self.assertEqual(pl.get_window(-5, 2), win[:2])
            self.assertEqual(pl.get_window(0, 0), [])
            self.assertEqual(pl.get_window(99, 5), [])

            # move(2, 0): c, a, b -> current stays on b.mp3 (now index 2)
            pl.move(2, 0)
            self.assertEqual([pl.tracks[i].filename for i in pl.order], ["c.mp3", "a.mp3", "b.mp3"])
            self.assertEqual(pl.current().filename, "b.mp3")  # type: ignore[union-attr]
            self.assertEqual(pl.current_index, 2)

            # remove_at(1) removes a.mp3 before current -> pos adjusts 2 -> 1, queue stays valid on c.mp3!
            removed = pl.remove_at(1)
            self.assertEqual(removed.filename, "a.mp3")
            self.assertEqual([pl.tracks[i].filename for i in pl.order], ["c.mp3", "b.mp3"])
            self.assertEqual(pl.current().filename, "b.mp3")  # type: ignore[union-attr]
            self.assertEqual(pl.current_index, 1)
            self.assertEqual([t.filename for t in pl.queued_tracks()], ["c.mp3"])

            # remove_at(0) removes queued track c.mp3 -> dropped from queue, current becomes pos 0 (b.mp3)
            pl.remove_at(0)
            self.assertEqual(pl.queue_len, 0)
            self.assertEqual(pl.current().filename, "b.mp3")  # type: ignore[union-attr]
            self.assertEqual(pl.current_index, 0)

            # Add duplicates (including unnormalized path) and deduplicate while filtered
            dup_path = str(Path(tmp) / "sub" / ".." / "b.mp3")
            pl.add_tracks(
                [
                    Track(str(t1), TrackMetadata(title="Alpha")),
                    Track(dup_path, TrackMetadata(title="Beta Dup")),
                    Track(str(t3), TrackMetadata(title="Gamma")),
                ]
            )
            self.assertEqual(pl.total, 4)
            pl.enqueue(2)  # queue the duplicate b.mp3
            pl.apply_filter("Dup")  # matches ONLY the duplicate copy!
            self.assertEqual(pl.total, 1)
            removed_dups = pl.deduplicate()
            self.assertEqual(removed_dups, 1)
            # Canonical b.mp3 must remain visible in the filtered view (not vanished!)
            self.assertEqual(pl.total, 1)
            self.assertEqual(pl.current().filename, "b.mp3")  # type: ignore[union-attr]
            self.assertEqual([t.filename for t in pl.queued_tracks()], ["b.mp3"])
            pl.clear_filter()
            self.assertEqual(pl.total, 3)
            self.assertEqual([pl.tracks[i].filename for i in pl.order], ["b.mp3", "a.mp3", "c.mp3"])

            # add_tracks while filtered to :favorites
            pl.tracks[0].favorite = True
            pl.filter_favorites()
            self.assertEqual(pl.total, 1)
            pl.add_tracks(
                [
                    Track(str(Path(tmp) / "fav_new.mp3"), favorite=True),
                    Track(str(Path(tmp) / "nonfav_new.mp3"), favorite=False),
                ]
            )
            self.assertEqual(pl.total, 2)
            self.assertEqual(pl.total_all, 5)
            pl.clear_filter()
            self.assertEqual(pl.total, 5)


if __name__ == "__main__":
    unittest.main()
