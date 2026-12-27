"""Tests for .mp3play.json tracklist import, --tui-import, Chrome Native Messaging host, and extension assets."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from mp3play.app import MP3PlayApp
from mp3play.cli import main as cli_main
from mp3play.commands import create_default_registry
from mp3play.config import XdgPaths
from mp3play.library import SongLibrary
from mp3play.models import AppConfig, PlayerMode
from mp3play.native_host import (
    NATIVE_HOST_NAME,
    build_terminal_command,
    extension_id_from_manifest,
    extension_id_from_public_key_b64,
    handle_message,
    install_native_host_manifest,
    main as native_host_main,
    read_native_message,
    uninstall_native_host_manifest,
    write_native_message,
)
from mp3play.songkey import song_key
from mp3play.spotify import SpotifyTrack
from mp3play.spotify_import import ImportFailure, ImportResult, SpotifyImporter
from mp3play.tracklist import (
    TRACKLIST_FORMAT,
    is_tracklist_file,
    load_tracklist_file,
    parse_tracklist_payload,
    save_tracklist_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = REPO_ROOT / "chrome-extension"


def _make_tracks(count: int) -> list[SpotifyTrack]:
    return [
        SpotifyTrack(
            spotify_id=f"trk{i:04d}",
            title=f"Song {i}",
            artists=(f"Artist {i}",),
            album=f"Album {i % 10}",
            duration_ms=180_000 + i * 1000,
            cover_url=f"https://i.scdn.co/image/ab67616d0000b273{i:016x}",
        )
        for i in range(1, count + 1)
    ]


class TestTracklistJson(unittest.TestCase):
    def test_save_load_roundtrip_250_tracks_with_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "mega.mp3play.json"
            tracks = _make_tracks(248)
            tracks.append(tracks[0])
            tracks.append(tracks[1])
            self.assertEqual(len(tracks), 250)

            saved = save_tracklist_file(
                tracks,
                dest,
                playlist_name="Mega 250",
                source_url="https://open.spotify.com/playlist/mega250",
            )
            self.assertEqual(saved, str(dest))
            self.assertTrue(is_tracklist_file(dest))
            self.assertTrue(is_tracklist_file(f'"{dest}"'))

            loaded, meta = load_tracklist_file(dest)
            self.assertEqual(len(loaded), 250)
            self.assertEqual(loaded[0].title, "Song 1")
            self.assertEqual(loaded[247].title, "Song 248")
            self.assertEqual(loaded[248].title, "Song 1")
            self.assertEqual(loaded[249].title, "Song 2")
            self.assertEqual(meta["playlist_name"], "Mega 250")
            self.assertEqual(meta["source_url"], "https://open.spotify.com/playlist/mega250")

    def test_is_tracklist_file_rejects_urls_and_other_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            other_json = Path(td) / "config.json"
            other_json.write_text('{"music_dir": "~/Music"}\n', encoding="utf-8")
            self.assertFalse(is_tracklist_file(other_json))
            self.assertFalse(is_tracklist_file("https://open.spotify.com/playlist/abc"))
            self.assertFalse(is_tracklist_file(Path(td) / "missing.mp3play.json"))

            tagged_json = Path(td) / "exported.json"
            tagged_json.write_text(
                json.dumps({"format": TRACKLIST_FORMAT, "tracks": [{"title": "Hi", "artist": "A"}]}),
                encoding="utf-8",
            )
            self.assertTrue(is_tracklist_file(tagged_json))

    def test_parse_tracklist_payload_rejects_invalid(self) -> None:
        with self.assertRaises(ValueError):
            parse_tracklist_payload({"format": "wrong-format", "tracks": [{"title": "A"}]})
        with self.assertRaises(ValueError):
            parse_tracklist_payload({"format": TRACKLIST_FORMAT, "tracks": []})
        with self.assertRaises(ValueError):
            parse_tracklist_payload("not-a-dict")


class TestSpotifyImporterTracklist(unittest.TestCase):
    def test_import_url_loads_150_track_file_without_resolver(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            music_dir = Path(td) / "music"
            music_dir.mkdir()
            tracks = _make_tracks(150)
            # Create matching local files for all 150 tracks so no downloads run
            for tr in tracks:
                (music_dir / f"{tr.artist} - {tr.title}.mp3").write_bytes(b"fake-mp3")

            tl_path = Path(td) / "big.mp3play.json"
            save_tracklist_file(tracks, tl_path, playlist_name="Big 150")

            resolver = mock.MagicMock()
            resolver.resolve.side_effect = AssertionError("resolver.resolve must not be called")

            importer = SpotifyImporter(
                music_dir,
                resolver=resolver,
                library=SongLibrary(music_dir),
                download_missing=False,
            )
            res = importer.import_url(str(tl_path))
            self.assertEqual(res.requested, 150)
            self.assertEqual(res.existing, 150)
            self.assertEqual(len(res.paths), 150)
            self.assertTrue(res.paths[0].endswith("Artist 1 - Song 1.mp3"))
            self.assertTrue(res.paths[149].endswith("Artist 150 - Song 150.mp3"))
            resolver.resolve.assert_not_called()

            res2 = importer.import_tracklist_file(tl_path)
            self.assertEqual(len(res2.paths), 150)


class TestCliAndTuiTracklistImport(unittest.TestCase):
    def test_cli_list_with_tracklist_file_no_download(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            music_dir = Path(td) / "music"
            music_dir.mkdir()
            xdg = XdgPaths(base_dir=Path(td) / "xdg")
            tracks = _make_tracks(5)
            for tr in tracks:
                (music_dir / f"{tr.artist} - {tr.title}.mp3").write_bytes(b"fake-mp3")
            tl_path = Path(td) / "five.mp3play.json"
            save_tracklist_file(tracks, tl_path, playlist_name="Five")

            out = io.StringIO()
            err = io.StringIO()
            rc = cli_main(
                ["--music-dir", str(music_dir), "--no-download", "--list", str(tl_path)],
                xdg_paths=xdg,
                is_tty=False,
                stream=out,
                stderr=err,
            )
            self.assertEqual(rc, 0, msg=err.getvalue())
            listing = out.getvalue()
            self.assertIn("Song 1", listing)
            self.assertIn("Song 5", listing)

    def test_cli_tui_import_passes_initial_spotify_import(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xdg = XdgPaths(base_dir=Path(td) / "xdg")
            tl_path = Path(td) / "tui.mp3play.json"
            save_tracklist_file(_make_tracks(3), tl_path, playlist_name="TUI Test")

            captured: dict[str, object] = {}

            class _DummyApp:
                def __init__(self, tracks, **kwargs):
                    captured["tracks"] = tracks
                    captured["kwargs"] = kwargs
                    self.playlist = mock.MagicMock()

                def run(self) -> int:
                    captured["ran"] = True
                    return 0

            with mock.patch("mp3play.app.MP3PlayApp", _DummyApp):
                rc = cli_main(
                    ["--tui-import", str(tl_path)],
                    xdg_paths=xdg,
                    is_tty=False,
                    stream=io.StringIO(),
                    stderr=io.StringIO(),
                )
            self.assertEqual(rc, 0)
            self.assertTrue(captured.get("ran"))
            self.assertEqual(captured["tracks"], [])
            self.assertEqual(captured["kwargs"]["initial_spotify_import"], [str(tl_path)])

    def test_app_initial_import_auto_replace_and_failure_choice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xdg = XdgPaths(base_dir=Path(td) / "xdg")
            tl_path = Path(td) / "auto.mp3play.json"
            save_tracklist_file(_make_tracks(2), tl_path, playlist_name="Auto")
            song1 = Path(td) / "Artist 1 - Song 1.mp3"
            song2 = Path(td) / "Artist 2 - Song 2.mp3"
            song1.write_bytes(b"fake1")
            song2.write_bytes(b"fake2")

            app = MP3PlayApp(
                [],
                config=AppConfig(music_dir=td),
                xdg_paths=xdg,
                audio_sink="fakesink",
                is_tty=False,
                stream=io.StringIO(),
                discover_async=False,
                save_session_on_exit=False,
                mpris_enabled=False,
                initial_spotify_import=[str(tl_path)],
            )
            try:
                # Simulate successful auto-import completion
                ev = threading.Event()
                app._spotify_cancel_event = ev
                app._spotify_pending_action = "auto"
                ok_res = ImportResult(
                    paths=[str(song1), str(song2)],
                    requested=2,
                    existing=2,
                )
                app._on_spotify_import_finished(ok_res, None, False, ev)
                self.assertEqual(app.playlist.total, 2)
                self.assertEqual(app._spotify_phase, "input")

                # Simulate partial failure under auto -> stays in choice screen
                ev2 = threading.Event()
                app._spotify_cancel_event = ev2
                app._spotify_pending_action = "auto"
                partial_res = ImportResult(
                    paths=[str(song1)],
                    requested=2,
                    existing=1,
                    failures=[
                        ImportFailure(
                            track=_make_tracks(2)[1],
                            reason="timeout",
                            category="network_timeout",
                            retryable=True,
                        )
                    ],
                )
                app._on_spotify_import_finished(partial_res, None, False, ev2)
                self.assertEqual(app._spotify_phase, "choice")
            finally:
                app.cleanup()

    def test_command_spotify_accepts_tracklist_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tl_path = Path(td) / "cmd.mp3play.json"
            save_tracklist_file(_make_tracks(2), tl_path, playlist_name="Cmd")
            reg = create_default_registry()
            ctx = mock.MagicMock()

            reg.execute(ctx, f"spotify {tl_path}")
            ctx.spotify_import.assert_called_with(str(tl_path), mode="prompt")

            ctx.spotify_import.reset_mock()
            reg.execute(ctx, f"spotify add {tl_path}")
            ctx.spotify_import.assert_called_with(str(tl_path), mode="add")

            ctx.spotify_import.reset_mock()
            reg.execute(ctx, f"spotify replace {tl_path}")
            ctx.spotify_import.assert_called_with(str(tl_path), mode="replace")


class TestNativeMessagingHost(unittest.TestCase):
    def test_framing_roundtrip_and_eof(self) -> None:
        buf = io.BytesIO()
        write_native_message(buf, {"ok": True, "count": 250})
        buf.seek(0)
        decoded = read_native_message(buf)
        self.assertEqual(decoded, {"ok": True, "count": 250})
        # Next read at EOF returns None
        self.assertIsNone(read_native_message(buf))

    def test_framing_rejects_oversized_payload(self) -> None:
        bad = io.BytesIO(struct.pack("<I", 100 * 1024 * 1024))
        with self.assertRaises(ValueError):
            read_native_message(bad)

    def test_terminal_command_builders(self) -> None:
        cmd = ["/usr/local/bin/mp3play", "--tui-import", "/tmp/p.mp3play.json"]
        self.assertEqual(
            build_terminal_command("gnome-terminal", "/usr/bin/gnome-terminal", cmd, title="mp3play: Mix"),
            ["/usr/bin/gnome-terminal", "--title=mp3play: Mix", "--", *cmd],
        )
        self.assertEqual(
            build_terminal_command("kitty", "/usr/bin/kitty", cmd, title="Mix"),
            ["/usr/bin/kitty", "--title", "Mix", *cmd],
        )
        self.assertEqual(
            build_terminal_command("alacritty", "/usr/bin/alacritty", cmd, title="Mix"),
            ["/usr/bin/alacritty", "--title", "Mix", "-e", *cmd],
        )
        self.assertEqual(
            build_terminal_command("ghostty", "/usr/bin/ghostty", cmd, title="Mix"),
            ["/usr/bin/ghostty", "--title=Mix", "-e", *cmd],
        )
        self.assertEqual(
            build_terminal_command("wezterm", "/usr/bin/wezterm", cmd, title="Mix"),
            ["/usr/bin/wezterm", "start", "--", *cmd],
        )
        self.assertEqual(
            build_terminal_command("konsole", "/usr/bin/konsole", cmd, title="Mix"),
            ["/usr/bin/konsole", "-e", *cmd],
        )
        self.assertEqual(
            build_terminal_command("xfce4-terminal", "/usr/bin/xfce4-terminal", cmd, title="Mix"),
            ["/usr/bin/xfce4-terminal", "--title", "Mix", "-x", *cmd],
        )
        self.assertEqual(
            build_terminal_command("x-terminal-emulator", "/usr/bin/x-terminal-emulator", cmd, title="Mix"),
            ["/usr/bin/x-terminal-emulator", "-e", *cmd],
        )
        self.assertEqual(
            build_terminal_command("xterm", "/usr/bin/xterm", cmd, title="Mix"),
            ["/usr/bin/xterm", "-T", "Mix", "-e", *cmd],
        )

    def test_handle_message_ping_and_import_250_tracks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_which = lambda name: "/usr/bin/gnome-terminal" if name == "gnome-terminal" else None

            ping_res = handle_message({"action": "ping"}, which_fn=fake_which, env={})
            self.assertTrue(ping_res["ok"])
            self.assertEqual(ping_res["host"], NATIVE_HOST_NAME)
            self.assertEqual(ping_res["terminal"], "gnome-terminal")

            popen_calls: list[tuple[list[str], dict[str, object]]] = []

            class _FakeProc:
                pid = 42424

            def _fake_popen(argv, **kwargs):
                popen_calls.append((list(argv), dict(kwargs)))
                return _FakeProc()

            payload = {
                "action": "import_playlist",
                "format": TRACKLIST_FORMAT,
                "version": 1,
                "playlist_name": "Roadtrip 250",
                "source_url": "https://open.spotify.com/playlist/roadtrip250",
                "tracks": [
                    {
                        "spotify_id": f"id{i}",
                        "title": f"Track {i}",
                        "artists": [f"Band {i}"],
                        "album": "Road",
                        "duration_ms": 200_000,
                    }
                    for i in range(1, 251)
                ],
            }
            res = handle_message(
                payload,
                cache_dir=td,
                popen_fn=_fake_popen,
                which_fn=fake_which,
                env={},
            )
            self.assertTrue(res["ok"], msg=res)
            self.assertEqual(res["count"], 250)
            self.assertEqual(res["terminal"], "gnome-terminal")
            self.assertEqual(res["pid"], 42424)
            self.assertTrue(os.path.isfile(res["file"]))

            # Verify detached Popen (never inherits native messaging stdio)
            self.assertEqual(len(popen_calls), 1)
            argv, kwargs = popen_calls[0]
            self.assertEqual(argv[0], "/usr/bin/gnome-terminal")
            self.assertIn("--", argv)
            self.assertIn("--tui-import", argv)
            self.assertIn(res["file"], argv)
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
            self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
            self.assertTrue(kwargs["close_fds"])
            self.assertTrue(kwargs["start_new_session"])

            loaded, meta = load_tracklist_file(res["file"])
            self.assertEqual(len(loaded), 250)
            self.assertEqual(meta["playlist_name"], "Roadtrip 250")

    def test_main_accepts_chrome_extension_origin_argv(self) -> None:
        in_buf = io.BytesIO()
        write_native_message(in_buf, {"action": "ping"})
        in_buf.seek(0)
        out_buf = io.BytesIO()
        rc = native_host_main(
            ["chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"],
            stdin=in_buf,
            stdout=out_buf,
        )
        self.assertEqual(rc, 0)
        out_buf.seek(0)
        reply = read_native_message(out_buf)
        self.assertIsNotNone(reply)
        assert reply is not None
        self.assertTrue(reply["ok"])
        self.assertEqual(reply["host"], NATIVE_HOST_NAME)

    def test_install_and_uninstall_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ext_id = extension_id_from_manifest(EXT_DIR / "manifest.json")
            self.assertEqual(len(ext_id), 32)
            self.assertRegex(ext_id, r"^[a-p]{32}$")

            host_exec = REPO_ROOT / "bin" / "mp3play-native-host"
            written = install_native_host_manifest(
                extension_id=ext_id,
                host_path=host_exec,
                target_dirs=[td],
            )
            self.assertEqual(len(written), 1)
            data = json.loads(Path(written[0]).read_text(encoding="utf-8"))
            self.assertEqual(data["name"], NATIVE_HOST_NAME)
            self.assertEqual(data["type"], "stdio")
            self.assertEqual(data["path"], str(host_exec.resolve()))
            self.assertEqual(data["allowed_origins"], [f"chrome-extension://{ext_id}/"])

            removed = uninstall_native_host_manifest(target_dirs=[td])
            self.assertEqual(removed, written)
            self.assertFalse(Path(written[0]).exists())


class TestChromeExtensionAssets(unittest.TestCase):
    def test_manifest_icons_and_deterministic_id(self) -> None:
        manifest_path = EXT_DIR / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(data["manifest_version"], 3)
        self.assertIn("nativeMessaging", data["permissions"])
        self.assertIn("https://open.spotify.com/*", data["host_permissions"])
        self.assertIn("key", data)

        ext_id = extension_id_from_public_key_b64(data["key"])
        self.assertEqual(ext_id, "ejemgbffhdeieapfepgbinghjpjlcejf")

        cs = data.get("content_scripts", [])
        net_entries = [
            e
            for e in cs
            if "net_hook.js" in e.get("js", [])
            and e.get("world") == "MAIN"
            and e.get("run_at") == "document_start"
        ]
        self.assertEqual(len(net_entries), 1, msg=f"expected MAIN document_start net_hook.js in {cs}")

        for rel in ("net_hook.js", "content.js", "background.js", "popup.html", "popup.css", "popup.js"):
            self.assertTrue((EXT_DIR / rel).is_file(), msg=f"missing {rel}")

        for size in ("16", "48", "128"):
            icon_path = EXT_DIR / data["icons"][size]
            self.assertTrue(icon_path.is_file(), msg=f"missing icon {icon_path}")
            sig = icon_path.read_bytes()[:8]
            self.assertEqual(sig, b"\x89PNG\r\n\x1a\n")


class TestNetHookParser(unittest.TestCase):
    def test_pathfinder_parsing_and_pagination_via_node(self) -> None:
        import shutil

        if not shutil.which("node"):
            self.skipTest("node is not installed")

        hook_path = str((EXT_DIR / "net_hook.js").resolve())
        js_script = r"""
const assert = require("assert");
const hook = require(process.argv[1]);

function makeTrackItem(i) {
  return {
    uid: "uid_" + i,
    itemV2: {
      __typename: "TrackResponseWrapper",
      data: {
        __typename: "Track",
        uri: "spotify:track:trk" + String(i).padStart(4, "0"),
        name: "Song " + i,
        trackDuration: { totalMilliseconds: 180000 + i * 1000 },
        artists: { items: [{ profile: { name: "Artist " + i } }] },
        albumOfTrack: {
          name: "Album " + (i % 5),
          coverArt: {
            sources: [
              { width: 64, height: 64, url: "https://i.scdn.co/image/small" + i },
              { width: 640, height: 640, url: "https://i.scdn.co/image/large" + i },
              { width: 300, height: 300, url: "https://i.scdn.co/image/med" + i },
            ],
          },
        },
      },
    },
  };
}

const restrictedItem = {
  uid: "uid_restricted",
  itemV2: {
    __typename: "EpisodeOrChapterResponseWrapper",
    data: { __typename: "RestrictedContent" },
  },
  itemV3: {
    __typename: "EntityResponseWrapper",
    data: {
      __typename: "Entity",
      entityTypeTrait: { __typename: "NotFound" },
      identityTrait: { __typename: "RestrictedContentError" },
      uri: "spotify:episode:63oyK5ycw6tqznnmNTN4Gj",
    },
  },
};

const localItem = {
  itemV2: {
    data: {
      __typename: "LocalTrack",
      name: "My Local Track",
      artistName: "Local Artist",
      albumName: "Local Album",
      localTrackDuration: { totalMilliseconds: 123456 },
    },
  },
};

const v3OnlyItem = {
  itemV3: {
    __typename: "EntityResponseWrapper",
    data: {
      __typename: "Entity",
      uri: "spotify:track:v3track001",
      entityTypeTrait: { type: "ENTITY_TYPE_TRACK" },
      identityTrait: {
        name: "V3 Fallback Song",
        contributors: { items: [{ name: "V3 Artist" }] },
        contentHierarchyParent: { identityTrait: { name: "V3 Album" } },
      },
      consumptionExperienceTrait: {
        duration: { seconds: 178, nanoSeconds: 493000000 },
      },
      visualIdentityTrait: {
        squareCoverImage: {
          image: {
            data: {
              sources: [
                { maxWidth: 64, url: "https://image-cdn-ak.spotifycdn.com/small" },
                { maxWidth: 640, url: "https://image-cdn-ak.spotifycdn.com/big640" },
              ],
            },
          },
        },
      },
    },
  },
};

(async () => {
  // 1. Unit parsePlaylistItem tests
  const pTrack = hook.parsePlaylistItem(makeTrackItem(1));
  assert.strictEqual(pTrack.kind, "track");
  assert.strictEqual(pTrack.track.spotify_id, "trk0001");
  assert.strictEqual(pTrack.track.cover_url, "https://i.scdn.co/image/large1");
  assert.strictEqual(pTrack.track.duration_ms, 181000);

  const pRestricted = hook.parsePlaylistItem(restrictedItem);
  assert.strictEqual(pRestricted.kind, "skip");
  assert.strictEqual(pRestricted.reason, "RestrictedContent");

  const pLocal = hook.parsePlaylistItem(localItem);
  assert.strictEqual(pLocal.kind, "track");
  assert.strictEqual(pLocal.track.title, "My Local Track");
  assert.deepStrictEqual(pLocal.track.artists, ["Local Artist"]);
  assert.strictEqual(pLocal.track.duration_ms, 123456);

  const pV3 = hook.parsePlaylistItem(v3OnlyItem);
  assert.strictEqual(pV3.kind, "track");
  assert.strictEqual(pV3.track.spotify_id, "v3track001");
  assert.strictEqual(pV3.track.title, "V3 Fallback Song");
  assert.deepStrictEqual(pV3.track.artists, ["V3 Artist"]);
  assert.strictEqual(pV3.track.album, "V3 Album");
  assert.strictEqual(pV3.track.duration_ms, 178493);
  assert.strictEqual(pV3.track.cover_url, "https://image-cdn-ak.spotifycdn.com/big640");

  // 2. Album & Liked Songs parsing
  const albParsed = hook.parsePathfinderResponse(
    {
      data: {
        albumUnion: {
          uri: "spotify:album:alb123",
          name: "Test Album",
          coverArt: { sources: [{ width: 640, url: "https://i.scdn.co/image/alb640" }] },
          tracksV2: {
            totalCount: 2,
            items: [
              { track: { __typename: "Track", uri: "spotify:track:a1", name: "A1", duration: { totalMilliseconds: 100000 }, artists: { items: [{ profile: { name: "Band" } }] } } },
              { track: { __typename: "Track", uri: "spotify:track:a2", name: "A2", duration: { totalMilliseconds: 110000 }, artists: { items: [{ profile: { name: "Band" } }] } } },
            ],
          },
        },
      },
    },
    { variables: { uri: "spotify:album:alb123", offset: 0, limit: 50 } }
  );
  assert.strictEqual(albParsed.entityKey, "spotify:album:alb123");
  assert.strictEqual(albParsed.entries.length, 2);
  assert.strictEqual(albParsed.entries[0].track.album, "Test Album");
  assert.strictEqual(albParsed.entries[0].track.cover_url, "https://i.scdn.co/image/alb640");

  const likedParsed = hook.parsePathfinderResponse(
    {
      data: {
        me: {
          library: {
            tracks: {
              totalCount: 1,
              pagingInfo: { offset: 0, limit: 50 },
              items: [{ track: { data: makeTrackItem(9).itemV2.data } }],
            },
          },
        },
      },
    },
    { variables: { offset: 0, limit: 50 } }
  );
  assert.strictEqual(likedParsed.entityKey, "liked");
  assert.strictEqual(likedParsed.name, "Liked Songs");
  assert.strictEqual(likedParsed.entries[0].track.title, "Song 9");

  // 3. Full multi-page pagination + limit 100 -> 50 downgrade + latestHeaders override + cache hit
  const TOTAL = 260;
  const allServerItems = [];
  for (let i = 0; i < TOTAL; i++) {
    allServerItems.push(i === 84 ? restrictedItem : makeTrackItem(i));
  }

  const store = hook.createNetStore();
  const PL_URI = "spotify:playlist:test260";
  const URL = "https://api-partner.spotify.com/pathfinder/v2/query";

  // Initial fetchPlaylist (offset 0, limit 25) with OLD auth token
  store.ingest(
    URL,
    "POST",
    { authorization: "Bearer OLD_TOKEN", "client-token": "ct1" },
    "same-origin",
    {
      operationName: "fetchPlaylist",
      variables: { uri: PL_URI, offset: 0, limit: 25, enableWatchFeedEntrypoint: true },
      extensions: { persistedQuery: { version: 1, sha256Hash: "hash_abc" } },
    },
    {
      data: {
        playlistV2: {
          uri: PL_URI,
          name: "Mega 260",
          revisionId: "rev1",
          content: {
            totalCount: TOTAL,
            pagingInfo: { offset: 0, limit: 25 },
            items: allServerItems.slice(0, 25),
          },
        },
      },
    }
  );

  // Newer Pathfinder call updates latestHeaders with FRESH auth token
  store.updateLatestHeaders({ authorization: "Bearer FRESH_TOKEN", "client-token": "ct2" });

  let calls = 0;
  let sawDowngrade = false;
  const mockFetch = async (_url, init) => {
    calls += 1;
    assert.strictEqual(init.headers.authorization, "Bearer FRESH_TOKEN");
    assert.strictEqual(init.headers["client-token"], "ct2");
    const body = JSON.parse(init.body);
    const { offset, limit } = body.variables;
    if (limit > 50) {
      sawDowngrade = true;
      return { ok: false, status: 400, headers: new Map(), json: async () => ({}) };
    }
    const slice = allServerItems.slice(offset, offset + limit);
    return {
      ok: true,
      status: 200,
      headers: new Map(),
      json: async () => ({
        data: {
          playlistV2: {
            // Omit name like real fetchPlaylistContents does
            content: {
              totalCount: TOTAL,
              pagingInfo: { offset, limit },
              items: slice,
            },
          },
        },
      }),
    };
  };

  const res = await store.fetchAll(PL_URI, "playlist", mockFetch, { delayMs: 0 });
  assert.strictEqual(res.ok, true);
  assert.strictEqual(sawDowngrade, true, "expected 100 -> 50 downgrade");
  assert.strictEqual(res.playlistName, "Mega 260");
  assert.strictEqual(res.totalCount, 260);
  assert.strictEqual(res.skippedCount, 1);
  assert.strictEqual(res.tracks.length, 259);
  assert.strictEqual(res.tracks[0].title, "Song 0");
  assert.strictEqual(res.tracks[258].title, "Song 259");
  assert.strictEqual(store.findNextMissingOffset(store.entities.get(PL_URI)), -1);

  // 4. Subsequent fetchAll uses network_cache with 0 extra fetches
  const callsBefore = calls;
  const cachedRes = await store.fetchAll(PL_URI, "playlist", mockFetch, { delayMs: 0 });
  assert.strictEqual(cachedRes.ok, true);
  assert.strictEqual(cachedRes.source, "network_cache");
  assert.strictEqual(cachedRes.tracks.length, 259);
  assert.strictEqual(calls, callsBefore);

  // 5. revisionId change invalidates stale offsets
  store.ingest(
    URL,
    "POST",
    { authorization: "Bearer FRESH_TOKEN" },
    "same-origin",
    {
      operationName: "fetchPlaylist",
      variables: { uri: PL_URI, offset: 0, limit: 2 },
      extensions: { persistedQuery: { version: 1, sha256Hash: "hash_abc" } },
    },
    {
      data: {
        playlistV2: {
          uri: PL_URI,
          name: "Mega 260 Edited",
          revisionId: "rev2",
          content: {
            totalCount: 2,
            pagingInfo: { offset: 0, limit: 2 },
            items: [makeTrackItem(1000), makeTrackItem(1001)],
          },
        },
      },
    }
  );
  const edited = store.assembleEntityTracks(store.entities.get(PL_URI));
  assert.strictEqual(edited.tracks.length, 2);
  assert.strictEqual(edited.tracks[0].title, "Song 1000");
  console.log("NET_HOOK_TESTS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        proc = subprocess.run(
            ["node", "-e", js_script, hook_path],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("NET_HOOK_TESTS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
