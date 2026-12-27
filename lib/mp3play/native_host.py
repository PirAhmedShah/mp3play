"""Chrome Native Messaging host for launching mp3play TUI on demand (no daemon).

Chrome spawns this executable only when the user clicks the extension button,
pipes a length-prefixed JSON payload over stdin, receives a length-prefixed
JSON response on stdout, and exits immediately once the terminal window running
``mp3play --tui-import <cached.mp3play.json>`` is launched.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from typing import Any, BinaryIO

from . import __version__

__all__ = [
    "NATIVE_HOST_NAME",
    "MAX_INCOMING_BYTES",
    "MAX_OUTGOING_BYTES",
    "MAX_CACHED_IMPORTS",
    "BROWSER_HOST_DIRS",
    "extension_id_from_public_key_b64",
    "extension_id_from_manifest",
    "read_native_message",
    "write_native_message",
    "resolve_mp3play_executable",
    "detect_terminal",
    "build_terminal_command",
    "save_import_to_cache",
    "launch_in_terminal",
    "handle_message",
    "install_native_host_manifest",
    "uninstall_native_host_manifest",
    "main",
]

NATIVE_HOST_NAME = "com.mp3play.host"
MAX_INCOMING_BYTES = 64 * 1024 * 1024  # 64 MiB Chrome extension -> host cap
MAX_OUTGOING_BYTES = 1024 * 1024 - 1024  # ~1 MiB Chrome host -> extension cap
MAX_CACHED_IMPORTS = 50

_TERMINAL_ORDER: tuple[str, ...] = (
    "gnome-terminal",
    "kitty",
    "alacritty",
    "ghostty",
    "wezterm",
    "foot",
    "konsole",
    "xfce4-terminal",
    "tilix",
    "terminator",
    "mate-terminal",
    "lxterminal",
    "x-terminal-emulator",
    "xterm",
)

BROWSER_HOST_DIRS: dict[str, str] = {
    "chrome": "~/.config/google-chrome/NativeMessagingHosts",
    "chromium": "~/.config/chromium/NativeMessagingHosts",
    "brave": "~/.config/BraveSoftware/Brave-Browser/NativeMessagingHosts",
    "edge": "~/.config/microsoft-edge/NativeMessagingHosts",
    "vivaldi": "~/.config/vivaldi/NativeMessagingHosts",
}

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_EXT_ID_RE = re.compile(r"^[a-p]{32}$")


def extension_id_from_public_key_b64(key_b64: str) -> str:
    """Compute Chrome's deterministic 32-char extension ID from a Base64 DER public key."""
    raw = "".join(str(key_b64 or "").split())
    if not raw:
        raise ValueError("empty public key")
    try:
        der = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError(f"invalid Base64 public key: {exc}") from exc
    if len(der) < 32:
        raise ValueError("public key DER payload is too short")
    digest = hashlib.sha256(der).digest()[:16]
    chars: list[str] = []
    for byte in digest:
        chars.append(chr(ord("a") + ((byte >> 4) & 0x0F)))
        chars.append(chr(ord("a") + (byte & 0x0F)))
    return "".join(chars)


def extension_id_from_manifest(manifest_path: str | os.PathLike[str]) -> str:
    """Read ``manifest.json`` and compute its deterministic Chrome extension ID."""
    path = os.path.abspath(os.path.expanduser(os.fspath(manifest_path)))
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not data.get("key"):
        raise ValueError(f"manifest '{path}' does not contain a 'key' field")
    return extension_id_from_public_key_b64(str(data["key"]))


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def read_native_message(stream: BinaryIO) -> dict[str, Any] | None:
    """Read a single Chrome Native Messaging length-prefixed JSON object from ``stream``."""
    header = _read_exact(stream, 4)
    if not header:
        return None
    if len(header) < 4:
        raise ValueError("truncated native messaging length header")
    (length,) = struct.unpack("<I", header)
    if length == 0:
        raise ValueError("empty native messaging payload")
    if length > MAX_INCOMING_BYTES:
        raise ValueError(
            f"native messaging payload too large ({length} bytes > {MAX_INCOMING_BYTES})"
        )
    raw = _read_exact(stream, length)
    if len(raw) < length:
        raise ValueError("truncated native messaging body")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid UTF-8 JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("native messaging payload must be a JSON object")
    return parsed


def write_native_message(stream: BinaryIO, payload: dict[str, Any]) -> None:
    """Write a single Chrome Native Messaging length-prefixed JSON object to ``stream``."""
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_OUTGOING_BYTES:
        raise ValueError(
            f"native messaging reply too large ({len(data)} bytes > {MAX_OUTGOING_BYTES})"
        )
    stream.write(struct.pack("<I", len(data)))
    stream.write(data)
    stream.flush()


def resolve_mp3play_executable(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> list[str]:
    """Resolve the command list used to invoke ``mp3play``."""
    env_bin = os.environ.get("MP3PLAY_BIN", "").strip()
    if env_bin:
        expanded = os.path.abspath(os.path.expanduser(env_bin))
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return [expanded]

    # Prefer sibling `mp3play` next to `bin/mp3play-native-host` (works in both
    # repo checkouts and `~/.local/bin` installs).
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0:
        cand_dir = os.path.dirname(os.path.realpath(argv0))
        sibling = os.path.join(cand_dir, "mp3play")
        if os.path.isfile(sibling) and os.access(sibling, os.X_OK):
            return [sibling]

    # Also check repo-relative `../../bin/mp3play` from `lib/mp3play/native_host.py`.
    repo_bin = os.path.abspath(
        os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "bin", "mp3play")
    )
    if os.path.isfile(repo_bin) and os.access(repo_bin, os.X_OK):
        return [repo_bin]

    found = which_fn("mp3play")
    if found:
        return [found]

    return [sys.executable, "-m", "mp3play.cli"]


def detect_terminal(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: dict[str, str] | None = None,
) -> tuple[str, str] | None:
    """Detect an installed terminal emulator, returning ``(name, path)`` or ``None``."""
    environ = os.environ if env is None else env
    for var in ("MP3PLAY_TERMINAL", "TERMINAL"):
        raw = str(environ.get(var, "") or "").strip()
        if not raw:
            continue
        expanded = os.path.expanduser(raw)
        if os.path.sep in expanded and os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return os.path.basename(expanded), expanded
        found = which_fn(raw)
        if found:
            return os.path.basename(found), found

    for name in _TERMINAL_ORDER:
        found = which_fn(name)
        if found:
            return name, found
    return None


def build_terminal_command(
    term_name: str,
    term_path: str,
    cmd: Sequence[str],
    *,
    title: str = "mp3play",
) -> list[str]:
    """Build the argv list to run ``cmd`` inside the given terminal emulator."""
    name = os.path.basename(term_name).lower()
    args = [str(c) for c in cmd]
    safe_title = (title or "mp3play").replace("\r", " ").replace("\n", " ").strip()[:80] or "mp3play"

    if name == "gnome-terminal":
        return [term_path, f"--title={safe_title}", "--", *args]
    if name == "kitty":
        return [term_path, "--title", safe_title, *args]
    if name == "alacritty":
        return [term_path, "--title", safe_title, "-e", *args]
    if name == "ghostty":
        return [term_path, f"--title={safe_title}", "-e", *args]
    if name == "wezterm":
        return [term_path, "start", "--", *args]
    if name == "foot":
        return [term_path, "--title", safe_title, *args]
    if name == "konsole":
        return [term_path, "-e", *args]
    if name in ("xfce4-terminal", "mate-terminal"):
        return [term_path, "--title", safe_title, "-x", *args]
    if name == "tilix":
        return [term_path, "-e", *args]
    if name == "terminator":
        return [term_path, "-x", *args]
    if name == "lxterminal":
        return [term_path, "-t", safe_title, "-e", *args]
    if name == "x-terminal-emulator":
        return [term_path, "-e", *args]
    return [term_path, "-T", safe_title, "-e", *args]


def _slugify(name: str) -> str:
    cleaned = _SLUG_RE.sub("-", str(name or "").strip()).strip("-._")
    return (cleaned[:48] or "playlist").lower()


def _default_imports_dir() -> Path:
    from .config import XdgPaths

    return XdgPaths().cache_dir / "imports"


def save_import_to_cache(
    tracks: Sequence[Any],
    *,
    playlist_name: str = "",
    source_url: str = "",
    cache_dir: str | os.PathLike[str] | None = None,
    max_cached: int = MAX_CACHED_IMPORTS,
) -> str:
    """Save a scraped tracklist to the mp3play imports cache and prune old files."""
    from .tracklist import TRACKLIST_EXT, save_tracklist_file

    base_dir = (
        Path(os.path.abspath(os.path.expanduser(os.fspath(cache_dir))))
        if cache_dir is not None
        else _default_imports_dir()
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    slug = _slugify(playlist_name)
    dest = base_dir / f"{stamp}-{slug}{TRACKLIST_EXT}"
    saved = save_tracklist_file(
        tracks,
        dest,
        playlist_name=playlist_name,
        source_url=source_url,
    )

    # Prune oldest cached tracklists beyond max_cached
    if max_cached > 0:
        try:
            existing = sorted(
                (p for p in base_dir.iterdir() if p.is_file() and p.name.endswith(TRACKLIST_EXT)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in existing[max_cached:]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass
    return saved


def launch_in_terminal(
    cmd: Sequence[str],
    *,
    title: str = "mp3play",
    popen_fn: Callable[..., Any] = subprocess.Popen,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: dict[str, str] | None = None,
) -> tuple[str, int]:
    """Spawn ``cmd`` inside a detached terminal window (never inheriting host stdio)."""
    detected = detect_terminal(which_fn=which_fn, env=env)
    if detected is None:
        raise RuntimeError(
            "no supported terminal emulator found (set MP3PLAY_TERMINAL or install gnome-terminal/kitty/alacritty/xterm)"
        )
    term_name, term_path = detected
    term_argv = build_terminal_command(term_name, term_path, cmd, title=title)
    proc = popen_fn(
        term_argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )
    return term_name, int(getattr(proc, "pid", 0) or 0)


def handle_message(
    msg: dict[str, Any],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Handle one Chrome Native Messaging request and return a JSON-serializable reply."""
    action = str(msg.get("action") or "").strip().lower()
    if action == "ping":
        detected = detect_terminal(which_fn=which_fn, env=env)
        mp3play_cmd = resolve_mp3play_executable(which_fn=which_fn)
        return {
            "ok": True,
            "version": __version__,
            "host": NATIVE_HOST_NAME,
            "terminal": detected[0] if detected else "",
            "mp3play": " ".join(mp3play_cmd),
        }

    if action == "import_playlist":
        from .tracklist import parse_tracklist_payload

        try:
            tracks, meta = parse_tracklist_payload(msg)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        playlist_name = meta.get("playlist_name") or "Spotify Playlist"
        source_url = meta.get("source_url") or ""
        try:
            saved_path = save_import_to_cache(
                tracks,
                playlist_name=playlist_name,
                source_url=source_url,
                cache_dir=cache_dir,
            )
        except Exception as exc:
            return {"ok": False, "error": f"failed to save tracklist: {exc}"}

        mp3play_cmd = resolve_mp3play_executable(which_fn=which_fn)
        launch_mode = str(msg.get("launch_mode") or "tui").strip().lower()
        no_download = bool(msg.get("no_download", False))

        cmd = list(mp3play_cmd)
        if launch_mode != "cli":
            cmd.append("--tui-import")
        if no_download:
            cmd.append("--no-download")
        cmd.append(saved_path)

        title = f"mp3play: {playlist_name}" if playlist_name else "mp3play"
        try:
            term_name, pid = launch_in_terminal(
                cmd,
                title=title,
                popen_fn=popen_fn,
                which_fn=which_fn,
                env=env,
            )
        except Exception as exc:
            return {
                "ok": False,
                "error": f"failed to launch terminal: {exc}",
                "file": saved_path,
            }

        return {
            "ok": True,
            "count": len(tracks),
            "playlist_name": playlist_name,
            "file": saved_path,
            "terminal": term_name,
            "pid": pid,
        }

    return {"ok": False, "error": f"unknown action: {action or '(empty)'}"}


def _resolve_target_host_dirs(
    browser: str | None = None,
    *,
    target_dirs: Sequence[str | os.PathLike[str]] | None = None,
) -> list[Path]:
    if target_dirs is not None:
        return [Path(os.path.abspath(os.path.expanduser(os.fspath(d)))) for d in target_dirs]
    if browser:
        key = browser.strip().lower()
        if key == "all":
            return [Path(os.path.expanduser(p)) for p in BROWSER_HOST_DIRS.values()]
        if key not in BROWSER_HOST_DIRS:
            raise ValueError(
                f"unknown browser '{browser}' (expected: {', '.join(BROWSER_HOST_DIRS)}, all)"
            )
        return [Path(os.path.expanduser(BROWSER_HOST_DIRS[key]))]

    # Default: always install for Google Chrome, plus any other Chromium-family
    # browser whose parent config directory already exists.
    chosen: list[Path] = []
    for name, raw_dir in BROWSER_HOST_DIRS.items():
        p = Path(os.path.expanduser(raw_dir))
        if name == "chrome" or p.parent.is_dir():
            chosen.append(p)
    return chosen


def install_native_host_manifest(
    *,
    extension_id: str,
    host_path: str | os.PathLike[str],
    browser: str | None = None,
    target_dirs: Sequence[str | os.PathLike[str]] | None = None,
) -> list[str]:
    """Write ``com.mp3play.host.json`` into Chrome/Chromium NativeMessagingHosts dirs."""
    ext_id = str(extension_id or "").strip().lower()
    if not _EXT_ID_RE.match(ext_id):
        raise ValueError(
            f"invalid Chrome extension ID '{extension_id}' (expected 32 lowercase a-p characters)"
        )
    abs_host = os.path.abspath(os.path.expanduser(os.fspath(host_path)))
    manifest = {
        "name": NATIVE_HOST_NAME,
        "description": "Launch mp3play TUI on demand from the mp3play Spotify Chrome extension",
        "path": abs_host,
        "type": "stdio",
        "allowed_origins": [f"chrome-extension://{ext_id}/"],
    }
    written: list[str] = []
    for host_dir in _resolve_target_host_dirs(browser, target_dirs=target_dirs):
        host_dir.mkdir(parents=True, exist_ok=True)
        out_path = host_dir / f"{NATIVE_HOST_NAME}.json"
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
        written.append(str(out_path))
    return written


def uninstall_native_host_manifest(
    *,
    browser: str | None = None,
    target_dirs: Sequence[str | os.PathLike[str]] | None = None,
) -> list[str]:
    """Remove ``com.mp3play.host.json`` from Chrome/Chromium NativeMessagingHosts dirs."""
    removed: list[str] = []
    dirs = (
        [Path(os.path.abspath(os.path.expanduser(os.fspath(d)))) for d in target_dirs]
        if target_dirs is not None
        else (
            _resolve_target_host_dirs(browser)
            if browser
            else [Path(os.path.expanduser(p)) for p in BROWSER_HOST_DIRS.values()]
        )
    )
    for host_dir in dirs:
        target = host_dir / f"{NATIVE_HOST_NAME}.json"
        if target.is_file():
            target.unlink()
            removed.append(str(target))
    return removed


def _default_repo_manifest_path() -> Path:
    return (
        Path(os.path.dirname(os.path.realpath(__file__))).parent.parent
        / "chrome-extension"
        / "manifest.json"
    )


def _default_host_executable_path() -> str:
    local_installed = Path(os.path.expanduser("~/.local/bin/mp3play-native-host"))
    if local_installed.is_file() and os.access(local_installed, os.X_OK):
        return str(local_installed)
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 and os.path.basename(argv0) == "mp3play-native-host":
        return os.path.abspath(argv0)
    repo_host = (
        Path(os.path.dirname(os.path.realpath(__file__))).parent.parent
        / "bin"
        / "mp3play-native-host"
    )
    return str(repo_host)


def run_stdio_host(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> int:
    """Run one Chrome Native Messaging stdio exchange and exit immediately."""
    in_stream = sys.stdin.buffer if stdin is None else stdin
    out_stream = sys.stdout.buffer if stdout is None else stdout
    try:
        msg = read_native_message(in_stream)
    except Exception as exc:
        try:
            write_native_message(out_stream, {"ok": False, "error": str(exc)})
        except Exception:
            pass
        return 1
    if msg is None:
        return 0
    reply = handle_message(
        msg,
        cache_dir=cache_dir,
        popen_fn=popen_fn,
        which_fn=which_fn,
    )
    write_native_message(out_stream, reply)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
) -> int:
    """Entry point for ``mp3play-native-host`` (stdio mode or ``--install`` CLI)."""
    raw_argv = sys.argv[1:] if argv is None else list(argv)

    # On Linux, Chrome passes `chrome-extension://<id>/` as argv[1] when spawning
    # a Native Messaging host. Treat empty argv or extension origin as stdio mode.
    if not raw_argv or raw_argv[0].startswith("chrome-extension://"):
        return run_stdio_host(stdin=stdin, stdout=stdout)

    import argparse

    ap = argparse.ArgumentParser(
        prog="mp3play-native-host",
        description="Chrome Native Messaging host for mp3play (no background daemon).",
    )
    ap.add_argument(
        "--install",
        action="store_true",
        help="register Native Messaging host manifest for Chrome/Chromium",
    )
    ap.add_argument(
        "--uninstall",
        action="store_true",
        help="remove Native Messaging host manifest from Chrome/Chromium",
    )
    ap.add_argument(
        "--extension-id",
        type=str,
        default=None,
        help="32-character Chrome extension ID (auto-computed from chrome-extension/manifest.json if omitted)",
    )
    ap.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="path to chrome-extension/manifest.json for extension ID derivation",
    )
    ap.add_argument(
        "--host-path",
        type=str,
        default=None,
        help="absolute path to mp3play-native-host executable",
    )
    ap.add_argument(
        "--browser",
        choices=("chrome", "chromium", "brave", "edge", "vivaldi", "all"),
        default=None,
        help="target browser config directory (default: chrome + existing Chromium-family dirs)",
    )
    ap.add_argument(
        "--print-extension-id",
        action="store_true",
        help="print the deterministic Chrome extension ID from manifest.json and exit",
    )
    args = ap.parse_args(raw_argv)

    manifest_path = Path(args.manifest) if args.manifest else _default_repo_manifest_path()

    if args.print_extension_id:
        try:
            print(extension_id_from_manifest(manifest_path))
            return 0
        except Exception as exc:
            print(f"mp3play-native-host: {exc}", file=sys.stderr)
            return 1

    if args.uninstall:
        removed = uninstall_native_host_manifest(browser=args.browser)
        if removed:
            for p in removed:
                print(f"Removed {p}")
        else:
            print("No Native Messaging host manifests found to remove.")
        return 0

    if args.install:
        ext_id = args.extension_id
        if not ext_id:
            try:
                ext_id = extension_id_from_manifest(manifest_path)
            except Exception as exc:
                print(
                    f"mp3play-native-host: could not derive extension ID from {manifest_path}: {exc}\n"
                    "Pass --extension-id <32-char-id> explicitly.",
                    file=sys.stderr,
                )
                return 1
        host_path = args.host_path or _default_host_executable_path()
        try:
            written = install_native_host_manifest(
                extension_id=ext_id,
                host_path=host_path,
                browser=args.browser,
            )
        except Exception as exc:
            print(f"mp3play-native-host: {exc}", file=sys.stderr)
            return 1
        print(f"Registered mp3play Native Messaging host (extension ID: {ext_id})")
        print(f"  host executable : {os.path.abspath(os.path.expanduser(host_path))}")
        for p in written:
            print(f"  manifest        : {p}")
        return 0

    ap.print_help()
    return 0
