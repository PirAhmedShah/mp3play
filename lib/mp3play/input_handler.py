"""Terminal input management, UTF-8/ANSI key decoding, and modal keymaps for mp3play.

Provides:
- ``TerminalManager``: safe TTY cbreak setup, idempotent restoration, and
  ``SIGWINCH`` terminal-resize hook registration.
- ``KeyDecoder``: incremental stateful UTF-8 and ANSI escape-sequence decoder
  handling split multi-byte UTF-8, CSI/SS3 navigation keys, modifiers, and
  SGR 1006 / X10 mouse wheel events.
- ``InputHandler``: command-line buffer with cursor movement, word editing,
  prefix-filtered history, Tab completion, and modal keymaps for
  ``NORMAL``, ``MENU``, ``SEARCH``, ``PLAYLIST``, ``EQ``, ``HELP``, and
  ``SPOTIFY``.
"""

from __future__ import annotations

import io
import os
import select
import shutil
import signal
import sys
import termios
import tty
from collections.abc import Callable, Sequence
from typing import Any

from .commands import CommandRegistry
from .models import (
    BUILTIN_EQ_PRESETS,
    EQ_BAND_COUNT,
    EQ_MAX_DB,
    EQ_MIN_DB,
    PlayerMode,
    ViewMode,
)

__all__ = [
    "TerminalManager",
    "KeyDecoder",
    "InputHandler",
    "read_keys_from_fd",
]

_CSI_SIMPLE: dict[str, str] = {
    "A": "up",
    "B": "down",
    "C": "right",
    "D": "left",
    "H": "home",
    "F": "end",
    "Z": "shift-tab",
}

_CSI_TILDE: dict[int, str] = {
    1: "home",
    2: "insert",
    3: "delete",
    4: "end",
    5: "pgup",
    6: "pgdn",
    7: "home",
    8: "end",
}

_SS3_KEYS: dict[str, str] = {
    "A": "up",
    "B": "down",
    "C": "right",
    "D": "left",
    "H": "home",
    "F": "end",
    "P": "f1",
    "Q": "f2",
    "R": "f3",
    "S": "f4",
}

_MAX_CSI_LEN = 32


def _build_ascii_key_map() -> tuple[str | None, ...]:
    table: list[str | None] = [None] * 128
    for b in range(0x01, 0x1B):
        table[b] = f"ctrl-{chr(ord('a') + b - 1)}"
    table[0x08] = "backspace"
    table[0x09] = "tab"
    table[0x0A] = "enter"
    table[0x0D] = "enter"
    table[0x7F] = "backspace"
    for b in range(0x20, 0x7F):
        table[b] = chr(b)
    return tuple(table)


_ASCII_KEY_MAP: tuple[str | None, ...] = _build_ascii_key_map()
_ALT_ASCII_MAP: tuple[str, ...] = tuple(
    f"alt+{chr(b)}" if 0x20 <= b <= 0x7E else "" for b in range(128)
)
_SS3_KEYS_BYTES: dict[int, str] = {ord(k): v for k, v in _SS3_KEYS.items()}
_CSI_SIMPLE_BYTES: dict[int, str] = {ord(k): v for k, v in _CSI_SIMPLE.items()}
_CSI_EXACT_BYTES: dict[bytes, str] = {
    b"1~": "home",
    b"2~": "insert",
    b"3~": "delete",
    b"4~": "end",
    b"5~": "pgup",
    b"6~": "pgdn",
    b"7~": "home",
    b"8~": "end",
    b"1;5A": "ctrl-up",
    b"1;5B": "ctrl-down",
    b"1;5C": "ctrl-right",
    b"1;5D": "ctrl-left",
    b"1;5H": "ctrl-home",
    b"1;5F": "ctrl-end",
    b"1;3A": "alt+up",
    b"1;3B": "alt+down",
    b"1;3C": "alt+right",
    b"1;3D": "alt+left",
    b"1;3H": "alt+home",
    b"1;3F": "alt+end",
    b"1;2A": "shift-up",
    b"1;2B": "shift-down",
    b"1;2C": "shift-right",
    b"1;2D": "shift-left",
    b"1;2H": "shift-home",
    b"1;2F": "shift-end",
}


class TerminalManager:
    """Safe TTY cbreak manager with idempotent restore and SIGWINCH callback support."""

    def __init__(self, fd: int | None = None) -> None:
        self._fd: int | None = fd
        self._old_term: list[Any] | None = None
        self._resize_cb: Callable[[int, int], None] | None = None
        self._prev_sigwinch: Any = None
        self._sigwinch_installed: bool = False

    def _resolve_fd(self) -> int | None:
        if self._fd is not None:
            return self._fd
        try:
            return sys.stdin.fileno()
        except (AttributeError, ValueError, io.UnsupportedOperation, OSError):
            return None

    @property
    def fd(self) -> int | None:
        return self._resolve_fd()

    @property
    def is_tty(self) -> bool:
        fd = self._resolve_fd()
        if fd is None or fd < 0:
            return False
        try:
            return os.isatty(fd)
        except OSError:
            return False

    @property
    def is_setup(self) -> bool:
        return self._old_term is not None

    def setup(self) -> bool:
        """Enter cbreak mode with XON/XOFF and IEXTEN disabled. Idempotent."""
        if self._old_term is not None:
            return True
        fd = self._resolve_fd()
        if fd is None or not self.is_tty:
            return False
        try:
            old = termios.tcgetattr(fd)
            self._old_term = [list(v) if isinstance(v, list) else v for v in old]
            tty.setcbreak(fd)
            new = termios.tcgetattr(fd)
            # Disable XON/XOFF software flow control so Ctrl-S reaches stdin
            # instead of freezing terminal output, and disable IEXTEN so
            # Ctrl-V / Ctrl-O aren't intercepted by the kernel line discipline.
            flow_flags = (
                getattr(termios, "IXON", 0)
                | getattr(termios, "IXOFF", 0)
                | getattr(termios, "IXANY", 0)
            )
            new[0] &= ~flow_flags
            new[3] &= ~getattr(termios, "IEXTEN", 0)
            termios.tcsetattr(fd, termios.TCSANOW, new)
            try:
                termios.tcflow(fd, termios.TCOON)
            except (termios.error, OSError):
                pass
            return True
        except (termios.error, OSError):
            self._old_term = None
            return False

    def restore(self) -> None:
        """Restore saved termios settings and SIGWINCH handler. Idempotent."""
        self.unregister_resize_handler()
        if self._old_term is None:
            return
        fd = self._resolve_fd()
        saved = self._old_term
        self._old_term = None
        if fd is not None:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            except (termios.error, OSError):
                pass

    def register_resize_handler(self, callback: Callable[[int, int], None]) -> bool:
        """Register a ``SIGWINCH`` callback receiving ``(columns, rows)``."""
        self._resize_cb = callback
        if not hasattr(signal, "SIGWINCH"):
            return False

        def _on_winch(_signum: int, _frame: Any) -> None:
            cb = self._resize_cb
            if cb is None:
                return
            sz = shutil.get_terminal_size((80, 24))
            try:
                cb(sz.columns, sz.lines)
            except Exception:
                pass

        try:
            prev = signal.signal(signal.SIGWINCH, _on_winch)
            if not self._sigwinch_installed:
                self._prev_sigwinch = prev
                self._sigwinch_installed = True
            return True
        except (ValueError, OSError):
            # signal.signal can only be called from the main thread.
            return False

    def unregister_resize_handler(self) -> None:
        """Restore previous ``SIGWINCH`` handler if we installed one."""
        self._resize_cb = None
        if not self._sigwinch_installed:
            return
        self._sigwinch_installed = False
        if hasattr(signal, "SIGWINCH"):
            try:
                signal.signal(signal.SIGWINCH, self._prev_sigwinch)
            except (ValueError, OSError):
                pass
        self._prev_sigwinch = None

    def __enter__(self) -> TerminalManager:
        self.setup()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.restore()


class KeyDecoder:
    """Incremental stateful UTF-8 and ANSI escape-sequence key decoder.

    Properly reassembles multi-byte UTF-8 characters and CSI/SS3/mouse escape
    sequences split across arbitrary ``os.read()`` chunk boundaries.
    """

    def __init__(self, *, defer_bare_esc: bool = False) -> None:
        self._buf = bytearray()
        self._defer_bare_esc = bool(defer_bare_esc)

    @property
    def has_pending(self) -> bool:
        return len(self._buf) > 0

    def reset(self) -> None:
        """Discard any buffered partial sequences."""
        self._buf.clear()

    def flush_pending(self) -> list[str]:
        """Flush buffered incomplete escape/UTF-8 bytes (e.g. after timeout)."""
        if not self._buf:
            return []
        out: list[str] = []
        if self._buf == b"\x1b":
            out.append("esc")
        elif self._buf == b"\x1bO":
            out.append("alt+O")
        elif self._buf.startswith(b"\x1b"):
            out.append("esc")
        self._buf.clear()
        return out

    def feed(self, data: bytes | bytearray | memoryview) -> list[str]:
        """Decode raw stdin bytes into normalized key names and UTF-8 characters."""
        buf: bytes | bytearray
        using_internal = bool(self._buf)
        if using_internal:
            if data:
                self._buf.extend(data)
            buf = self._buf
        else:
            if not data:
                return []
            buf = bytes(data) if isinstance(data, memoryview) else data

        keys: list[str] = []
        append = keys.append
        ascii_map = _ASCII_KEY_MAP
        n = len(buf)
        i = 0

        while i < n:
            b = buf[i]

            if b < 0x80:
                if b == 0x1B:
                    consumed, key, need_more = self._decode_escape(buf, i, n)
                    if need_more:
                        break
                    if key is not None:
                        append(key)
                    i += consumed
                    continue
                if b == 0x0D:
                    append("enter")
                    if i + 1 < n and buf[i + 1] == 0x0A:
                        i += 2
                    else:
                        i += 1
                    continue
                mapped = ascii_map[b]
                if mapped is not None:
                    append(mapped)
                i += 1
                continue

            # ---- Multi-byte UTF-8 ----
            ch, consumed, need_more = self._decode_utf8(buf, i, n)
            if need_more:
                break
            if ch is not None and ch.isprintable():
                append(ch)
            i += consumed

        if using_internal:
            if i > 0:
                del self._buf[:i]
        elif i < n:
            self._buf.extend(buf[i:])
        return keys

    @staticmethod
    def _utf8_seq_len(lead: int) -> int:
        if 0xC2 <= lead <= 0xDF:
            return 2
        if 0xE0 <= lead <= 0xEF:
            return 3
        if 0xF0 <= lead <= 0xF4:
            return 4
        return 0

    def _decode_utf8(
        self, buf: bytes | bytearray, i: int, n: int
    ) -> tuple[str | None, int, bool]:
        lead = buf[i]
        if 0xC2 <= lead <= 0xDF:
            if i + 2 > n:
                return None, 0, True
            if (buf[i + 1] & 0xC0) != 0x80:
                return None, 1, False
            expected = 2
        elif 0xE0 <= lead <= 0xEF:
            avail = n - i
            if avail < 3:
                if avail == 2 and (buf[i + 1] & 0xC0) != 0x80:
                    return None, 1, False
                return None, 0, True
            if (buf[i + 1] & 0xC0) != 0x80 or (buf[i + 2] & 0xC0) != 0x80:
                return None, 1, False
            expected = 3
        elif 0xF0 <= lead <= 0xF4:
            avail = n - i
            if avail < 4:
                for k in range(1, avail):
                    if (buf[i + k] & 0xC0) != 0x80:
                        return None, 1, False
                return None, 0, True
            if (
                (buf[i + 1] & 0xC0) != 0x80
                or (buf[i + 2] & 0xC0) != 0x80
                or (buf[i + 3] & 0xC0) != 0x80
            ):
                return None, 1, False
            expected = 4
        else:
            # Stray continuation byte or invalid UTF-8 lead byte: skip 1 byte.
            return None, 1, False

        try:
            ch = buf[i : i + expected].decode("utf-8")
            return ch, expected, False
        except UnicodeDecodeError:
            return None, 1, False

    def _decode_escape(
        self, buf: bytes | bytearray, i: int, n: int
    ) -> tuple[int, str | None, bool]:
        """Decode an escape sequence starting at ``buf[i] == 0x1B``.

        Returns ``(bytes_consumed, key_or_none, need_more_bytes)``.
        """
        if i + 1 >= n:
            if self._defer_bare_esc:
                return 0, None, True
            return 1, "esc", False

        nxt = buf[i + 1]

        # ---- CSI: ESC [ ... ----
        if nxt == 0x5B:  # '['
            return self._decode_csi(buf, i, n)

        # ---- SS3: ESC O <final> ----
        if nxt == 0x4F:  # 'O'
            if i + 2 >= n:
                return 0, None, True
            mapped = _SS3_KEYS_BYTES.get(buf[i + 2])
            if mapped is not None:
                return 3, mapped, False
            # Not a recognized SS3 sequence: treat ESC O as alt+O, reprocess buf[i+2]
            return 2, "alt+O", False

        # ---- Alt + printable ASCII ----
        if 0x20 <= nxt <= 0x7E:
            return 2, _ALT_ASCII_MAP[nxt], False

        # ---- Alt + Backspace ----
        if nxt == 0x7F or nxt == 0x08:
            return 2, "alt+backspace", False

        # Double Escape -> emit first esc, let loop parse the second
        if nxt == 0x1B:
            return 1, "esc", False

        # ---- Alt + multi-byte UTF-8 ----
        if nxt >= 0x80:
            ch, consumed, need_more = self._decode_utf8(buf, i + 1, n)
            if need_more:
                return 0, None, True
            if ch is not None and ch.isprintable():
                return 1 + consumed, f"alt+{ch}", False
            return 1 + consumed, "esc", False

        # ESC followed by another control byte -> emit esc, keep control byte
        return 1, "esc", False

    def _decode_csi(
        self, buf: bytes | bytearray, i: int, n: int
    ) -> tuple[int, str | None, bool]:
        start = i + 2
        if start >= n:
            return 0, None, True

        b0 = buf[start]
        # Fast path for unparameterized CSI: ESC [ A/B/C/D/H/F/Z
        if 0x40 <= b0 <= 0x7E:
            if b0 == 0x4D:  # X10 mouse event: ESC [ M <cb> <cx> <cy>
                if start + 4 > n:
                    return 0, None, True
                btn = buf[start + 1] - 32
                if btn & 64:
                    code = btn & 3
                    if code == 0:
                        return 6, "wheel-up", False
                    if code == 1:
                        return 6, "wheel-down", False
                return 6, None, False
            return 3, _CSI_SIMPLE_BYTES.get(b0), False

        # Scan CSI parameter/intermediate bytes until final byte in 0x40..0x7E
        j = start
        limit = min(n, start + _MAX_CSI_LEN)
        while j < limit:
            b = buf[j]
            if 0x40 <= b <= 0x7E:
                consumed = (j + 1) - i
                seq = bytes(buf[start : j + 1]) if isinstance(buf, bytearray) else buf[start : j + 1]
                exact = _CSI_EXACT_BYTES.get(seq)
                if exact is not None:
                    return consumed, exact, False
                params = seq[:-1].decode("ascii", errors="ignore")
                return consumed, self._interpret_csi(params, chr(b)), False
            if not (0x20 <= b <= 0x3F):
                # Malformed CSI byte: emit esc and stop consuming bad bytes
                return 1, "esc", False
            j += 1

        if j - start >= _MAX_CSI_LEN:
            return j - i, None, False
        return 0, None, True

    @staticmethod
    def _interpret_csi(params: str, final: str) -> str | None:
        # SGR 1006 mouse: ESC [ < Pb ; Px ; Py M/m
        if params.startswith("<") and final in ("M", "m"):
            parts = params[1:].split(";")
            if parts and parts[0].isdigit():
                pb = int(parts[0])
                if pb & 64:
                    code = pb & 3
                    if code == 0:
                        return "wheel-up"
                    if code == 1:
                        return "wheel-down"
            return None

        # Simple unparameterized CSI (arrows, home, end, shift-tab)
        if not params and final in _CSI_SIMPLE:
            return _CSI_SIMPLE[final]

        # Tilde keys: ESC [ <code> (~) or ESC [ <code> ; <mod> ~
        if final == "~":
            head = params.split(";", 1)[0]
            if head.isdigit():
                return _CSI_TILDE.get(int(head))
            return None

        # Modified arrows / home / end: ESC [ 1 ; <mod> <final>
        if final in _CSI_SIMPLE and ";" in params:
            parts = params.split(";")
            base = _CSI_SIMPLE[final]
            if len(parts) >= 2 and parts[-1].isdigit():
                mod = int(parts[-1])
                if mod == 5:
                    return f"ctrl-{base}"
                if mod == 3:
                    return f"alt+{base}"
                if mod == 2:
                    return f"shift-{base}"
            return base

        # Consume unknown valid CSI (focus events, bracketed paste, etc.) silently
        return None


def read_keys_from_fd(fd: int, decoder: KeyDecoder) -> list[str]:
    """Drain all immediately available bytes from *fd* and decode into keys."""
    chunks: list[bytes] = []
    sel = select.select
    os_read = os.read
    fds = (fd,)
    while True:
        try:
            r, _, _ = sel(fds, (), (), 0)
        except (OSError, ValueError):
            break
        if not r:
            break
        try:
            chunk = os_read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    if not chunks:
        return []
    payload = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    return decoder.feed(payload)


class InputHandler:
    """Modal input state machine with line editing, history, and Tab completion."""

    def __init__(
        self,
        registry: CommandRegistry,
        *,
        max_input: int = 1024,
        max_history: int = 500,
        initial_history: Sequence[str] = (),
    ) -> None:
        self.registry = registry
        self.max_input = max(16, int(max_input))
        self.max_history = max(1, int(max_history))

        self.buf: str = ""
        self.cursor: int = 0
        self.history: list[str] = [str(h) for h in initial_history][-self.max_history :]
        self.hist_idx: int = len(self.history)
        self._hist_prefix: str | None = None

        self.mode: PlayerMode = PlayerMode.NORMAL
        self.prev_mode: PlayerMode = PlayerMode.NORMAL

        self.search_query: str = ""
        self.search_cursor: int = 0
        self.playlist_cursor: int = 0
        self.eq_selected_band: int = 0
        self.spotify_cursor: int = 0

    def set_mode(self, mode: PlayerMode, ctx: Any | None = None) -> None:
        """Transition to *mode*, saving previous mode and initializing modal state."""
        if mode != self.mode:
            if self.mode in (PlayerMode.NORMAL, PlayerMode.MENU, PlayerMode.PLAYLIST):
                self.prev_mode = self.mode
            self.mode = mode

        if mode == PlayerMode.NORMAL:
            self.buf = ""
            self.cursor = 0
            self._hist_prefix = None
            self.hist_idx = len(self.history)
        elif mode == PlayerMode.SPOTIFY:
            self.buf = ""
            self.cursor = 0
            self.spotify_cursor = 0
            self._hist_prefix = None
            self.hist_idx = len(self.history)
            if ctx is not None:
                open_hook = getattr(ctx, "open_spotify_import", None)
                if callable(open_hook):
                    open_hook()
        elif mode == PlayerMode.SEARCH:
            self.search_query = ""
            self.search_cursor = 0
            if ctx is not None:
                upd = getattr(ctx, "update_search", None)
                if callable(upd):
                    upd("")
        elif mode == PlayerMode.PLAYLIST:
            if ctx is not None:
                total = max(0, int(getattr(ctx, "total_tracks", 0)))
                cur = int(getattr(ctx, "current_track_index", 0))
                self.playlist_cursor = max(0, min(cur, max(0, total - 1)))

        if ctx is not None:
            hook = getattr(ctx, "on_mode_change", None)
            if callable(hook):
                hook(self.mode)

    def completion_hint(self, ctx: Any) -> str:
        """Return live ghost-text Tab-completion hint when editing at end of line."""
        if self.mode != PlayerMode.NORMAL or not self.buf:
            return ""
        if self.cursor != len(self.buf):
            return ""
        return self.registry.inline_hint(ctx, self.buf)

    def handle_key(self, ctx: Any, key: str) -> None:
        """Dispatch a single decoded key according to the active ``PlayerMode``."""
        if not key:
            return
        mode = self.mode
        try:
            if mode is PlayerMode.NORMAL:
                self._handle_normal(ctx, key)
            elif mode is PlayerMode.MENU:
                self._handle_menu(ctx, key)
            elif mode is PlayerMode.SEARCH:
                self._handle_search(ctx, key)
            elif mode is PlayerMode.PLAYLIST:
                self._handle_playlist(ctx, key)
            elif mode is PlayerMode.EQ:
                self._handle_eq(ctx, key)
            elif mode is PlayerMode.HELP:
                self._handle_help(ctx, key)
            elif mode is PlayerMode.SPOTIFY:
                self._handle_spotify(ctx, key)
        except ValueError as exc:
            ctx.say(str(exc), "err")

    # ------------------------------------------------------------------
    # NORMAL mode
    # ------------------------------------------------------------------

    def _delete_prev_word(self) -> None:
        if self.cursor <= 0:
            return
        before = self.buf[: self.cursor]
        after = self.buf[self.cursor :]
        trimmed = before.rstrip()
        if not trimmed:
            new_before = ""
        else:
            cut = trimmed.rfind(" ")
            new_before = "" if cut == -1 else trimmed[: cut + 1]
        self.buf = new_before + after
        self.cursor = len(new_before)
        self._hist_prefix = None

    def _word_left(self) -> None:
        pos = self.cursor
        while pos > 0 and self.buf[pos - 1].isspace():
            pos -= 1
        while pos > 0 and not self.buf[pos - 1].isspace():
            pos -= 1
        self.cursor = pos

    def _word_right(self) -> None:
        n = len(self.buf)
        pos = self.cursor
        while pos < n and not self.buf[pos].isspace():
            pos += 1
        while pos < n and self.buf[pos].isspace():
            pos += 1
        self.cursor = pos

    def _history_prev(self) -> None:
        if not self.history:
            return
        if self._hist_prefix is None:
            self._hist_prefix = self.buf
            self.hist_idx = len(self.history)
        prefix = self._hist_prefix
        idx = self.hist_idx - 1
        while idx >= 0:
            if not prefix or self.history[idx].startswith(prefix):
                self.hist_idx = idx
                self.buf = self.history[idx]
                self.cursor = len(self.buf)
                return
            idx -= 1

    def _history_next(self) -> None:
        if not self.history or self._hist_prefix is None:
            return
        prefix = self._hist_prefix
        idx = self.hist_idx + 1
        while idx < len(self.history):
            if not prefix or self.history[idx].startswith(prefix):
                self.hist_idx = idx
                self.buf = self.history[idx]
                self.cursor = len(self.buf)
                return
            idx += 1
        self.hist_idx = len(self.history)
        self.buf = prefix
        self.cursor = len(self.buf)
        self._hist_prefix = None

    def _open_help(self, ctx: Any) -> None:
        view = getattr(ctx, "view_mode", ViewMode.COMPACT)
        if view == ViewMode.DASHBOARD:
            self.set_mode(PlayerMode.HELP, ctx)
        else:
            ctx.show_help()

    def _normal_enter(self, ctx: Any) -> None:
        cmd = self.buf.strip()
        self.buf = ""
        self.cursor = 0
        self._hist_prefix = None
        if cmd:
            hist_entry = cmd
            low_toks = cmd.lower().split()
            if (
                (len(low_toks) >= 4 and low_toks[0] == "auth" and low_toks[1] in ("spotify", "sp"))
                or (
                    len(low_toks) >= 5
                    and low_toks[0] in ("spotify", "sp", "spot")
                    and low_toks[1] in ("auth", "login")
                    and low_toks[2] in ("spotify", "sp")
                )
            ):
                # Never persist Spotify client secrets in command history.
                raw_toks = cmd.split()
                hist_entry = " ".join(raw_toks[:-1] + ["***"])
            if not self.history or self.history[-1] != hist_entry:
                self.history.append(hist_entry)
                if len(self.history) > self.max_history:
                    del self.history[: len(self.history) - self.max_history]
            self.hist_idx = len(self.history)
            try:
                self.registry.execute(ctx, cmd)
            except ValueError as exc:
                ctx.say(str(exc), "err")
            except Exception as exc:
                ctx.say(f"internal error: {exc}", "err")

    def _normal_clear(self, _ctx: Any) -> None:
        self.buf = ""
        self.cursor = 0
        self._hist_prefix = None
        self.hist_idx = len(self.history)

    def _normal_ctrl_c(self, ctx: Any) -> None:
        if self.buf:
            self.buf = ""
            self.cursor = 0
            self._hist_prefix = None
            self.hist_idx = len(self.history)
        else:
            ctx.quit()

    def _normal_backspace(self, _ctx: Any) -> None:
        cur = self.cursor
        if cur > 0:
            if cur == len(self.buf):
                self.buf = self.buf[:-1]
            else:
                self.buf = self.buf[: cur - 1] + self.buf[cur:]
            self.cursor = cur - 1
            self._hist_prefix = None

    def _normal_delete(self, _ctx: Any) -> None:
        cur = self.cursor
        if cur < len(self.buf):
            self.buf = self.buf[:cur] + self.buf[cur + 1 :]
            self._hist_prefix = None

    def _normal_left(self, _ctx: Any) -> None:
        if self.cursor > 0:
            self.cursor -= 1

    def _normal_right(self, _ctx: Any) -> None:
        if self.cursor < len(self.buf):
            self.cursor += 1

    def _normal_home(self, _ctx: Any) -> None:
        self.cursor = 0

    def _normal_end(self, _ctx: Any) -> None:
        self.cursor = len(self.buf)

    def _normal_ctrl_k(self, _ctx: Any) -> None:
        self.buf = self.buf[: self.cursor]
        self._hist_prefix = None

    def _normal_tab(self, ctx: Any) -> None:
        completed, matches = self.registry.complete(ctx, self.buf)
        if completed != self.buf:
            self.buf = completed
            self.cursor = len(self.buf)
            self._hist_prefix = None
        if len(matches) > 1:
            preview = "  ".join(matches[:10])
            if len(matches) > 10:
                preview += f"  (+{len(matches) - 10})"
            ctx.say(preview, "info")

    _NORMAL_ACTIONS: dict[str, Callable[[InputHandler, Any], None]] = {
        "enter": _normal_enter,
        "esc": _normal_clear,
        "ctrl-u": _normal_clear,
        "ctrl-c": _normal_ctrl_c,
        "backspace": _normal_backspace,
        "delete": _normal_delete,
        "ctrl-d": _normal_delete,
        "left": _normal_left,
        "ctrl-b": _normal_left,
        "right": _normal_right,
        "ctrl-f": _normal_right,
        "home": _normal_home,
        "ctrl-a": _normal_home,
        "end": _normal_end,
        "ctrl-e": _normal_end,
        "ctrl-left": lambda self, _ctx: self._word_left(),
        "alt+left": lambda self, _ctx: self._word_left(),
        "alt+b": lambda self, _ctx: self._word_left(),
        "ctrl-right": lambda self, _ctx: self._word_right(),
        "alt+right": lambda self, _ctx: self._word_right(),
        "alt+f": lambda self, _ctx: self._word_right(),
        "ctrl-k": _normal_ctrl_k,
        "ctrl-w": lambda self, _ctx: self._delete_prev_word(),
        "alt+backspace": lambda self, _ctx: self._delete_prev_word(),
        "up": lambda self, _ctx: self._history_prev(),
        "ctrl-p": lambda self, _ctx: self._history_prev(),
        "down": lambda self, _ctx: self._history_next(),
        "ctrl-n": lambda self, _ctx: self._history_next(),
        "tab": _normal_tab,
        "ctrl-s": lambda self, ctx: self.set_mode(PlayerMode.SEARCH, ctx),
    }

    def _handle_normal(self, ctx: Any, key: str) -> None:
        # Fast path for regular printable characters
        if len(key) == 1:
            if key == "\r" or key == "\n":
                self._normal_enter(ctx)
                return
            if key == "m" and not self.buf:
                self.set_mode(PlayerMode.MENU, ctx)
                return
            if key == "?" and not self.buf:
                self._open_help(ctx)
                return
            if key.isprintable():
                if len(self.buf) < self.max_input:
                    cur = self.cursor
                    if cur == len(self.buf):
                        self.buf += key
                    else:
                        self.buf = self.buf[:cur] + key + self.buf[cur:]
                    self.cursor = cur + 1
                    self._hist_prefix = None
                return

        action = self._NORMAL_ACTIONS.get(key)
        if action is not None:
            action(self, ctx)

    # ------------------------------------------------------------------
    # MENU mode (O(1) dispatch table)
    # ------------------------------------------------------------------

    @staticmethod
    def _menu_loop_cycle(ctx: Any) -> None:
        lp = ctx.loop_points
        if not lp.has_a:
            ctx.set_loop_a(None)
        elif not lp.has_b:
            ctx.set_loop_b(None)
        else:
            ctx.clear_loop()

    _MENU_ACTIONS: dict[str, Callable[[InputHandler, Any], None]] = {
        "esc": lambda self, ctx: self.set_mode(PlayerMode.NORMAL, ctx),
        "m": lambda self, ctx: self.set_mode(PlayerMode.NORMAL, ctx),
        "q": lambda self, ctx: ctx.quit(),
        "Q": lambda self, ctx: ctx.quit(),
        "ctrl-c": lambda self, ctx: ctx.quit(),
        " ": lambda self, ctx: ctx.toggle_pause(None),
        "k": lambda self, ctx: ctx.toggle_pause(None),
        "n": lambda self, ctx: ctx.next_track(),
        "right": lambda self, ctx: ctx.next_track(),
        "p": lambda self, ctx: ctx.prev_track(),
        "left": lambda self, ctx: ctx.prev_track(),
        "s": lambda self, ctx: ctx.set_shuffle(None),
        "l": lambda self, ctx: ctx.set_repeat(ctx.repeat_mode.next_mode()),
        "+": lambda self, ctx: ctx.set_volume(min(2.0, round(ctx.audio.volume + 0.05, 4))),
        "=": lambda self, ctx: ctx.set_volume(min(2.0, round(ctx.audio.volume + 0.05, 4))),
        "up": lambda self, ctx: ctx.set_volume(min(2.0, round(ctx.audio.volume + 0.05, 4))),
        "wheel-up": lambda self, ctx: ctx.set_volume(min(2.0, round(ctx.audio.volume + 0.05, 4))),
        "-": lambda self, ctx: ctx.set_volume(max(0.0, round(ctx.audio.volume - 0.05, 4))),
        "_": lambda self, ctx: ctx.set_volume(max(0.0, round(ctx.audio.volume - 0.05, 4))),
        "down": lambda self, ctx: ctx.set_volume(max(0.0, round(ctx.audio.volume - 0.05, 4))),
        "wheel-down": lambda self, ctx: ctx.set_volume(max(0.0, round(ctx.audio.volume - 0.05, 4))),
        "?": lambda self, ctx: self._open_help(ctx),
        "M": lambda self, ctx: ctx.set_muted(None),
        ",": lambda self, ctx: ctx.seek_relative(-5.0),
        ".": lambda self, ctx: ctx.seek_relative(+5.0),
        "<": lambda self, ctx: ctx.seek_relative(-30.0),
        ">": lambda self, ctx: ctx.seek_relative(+30.0),
        "[": lambda self, ctx: ctx.set_speed(max(0.25, round(ctx.audio.speed - 0.1, 4))),
        "]": lambda self, ctx: ctx.set_speed(min(4.0, round(ctx.audio.speed + 0.1, 4))),
        "\\": lambda self, ctx: ctx.set_speed(1.0),
        "a": lambda self, ctx: InputHandler._menu_loop_cycle(ctx),
        "f": lambda self, ctx: ctx.toggle_favorite(None),
        "v": lambda self, ctx: ctx.set_view_mode(ctx.view_mode.toggle()),
        "z": lambda self, ctx: ctx.set_visualizer(ctx.visualizer_style.next_style()),
        "t": lambda self, ctx: ctx.next_theme(),
        "e": lambda self, ctx: self.set_mode(PlayerMode.EQ, ctx),
        "b": lambda self, ctx: self.set_mode(PlayerMode.PLAYLIST, ctx),
        "/": lambda self, ctx: self.set_mode(PlayerMode.SEARCH, ctx),
        "S": lambda self, ctx: self.set_mode(PlayerMode.SPOTIFY, ctx),
        "i": lambda self, ctx: ctx.show_track_info(),
        "r": lambda self, ctx: ctx.set_replay_gain(None),
    }

    def _handle_menu(self, ctx: Any, key: str) -> None:
        action = self._MENU_ACTIONS.get(key)
        if action is not None:
            action(self, ctx)

    # ------------------------------------------------------------------
    # SPOTIFY import mode (URL paste -> progress -> preview & add/replace)
    # ------------------------------------------------------------------

    @staticmethod
    def _clear_spotify_err(ctx: Any) -> None:
        fn = getattr(ctx, "clear_spotify_error", None)
        if callable(fn):
            fn()

    def _handle_spotify(self, ctx: Any, key: str) -> None:
        phase_getter = getattr(ctx, "spotify_import_phase", "input")
        phase = phase_getter() if callable(phase_getter) else str(phase_getter or "input")
        target_back = (
            self.prev_mode
            if self.prev_mode in (PlayerMode.MENU, PlayerMode.NORMAL, PlayerMode.PLAYLIST)
            else PlayerMode.MENU
        )
        preview_count = max(0, int(getattr(ctx, "spotify_preview_count", 0) or 0))
        max_preview_idx = max(0, preview_count - 1)

        if phase == "choice":
            if key in ("r", "R"):
                ctx.apply_spotify_import("replace")
                self.set_mode(PlayerMode.NORMAL, ctx)
            elif key in ("a", "A"):
                ctx.apply_spotify_import("add")
                self.set_mode(PlayerMode.NORMAL, ctx)
            elif key in ("f", "F"):
                failed_cnt = max(0, int(getattr(ctx, "spotify_failed_count", 0) or 0))
                retry_fn = getattr(ctx, "retry_spotify_failed", None)
                if failed_cnt > 0 and callable(retry_fn):
                    retry_fn(only_retryable=False)
            elif key in ("i", "I"):
                show_fail_fn = getattr(ctx, "show_spotify_failures", None)
                if callable(show_fail_fn):
                    show_fail_fn()
            elif key in ("down", "j", "ctrl-n", "wheel-down"):
                if preview_count > 0:
                    self.spotify_cursor = min(max_preview_idx, self.spotify_cursor + 1)
            elif key in ("up", "k", "ctrl-p", "wheel-up"):
                if preview_count > 0:
                    self.spotify_cursor = max(0, self.spotify_cursor - 1)
            elif key in ("pgdn", "ctrl-d"):
                if preview_count > 0:
                    self.spotify_cursor = min(max_preview_idx, self.spotify_cursor + 10)
            elif key in ("pgup", "ctrl-u"):
                if preview_count > 0:
                    self.spotify_cursor = max(0, self.spotify_cursor - 10)
            elif key in ("g", "home"):
                self.spotify_cursor = 0
            elif key in ("G", "end"):
                self.spotify_cursor = max_preview_idx
            elif key in ("esc", "ctrl-c", "q", "Q"):
                cancel = getattr(ctx, "cancel_spotify_import", None)
                if callable(cancel):
                    cancel()
                self.set_mode(target_back, ctx)
            return

        if phase == "working":
            if key in ("esc", "ctrl-c"):
                cancel = getattr(ctx, "cancel_spotify_import", None)
                if callable(cancel):
                    cancel()
                self.set_mode(target_back, ctx)
            return

        # Input phase: line editing for a pasted Spotify URL/URI.
        if key in ("esc", "ctrl-c"):
            cancel = getattr(ctx, "cancel_spotify_import", None)
            if callable(cancel):
                cancel()
            self.buf = ""
            self.cursor = 0
            self.spotify_cursor = 0
            self.set_mode(target_back, ctx)
            return
        if key in ("enter", "\r", "\n"):
            url = self.buf.strip()
            if not url:
                ctx.say("paste a Spotify track, album, or playlist link", "err")
                return
            self.buf = ""
            self.cursor = 0
            ok = ctx.start_spotify_import(url)
            if ok is False:
                self.buf = url
                self.cursor = len(url)
            return
        if key in ("down", "wheel-down") and preview_count > 0:
            self.spotify_cursor = min(max_preview_idx, self.spotify_cursor + 1)
            return
        if key in ("up", "wheel-up") and preview_count > 0:
            self.spotify_cursor = max(0, self.spotify_cursor - 1)
            return
        if key == "backspace":
            if self.cursor > 0:
                self.buf = self.buf[: self.cursor - 1] + self.buf[self.cursor :]
                self.cursor -= 1
                self._clear_spotify_err(ctx)
            return
        if key in ("delete", "ctrl-d"):
            if self.cursor < len(self.buf):
                self.buf = self.buf[: self.cursor] + self.buf[self.cursor + 1 :]
                self._clear_spotify_err(ctx)
            return
        if key in ("left", "ctrl-b"):
            self.cursor = max(0, self.cursor - 1)
            return
        if key in ("right", "ctrl-f"):
            self.cursor = min(len(self.buf), self.cursor + 1)
            return
        if key in ("ctrl-left", "alt+left", "alt+b"):
            self._word_left()
            return
        if key in ("ctrl-right", "alt+right", "alt+f"):
            self._word_right()
            return
        if key in ("home", "ctrl-a"):
            self.cursor = 0
            return
        if key in ("end", "ctrl-e"):
            self.cursor = len(self.buf)
            return
        if key == "ctrl-k":
            self.buf = self.buf[: self.cursor]
            self._clear_spotify_err(ctx)
            return
        if key == "ctrl-u":
            self.buf = ""
            self.cursor = 0
            self._clear_spotify_err(ctx)
            return
        if key in ("ctrl-w", "alt+backspace"):
            self._delete_prev_word()
            self._clear_spotify_err(ctx)
            return
        if key == "ctrl-r":
            failed_cnt = max(0, int(getattr(ctx, "spotify_failed_count", 0) or 0))
            retry_fn = getattr(ctx, "retry_spotify_failed", None)
            if failed_cnt > 0 and callable(retry_fn):
                retry_fn(only_retryable=False)
            return
        if key == "ctrl-v":
            paste_fn = getattr(ctx, "read_clipboard", None)
            pasted = paste_fn() if callable(paste_fn) else None
            if pasted:
                clean_paste = " ".join(str(pasted).splitlines()).strip()
                if clean_paste:
                    max_url_len = max(self.max_input, 1024)
                    room = max(0, max_url_len - len(self.buf))
                    if room > 0:
                        chunk = clean_paste[:room]
                        self.buf = self.buf[: self.cursor] + chunk + self.buf[self.cursor :]
                        self.cursor += len(chunk)
                        self._clear_spotify_err(ctx)
            else:
                ctx.say("clipboard empty — use terminal paste (Ctrl+Shift+V)", "info")
            return
        if len(key) == 1 and key.isprintable():
            max_url_len = max(self.max_input, 1024)
            if len(self.buf) < max_url_len:
                self.buf = self.buf[: self.cursor] + key + self.buf[self.cursor :]
                self.cursor += 1
                self._clear_spotify_err(ctx)

    # ------------------------------------------------------------------
    # SEARCH mode (live incremental fuzzy search)
    # ------------------------------------------------------------------

    def _handle_search(self, ctx: Any, key: str) -> None:
        if key in ("esc", "ctrl-c"):
            self.search_query = ""
            self.search_cursor = 0
            ctx.update_search("")
            target = (
                self.prev_mode
                if self.prev_mode != PlayerMode.SEARCH
                else PlayerMode.NORMAL
            )
            self.set_mode(target, ctx)
            return

        if key in ("enter", "\r", "\n"):
            matches = ctx.get_search_matches()
            query = self.search_query
            sel_idx = (
                matches[max(0, min(self.search_cursor, len(matches) - 1))]
                if matches
                else None
            )
            self.search_query = ""
            self.search_cursor = 0
            ctx.update_search("")
            self.set_mode(PlayerMode.NORMAL, ctx)
            if sel_idx is not None:
                ctx.jump_track(sel_idx)
            elif query:
                ctx.say(f"no match: {query}", "err")
            return

        if key in ("down", "ctrl-n", "wheel-down"):
            matches = ctx.get_search_matches()
            if matches:
                self.search_cursor = (self.search_cursor + 1) % len(matches)
            return

        if key in ("up", "ctrl-p", "wheel-up"):
            matches = ctx.get_search_matches()
            if matches:
                self.search_cursor = (self.search_cursor - 1) % len(matches)
            return

        if key == "backspace":
            if self.search_query:
                self.search_query = self.search_query[:-1]
                self.search_cursor = 0
                ctx.update_search(self.search_query)
            return

        if key == "ctrl-u":
            self.search_query = ""
            self.search_cursor = 0
            ctx.update_search("")
            return

        if key in ("ctrl-w", "alt+backspace"):
            trimmed = self.search_query.rstrip()
            cut = trimmed.rfind(" ")
            self.search_query = "" if cut == -1 else trimmed[: cut + 1]
            self.search_cursor = 0
            ctx.update_search(self.search_query)
            return

        if len(key) == 1 and key.isprintable():
            if len(self.search_query) < self.max_input:
                self.search_query += key
                self.search_cursor = 0
                ctx.update_search(self.search_query)

    # ------------------------------------------------------------------
    # PLAYLIST mode (interactive browser)
    # ------------------------------------------------------------------

    def _handle_playlist(self, ctx: Any, key: str) -> None:
        total = max(0, int(ctx.total_tracks))
        max_idx = max(0, total - 1)

        if key in ("esc", "b", "ctrl-c"):
            target = (
                self.prev_mode
                if self.prev_mode != PlayerMode.PLAYLIST
                else PlayerMode.NORMAL
            )
            self.set_mode(target, ctx)
        elif key in ("j", "down", "wheel-down"):
            if total > 0:
                self.playlist_cursor = min(max_idx, self.playlist_cursor + 1)
        elif key in ("k", "up", "wheel-up"):
            if total > 0:
                self.playlist_cursor = max(0, self.playlist_cursor - 1)
        elif key in ("pgdn", "ctrl-d"):
            if total > 0:
                self.playlist_cursor = min(max_idx, self.playlist_cursor + 10)
        elif key in ("pgup", "ctrl-u"):
            if total > 0:
                self.playlist_cursor = max(0, self.playlist_cursor - 10)
        elif key in ("g", "home"):
            self.playlist_cursor = 0
        elif key in ("G", "end"):
            self.playlist_cursor = max_idx
        elif key in ("enter", "\r", "\n"):
            if total > 0:
                self.playlist_cursor = max(0, min(self.playlist_cursor, max_idx))
                ctx.jump_track(self.playlist_cursor)
        elif key in ("q", "Q"):
            if total > 0:
                self.playlist_cursor = max(0, min(self.playlist_cursor, max_idx))
                ctx.queue_add([self.playlist_cursor])
        elif key == "f":
            if total > 0:
                self.playlist_cursor = max(0, min(self.playlist_cursor, max_idx))
                ctx.toggle_favorite(self.playlist_cursor)
        elif key in ("d", "delete"):
            if total > 0:
                self.playlist_cursor = max(0, min(self.playlist_cursor, max_idx))
                ctx.remove_track(self.playlist_cursor)
                new_total = max(0, int(ctx.total_tracks))
                self.playlist_cursor = max(0, min(self.playlist_cursor, max(0, new_total - 1)))
        elif key == "/":
            self.set_mode(PlayerMode.SEARCH, ctx)
        elif key == "S":
            self.set_mode(PlayerMode.SPOTIFY, ctx)

    # ------------------------------------------------------------------
    # EQ mode (interactive 10-band graphic equalizer)
    # ------------------------------------------------------------------

    def _handle_eq(self, ctx: Any, key: str) -> None:
        if key in ("esc", "ctrl-c"):
            target = (
                self.prev_mode
                if self.prev_mode != PlayerMode.EQ
                else PlayerMode.NORMAL
            )
            self.set_mode(target, ctx)
        elif key in ("left", "h"):
            self.eq_selected_band = (self.eq_selected_band - 1) % EQ_BAND_COUNT
        elif key in ("right", "l"):
            self.eq_selected_band = (self.eq_selected_band + 1) % EQ_BAND_COUNT
        elif key in ("up", "k", "+", "=", "wheel-up"):
            bands = ctx.audio.eq_bands
            cur = bands[self.eq_selected_band] if self.eq_selected_band < len(bands) else 0.0
            ctx.set_eq_band(self.eq_selected_band, min(EQ_MAX_DB, round(cur + 1.0, 2)))
        elif key in ("down", "j", "-", "_", "wheel-down"):
            bands = ctx.audio.eq_bands
            cur = bands[self.eq_selected_band] if self.eq_selected_band < len(bands) else 0.0
            ctx.set_eq_band(self.eq_selected_band, max(EQ_MIN_DB, round(cur - 1.0, 2)))
        elif key == "p":
            presets = list(ctx.get_eq_preset_names()) or list(BUILTIN_EQ_PRESETS.keys())
            cur_name = ctx.audio.eq_preset.lower()
            low_list = [p.lower() for p in presets]
            if cur_name in low_list:
                nxt_idx = (low_list.index(cur_name) + 1) % len(presets)
            else:
                nxt_idx = 0
            ctx.set_eq_preset(presets[nxt_idx])
        elif key == "r":
            ctx.reset_eq()
        elif key in (" ", "e"):
            ctx.set_eq_enabled(None)
        elif len(key) == 1 and key.isascii() and key.isdigit():
            self.eq_selected_band = int(key) % EQ_BAND_COUNT

    # ------------------------------------------------------------------
    # HELP mode
    # ------------------------------------------------------------------

    def _handle_help(self, ctx: Any, key: str) -> None:
        if key in ("esc", "q", "?", "ctrl-c"):
            target = (
                self.prev_mode
                if self.prev_mode != PlayerMode.HELP
                else PlayerMode.NORMAL
            )
            self.set_mode(target, ctx)
