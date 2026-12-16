"""Command registry, dispatcher, and intelligent Tab completer for mp3play.

Preserves 100% backward compatibility with classic mp3play commands, aliases,
`/search`, and bare seek shortcuts (`+30`, `-15`, `50%`, `12:30`, `1h2m3s`, `90`),
while adding rich audio DSP, playlist, bookmark, queue, timer, and UI commands.
"""

from __future__ import annotations

import difflib
import os
import re
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .models import (
    BUILTIN_EQ_PRESETS,
    EQ_BAND_LABELS,
    AudioSettings,
    LoopPoints,
    PlayerMode,
    RepeatMode,
    SleepTimerState,
    SortKey,
    ViewMode,
    VisualizerStyle,
)
from .parsers import (
    parse_balance,
    parse_bool,
    parse_count,
    parse_duration_spec,
    parse_eq_band_spec,
    parse_repeat,
    parse_seek,
    parse_speed,
    parse_track_target,
    parse_volume,
)
from .themes import THEMES, list_themes

__all__ = [
    "CommandContext",
    "CommandSpec",
    "CommandRegistry",
    "create_default_registry",
]

_BARE_TIME_RE = re.compile(r"^[\d:.\shms]+$", re.ASCII)
_TRACK_RANGE_RE = re.compile(r"^(\d+)-(\d+)$", re.ASCII)
_TIMER_TRACKS_RE = re.compile(r"^(\d+)\s*(?:tracks?|trks?|t)$", re.ASCII)

_SORT_KEY_ALIASES: dict[str, SortKey] = {
    "name": SortKey.NAME,
    "title": SortKey.TITLE,
    "artist": SortKey.ARTIST,
    "album": SortKey.ALBUM,
    "duration": SortKey.DURATION,
    "length": SortKey.DURATION,
    "time": SortKey.DURATION,
    "track": SortKey.TRACK_NUM,
    "track_num": SortKey.TRACK_NUM,
    "tracknum": SortKey.TRACK_NUM,
    "num": SortKey.TRACK_NUM,
    "year": SortKey.YEAR,
    "date": SortKey.YEAR,
    "path": SortKey.PATH,
    "modified": SortKey.MODIFIED,
    "mtime": SortKey.MODIFIED,
    "random": SortKey.RANDOM,
    "shuffle": SortKey.RANDOM,
}

_SORT_COMPLETIONS: tuple[str, ...] = (
    "name",
    "title",
    "artist",
    "album",
    "duration",
    "track",
    "year",
    "path",
    "modified",
    "random",
)


@runtime_checkable
class CommandContext(Protocol):
    """Interface implemented by the player controller (or test mocks)."""

    @property
    def current_track_index(self) -> int: ...

    @property
    def total_tracks(self) -> int: ...

    @property
    def position_ns(self) -> int: ...

    @property
    def duration_ns(self) -> int | None: ...

    @property
    def audio(self) -> AudioSettings: ...

    @property
    def repeat_mode(self) -> RepeatMode: ...

    @property
    def shuffle(self) -> bool: ...

    @property
    def loop_points(self) -> LoopPoints: ...

    @property
    def timer_state(self) -> SleepTimerState: ...

    @property
    def theme_name(self) -> str: ...

    @property
    def view_mode(self) -> ViewMode: ...

    @property
    def visualizer_style(self) -> VisualizerStyle: ...

    @property
    def show_art(self) -> bool: ...

    @property
    def command_history(self) -> Sequence[str]: ...

    # Feedback & views
    def say(self, text: str, level: str = "info") -> None: ...

    def print_block(self, text: str) -> None: ...

    def quit(self) -> None: ...

    def show_help(self) -> None: ...

    def show_playlist(self) -> None: ...

    def show_status(self) -> None: ...

    def show_track_info(self) -> None: ...

    def show_history(self) -> None: ...

    def clear_screen(self) -> None: ...

    # Playback & navigation
    def next_track(self) -> None: ...

    def prev_track(self) -> None: ...

    def step_track(self, direction: int, count: int = 1) -> None: ...

    def jump_track(self, index: int) -> None: ...

    def toggle_pause(self, force: bool | None = None) -> None: ...

    def seek_abs(self, position_ns: int) -> None: ...

    def seek_relative(self, delta_secs: float) -> None: ...

    def search_track(self, query: str) -> None: ...

    # Audio DSP
    def set_volume(self, volume: float) -> None: ...

    def set_muted(self, muted: bool | None = None) -> None: ...

    def set_speed(self, speed: float) -> None: ...

    def set_balance(self, balance: float) -> None: ...

    def set_replay_gain(self, enabled: bool | None = None) -> None: ...

    # Equalizer
    def open_eq(self) -> None: ...

    def show_eq(self) -> None: ...

    def set_eq_enabled(self, enabled: bool | None = None) -> None: ...

    def set_eq_preset(self, preset_name: str) -> None: ...

    def set_eq_band(self, band_index: int, gain_db: float) -> None: ...

    def reset_eq(self) -> None: ...

    def get_eq_preset_names(self) -> Sequence[str]: ...

    # Repeat, shuffle, A-B loop
    def set_shuffle(self, value: bool | None = None) -> None: ...

    def set_repeat(self, mode: RepeatMode) -> None: ...

    def set_loop_a(self, position_ns: int | None = None) -> None: ...

    def set_loop_b(self, position_ns: int | None = None) -> None: ...

    def clear_loop(self) -> None: ...

    # Up-next queue
    def queue_add(self, track_indices: list[int]) -> None: ...

    def queue_list(self) -> None: ...

    def queue_clear(self) -> None: ...

    def queue_remove(self, queue_pos: int) -> None: ...

    # Bookmarks & favorites
    def bookmark_save(self, name: str, note: str = "") -> None: ...

    def bookmark_load(self, name: str) -> None: ...

    def bookmark_delete(self, name: str) -> None: ...

    def bookmark_list(self) -> None: ...

    def get_bookmark_names(self) -> Sequence[str]: ...

    def toggle_favorite(self, track_index: int | None = None) -> None: ...

    def list_favorites(self) -> None: ...

    def filter_favorites(self) -> None: ...

    # Playlist management
    def sort_playlist(self, key: SortKey, reverse: bool = False) -> None: ...

    def set_filter(self, query: str) -> None: ...

    def add_paths(self, paths: list[str], recursive: bool = False) -> None: ...

    def remove_track(self, track_index: int | None = None) -> None: ...

    def dedupe_playlist(self) -> None: ...

    def export_playlist(self, path: str) -> None: ...

    # Sleep timer
    def set_sleep_timer_time(self, seconds: float, action: str = "pause") -> None: ...

    def set_sleep_timer_tracks(self, count: int, action: str = "pause") -> None: ...

    def cancel_sleep_timer(self) -> None: ...

    def show_sleep_timer(self) -> None: ...

    # UI preferences
    def set_theme(self, name: str) -> None: ...

    def next_theme(self) -> None: ...

    def set_view_mode(self, mode: ViewMode) -> None: ...

    def set_visualizer(self, style: VisualizerStyle) -> None: ...

    def set_show_art(self, enabled: bool | None = None) -> None: ...

    # Live search & modal sync hooks
    def update_search(self, query: str) -> list[int]: ...

    def get_search_matches(self) -> list[int]: ...

    def on_mode_change(self, mode: PlayerMode) -> None: ...


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Declarative specification for a registered CLI/TUI command."""

    name: str
    aliases: tuple[str, ...]
    category: str
    usage: str
    summary: str
    handler: Callable[[Any, str], None]
    completer: Callable[[Any, str], list[str]] | None = None


def _is_bare_seek(text: str) -> bool:
    """Return True if *text* looks like a bare seek shortcut (`+30`, `50%`, `12:30`, `90`)."""
    if not text or not any(ch.isdigit() for ch in text):
        return False
    if text[0] in "+-":
        return True
    if text.endswith("%"):
        return True
    return bool(_BARE_TIME_RE.fullmatch(text.lower()))


def _format_balance(val: float) -> str:
    if abs(val) < 0.005:
        return "center"
    pct = int(round(abs(val) * 100))
    return f"L {pct}%" if val < 0 else f"R {pct}%"


def _safe_shlex_split(arg: str) -> list[str]:
    try:
        return shlex.split(arg)
    except ValueError:
        return arg.split()


def _parse_track_target_list(arg: str, current_idx: int, total: int) -> list[int]:
    """Parse one or more track targets or inclusive ranges (e.g. ``3 5 8-10 +1``)."""
    tokens = arg.split()
    if not tokens:
        raise ValueError("expected track number(s)")
    indices: list[int] = []
    for tok in tokens:
        m = _TRACK_RANGE_RE.fullmatch(tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if total <= 0:
                raise ValueError("playlist is empty")
            if not (1 <= a <= total and 1 <= b <= total):
                raise ValueError(f"track range out of bounds: {tok} (1-{total})")
            step = 1 if a <= b else -1
            for n in range(a, b + step, step):
                indices.append(n - 1)
        else:
            indices.append(parse_track_target(tok, current_idx, total))
    return indices


def _complete_prefix(options: Sequence[str], prefix: str) -> list[str]:
    low = prefix.lower()
    seen: set[str] = set()
    out: list[str] = []
    for opt in options:
        if opt.lower().startswith(low) and opt not in seen:
            seen.add(opt)
            out.append(opt)
    return out


def _split_arg_tokens(arg: str) -> tuple[list[str], str, bool]:
    """Return ``(completed_tokens, current_prefix, has_trailing_space)``."""
    trailing = bool(arg) and arg[-1].isspace()
    parts = arg.split()
    if not parts:
        return [], "", trailing
    if trailing:
        return parts, "", True
    return parts[:-1], parts[-1], False


def _complete_path(prefix: str) -> list[str]:
    """Best-effort filesystem path completion for ``add`` and ``export``."""
    if prefix == "~":
        return ["~/"]
    expanded = os.path.expanduser(prefix)
    dirname, base = os.path.split(expanded)
    search_dir = dirname if dirname else "."
    raw_dir = os.path.split(prefix)[0]
    try:
        entries = sorted(os.listdir(search_dir))
    except OSError:
        return []
    matches: list[str] = []
    for entry in entries:
        if base and not entry.startswith(base):
            continue
        if not base and entry.startswith("."):
            continue
        full = os.path.join(search_dir, entry)
        suffix = "/" if os.path.isdir(full) else ""
        if raw_dir:
            joined = os.path.join(raw_dir, entry) + suffix
        elif prefix.startswith("/"):
            joined = "/" + entry + suffix
        else:
            joined = entry + suffix
        matches.append(joined)
        if len(matches) >= 32:
            break
    return matches


def _ctx_eq_presets(ctx: Any) -> list[str]:
    getter = getattr(ctx, "get_eq_preset_names", None)
    if callable(getter):
        try:
            names = list(getter())
            if names:
                return names
        except Exception:
            pass
    return list(BUILTIN_EQ_PRESETS.keys())


def _ctx_bookmarks(ctx: Any) -> list[str]:
    getter = getattr(ctx, "get_bookmark_names", None)
    if callable(getter):
        try:
            return list(getter())
        except Exception:
            pass
    return []


class CommandRegistry:
    """O(1) alias-indexed command registry with dispatch, fuzzy suggestions, and Tab completion."""

    def __init__(self) -> None:
        self._specs: list[CommandSpec] = []
        self._primary: dict[str, CommandSpec] = {}
        self._lookup: dict[str, CommandSpec] = {}

    def register(self, spec: CommandSpec) -> None:
        """Register a ``CommandSpec`` and all of its aliases."""
        key = spec.name.strip().lower()
        if not key:
            raise ValueError("command name cannot be empty")
        if key in self._primary:
            # Replace existing primary spec cleanly if re-registered
            old = self._primary[key]
            self._specs = [s for s in self._specs if s is not old]
            for alias in (old.name.lower(), *(a.lower() for a in old.aliases)):
                if self._lookup.get(alias) is old:
                    del self._lookup[alias]

        self._specs.append(spec)
        self._primary[key] = spec
        self._lookup[key] = spec
        for alias in spec.aliases:
            ak = alias.strip().lower()
            if ak:
                self._lookup[ak] = spec

    @property
    def commands(self) -> tuple[CommandSpec, ...]:
        """All registered ``CommandSpec`` entries in registration order."""
        return tuple(self._specs)

    def get(self, name: str) -> CommandSpec | None:
        """Resolve a primary command name or alias in O(1)."""
        return self._lookup.get(name.strip().lower())

    def all_names(self) -> list[str]:
        """Return sorted primary command names."""
        return sorted(self._primary.keys())

    def all_triggers(self) -> list[str]:
        """Return sorted primary command names and aliases."""
        return sorted(self._lookup.keys())

    def execute(self, ctx: Any, raw_text: str) -> None:
        """Parse and execute a command string against *ctx*.

        Raises ``ValueError`` with actionable usage or fuzzy suggestions on
        invalid syntax or unknown commands.
        """
        cleaned = raw_text.replace("\t", " ").strip().lstrip(":").strip()
        if not cleaned:
            return

        if cleaned.startswith("/"):
            query = cleaned[1:].strip()
            if not query:
                raise ValueError("usage: /text")
            ctx.search_track(query)
            return

        if cleaned == "?":
            spec = self._lookup.get("?") or self._lookup.get("help")
            if spec is not None:
                spec.handler(ctx, "")
            else:
                ctx.show_help()
            return

        parts = cleaned.split(None, 1)
        name = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        spec = self._lookup.get(name)
        if spec is not None:
            spec.handler(ctx, arg)
            return

        # Bare seek shorthand (+30, -15, 50%, 12:30, 1h2m3s, 90)
        collapsed = " ".join(cleaned.split())
        if _is_bare_seek(collapsed):
            target_ns = parse_seek(collapsed, ctx.position_ns, ctx.duration_ns)
            ctx.seek_abs(target_ns)
            return

        # Fuzzy suggestion for typos
        suggestions = difflib.get_close_matches(
            name, list(self._primary.keys()), n=3, cutoff=0.6
        )
        if not suggestions:
            suggestions = difflib.get_close_matches(
                name, list(self._lookup.keys()), n=3, cutoff=0.6
            )
        if suggestions:
            raise ValueError(
                f"unknown command: {name[:24]} — Did you mean: {', '.join(suggestions)}?"
            )
        raise ValueError(f"unknown command: {name[:24]}  (try help)")

    def _completion_candidates(
        self, ctx: Any, buffer: str
    ) -> tuple[str, str, list[str], bool]:
        """Compute ``(prefix_kept, token_being_completed, matches, is_command_pos)``."""
        if not buffer:
            return "", "", [], True

        # Preserve optional leading ':'
        lead_idx = 0
        while lead_idx < len(buffer) and buffer[lead_idx] in (" ", "\t", ":"):
            lead_idx += 1
        lead = buffer[:lead_idx]
        body = buffer[lead_idx:]

        if not body or body.startswith("/"):
            return buffer, "", [], True

        # Determine if still completing the first word (command name)
        m = re.match(r"^(\S+)(\s+)(.*)$", body)
        if m is None:
            low = body.lower()
            primary_matches = sorted(k for k in self._primary if k.startswith(low))
            if primary_matches:
                return lead, body, primary_matches, True
            alias_matches = sorted(k for k in self._lookup if k.startswith(low))
            return lead, body, alias_matches, True

        cmd_word, sep, arg_text = m.group(1), m.group(2), m.group(3)
        spec = self._lookup.get(cmd_word.lower())
        if spec is None or spec.completer is None:
            return buffer, "", [], False

        matches = spec.completer(ctx, arg_text)
        if not matches:
            return buffer, "", [], False

        if not arg_text or arg_text[-1].isspace():
            arg_prefix = arg_text
            cur_tok = ""
        else:
            last_ws = max(arg_text.rfind(" "), arg_text.rfind("\t"))
            if last_ws == -1:
                arg_prefix = ""
                cur_tok = arg_text
            else:
                arg_prefix = arg_text[: last_ws + 1]
                cur_tok = arg_text[last_ws + 1 :]

        prefix_kept = lead + cmd_word + sep + arg_prefix
        return prefix_kept, cur_tok, matches, False

    def complete(self, ctx: Any, buffer: str) -> tuple[str, list[str]]:
        """Perform Tab completion on *buffer*, returning ``(new_buffer, matches)``."""
        prefix_kept, cur_tok, matches, is_cmd = self._completion_candidates(ctx, buffer)
        if not matches:
            return buffer, []

        if len(matches) == 1:
            choice = matches[0]
            suffix = " " if is_cmd else ""
            return prefix_kept + choice + suffix, matches

        lcp = os.path.commonprefix(matches)
        if len(lcp) > len(cur_tok):
            return prefix_kept + lcp, matches
        return buffer, matches

    def inline_hint(self, ctx: Any, buffer: str) -> str:
        """Return subtle ghost-text suffix completing *buffer*, or ``""``."""
        if not buffer or buffer.lstrip(":").startswith("/"):
            return ""
        _, cur_tok, matches, _ = self._completion_candidates(ctx, buffer)
        if not matches:
            return ""
        best = matches[0]
        if not cur_tok:
            return best
        if best.lower().startswith(cur_tok.lower()):
            return best[len(cur_tok) :]
        return ""


# ---------------------------------------------------------------------------
# Command Handlers
# ---------------------------------------------------------------------------

def _cmd_quit(ctx: Any, _arg: str) -> None:
    ctx.quit()


def _cmd_help(ctx: Any, _arg: str) -> None:
    ctx.show_help()


def _cmd_list(ctx: Any, _arg: str) -> None:
    ctx.show_playlist()


def _cmd_status(ctx: Any, _arg: str) -> None:
    ctx.show_status()


def _cmd_next(ctx: Any, arg: str) -> None:
    ctx.step_track(+1, parse_count(arg))


def _cmd_prev(ctx: Any, arg: str) -> None:
    ctx.step_track(-1, parse_count(arg))


def _cmd_pause(ctx: Any, arg: str) -> None:
    a = arg.strip().lower()
    if not a or a == "toggle":
        ctx.toggle_pause(None)
    else:
        ctx.toggle_pause(parse_bool(a))


def _cmd_play(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.toggle_pause(False)
        return
    idx = parse_track_target(arg, ctx.current_track_index, ctx.total_tracks)
    ctx.jump_track(idx)
    ctx.toggle_pause(False)


def _cmd_volume(ctx: Any, arg: str) -> None:
    if not arg:
        pct = int(round(ctx.audio.volume * 100))
        muted_note = " (muted)" if ctx.audio.muted else ""
        ctx.say(f"volume {pct}%{muted_note}", "info")
        return
    new_vol, mute_override = parse_volume(arg, ctx.audio.volume)
    if new_vol is None:
        ctx.set_muted(mute_override)
    else:
        ctx.set_volume(new_vol)


def _cmd_mute(ctx: Any, arg: str) -> None:
    a = arg.strip().lower()
    if not a or a == "toggle":
        ctx.set_muted(None)
    else:
        ctx.set_muted(parse_bool(a))


def _cmd_shuffle(ctx: Any, arg: str) -> None:
    a = arg.strip().lower()
    if not a or a == "toggle":
        ctx.set_shuffle(None)
    else:
        ctx.set_shuffle(parse_bool(a))


def _cmd_repeat(ctx: Any, arg: str) -> None:
    mode = parse_repeat(arg, ctx.repeat_mode)
    ctx.set_repeat(mode)


def _cmd_track(ctx: Any, arg: str) -> None:
    if not arg:
        raise ValueError("usage: track 12  (or track +1 / -1 / first / last)")
    idx = parse_track_target(arg, ctx.current_track_index, ctx.total_tracks)
    ctx.jump_track(idx)


def _cmd_goto(ctx: Any, arg: str) -> None:
    if not arg:
        raise ValueError("usage: goto 12:30  (or +30 / -15 / 50%)")
    target_ns = parse_seek(arg, ctx.position_ns, ctx.duration_ns)
    ctx.seek_abs(target_ns)


def _cmd_speed(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.say(f"speed {ctx.audio.speed:g}x", "info")
        return
    val = parse_speed(arg, ctx.audio.speed)
    ctx.set_speed(val)


def _cmd_balance(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.say(f"balance {_format_balance(ctx.audio.balance)}", "info")
        return
    val = parse_balance(arg, ctx.audio.balance)
    ctx.set_balance(val)


def _cmd_eq(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.open_eq()
        return

    toks = arg.split()
    sub = toks[0].lower()

    if sub in ("presets", "list", "ls"):
        names = _ctx_eq_presets(ctx)
        ctx.say("EQ presets: " + ", ".join(names), "info")
        return
    if sub in ("show", "status"):
        ctx.show_eq()
        return
    if sub == "toggle":
        ctx.set_eq_enabled(None)
        return
    if sub in ("on", "enable", "enabled"):
        ctx.set_eq_enabled(True)
        return
    if sub in ("off", "disable", "disabled"):
        ctx.set_eq_enabled(False)
        return
    if sub == "reset":
        ctx.reset_eq()
        return
    if sub in ("set", "band"):
        band_idx, gain_db = parse_eq_band_spec(toks[1:])
        ctx.set_eq_band(band_idx, gain_db)
        return

    if len(toks) == 2:
        band_idx, gain_db = parse_eq_band_spec(toks)
        ctx.set_eq_band(band_idx, gain_db)
        return

    if len(toks) == 1:
        presets = _ctx_eq_presets(ctx)
        preset_map = {p.lower(): p for p in presets}
        matched = preset_map.get(sub)
        if matched is not None:
            ctx.set_eq_preset(matched)
            return
        close = difflib.get_close_matches(sub, list(preset_map.keys()), n=3, cutoff=0.5)
        if close:
            raise ValueError(
                f"unknown EQ preset: {toks[0]} — Did you mean: {', '.join(preset_map[c] for c in close)}?"
            )
        raise ValueError(
            f"unknown EQ preset: {toks[0]} (try: eq presets | eq on|off|reset | eq set <band> <dB>)"
        )

    raise ValueError("usage: eq [preset | presets | on|off|toggle|reset | set <band|freq> <dB>]")


def _cmd_rg(ctx: Any, arg: str) -> None:
    a = arg.strip().lower()
    if not a or a == "toggle":
        ctx.set_replay_gain(None)
    else:
        ctx.set_replay_gain(parse_bool(a))


def _cmd_ab(ctx: Any, arg: str) -> None:
    if not arg:
        lp = ctx.loop_points
        if not lp.has_a:
            ctx.set_loop_a(None)
        elif not lp.has_b:
            ctx.set_loop_b(None)
        else:
            ctx.clear_loop()
        return

    parts = arg.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub == "a":
        pos = parse_seek(rest, ctx.position_ns, ctx.duration_ns) if rest else None
        ctx.set_loop_a(pos)
        return
    if sub == "b":
        pos = parse_seek(rest, ctx.position_ns, ctx.duration_ns) if rest else None
        ctx.set_loop_b(pos)
        return
    if sub in ("clear", "off", "reset"):
        ctx.clear_loop()
        return
    raise ValueError("usage: ab [a [time] | b [time] | clear]")


def _cmd_queue(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.queue_list()
        return
    parts = arg.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in ("list", "ls", "show"):
        ctx.queue_list()
        return
    if sub in ("clear", "reset"):
        ctx.queue_clear()
        return
    if sub in ("rm", "del", "remove", "delete"):
        _cmd_qrm(ctx, rest)
        return
    if sub == "add":
        _cmd_qadd(ctx, rest)
        return
    # Shorthand: `queue 3 5` -> add track 3 & 5
    _cmd_qadd(ctx, arg)


def _cmd_qadd(ctx: Any, arg: str) -> None:
    if not arg:
        raise ValueError("usage: qadd <track_num> [...]  (e.g. qadd 3 5-7)")
    indices = _parse_track_target_list(arg, ctx.current_track_index, ctx.total_tracks)
    ctx.queue_add(indices)


def _cmd_qlist(ctx: Any, _arg: str) -> None:
    ctx.queue_list()


def _cmd_qclear(ctx: Any, _arg: str) -> None:
    ctx.queue_clear()


def _cmd_qrm(ctx: Any, arg: str) -> None:
    a = arg.strip()
    if not a or not (a.isascii() and a.isdigit()) or int(a) < 1:
        raise ValueError("usage: qrm <1-based queue position>")
    ctx.queue_remove(int(a) - 1)


def _cmd_bookmark(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.bookmark_save("")
        return
    parts = arg.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in ("list", "ls"):
        ctx.bookmark_list()
        return
    if sub in ("load", "goto", "jump"):
        if not rest:
            raise ValueError("usage: bm load <name>")
        ctx.bookmark_load(rest)
        return
    if sub in ("del", "rm", "delete", "remove"):
        if not rest:
            raise ValueError("usage: bm del <name>")
        ctx.bookmark_delete(rest)
        return
    if sub == "save":
        if not rest:
            ctx.bookmark_save("")
            return
        save_parts = rest.split(None, 1)
        ctx.bookmark_save(save_parts[0], save_parts[1].strip() if len(save_parts) > 1 else "")
        return

    ctx.bookmark_save(parts[0], rest)


def _cmd_fav(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.toggle_favorite(None)
        return
    low = arg.strip().lower()
    if low in ("list", "ls"):
        ctx.list_favorites()
        return
    if low in ("filter", "only"):
        ctx.filter_favorites()
        return
    idx = parse_track_target(arg, ctx.current_track_index, ctx.total_tracks)
    ctx.toggle_favorite(idx)


def _cmd_favs(ctx: Any, arg: str) -> None:
    low = arg.strip().lower()
    if not low or low in ("list", "ls"):
        ctx.list_favorites()
        return
    if low in ("filter", "only"):
        ctx.filter_favorites()
        return
    raise ValueError("usage: favs [list | filter]")


def _cmd_sort(ctx: Any, arg: str) -> None:
    if not arg:
        raise ValueError(
            "usage: sort <name|title|artist|album|duration|track|year|path|modified|random> [desc]"
        )
    toks = arg.split()
    key_raw = toks[0].lower()
    sort_key = _SORT_KEY_ALIASES.get(key_raw)
    if sort_key is None:
        close = difflib.get_close_matches(key_raw, list(_SORT_COMPLETIONS), n=3, cutoff=0.5)
        hint = f" — Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(f"unknown sort key: {toks[0]}{hint}")

    reverse = False
    if len(toks) == 2:
        dir_tok = toks[1].lower()
        if dir_tok in ("desc", "reverse", "rev", "-"):
            reverse = True
        elif dir_tok in ("asc", "+"):
            reverse = False
        else:
            raise ValueError(f"expected asc or desc, got {toks[1]}")
    elif len(toks) > 2:
        raise ValueError("usage: sort <key> [asc|desc]")

    ctx.sort_playlist(sort_key, reverse=reverse)


def _cmd_filter(ctx: Any, arg: str) -> None:
    low = arg.strip().lower()
    if not low or low in ("clear", "off", "reset"):
        ctx.set_filter("")
    else:
        ctx.set_filter(arg.strip())


def _cmd_add(ctx: Any, arg: str) -> None:
    if not arg:
        raise ValueError("usage: add [-r] <path> [...]")
    toks = _safe_shlex_split(arg)
    recursive = False
    paths: list[str] = []
    for tok in toks:
        if tok in ("-r", "--recursive"):
            recursive = True
        else:
            paths.append(tok)
    if not paths:
        raise ValueError("usage: add [-r] <path> [...]")
    ctx.add_paths(paths, recursive=recursive)


def _cmd_remove(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.remove_track(None)
        return
    idx = parse_track_target(arg, ctx.current_track_index, ctx.total_tracks)
    ctx.remove_track(idx)


def _cmd_dedupe(ctx: Any, _arg: str) -> None:
    ctx.dedupe_playlist()


def _cmd_export(ctx: Any, arg: str) -> None:
    if not arg:
        raise ValueError("usage: export <path.m3u8|path.pls>")
    toks = _safe_shlex_split(arg)
    if not toks:
        raise ValueError("usage: export <path.m3u8|path.pls>")
    path = toks[0] if len(toks) == 1 else arg.strip()
    ctx.export_playlist(path)


def _cmd_timer(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.show_sleep_timer()
        return

    low = arg.strip().lower()
    if low in ("status", "show"):
        ctx.show_sleep_timer()
        return
    if low in ("off", "cancel", "stop", "clear"):
        ctx.cancel_sleep_timer()
        return

    toks = arg.split()
    action = "pause"
    remaining: list[str] = []
    for tok in toks:
        tl = tok.lower()
        if tl in ("quit", "exit"):
            action = "quit"
        elif tl == "pause":
            action = "pause"
        else:
            remaining.append(tok)

    if not remaining:
        raise ValueError("usage: timer <30m | 3t | 3 tracks | off> [pause|quit]")

    spec = " ".join(remaining).strip().lower()
    m_tracks = _TIMER_TRACKS_RE.fullmatch(spec)
    if m_tracks:
        count = int(m_tracks.group(1))
        if count <= 0:
            raise ValueError(f"track count must be positive: {spec}")
        ctx.set_sleep_timer_tracks(count, action=action)
        return

    secs = parse_duration_spec(spec)
    ctx.set_sleep_timer_time(secs, action=action)


def _cmd_theme(ctx: Any, arg: str) -> None:
    if not arg:
        ctx.say(f"theme: {ctx.theme_name}  ({', '.join(list_themes())})", "info")
        return
    low = arg.strip().lower()
    if low in ("list", "ls"):
        ctx.say("themes: " + ", ".join(list_themes()), "info")
        return
    if low in ("next", "cycle"):
        ctx.next_theme()
        return
    key = low.replace("_", "-").replace(" ", "-")
    if key in THEMES:
        ctx.set_theme(key)
        return
    close = difflib.get_close_matches(key, list_themes(), n=3, cutoff=0.45)
    hint = f" — Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(f"unknown theme: {arg}{hint} (available: {', '.join(list_themes())})")


def _cmd_view(ctx: Any, arg: str) -> None:
    low = arg.strip().lower()
    if not low or low == "toggle":
        ctx.set_view_mode(ctx.view_mode.toggle())
        return
    if low in ("compact", "mini", "inline"):
        ctx.set_view_mode(ViewMode.COMPACT)
        return
    if low in ("dashboard", "dash", "full"):
        ctx.set_view_mode(ViewMode.DASHBOARD)
        return
    raise ValueError(f"expected compact/dashboard/toggle, got {arg}")


def _cmd_viz(ctx: Any, arg: str) -> None:
    low = arg.strip().lower()
    if not low or low in ("next", "cycle"):
        ctx.set_visualizer(ctx.visualizer_style.next_style())
        return
    try:
        style = VisualizerStyle(low)
    except ValueError as exc:
        valid = ", ".join(s.value for s in VisualizerStyle)
        raise ValueError(f"unknown visualizer style: {arg} (expected: {valid}, next)") from exc
    ctx.set_visualizer(style)


def _cmd_art(ctx: Any, arg: str) -> None:
    low = arg.strip().lower()
    if not low or low == "toggle":
        ctx.set_show_art(None)
    else:
        ctx.set_show_art(parse_bool(low))


def _cmd_meta(ctx: Any, _arg: str) -> None:
    ctx.show_track_info()


def _cmd_history(ctx: Any, _arg: str) -> None:
    ctx.show_history()


def _cmd_clear(ctx: Any, _arg: str) -> None:
    ctx.clear_screen()


# ---------------------------------------------------------------------------
# Completers
# ---------------------------------------------------------------------------

def _complete_on_off(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("on", "off", "toggle"), cur)


def _complete_repeat(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("off", "all", "one", "toggle"), cur)


def _complete_volume(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("25%", "50%", "75%", "100%", "150%", "mute", "unmute", "max", "reset"), cur)


def _complete_speed(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x", "normal"), cur)


def _complete_balance(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("left", "center", "right"), cur)


def _complete_eq(ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        opts = list(_ctx_eq_presets(ctx)) + ["presets", "on", "off", "toggle", "reset", "set", "show"]
        return _complete_prefix(opts, cur)
    if len(done) == 1 and done[0].lower() in ("set", "band"):
        band_opts = [str(i) for i in range(len(EQ_BAND_LABELS))] + list(EQ_BAND_LABELS)
        return _complete_prefix(band_opts, cur)
    return []


def _complete_ab(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("a", "b", "clear"), cur)


def _complete_queue(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("add", "list", "clear", "rm"), cur)


def _complete_bookmark(ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix(("list", "load", "del", "save"), cur)
    if len(done) == 1 and done[0].lower() in ("load", "goto", "jump", "del", "rm", "delete", "remove"):
        return _complete_prefix(_ctx_bookmarks(ctx), cur)
    return []


def _complete_fav(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("list", "filter"), cur)


def _complete_sort(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix(_SORT_COMPLETIONS, cur)
    if len(done) == 1:
        return _complete_prefix(("asc", "desc"), cur)
    return []


def _complete_filter(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("clear",), cur)


def _complete_timer(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix(("15m", "30m", "45m", "1h", "1t", "3t", "off", "status"), cur)
    if len(done) == 1:
        return _complete_prefix(("pause", "quit"), cur)
    return []


def _complete_theme(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(list_themes() + ["next", "list"], cur)


def _complete_view(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("compact", "dashboard", "toggle"), cur)


def _complete_viz(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("bars", "mirror", "peaks", "wave", "off", "next"), cur)


def _complete_track(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix(("first", "last"), cur)


def _complete_add_or_export(_ctx: Any, arg: str) -> list[str]:
    _, cur, _ = _split_arg_tokens(arg)
    return _complete_path(cur)


def create_default_registry() -> CommandRegistry:
    """Create a ``CommandRegistry`` populated with all built-in mp3play commands."""
    reg = CommandRegistry()

    specs: tuple[CommandSpec, ...] = (
        # ---- Playback ----
        CommandSpec(
            name="play",
            aliases=("resume",),
            category="Playback",
            usage="play [track]",
            summary="Resume playback (or jump to track)",
            handler=_cmd_play,
            completer=_complete_track,
        ),
        CommandSpec(
            name="pause",
            aliases=("toggle",),
            category="Playback",
            usage="pause [on|off]",
            summary="Toggle pause/resume",
            handler=_cmd_pause,
            completer=_complete_on_off,
        ),
        CommandSpec(
            name="next",
            aliases=("n",),
            category="Playback",
            usage="next [count]",
            summary="Skip forward by 1 (or count) tracks",
            handler=_cmd_next,
        ),
        CommandSpec(
            name="prev",
            aliases=("previous", "p"),
            category="Playback",
            usage="prev [count]",
            summary="Skip backward by 1 (or count) tracks",
            handler=_cmd_prev,
        ),
        CommandSpec(
            name="track",
            aliases=("t",),
            category="Playback",
            usage="track <n|+n|-n|first|last>",
            summary="Jump to absolute or relative track",
            handler=_cmd_track,
            completer=_complete_track,
        ),
        CommandSpec(
            name="goto",
            aliases=("g", "seek", "jump"),
            category="Seeking",
            usage="goto <time|+sec|-sec|pct%>",
            summary="Seek to timestamp, offset, or percentage",
            handler=_cmd_goto,
        ),
        CommandSpec(
            name="ab",
            aliases=("loop-ab",),
            category="Seeking",
            usage="ab [a [time]|b [time]|clear]",
            summary="Set or cycle A-B section loop points",
            handler=_cmd_ab,
            completer=_complete_ab,
        ),
        CommandSpec(
            name="shuffle",
            aliases=("shuf",),
            category="Playback",
            usage="shuffle [on|off]",
            summary="Toggle or set shuffle mode",
            handler=_cmd_shuffle,
            completer=_complete_on_off,
        ),
        CommandSpec(
            name="repeat",
            aliases=("loop",),
            category="Playback",
            usage="repeat [off|all|one]",
            summary="Cycle or set repeat mode (off/all/one)",
            handler=_cmd_repeat,
            completer=_complete_repeat,
        ),
        # ---- Audio & DSP ----
        CommandSpec(
            name="volume",
            aliases=("vol",),
            category="Audio & DSP",
            usage="volume [0-200%|+n|-n|mute|max]",
            summary="Show or adjust volume",
            handler=_cmd_volume,
            completer=_complete_volume,
        ),
        CommandSpec(
            name="mute",
            aliases=(),
            category="Audio & DSP",
            usage="mute [on|off|toggle]",
            summary="Mute or unmute audio output",
            handler=_cmd_mute,
            completer=_complete_on_off,
        ),
        CommandSpec(
            name="speed",
            aliases=("rate", "tempo"),
            category="Audio & DSP",
            usage="speed [0.25-4.0|+n|-n|normal]",
            summary="Show or adjust playback speed",
            handler=_cmd_speed,
            completer=_complete_speed,
        ),
        CommandSpec(
            name="balance",
            aliases=("pan",),
            category="Audio & DSP",
            usage="balance [left|center|right|-1..1|+=n]",
            summary="Show or adjust stereo pan/balance",
            handler=_cmd_balance,
            completer=_complete_balance,
        ),
        CommandSpec(
            name="eq",
            aliases=(),
            category="Audio & DSP",
            usage="eq [preset|presets|on|off|reset|set <b> <dB>]",
            summary="Open 10-band equalizer or apply preset/gain",
            handler=_cmd_eq,
            completer=_complete_eq,
        ),
        CommandSpec(
            name="rg",
            aliases=("replaygain",),
            category="Audio & DSP",
            usage="rg [on|off|toggle]",
            summary="Toggle ReplayGain loudness normalization",
            handler=_cmd_rg,
            completer=_complete_on_off,
        ),
        # ---- Playlist & Queue ----
        CommandSpec(
            name="list",
            aliases=("ls", "playlist"),
            category="Playlist & Queue",
            usage="list",
            summary="Show the current playlist",
            handler=_cmd_list,
        ),
        CommandSpec(
            name="queue",
            aliases=("upnext",),
            category="Playlist & Queue",
            usage="queue [add <n...>|list|clear|rm <pos>]",
            summary="Manage up-next track queue",
            handler=_cmd_queue,
            completer=_complete_queue,
        ),
        CommandSpec(
            name="qadd",
            aliases=(),
            category="Playlist & Queue",
            usage="qadd <track_num...>",
            summary="Add track(s) to up-next queue",
            handler=_cmd_qadd,
            completer=_complete_track,
        ),
        CommandSpec(
            name="qlist",
            aliases=(),
            category="Playlist & Queue",
            usage="qlist",
            summary="Display queued tracks",
            handler=_cmd_qlist,
        ),
        CommandSpec(
            name="qclear",
            aliases=(),
            category="Playlist & Queue",
            usage="qclear",
            summary="Clear the up-next queue",
            handler=_cmd_qclear,
        ),
        CommandSpec(
            name="qrm",
            aliases=(),
            category="Playlist & Queue",
            usage="qrm <pos>",
            summary="Remove item from up-next queue",
            handler=_cmd_qrm,
        ),
        CommandSpec(
            name="sort",
            aliases=(),
            category="Playlist & Queue",
            usage="sort <key> [asc|desc]",
            summary="Sort playlist by tag, duration, path, or random",
            handler=_cmd_sort,
            completer=_complete_sort,
        ),
        CommandSpec(
            name="filter",
            aliases=("grep",),
            category="Playlist & Queue",
            usage="filter [query|clear]",
            summary="Live-filter playlist by text query",
            handler=_cmd_filter,
            completer=_complete_filter,
        ),
        CommandSpec(
            name="add",
            aliases=(),
            category="Playlist & Queue",
            usage="add [-r] <path...>",
            summary="Add audio file(s), folder, or playlist live",
            handler=_cmd_add,
            completer=_complete_add_or_export,
        ),
        CommandSpec(
            name="remove",
            aliases=("rm", "del"),
            category="Playlist & Queue",
            usage="remove [track]",
            summary="Remove current or numbered track from playlist",
            handler=_cmd_remove,
            completer=_complete_track,
        ),
        CommandSpec(
            name="dedupe",
            aliases=(),
            category="Playlist & Queue",
            usage="dedupe",
            summary="Remove duplicate tracks from playlist",
            handler=_cmd_dedupe,
        ),
        CommandSpec(
            name="export",
            aliases=("save",),
            category="Playlist & Queue",
            usage="export <file.m3u8|file.pls>",
            summary="Export current playlist order to M3U8 or PLS",
            handler=_cmd_export,
            completer=_complete_add_or_export,
        ),
        # ---- Bookmarks & Utility ----
        CommandSpec(
            name="bookmark",
            aliases=("bm",),
            category="Utility",
            usage="bookmark [name|list|load <n>|del <n>]",
            summary="Save, list, load, or delete timestamp bookmarks",
            handler=_cmd_bookmark,
            completer=_complete_bookmark,
        ),
        CommandSpec(
            name="fav",
            aliases=("favorite", "star"),
            category="Utility",
            usage="fav [track|list|filter]",
            summary="Toggle favorite on current/given track, or list/filter",
            handler=_cmd_fav,
            completer=_complete_fav,
        ),
        CommandSpec(
            name="favs",
            aliases=(),
            category="Utility",
            usage="favs [list|filter]",
            summary="List or filter favorite tracks",
            handler=_cmd_favs,
            completer=_complete_fav,
        ),
        CommandSpec(
            name="timer",
            aliases=("sleep",),
            category="Utility",
            usage="timer [30m|3t|off] [pause|quit]",
            summary="Set or cancel sleep timer by duration or tracks",
            handler=_cmd_timer,
            completer=_complete_timer,
        ),
        CommandSpec(
            name="meta",
            aliases=("tags", "inspect"),
            category="Info & System",
            usage="meta",
            summary="Show full audio tags, codec specs, and cover art",
            handler=_cmd_meta,
        ),
        CommandSpec(
            name="status",
            aliases=("info",),
            category="Info & System",
            usage="status",
            summary="Show detailed player status summary",
            handler=_cmd_status,
        ),
        CommandSpec(
            name="history",
            aliases=("hist",),
            category="Info & System",
            usage="history",
            summary="Show recent command history",
            handler=_cmd_history,
        ),
        # ---- Appearance & Views ----
        CommandSpec(
            name="theme",
            aliases=(),
            category="Appearance",
            usage="theme [name|next|list]",
            summary="Switch or list color themes",
            handler=_cmd_theme,
            completer=_complete_theme,
        ),
        CommandSpec(
            name="view",
            aliases=(),
            category="Appearance",
            usage="view [compact|dashboard|toggle]",
            summary="Switch between compact HUD and full dashboard",
            handler=_cmd_view,
            completer=_complete_view,
        ),
        CommandSpec(
            name="viz",
            aliases=("visualizer",),
            category="Appearance",
            usage="viz [bars|mirror|peaks|wave|off|next]",
            summary="Select or cycle audio spectrum visualizer style",
            handler=_cmd_viz,
            completer=_complete_viz,
        ),
        CommandSpec(
            name="art",
            aliases=(),
            category="Appearance",
            usage="art [on|off|toggle]",
            summary="Toggle album cover art display",
            handler=_cmd_art,
            completer=_complete_on_off,
        ),
        # ---- System ----
        CommandSpec(
            name="clear",
            aliases=("cls",),
            category="Info & System",
            usage="clear",
            summary="Clear screen and transient status message",
            handler=_cmd_clear,
        ),
        CommandSpec(
            name="help",
            aliases=("h", "?"),
            category="Info & System",
            usage="help",
            summary="Show command and keybinding reference",
            handler=_cmd_help,
        ),
        CommandSpec(
            name="quit",
            aliases=("q", "x", "wq", "exit"),
            category="Info & System",
            usage="quit",
            summary="Exit mp3play cleanly",
            handler=_cmd_quit,
        ),
    )

    for spec in specs:
        reg.register(spec)
    return reg
