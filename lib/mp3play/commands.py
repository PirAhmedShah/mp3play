"""Command registry, dispatcher, and intelligent Tab completer for mp3play.

Preserves 100% backward compatibility with classic mp3play commands, aliases,
`/search`, and bare seek shortcuts (`+30`, `-15`, `50%`, `12:30`, `1h2m3s`, `90`),
while adding rich audio DSP, playlist, bookmark, queue, timer, and UI commands.
"""

from __future__ import annotations

from bisect import bisect_left
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .models import (
    BUILTIN_EQ_PRESETS,
    DEFAULT_DOWNLOAD_FORMAT,
    DEFAULT_DOWNLOAD_QUALITY,
    DEFAULT_DOWNLOAD_WORKERS,
    DOWNLOAD_FORMATS,
    DOWNLOAD_QUALITIES,
    EQ_BAND_LABELS,
    MAX_DOWNLOAD_WORKERS,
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

__all__ = [
    "CommandContext",
    "CommandSpec",
    "CommandRegistry",
    "create_default_registry",
]

_BARE_TIME_RE = re.compile(r"^[\d:.\shms]+$", re.ASCII | re.IGNORECASE)
_HAS_DIGIT_RE = re.compile(r"\d", re.ASCII)
_TRACK_RANGE_RE = re.compile(r"^(\d+)-(\d+)$", re.ASCII)
_TIMER_TRACKS_RE = re.compile(r"^(\d+)\s*(?:tracks?|trks?|t)$", re.ASCII)


_SPOTIFY_IS_URL_FN: Callable[[str], bool] | None = None
_THEMES_CACHE: tuple[dict[str, Any], Callable[[], list[str]]] | None = None
_THEME_COMPLETION_OPTS: tuple[str, ...] | None = None


def _is_spotify_url(text: str) -> bool:
    global _SPOTIFY_IS_URL_FN
    fn = _SPOTIFY_IS_URL_FN
    if fn is None:
        from .spotify import is_spotify_url

        _SPOTIFY_IS_URL_FN = is_spotify_url
        fn = is_spotify_url
    return fn(text)


def _get_themes() -> tuple[dict[str, Any], Callable[[], list[str]]]:
    global _THEMES_CACHE
    cached = _THEMES_CACHE
    if cached is None:
        from .themes import THEMES, list_themes

        cached = (THEMES, list_themes)
        _THEMES_CACHE = cached
    return cached


def _close_matches(word: str, possibilities: Sequence[str], *, n: int = 3, cutoff: float = 0.6) -> list[str]:
    import difflib

    return difflib.get_close_matches(word, possibilities, n=n, cutoff=cutoff)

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

    # Spotify import
    def open_spotify(self) -> None: ...

    def spotify_import(self, url: str, mode: str = "prompt") -> None: ...

    def cancel_spotify_import(self) -> None: ...

    def show_spotify_status(self) -> None: ...

    def set_spotify_music_dir(self, path: str | None = None) -> None: ...

    def set_spotify_download_missing(self, enabled: bool | None = None) -> None: ...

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
    if not text or _HAS_DIGIT_RE.search(text) is None:
        return False
    first = text[0]
    if first == "+" or first == "-":
        return True
    if text[-1] == "%":
        return True
    return _BARE_TIME_RE.fullmatch(text) is not None


def _format_balance(val: float) -> str:
    if abs(val) < 0.005:
        return "center"
    pct = int(round(abs(val) * 100))
    return f"L {pct}%" if val < 0 else f"R {pct}%"


def _safe_shlex_split(arg: str) -> list[str]:
    if '"' not in arg and "'" not in arg and "\\" not in arg:
        return arg.split()
    import shlex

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
    append = indices.append
    for tok in tokens:
        if "-" in tok and tok[0] != "-":
            m = _TRACK_RANGE_RE.fullmatch(tok)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if total <= 0:
                    raise ValueError("playlist is empty")
                if not (1 <= a <= total and 1 <= b <= total):
                    raise ValueError(f"track range out of bounds: {tok} (1-{total})")
                step = 1 if a <= b else -1
                indices.extend(range(a - 1, b - 1 + step, step))
                continue
        append(parse_track_target(tok, current_idx, total))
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


def _complete_prefix_static(options: tuple[str, ...], prefix: str) -> list[str]:
    """Fast path for pre-lowercased, deduplicated static option tuples."""
    if not prefix:
        return list(options)
    low = prefix.lower()
    return [opt for opt in options if opt.startswith(low)]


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
    expanded = os.path.expanduser(prefix) if prefix.startswith("~") else prefix
    dirname, base = os.path.split(expanded)
    search_dir = dirname if dirname else "."
    raw_dir = os.path.split(prefix)[0]
    matched: list[tuple[str, bool]] = []
    try:
        with os.scandir(search_dir) as it:
            for entry in it:
                name = entry.name
                if base:
                    if not name.startswith(base):
                        continue
                elif name.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    is_dir = False
                matched.append((name, is_dir))
    except OSError:
        return []
    if not matched:
        return []
    matched.sort(key=lambda item: item[0])
    if len(matched) > 32:
        del matched[32:]
    matches: list[str] = []
    if raw_dir:
        join = os.path.join
        for name, is_dir in matched:
            matches.append(join(raw_dir, name) + ("/" if is_dir else ""))
    elif prefix.startswith("/"):
        for name, is_dir in matched:
            matches.append("/" + name + ("/" if is_dir else ""))
    else:
        for name, is_dir in matched:
            matches.append(name + ("/" if is_dir else ""))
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


def _prefix_slice(sorted_keys: tuple[str, ...], low: str) -> list[str]:
    """Return all keys in *sorted_keys* starting with *low* in O(log N + K)."""
    n = len(sorted_keys)
    idx = bisect_left(sorted_keys, low)
    out: list[str] = []
    while idx < n:
        key = sorted_keys[idx]
        if not key.startswith(low):
            break
        out.append(key)
        idx += 1
    return out


def _split_first_word(body: str) -> tuple[str, str, str] | None:
    """Split *body* into ``(cmd_word, whitespace_sep, rest)`` if whitespace follows cmd."""
    n = len(body)
    i = 0
    while i < n and not body[i].isspace():
        i += 1
    if i >= n:
        return None
    j = i
    while j < n and body[j].isspace():
        j += 1
    return body[:i], body[i:j], body[j:]


class CommandRegistry:
    """O(1) alias-indexed command registry with dispatch, fuzzy suggestions, and Tab completion."""

    def __init__(self) -> None:
        self._specs: list[CommandSpec] = []
        self._primary: dict[str, CommandSpec] = {}
        self._lookup: dict[str, CommandSpec] = {}
        self._specs_tuple: tuple[CommandSpec, ...] | None = None
        self._sorted_primary: tuple[str, ...] | None = None
        self._sorted_lookup: tuple[str, ...] | None = None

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
        self._specs_tuple = None
        self._sorted_primary = None
        self._sorted_lookup = None

    def _get_sorted_primary(self) -> tuple[str, ...]:
        cached = self._sorted_primary
        if cached is None:
            cached = tuple(sorted(self._primary.keys()))
            self._sorted_primary = cached
        return cached

    def _get_sorted_lookup(self) -> tuple[str, ...]:
        cached = self._sorted_lookup
        if cached is None:
            cached = tuple(sorted(self._lookup.keys()))
            self._sorted_lookup = cached
        return cached

    @property
    def commands(self) -> tuple[CommandSpec, ...]:
        """All registered ``CommandSpec`` entries in registration order."""
        cached = self._specs_tuple
        if cached is None:
            cached = tuple(self._specs)
            self._specs_tuple = cached
        return cached

    def get(self, name: str) -> CommandSpec | None:
        """Resolve a primary command name or alias in O(1)."""
        return self._lookup.get(name.strip().lower())

    def all_names(self) -> list[str]:
        """Return sorted primary command names."""
        return list(self._get_sorted_primary())

    def all_triggers(self) -> list[str]:
        """Return sorted primary command names and aliases."""
        return list(self._get_sorted_lookup())

    def execute(self, ctx: Any, raw_text: str) -> None:
        """Parse and execute a command string against *ctx*.

        Raises ``ValueError`` with actionable usage or fuzzy suggestions on
        invalid syntax or unknown commands.
        """
        cleaned = raw_text.replace("\t", " ") if "\t" in raw_text else raw_text
        cleaned = cleaned.strip()
        if cleaned.startswith(":"):
            cleaned = cleaned.lstrip(":").strip()
        if not cleaned:
            return

        if cleaned[0] == "/":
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
        collapsed = " ".join(cleaned.split()) if " " in cleaned else cleaned
        if _is_bare_seek(collapsed):
            target_ns = parse_seek(collapsed, ctx.position_ns, ctx.duration_ns)
            ctx.seek_abs(target_ns)
            return

        # Bare Spotify URL/URI paste (e.g. https://open.spotify.com/... or spotify:...)
        bare_link = cleaned.strip("\"'")
        if bare_link.lower().startswith(("http://", "https://", "spotify:")) and _is_spotify_url(
            bare_link
        ):
            ctx.spotify_import(bare_link, mode="prompt")
            return

        # Fuzzy suggestion for typos
        suggestions = _close_matches(name, self._get_sorted_primary(), n=3, cutoff=0.6)
        if not suggestions:
            suggestions = _close_matches(name, self._get_sorted_lookup(), n=3, cutoff=0.6)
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
        n = len(buffer)
        while lead_idx < n and buffer[lead_idx] in (" ", "\t", ":"):
            lead_idx += 1
        lead = buffer[:lead_idx]
        body = buffer[lead_idx:]

        if not body or body[0] == "/":
            return buffer, "", [], True

        # Determine if still completing the first word (command name)
        split = _split_first_word(body)
        if split is None:
            low = body.lower()
            primary_matches = _prefix_slice(self._get_sorted_primary(), low)
            if primary_matches:
                return lead, body, primary_matches, True
            alias_matches = _prefix_slice(self._get_sorted_lookup(), low)
            return lead, body, alias_matches, True

        cmd_word, sep, arg_text = split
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
        if not buffer:
            return ""
        lead_idx = 0
        n = len(buffer)
        while lead_idx < n and buffer[lead_idx] in (" ", "\t", ":"):
            lead_idx += 1
        if lead_idx >= n or buffer[lead_idx] == "/":
            return ""
        body = buffer[lead_idx:]
        # Fast O(log N) path for command-name position (zero list allocation)
        split = _split_first_word(body)
        if split is None:
            low = body.lower()
            prim = self._get_sorted_primary()
            idx = bisect_left(prim, low)
            if idx < len(prim) and prim[idx].startswith(low):
                return prim[idx][len(body) :]
            lkp = self._get_sorted_lookup()
            idx = bisect_left(lkp, low)
            if idx < len(lkp) and lkp[idx].startswith(low):
                return lkp[idx][len(body) :]
            return ""

        cmd_word, _sep, arg_text = split
        spec = self._lookup.get(cmd_word.lower())
        if spec is None or spec.completer is None:
            return ""
        matches = spec.completer(ctx, arg_text)
        if not matches:
            return ""
        best = matches[0]
        if not arg_text or arg_text[-1].isspace():
            return best
        last_ws = max(arg_text.rfind(" "), arg_text.rfind("\t"))
        cur_tok = arg_text if last_ws == -1 else arg_text[last_ws + 1 :]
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
        if sub in presets:
            ctx.set_eq_preset(sub)
            return
        preset_map = {p.lower(): p for p in presets}
        matched = preset_map.get(sub)
        if matched is not None:
            ctx.set_eq_preset(matched)
            return
        close = _close_matches(sub, list(preset_map.keys()), n=3, cutoff=0.5)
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
        close = _close_matches(key_raw, _SORT_COMPLETIONS, n=3, cutoff=0.5)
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
        raise ValueError("usage: add [-r] <path|spotify-url> [...]")
    toks = _safe_shlex_split(arg)
    recursive = False
    paths: list[str] = []
    for tok in toks:
        if tok in ("-r", "--recursive"):
            recursive = True
        else:
            paths.append(tok)
    if not paths:
        raise ValueError("usage: add [-r] <path|spotify-url> [...]")
    ctx.add_paths(paths, recursive=recursive)


def _cmd_spotify(ctx: Any, arg: str) -> None:
    cleaned = arg.strip()
    if not cleaned:
        ctx.open_spotify()
        return

    parts = cleaned.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in ("status", "info", "show") and not rest:
        ctx.show_spotify_status()
        return

    if sub in ("cancel", "stop", "abort") and not rest:
        ctx.cancel_spotify_import()
        return

    if sub in ("retry", "retry-failed"):
        retry_fn = getattr(ctx, "retry_spotify_failed", None)
        if not callable(retry_fn):
            raise ValueError("Spotify retry is not supported in this context")
        low = rest.lower()
        if not low or low == "all":
            retry_fn(only_retryable=False)
            return
        if low in ("retryable", "transient"):
            retry_fn(only_retryable=True)
            return
        raise ValueError("usage: spotify retry [all|retryable]")

    if sub in ("failed", "failures", "errors") and not rest:
        show_fn = getattr(ctx, "show_spotify_failures", None)
        if callable(show_fn):
            show_fn()
            return
        ctx.show_spotify_status()
        return

    if sub in ("auth", "login", "cookies"):
        _cmd_auth(ctx, rest if sub != "cookies" else f"cookies {rest}".strip())
        return

    if sub in ("dir", "music-dir", "library", "path"):
        if not rest:
            ctx.set_spotify_music_dir(None)
            return
        toks = _safe_shlex_split(rest)
        target = toks[0] if len(toks) == 1 else rest
        ctx.set_spotify_music_dir(target)
        return

    if sub in ("download", "dl"):
        low = rest.lower()
        if not low or low == "toggle":
            ctx.set_spotify_download_missing(None)
        else:
            ctx.set_spotify_download_missing(parse_bool(low))
        return

    if sub in ("workers", "jobs", "concurrency"):
        setter = getattr(ctx, "set_spotify_workers", None)
        if not rest:
            if callable(setter):
                setter(None)
            else:
                cur = getattr(ctx, "download_workers", DEFAULT_DOWNLOAD_WORKERS)
                ctx.say(
                    f"Spotify download workers: {cur} (1-{MAX_DOWNLOAD_WORKERS})",
                    "info",
                )
            return
        toks = rest.split()
        if len(toks) != 1:
            raise ValueError(f"usage: spotify workers [1-{MAX_DOWNLOAD_WORKERS}]")
        try:
            count = int(toks[0])
        except ValueError as exc:
            raise ValueError(
                f"expected integer worker count 1-{MAX_DOWNLOAD_WORKERS}, got {toks[0]}"
            ) from exc
        if count < 1:
            raise ValueError(
                f"download workers must be at least 1 (1-{MAX_DOWNLOAD_WORKERS})"
            )
        clamped = min(MAX_DOWNLOAD_WORKERS, count)
        if callable(setter):
            setter(clamped)
        else:
            if hasattr(ctx, "download_workers"):
                setattr(ctx, "download_workers", clamped)
            ctx.say(f"Spotify download workers: {clamped}", "ok")
        return

    if sub in ("format", "fmt"):
        _exec_spotify_format(ctx, rest)
        return

    if sub in ("quality", "qual", "bitrate"):
        _exec_spotify_quality(ctx, rest)
        return

    if sub in ("add", "append", "a"):
        if not rest:
            phase = getattr(ctx, "spotify_import_phase", "")
            phase_val = phase() if callable(phase) else str(phase or "")
            apply_fn = getattr(ctx, "apply_spotify_import", None)
            if phase_val == "choice" and callable(apply_fn):
                apply_fn("add")
                return
            raise ValueError("usage: spotify add <spotify-url>")
        link = rest.strip("\"'")
        if not _is_spotify_url(link):
            raise ValueError("not a valid Spotify track, album, or playlist link")
        ctx.spotify_import(link, mode="add")
        return

    if sub in ("replace", "play", "load", "r"):
        if not rest:
            phase = getattr(ctx, "spotify_import_phase", "")
            phase_val = phase() if callable(phase) else str(phase or "")
            apply_fn = getattr(ctx, "apply_spotify_import", None)
            if phase_val == "choice" and callable(apply_fn):
                apply_fn("replace")
                return
            raise ValueError("usage: spotify replace <spotify-url>")
        link = rest.strip("\"'")
        if not _is_spotify_url(link):
            raise ValueError("not a valid Spotify track, album, or playlist link")
        ctx.spotify_import(link, mode="replace")
        return

    link = cleaned.strip("\"'")
    if _is_spotify_url(link):
        ctx.spotify_import(link, mode="prompt")
        return

    raise ValueError(
        f"usage: spotify [url | add <url> | replace <url> | dir [path] | download [on|off] | format [opus|m4a|mp3|flac] [quality] | quality [128|192|256|320|best] | workers [1-{MAX_DOWNLOAD_WORKERS}] | auth [...] | retry | failed | status | cancel]"
    )


def _cmd_auth(ctx: Any, arg: str) -> None:
    cleaned = arg.strip()
    if not cleaned:
        show_fn = getattr(ctx, "show_auth_status", None)
        if callable(show_fn):
            show_fn()
            return
        raise ValueError("auth status is not supported in this context")

    parts = cleaned.split(None, 1)
    sub = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in ("status", "show", "info") and not rest:
        show_fn = getattr(ctx, "show_auth_status", None)
        if callable(show_fn):
            show_fn()
            return
        raise ValueError("auth status is not supported in this context")

    if sub in ("browser", "yt-browser", "youtube-browser"):
        setter = getattr(ctx, "set_youtube_auth_browser", None)
        if not callable(setter):
            raise ValueError("YouTube browser auth is not supported in this context")
        if not rest:
            raise ValueError("usage: auth browser <firefox|chrome|chromium|brave|edge|...|clear>")
        toks = _safe_shlex_split(rest)
        if len(toks) == 1:
            spec = toks[0]
        elif ":" in rest:
            # Allow unquoted spaces in profile names like `auth browser chrome:Profile 2`.
            spec = rest.strip()
        else:
            raise ValueError("usage: auth browser <browser[:profile]|clear>")
        setter(spec)
        return

    if sub in ("cookies", "cookie", "file", "yt-cookies"):
        setter = getattr(ctx, "set_youtube_auth_cookies", None)
        if not callable(setter):
            raise ValueError("YouTube cookie file auth is not supported in this context")
        if not rest:
            raise ValueError("usage: auth cookies <path/to/cookies.txt|clear>")
        toks = _safe_shlex_split(rest)
        target = toks[0] if len(toks) == 1 else rest
        setter(target)
        return

    if sub in ("spotify", "sp"):
        setter = getattr(ctx, "set_spotify_auth", None)
        if not callable(setter):
            raise ValueError("Spotify Web API auth is not supported in this context")
        toks = _safe_shlex_split(rest)
        if len(toks) != 2:
            raise ValueError("usage: auth spotify <client_id> <client_secret>")
        setter(toks[0], toks[1])
        return

    if sub in ("clear", "reset", "logout", "off"):
        clear_fn = getattr(ctx, "clear_auth", None)
        if not callable(clear_fn):
            raise ValueError("clearing auth is not supported in this context")
        toks = rest.split()
        if len(toks) > 1:
            raise ValueError("usage: auth clear [all|youtube|browser|cookies|spotify]")
        clear_fn(toks[0] if toks else "all")
        return

    raise ValueError(
        "usage: auth [status | browser <name> | cookies <file> | spotify <id> <secret> | clear [all|youtube|browser|cookies|spotify]]"
    )


def _parse_download_format_arg(raw: str) -> str:
    clean = raw.strip().lstrip(".").lower()
    if clean not in DOWNLOAD_FORMATS:
        raise ValueError(
            f"unknown download format: {raw} (available: {', '.join(DOWNLOAD_FORMATS)})"
        )
    return clean


def _parse_download_quality_arg(raw: str) -> str:
    low = raw.strip().lower()
    if low in ("best", "vbr", "auto"):
        return "0"
    if low.endswith("kbps"):
        clean = low[:-4].strip()
    elif low.endswith("k"):
        clean = low[:-1].strip()
    else:
        clean = low
    if clean not in DOWNLOAD_QUALITIES:
        raise ValueError(
            f"unknown download quality: {raw} (available: 128, 192, 256, 320, best)"
        )
    return clean


def _exec_spotify_format(ctx: Any, rest: str) -> None:
    setter = getattr(ctx, "set_spotify_format", None)
    if not rest:
        if callable(setter):
            setter(None)
        else:
            cur = getattr(ctx, "download_format", DEFAULT_DOWNLOAD_FORMAT)
            ctx.say(
                f"Spotify download format: {cur} (available: {', '.join(DOWNLOAD_FORMATS)})",
                "info",
            )
        return
    toks = rest.split()
    if len(toks) > 2:
        raise ValueError("usage: spotify format [opus|m4a|mp3|flac] [128|192|256|320|best]")
    fmt = _parse_download_format_arg(toks[0])
    qual = _parse_download_quality_arg(toks[1]) if len(toks) == 2 else None
    if callable(setter):
        if qual is not None:
            setter(fmt, qual)
        else:
            setter(fmt)
    else:
        if hasattr(ctx, "download_format"):
            setattr(ctx, "download_format", fmt)
        if qual is not None and hasattr(ctx, "download_quality"):
            setattr(ctx, "download_quality", qual)
        ctx.say(f"Spotify download format: {fmt}", "ok")


def _exec_spotify_quality(ctx: Any, rest: str) -> None:
    setter = getattr(ctx, "set_spotify_quality", None)
    if not rest:
        if callable(setter):
            setter(None)
        else:
            cur = getattr(ctx, "download_quality", DEFAULT_DOWNLOAD_QUALITY)
            ctx.say(
                f"Spotify download quality: {cur} (available: 128, 192, 256, 320, best)",
                "info",
            )
        return
    toks = rest.split()
    if len(toks) != 1:
        raise ValueError("usage: spotify quality [128|192|256|320|best|0]")
    qual = _parse_download_quality_arg(toks[0])
    if callable(setter):
        setter(qual)
    else:
        if hasattr(ctx, "download_quality"):
            setattr(ctx, "download_quality", qual)
        ctx.say(f"Spotify download quality: {qual}", "ok")


def _cmd_format(ctx: Any, arg: str) -> None:
    _exec_spotify_format(ctx, arg.strip())


def _cmd_quality(ctx: Any, arg: str) -> None:
    _exec_spotify_quality(ctx, arg.strip())


def _complete_format(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(_DOWNLOAD_FORMAT_OPTS, cur)
    if len(done) == 1:
        return _complete_prefix_static(_DOWNLOAD_QUALITY_OPTS, cur)
    return []


def _complete_quality(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(_DOWNLOAD_QUALITY_OPTS, cur)
    return []


def _cmd_workers(ctx: Any, arg: str) -> None:
    rest = arg.strip()
    setter = getattr(ctx, "set_spotify_workers", None)
    if not rest:
        if callable(setter):
            setter(None)
        else:
            cur = getattr(ctx, "download_workers", DEFAULT_DOWNLOAD_WORKERS)
            ctx.say(
                f"Spotify download workers: {cur} (1-{MAX_DOWNLOAD_WORKERS})",
                "info",
            )
        return
    toks = rest.split()
    if len(toks) != 1:
        raise ValueError(f"usage: workers [1-{MAX_DOWNLOAD_WORKERS}]")
    try:
        count = int(toks[0])
    except ValueError as exc:
        raise ValueError(
            f"expected integer worker count 1-{MAX_DOWNLOAD_WORKERS}, got {toks[0]}"
        ) from exc
    if count < 1:
        raise ValueError(
            f"download workers must be at least 1 (1-{MAX_DOWNLOAD_WORKERS})"
        )
    clamped = min(MAX_DOWNLOAD_WORKERS, count)
    if callable(setter):
        setter(clamped)
    else:
        if hasattr(ctx, "download_workers"):
            setattr(ctx, "download_workers", clamped)
        ctx.say(f"Spotify download workers: {clamped}", "ok")


def _complete_workers(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(("1", "2", "4", "8", "12", "16", "24", "32"), cur)
    return []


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
    themes, list_themes_fn = _get_themes()
    if not arg:
        ctx.say(f"theme: {ctx.theme_name}  ({', '.join(list_themes_fn())})", "info")
        return
    low = arg.strip().lower()
    if low in ("list", "ls"):
        ctx.say("themes: " + ", ".join(list_themes_fn()), "info")
        return
    if low in ("next", "cycle"):
        ctx.next_theme()
        return
    key = low.replace("_", "-").replace(" ", "-")
    if key in themes:
        ctx.set_theme(key)
        return
    names = list_themes_fn()
    close = _close_matches(key, names, n=3, cutoff=0.45)
    hint = f" — Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(f"unknown theme: {arg}{hint} (available: {', '.join(names)})")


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

_ON_OFF_OPTS: tuple[str, ...] = ("on", "off", "toggle")
_REPEAT_OPTS: tuple[str, ...] = ("off", "all", "one", "toggle")
_VOLUME_OPTS: tuple[str, ...] = ("25%", "50%", "75%", "100%", "150%", "mute", "unmute", "max", "reset")
_SPEED_OPTS: tuple[str, ...] = ("0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x", "normal")
_BALANCE_OPTS: tuple[str, ...] = ("left", "center", "right")
_EQ_SUB_OPTS: tuple[str, ...] = ("presets", "on", "off", "toggle", "reset", "set", "show")
_EQ_BAND_OPTS: tuple[str, ...] = tuple(str(i) for i in range(len(EQ_BAND_LABELS))) + tuple(EQ_BAND_LABELS)
_AB_OPTS: tuple[str, ...] = ("a", "b", "clear")
_QUEUE_OPTS: tuple[str, ...] = ("add", "list", "clear", "rm")
_BM_SUB_OPTS: tuple[str, ...] = ("list", "load", "del", "save")
_FAV_OPTS: tuple[str, ...] = ("list", "filter")
_SORT_DIR_OPTS: tuple[str, ...] = ("asc", "desc")
_FILTER_OPTS: tuple[str, ...] = ("clear",)
_TIMER_OPTS: tuple[str, ...] = ("15m", "30m", "45m", "1h", "1t", "3t", "off", "status")
_TIMER_ACTION_OPTS: tuple[str, ...] = ("pause", "quit")
_VIEW_OPTS: tuple[str, ...] = ("compact", "dashboard", "toggle")
_VIZ_OPTS: tuple[str, ...] = ("bars", "mirror", "peaks", "wave", "off", "next")
_TRACK_OPTS: tuple[str, ...] = ("first", "last")
_SPOTIFY_SUB_OPTS: tuple[str, ...] = (
    "add",
    "replace",
    "dir",
    "download",
    "format",
    "quality",
    "workers",
    "retry",
    "failed",
    "status",
    "cancel",
)
_DOWNLOAD_FORMAT_OPTS: tuple[str, ...] = ("opus", "m4a", "mp3", "flac")
_DOWNLOAD_QUALITY_OPTS: tuple[str, ...] = ("best", "320", "256", "192", "128", "0")
_SPOTIFY_RETRY_OPTS: tuple[str, ...] = ("all", "retryable")
_AUTH_SUB_OPTS: tuple[str, ...] = ("status", "browser", "cookies", "spotify", "clear")
_AUTH_BROWSER_OPTS: tuple[str, ...] = (
    "brave",
    "chrome",
    "chromium",
    "edge",
    "firefox",
    "opera",
    "safari",
    "vivaldi",
    "whale",
    "clear",
)
_AUTH_CLEAR_OPTS: tuple[str, ...] = ("all", "youtube", "browser", "cookies", "spotify")
_WORKER_OPTS: tuple[str, ...] = ("1", "2", "4", "8", "12", "16", "24", "32")


def _complete_on_off(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_ON_OFF_OPTS, cur)


def _complete_repeat(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_REPEAT_OPTS, cur)


def _complete_volume(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_VOLUME_OPTS, cur)


def _complete_speed(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_SPEED_OPTS, cur)


def _complete_balance(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_BALANCE_OPTS, cur)


def _complete_eq(ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        opts = list(_ctx_eq_presets(ctx))
        opts.extend(_EQ_SUB_OPTS)
        return _complete_prefix(opts, cur)
    if len(done) == 1 and done[0].lower() in ("set", "band"):
        return _complete_prefix(_EQ_BAND_OPTS, cur)
    return []


def _complete_ab(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_AB_OPTS, cur)


def _complete_queue(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_QUEUE_OPTS, cur)


def _complete_bookmark(ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(_BM_SUB_OPTS, cur)
    if len(done) == 1 and done[0].lower() in ("load", "goto", "jump", "del", "rm", "delete", "remove"):
        return _complete_prefix(_ctx_bookmarks(ctx), cur)
    return []


def _complete_fav(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_FAV_OPTS, cur)


def _complete_sort(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(_SORT_COMPLETIONS, cur)
    if len(done) == 1:
        return _complete_prefix_static(_SORT_DIR_OPTS, cur)
    return []


def _complete_filter(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_FILTER_OPTS, cur)


def _complete_timer(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(_TIMER_OPTS, cur)
    if len(done) == 1:
        return _complete_prefix_static(_TIMER_ACTION_OPTS, cur)
    return []


def _complete_theme(_ctx: Any, arg: str) -> list[str]:
    global _THEME_COMPLETION_OPTS
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    opts = _THEME_COMPLETION_OPTS
    if opts is None:
        _, list_themes_fn = _get_themes()
        opts = tuple(list_themes_fn()) + ("next", "list")
        _THEME_COMPLETION_OPTS = opts
    return _complete_prefix_static(opts, cur)


def _complete_view(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_VIEW_OPTS, cur)


def _complete_viz(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_VIZ_OPTS, cur)


def _complete_track(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if done:
        return []
    return _complete_prefix_static(_TRACK_OPTS, cur)


def _complete_add_or_export(_ctx: Any, arg: str) -> list[str]:
    _, cur, _ = _split_arg_tokens(arg)
    return _complete_path(cur)


def _complete_auth(_ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(_AUTH_SUB_OPTS, cur)
    sub = done[0].lower()
    if len(done) == 1:
        if sub in ("browser", "yt-browser", "youtube-browser"):
            return _complete_prefix_static(_AUTH_BROWSER_OPTS, cur)
        if sub in ("cookies", "cookie", "file", "yt-cookies"):
            return _complete_path(cur)
        if sub in ("clear", "reset", "logout", "off"):
            return _complete_prefix_static(_AUTH_CLEAR_OPTS, cur)
    return []


def _complete_spotify(ctx: Any, arg: str) -> list[str]:
    done, cur, _ = _split_arg_tokens(arg)
    if not done:
        return _complete_prefix_static(_SPOTIFY_SUB_OPTS, cur)
    sub = done[0].lower()
    if sub in ("auth", "login"):
        sub_arg = arg.lstrip()[len(done[0]) :].lstrip()
        return _complete_auth(ctx, sub_arg)
    if len(done) == 1:
        if sub in ("dir", "music-dir", "library", "path"):
            return _complete_path(cur)
        if sub in ("download", "dl"):
            return _complete_prefix_static(_ON_OFF_OPTS, cur)
        if sub in ("format", "fmt"):
            return _complete_prefix_static(_DOWNLOAD_FORMAT_OPTS, cur)
        if sub in ("quality", "qual", "bitrate"):
            return _complete_prefix_static(_DOWNLOAD_QUALITY_OPTS, cur)
        if sub in ("workers", "jobs", "concurrency"):
            return _complete_prefix_static(_WORKER_OPTS, cur)
        if sub in ("retry", "retry-failed"):
            return _complete_prefix_static(_SPOTIFY_RETRY_OPTS, cur)
    elif len(done) == 2 and sub in ("format", "fmt"):
        return _complete_prefix_static(_DOWNLOAD_QUALITY_OPTS, cur)
    return []


_DEFAULT_SPECS: tuple[CommandSpec, ...] | None = None
_DEFAULT_TEMPLATE: tuple[
    tuple[CommandSpec, ...],
    dict[str, CommandSpec],
    dict[str, CommandSpec],
    tuple[str, ...],
    tuple[str, ...],
] | None = None


def _build_default_template() -> tuple[
    tuple[CommandSpec, ...],
    dict[str, CommandSpec],
    dict[str, CommandSpec],
    tuple[str, ...],
    tuple[str, ...],
]:
    global _DEFAULT_SPECS, _DEFAULT_TEMPLATE
    if _DEFAULT_TEMPLATE is not None:
        return _DEFAULT_TEMPLATE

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
            usage="add [-r] <path|spotify-url...>",
            summary="Add audio file(s), folder, playlist, or Spotify link",
            handler=_cmd_add,
            completer=_complete_add_or_export,
        ),
        CommandSpec(
            name="spotify",
            aliases=("sp", "spot"),
            category="Playlist & Queue",
            usage="spotify [url|add|replace|dir|download|format|quality|workers|auth|retry|failed|status|cancel]",
            summary="Import Spotify track/album/playlist or configure downloader",
            handler=_cmd_spotify,
            completer=_complete_spotify,
        ),
        CommandSpec(
            name="format",
            aliases=("fmt",),
            category="Playlist & Queue",
            usage="format [opus|m4a|mp3|flac] [128|192|256|320|best]",
            summary="Show or set Spotify download audio format (and optional quality)",
            handler=_cmd_format,
            completer=_complete_format,
        ),
        CommandSpec(
            name="quality",
            aliases=("qual",),
            category="Playlist & Queue",
            usage="quality [128|192|256|320|best|0]",
            summary="Show or set Spotify download audio quality/bitrate",
            handler=_cmd_quality,
            completer=_complete_quality,
        ),
        CommandSpec(
            name="auth",
            aliases=(),
            category="Playlist & Queue",
            usage="auth [status|browser <name>|cookies <file>|spotify <id> <secret>|clear]",
            summary="Show or persist YouTube (yt-dlp) & Spotify Web API auth",
            handler=_cmd_auth,
            completer=_complete_auth,
        ),
        CommandSpec(
            name="workers",
            aliases=("jobs",),
            category="Playlist & Queue",
            usage=f"workers [1-{MAX_DOWNLOAD_WORKERS}]",
            summary="Show or set parallel download worker count",
            handler=_cmd_workers,
            completer=_complete_workers,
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

    reg = CommandRegistry()
    for spec in specs:
        reg.register(spec)
    _DEFAULT_SPECS = specs
    _DEFAULT_TEMPLATE = (
        specs,
        reg._primary,
        reg._lookup,
        reg._get_sorted_primary(),
        reg._get_sorted_lookup(),
    )
    return _DEFAULT_TEMPLATE


def create_default_registry() -> CommandRegistry:
    """Create a ``CommandRegistry`` populated with all built-in mp3play commands."""
    specs, primary, lookup, sorted_primary, sorted_lookup = _build_default_template()
    reg = CommandRegistry()
    reg._specs = list(specs)
    reg._primary = primary.copy()
    reg._lookup = lookup.copy()
    reg._specs_tuple = specs
    reg._sorted_primary = sorted_primary
    reg._sorted_lookup = sorted_lookup
    return reg
