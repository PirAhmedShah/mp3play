"""File discovery, playlist I/O, fuzzy search, and thread-safe Playlist management.

Preserves backward compatibility with original ``mp3play`` path collection,
shuffle prefix preservation, cyclic search, and step semantics while adding
M3U/M3U8/PLS import & export, multi-token fuzzy search, Up-Next priority
queueing, gapless playback coordination, sorting, live filtering, and mutation.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import threading
from urllib.parse import unquote, urlparse

try:
    from rapidfuzz import fuzz as _rf_fuzz  # type: ignore[import-not-found]

    HAS_RAPIDFUZZ: bool = True
except ImportError:
    _rf_fuzz = None
    HAS_RAPIDFUZZ = False

from .models import DEFAULT_SUPPORTED_EXTS, RepeatMode, SortKey, Track
from .parsers import GST_SECOND

__all__ = [
    "HAS_RAPIDFUZZ",
    "PLAYLIST_EXTS",
    "collect_paths",
    "load_m3u",
    "load_pls",
    "export_m3u8",
    "export_pls",
    "fuzzy_score",
    "Playlist",
]

PLAYLIST_EXTS: tuple[str, ...] = (".m3u", ".m3u8", ".pls")
_WORD_BOUNDARY_CHARS: frozenset[str] = frozenset(" _-/\\.,;:()[]{}|&+")
_PLS_FILE_RE = re.compile(r"^file(\d+)\s*=\s*(.+)$", re.IGNORECASE)
_MAX_HISTORY_STACK: int = 500


# ---- Path resolution & atomic writing helpers ----------------------------

def _default_warn(msg: str) -> None:
    print(msg, file=sys.stderr)


def _normalize_exts(exts: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in exts:
        ext = str(raw).strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        if ext not in seen:
            seen.add(ext)
            out.append(ext)
    return tuple(out) if out else DEFAULT_SUPPORTED_EXTS


def _resolve_playlist_entry(raw_entry: str, base_dir: str) -> str:
    """Resolve a single playlist path or ``file://`` URI relative to ``base_dir``."""
    entry = raw_entry.strip()
    if not entry:
        return ""
    if entry.lower().startswith("file://"):
        parsed = urlparse(entry)
        entry = unquote(parsed.path)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            entry = f"//{parsed.netloc}{entry}"
    else:
        entry = os.path.expanduser(entry)
    if not os.path.isabs(entry):
        entry = os.path.join(base_dir, entry)
    return os.path.abspath(os.path.normpath(entry))


def _read_text_lines(path: str) -> list[str]:
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")
    return text.splitlines()


def _atomic_write_text(path: str | os.PathLike[str], content: str) -> None:
    target = Path(os.path.abspath(os.fspath(path)))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _sanitize_single_line(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").strip()


def _safe_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


# ---- Playlist file import / export ---------------------------------------

def load_m3u(path: str | os.PathLike[str]) -> list[str]:
    """Parse an ``.m3u`` or ``.m3u8`` playlist file into absolute file paths."""
    abs_pl = os.path.abspath(os.path.expanduser(os.fspath(path)))
    base_dir = os.path.dirname(abs_pl)
    entries: list[str] = []
    for line in _read_text_lines(abs_pl):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        resolved = _resolve_playlist_entry(s, base_dir)
        if resolved:
            entries.append(resolved)
    return entries


def load_pls(path: str | os.PathLike[str]) -> list[str]:
    """Parse a ``.pls`` playlist file into absolute file paths sorted by entry number."""
    abs_pl = os.path.abspath(os.path.expanduser(os.fspath(path)))
    base_dir = os.path.dirname(abs_pl)
    indexed: list[tuple[int, int, str]] = []
    for seq, line in enumerate(_read_text_lines(abs_pl)):
        s = line.strip()
        if not s or s.startswith((";", "#", "[")):
            continue
        m = _PLS_FILE_RE.match(s)
        if not m:
            continue
        idx = int(m.group(1))
        resolved = _resolve_playlist_entry(m.group(2), base_dir)
        if resolved:
            indexed.append((idx, seq, resolved))
    indexed.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in indexed]


def export_m3u8(
    path: str | os.PathLike[str],
    tracks: Sequence[Track],
    relative: bool = False,
) -> int:
    """Export ``tracks`` as an extended UTF-8 ``.m3u8`` playlist; returns track count."""
    abs_out = os.path.abspath(os.path.expanduser(os.fspath(path)))
    out_dir = os.path.dirname(abs_out)
    lines: list[str] = ["#EXTM3U"]
    for tr in tracks:
        dur_sec = (
            int(round(tr.meta.duration_ns / GST_SECOND))
            if tr.meta.duration_ns is not None and tr.meta.duration_ns >= 0
            else -1
        )
        artist = _sanitize_single_line(tr.display_artist)
        title = _sanitize_single_line(tr.display_title)
        info = f"{artist} - {title}" if artist else title
        lines.append(f"#EXTINF:{dur_sec},{info}")
        abs_track = os.path.abspath(tr.path)
        entry_path = os.path.relpath(abs_track, start=out_dir) if relative else abs_track
        lines.append(entry_path)
    _atomic_write_text(abs_out, "\n".join(lines) + "\n")
    return len(tracks)


def export_pls(
    path: str | os.PathLike[str],
    tracks: Sequence[Track],
    relative: bool = False,
) -> int:
    """Export ``tracks`` as a standard PLS v2 playlist; returns track count."""
    abs_out = os.path.abspath(os.path.expanduser(os.fspath(path)))
    out_dir = os.path.dirname(abs_out)
    lines: list[str] = ["[playlist]"]
    for i, tr in enumerate(tracks, start=1):
        abs_track = os.path.abspath(tr.path)
        entry_path = os.path.relpath(abs_track, start=out_dir) if relative else abs_track
        artist = _sanitize_single_line(tr.display_artist)
        title = _sanitize_single_line(tr.display_title)
        label = f"{artist} - {title}" if artist else title
        dur_sec = (
            int(round(tr.meta.duration_ns / GST_SECOND))
            if tr.meta.duration_ns is not None and tr.meta.duration_ns >= 0
            else -1
        )
        lines.append(f"File{i}={entry_path}")
        lines.append(f"Title{i}={label}")
        lines.append(f"Length{i}={dur_sec}")
    lines.append(f"NumberOfEntries={len(tracks)}")
    lines.append("Version=2")
    _atomic_write_text(abs_out, "\n".join(lines) + "\n")
    return len(tracks)


# ---- File discovery ------------------------------------------------------

def collect_paths(
    paths: Sequence[str | os.PathLike[str]] | str | os.PathLike[str],
    recursive: bool = False,
    exts: Sequence[str] = DEFAULT_SUPPORTED_EXTS,
    warn_cb: Callable[[str], None] | None = None,
) -> list[str]:
    """Discover audio files from paths, directories, and M3U/M3U8/PLS playlists.

    Preserves original ``mp3play`` ``collect()`` compatibility:
      - Expands ``~`` via ``os.path.expanduser``
      - Accepts directly specified audio files regardless of extension
      - Automatically parses ``.m3u``, ``.m3u8``, and ``.pls`` playlist files
      - Walks directories in deterministic lexicographical order
      - Invokes ``warn_cb`` (defaulting to stderr) on missing paths
      - Deduplicates while preserving discovery order
    """
    warn = warn_cb if warn_cb is not None else _default_warn
    norm_exts = _normalize_exts(exts)

    if isinstance(paths, (str, os.PathLike)):
        items: list[str | os.PathLike[str]] = [paths]
    else:
        items = list(paths)

    collected: list[str] = []
    seen_files: set[str] = set()
    seen_playlists: set[str] = set()

    def _add_file(abs_file: str) -> None:
        if abs_file not in seen_files:
            seen_files.add(abs_file)
            collected.append(abs_file)

    def _expand_playlist(pl_path: str) -> None:
        if pl_path in seen_playlists:
            return
        seen_playlists.add(pl_path)
        lower = pl_path.lower()
        try:
            entries = load_pls(pl_path) if lower.endswith(".pls") else load_m3u(pl_path)
        except OSError as exc:
            warn(f"mp3play: skipping {pl_path}: {exc}")
            return
        for entry in entries:
            if os.path.isfile(entry):
                elower = entry.lower()
                if elower.endswith(PLAYLIST_EXTS):
                    _expand_playlist(entry)
                else:
                    _add_file(entry)
            else:
                warn(f"mp3play: skipping {entry}: no such file or directory")

    for raw in items:
        p = os.path.expanduser(os.fspath(raw))
        if os.path.isfile(p):
            abs_p = os.path.abspath(p)
            if abs_p.lower().endswith(PLAYLIST_EXTS):
                _expand_playlist(abs_p)
            else:
                _add_file(abs_p)
        elif os.path.isdir(p):
            abs_dir = os.path.abspath(p)
            if recursive:
                def _on_walk_error(exc: OSError) -> None:
                    warn(f"mp3play: skipping {getattr(exc, 'filename', p) or p}: {exc}")

                for root, dirs, names in os.walk(abs_dir, onerror=_on_walk_error):
                    dirs.sort()
                    for name in sorted(names):
                        if name.lower().endswith(norm_exts):
                            full = os.path.join(root, name)
                            if os.path.isfile(full):
                                _add_file(os.path.abspath(full))
            else:
                try:
                    names = sorted(os.listdir(abs_dir))
                except OSError as exc:
                    warn(f"mp3play: skipping {p}: {exc}")
                    continue
                for name in names:
                    if name.lower().endswith(norm_exts):
                        full = os.path.join(abs_dir, name)
                        if os.path.isfile(full):
                            _add_file(os.path.abspath(full))
        else:
            warn(f"mp3play: skipping {p}: no such file or directory")

    return collected


# ---- Fuzzy scoring -------------------------------------------------------

def _is_word_boundary(text: str, index: int) -> bool:
    return index == 0 or text[index - 1] in _WORD_BOUNDARY_CHARS


def _subsequence_score(tok: str, text: str) -> tuple[float, int]:
    """Score an ordered subsequence match of ``tok`` in ``text``; returns ``(score, first_pos)``."""
    tlen = len(tok)
    slen = len(text)
    if tlen > slen:
        return (0.0, -1)

    # Try matching starting from every occurrence of tok[0] (preferring word boundaries)
    best_score = 0.0
    best_start = -1
    start_search = 0
    attempts = 0
    while attempts < 16:
        first = text.find(tok[0], start_search)
        if first < 0:
            break
        start_search = first + 1
        attempts += 1

        positions = [first]
        cur = first + 1
        matched = True
        for ch in tok[1:]:
            nxt = text.find(ch, cur)
            if nxt < 0:
                matched = False
                break
            positions.append(nxt)
            cur = nxt + 1
        if not matched:
            if attempts == 1:
                return (0.0, -1)
            break

        span = positions[-1] - positions[0] + 1
        consecutive = sum(1 for a, b in zip(positions, positions[1:]) if b == a + 1)
        boundaries = sum(1 for pos in positions if _is_word_boundary(text, pos))

        tightness = tlen / span  # 1.0 when contiguous
        coverage = tlen / slen
        run_ratio = consecutive / max(1, tlen - 1) if tlen > 1 else 0.0
        boundary_ratio = boundaries / tlen
        early_bonus = max(0.0, 1.0 - (positions[0] / max(1, slen)))

        score = (
            26.0
            + 20.0 * tightness
            + 12.0 * run_ratio
            + 10.0 * boundary_ratio
            + 4.0 * coverage
            + 3.0 * early_bonus
        )
        if score > best_score:
            best_score = score
            best_start = first

    return (min(71.0, best_score), best_start)


def _score_single_token(tok: str, text: str) -> tuple[float, int]:
    """Score a single lowercase token against lowercase ``text``."""
    tlen = len(tok)
    slen = len(text)
    if tlen == 0 or slen == 0:
        return (0.0, -1)

    if tok == text:
        return (100.0, 0)

    coverage = tlen / slen
    if text.startswith(tok):
        return (min(99.0, 92.0 + 7.0 * coverage), 0)

    # Check for word-boundary exact substring match first
    best_sub = text.find(tok)
    if best_sub >= 0:
        wb_pos = -1
        scan = best_sub
        while scan >= 0:
            if _is_word_boundary(text, scan):
                wb_pos = scan
                break
            scan = text.find(tok, scan + 1)
        if wb_pos >= 0:
            early = max(0.0, 1.0 - wb_pos / max(1, slen))
            return (min(91.5, 84.0 + 5.0 * coverage + 2.5 * early), wb_pos)
        early = max(0.0, 1.0 - best_sub / max(1, slen))
        return (min(83.5, 73.0 + 6.5 * coverage + 4.0 * early), best_sub)

    # Subsequence match
    sub_score, sub_pos = _subsequence_score(tok, text)
    if sub_score > 0.0:
        return (sub_score, sub_pos)

    # Optional typo tolerance via rapidfuzz if installed
    if HAS_RAPIDFUZZ and _rf_fuzz is not None and tlen >= 3:
        rf = float(_rf_fuzz.partial_ratio(tok, text))
        if rf >= 75.0:
            return (min(45.0, (rf - 60.0) * 1.1), 0)

    return (0.0, -1)


def fuzzy_score(query: str, text: str) -> float:
    """Compute a fuzzy match score in ``[0.0, 100.0]`` for ``query`` against ``text``.

    Case-insensitive, multi-token, and subsequence-aware: rewards exact matches,
    prefix matches, word-boundary matches, consecutive runs, and ordered token
    positions. Returns ``0.0`` when no match is found.
    """
    q = query.strip().lower()
    t = text.strip().lower()
    if not q or not t:
        return 0.0
    if q == t:
        return 100.0

    tokens = q.split()
    if len(tokens) == 1:
        score, _ = _score_single_token(tokens[0], t)
        return round(max(0.0, min(100.0, score)), 3)

    # Multi-token query: also check full phrase directly
    full_score, _ = _score_single_token(q, t)

    tok_scores: list[float] = []
    positions: list[int] = []
    for tok in tokens:
        sc, pos = _score_single_token(tok, t)
        if sc <= 0.0:
            return 0.0
        tok_scores.append(sc)
        positions.append(pos)

    avg = sum(tok_scores) / len(tok_scores)
    # Small order bonus when tokens appear in ascending order
    in_order = all(a <= b for a, b in zip(positions, positions[1:]))
    combined = avg + (2.0 if in_order else -2.0)
    if full_score > combined:
        combined = full_score
    return round(max(0.0, min(99.5, combined)), 3)


# ---- Playlist class ------------------------------------------------------

def _track_from_item(item: Track | str | os.PathLike[str]) -> Track:
    if isinstance(item, Track):
        return item
    return Track(path=os.path.abspath(os.path.expanduser(os.fspath(item))))


def _track_search_score(query: str, track: Track) -> float:
    """Score a track across title, artist, album, filename, and combined label."""
    best = 0.0
    fields = (
        (track.meta.title, 1.0),
        (track.meta.artist, 0.98),
        (track.meta.album, 0.94),
        (track.meta.album_artist, 0.92),
        (track.filename, 0.96),
    )
    for text, weight in fields:
        if text:
            sc = fuzzy_score(query, text) * weight
            if sc > best:
                best = sc
    combined = " ".join(
        part
        for part in (
            track.meta.artist,
            track.meta.title,
            track.meta.album,
            track.filename,
        )
        if part
    )
    if combined:
        sc = fuzzy_score(query, combined) * 0.95
        if sc > best:
            best = sc
    return round(best, 3)


def _track_exact_match(needle_lower: str, track: Track) -> bool:
    return (
        needle_lower in track.filename.lower()
        or needle_lower in track.meta.title.lower()
        or needle_lower in track.meta.artist.lower()
        or needle_lower in track.meta.album.lower()
        or needle_lower in track.meta.album_artist.lower()
    )


class Playlist:
    """Thread-safe playlist manager with Up-Next queue, gapless peeking, search, sort, and filtering."""

    def __init__(
        self,
        tracks: Sequence[Track | str | os.PathLike[str]] = (),
        *,
        shuffle: bool = False,
        repeat: RepeatMode | bool = RepeatMode.OFF,
        seed: int | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._rng = random.Random(seed) if seed is not None else None

        self.tracks: list[Track] = [_track_from_item(t) for t in tracks]
        self.order: list[int] = list(range(len(self.tracks)))
        self.pos: int = 0
        self.shuffle: bool = bool(shuffle)
        if isinstance(repeat, bool):
            self.repeat: RepeatMode = RepeatMode.ALL if repeat else RepeatMode.OFF
        elif isinstance(repeat, RepeatMode):
            self.repeat = repeat
        else:
            self.repeat = RepeatMode(str(repeat).strip().lower())

        self.queue: deque[int] = deque()
        self.history_stack: list[int] = []
        self.filter_query: str = ""
        self.unfiltered_order: list[int] | None = None

        # Used only if a queued track played while excluded by an active filter
        self._override_track_idx: int | None = None

        if self.shuffle and len(self.order) > 1:
            self._shuffle_list(self.order)

    def _shuffle_list(self, seq: list[int]) -> None:
        if self._rng is not None:
            self._rng.shuffle(seq)
        else:
            random.shuffle(seq)

    def _push_history(self, order_pos: int) -> None:
        if not self.order or not (0 <= order_pos < len(self.order)):
            return
        self.history_stack.append(order_pos)
        if len(self.history_stack) > _MAX_HISTORY_STACK:
            del self.history_stack[: len(self.history_stack) - _MAX_HISTORY_STACK]

    def _current_track_idx_locked(self) -> int | None:
        if self._override_track_idx is not None and 0 <= self._override_track_idx < len(self.tracks):
            return self._override_track_idx
        if not self.order or not (0 <= self.pos < len(self.order)):
            return None
        return self.order[self.pos]

    # ---- Basic state properties -------------------------------------------

    @property
    def current_index(self) -> int:
        with self._lock:
            return self.pos

    @property
    def total(self) -> int:
        with self._lock:
            return len(self.order)

    @property
    def total_all(self) -> int:
        with self._lock:
            return len(self.tracks)

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return len(self.order) == 0

    @property
    def is_filtered(self) -> bool:
        with self._lock:
            return self.unfiltered_order is not None

    @property
    def queue_len(self) -> int:
        with self._lock:
            return len(self.queue)

    def __len__(self) -> int:
        return self.total

    def current(self) -> Track | None:
        """Return the currently active ``Track``, or ``None`` if the playlist is empty."""
        with self._lock:
            tidx = self._current_track_idx_locked()
            return self.tracks[tidx] if tidx is not None else None

    # ---- Core playback navigation & gapless support -----------------------

    def peek_next(self) -> Track | None:
        """Peek at the next track without mutating playback position (thread-safe).

        Priority: Up-Next ``queue`` -> ``RepeatMode.ONE`` -> ``pos + 1`` ->
        ``RepeatMode.ALL`` wrap to ``0`` -> ``None``.
        """
        with self._lock:
            while self.queue and not (0 <= self.queue[0] < len(self.tracks)):
                self.queue.popleft()
            if self.queue:
                return self.tracks[self.queue[0]]
            if self.repeat is RepeatMode.ONE:
                cur = self.current()
                if cur is not None:
                    return cur
            if not self.order:
                return None
            if self.pos + 1 < len(self.order):
                return self.tracks[self.order[self.pos + 1]]
            if self.repeat is RepeatMode.ALL:
                return self.tracks[self.order[0]]
            return None

    def peek_next_track(self) -> Track | None:
        """Thread-safe alias for ``peek_next()`` intended for GStreamer ``about-to-finish``."""
        return self.peek_next()

    def advance(self) -> Track | None:
        """Advance playback to the next track (thread-safe).

        Pops from ``queue`` if non-empty; on ``RepeatMode.ONE`` returns current;
        else advances ``pos``; wraps to ``0`` on ``RepeatMode.ALL`` (reshuffling
        if ``shuffle=True``); returns ``None`` at end with ``RepeatMode.OFF``.
        """
        with self._lock:
            while self.queue:
                track_idx = self.queue.popleft()
                if not (0 <= track_idx < len(self.tracks)):
                    continue
                if self.order:
                    self._push_history(self.pos)
                if track_idx in self.order:
                    self.pos = self.order.index(track_idx)
                    self._override_track_idx = None
                else:
                    self._override_track_idx = track_idx
                return self.tracks[track_idx]

            if self.repeat is RepeatMode.ONE:
                cur = self.current()
                if cur is not None:
                    return cur

            if not self.order:
                return None

            if self.pos + 1 < len(self.order):
                self._push_history(self.pos)
                self._override_track_idx = None
                self.pos += 1
                return self.tracks[self.order[self.pos]]

            if self.repeat is RepeatMode.ALL:
                self._push_history(self.pos)
                self._override_track_idx = None
                if self.shuffle and len(self.order) > 1:
                    self._shuffle_list(self.order)
                self.pos = 0
                return self.tracks[self.order[0]]

            return None

    def commit_gapless_advance(self, expected_path: str | None = None) -> Track | None:
        """Commit a previously peeked gapless transition (thread-safe).

        When ``expected_path`` is supplied, verifies alignment with the track
        preloaded on ``about-to-finish`` (preserving preloaded track even across
        shuffle wrap or mid-song mutations).
        """
        with self._lock:
            if expected_path is None:
                return self.advance()

            norm_expected = os.path.abspath(expected_path)
            peeked = self.peek_next()

            # Normal fast path: preloaded track still matches next-in-line
            if peeked is not None and os.path.abspath(peeked.path) == norm_expected:
                # If wrapping with shuffle=True, advance() reshuffles; pin expected at index 0
                will_wrap_shuffle = (
                    not self.queue
                    and self.repeat is RepeatMode.ALL
                    and self.shuffle
                    and self.pos + 1 >= len(self.order)
                    and len(self.order) > 1
                )
                advanced = self.advance()
                if will_wrap_shuffle and advanced is not None and os.path.abspath(advanced.path) != norm_expected:
                    for i, tidx in enumerate(self.order):
                        if os.path.abspath(self.tracks[tidx].path) == norm_expected:
                            self.order[0], self.order[i] = self.order[i], self.order[0]
                            self.pos = 0
                            return self.tracks[self.order[0]]
                return advanced

            # Fallback: user mutated order/queue while track was preloaded -> sync pos to expected_path
            for order_i, tidx in enumerate(self.order):
                if os.path.abspath(self.tracks[tidx].path) == norm_expected:
                    if order_i != self.pos:
                        self._push_history(self.pos)
                    self._override_track_idx = None
                    self.pos = order_i
                    return self.tracks[tidx]
            return self.advance()

    def step(self, direction: int, count: int = 1) -> tuple[int, Track | None]:
        """Move ``count`` tracks forward (``direction >= 0``) or backward (``direction < 0``).

        Matches original ``mp3play`` ``next [n]`` / ``prev [n]`` semantics: clamps
        to ``[0, len-1]``, wrapping to ``0`` on forward past end when repeat is
        ``ALL`` or ``ONE``.
        """
        with self._lock:
            if not self.order:
                return (0, None)
            if direction == 0:
                return (self.pos, self.current())
            cnt = max(1, int(count))
            sign = 1 if direction > 0 else -1
            target = self.pos + sign * cnt
            if target < 0:
                target = 0
            if target >= len(self.order):
                target = 0 if self.repeat is not RepeatMode.OFF else len(self.order) - 1
            if target != self.pos or self._override_track_idx is not None:
                self._push_history(self.pos)
                self._override_track_idx = None
                self.pos = target
            return (self.pos, self.tracks[self.order[self.pos]])

    def prev_index(self) -> int | None:
        """Return the 0-based order index of the previous track, or ``None`` if at start."""
        with self._lock:
            if not self.order:
                return None
            if self.pos > 0:
                return self.pos - 1
            if self.repeat is RepeatMode.ALL and len(self.order) > 1:
                return len(self.order) - 1
            return None

    def pop_history(self) -> int | None:
        """Pop the most recent valid position from ``history_stack``."""
        with self._lock:
            while self.history_stack:
                idx = self.history_stack.pop()
                if 0 <= idx < len(self.order) and idx != self.pos:
                    return idx
            return None

    def jump(self, index_0based: int) -> Track:
        """Jump directly to 0-based ``index_0based`` in ``self.order``."""
        with self._lock:
            if not self.order:
                raise IndexError("playlist is empty")
            idx = int(index_0based)
            if not (0 <= idx < len(self.order)):
                raise IndexError(f"track index {idx} out of range (0..{len(self.order) - 1})")
            if idx != self.pos:
                self._push_history(self.pos)
            self._override_track_idx = None
            self.pos = idx
            return self.tracks[self.order[self.pos]]

    # ---- Shuffle & Repeat -------------------------------------------------

    def set_shuffle(self, value: bool | None = None) -> bool:
        """Enable, disable, or toggle shuffle while preserving ``order[:pos+1]``."""
        with self._lock:
            self.shuffle = (not self.shuffle) if value is None else bool(value)
            if self.order:
                prefix = self.order[: self.pos + 1]
                rest = list(self.order[self.pos + 1 :])
                if self.shuffle:
                    self._shuffle_list(rest)
                else:
                    rest.sort()
                self.order = prefix + rest

            if self.unfiltered_order is not None and self.unfiltered_order:
                cur_tidx = self._current_track_idx_locked()
                if cur_tidx is not None and cur_tidx in self.unfiltered_order:
                    u_pos = self.unfiltered_order.index(cur_tidx)
                    u_prefix = self.unfiltered_order[: u_pos + 1]
                    u_rest = list(self.unfiltered_order[u_pos + 1 :])
                else:
                    u_prefix = []
                    u_rest = list(self.unfiltered_order)
                if self.shuffle:
                    self._shuffle_list(u_rest)
                else:
                    u_rest.sort()
                self.unfiltered_order = u_prefix + u_rest

            return self.shuffle

    def set_repeat(self, mode: RepeatMode | bool | str | None = None) -> RepeatMode:
        """Set or cycle repeat mode (``OFF -> ALL -> ONE -> OFF``)."""
        with self._lock:
            if mode is None:
                self.repeat = self.repeat.next_mode()
            elif isinstance(mode, bool):
                self.repeat = RepeatMode.ALL if mode else RepeatMode.OFF
            elif isinstance(mode, RepeatMode):
                self.repeat = mode
            elif isinstance(mode, str):
                self.repeat = RepeatMode(mode.strip().lower())
            else:
                raise TypeError(f"unsupported repeat mode: {mode!r}")
            return self.repeat

    # ---- Up-Next priority queue -------------------------------------------

    def _resolve_track_index_locked(
        self,
        target: int | Track,
        *,
        by_track_index: bool = False,
    ) -> int:
        if isinstance(target, Track):
            for i, tr in enumerate(self.tracks):
                if tr is target or tr.path == target.path:
                    return i
            raise ValueError(f"track not found in playlist: {target.path}")
        idx = int(target)
        if by_track_index:
            if not self.tracks:
                raise IndexError("playlist is empty")
            if not (0 <= idx < len(self.tracks)):
                raise IndexError(f"track index {idx} out of range (0..{len(self.tracks) - 1})")
            return idx
        if not self.order:
            raise IndexError("playlist is empty")
        if not (0 <= idx < len(self.order)):
            raise IndexError(f"order index {idx} out of range (0..{len(self.order) - 1})")
        return self.order[idx]

    def enqueue(
        self,
        order_pos_or_track_idx: int | Track,
        *,
        by_track_index: bool = False,
    ) -> Track:
        """Append a track to the back of the priority Up-Next queue."""
        with self._lock:
            tidx = self._resolve_track_index_locked(
                order_pos_or_track_idx, by_track_index=by_track_index
            )
            self.queue.append(tidx)
            return self.tracks[tidx]

    def enqueue_next(
        self,
        order_pos_or_track_idx: int | Track,
        *,
        by_track_index: bool = False,
    ) -> Track:
        """Insert a track at the front of the priority Up-Next queue (plays immediately next)."""
        with self._lock:
            tidx = self._resolve_track_index_locked(
                order_pos_or_track_idx, by_track_index=by_track_index
            )
            self.queue.appendleft(tidx)
            return self.tracks[tidx]

    def dequeue(self, queue_pos: int) -> Track:
        """Remove and return the track at ``queue_pos`` in the Up-Next queue."""
        with self._lock:
            if not self.queue:
                raise IndexError("queue is empty")
            idx = int(queue_pos)
            if not (0 <= idx < len(self.queue)):
                raise IndexError(f"queue index {idx} out of range (0..{len(self.queue) - 1})")
            q_list = list(self.queue)
            tidx = q_list.pop(idx)
            self.queue = deque(q_list)
            return self.tracks[tidx]

    def clear_queue(self) -> int:
        """Clear the Up-Next queue and return how many entries were removed."""
        with self._lock:
            n = len(self.queue)
            self.queue.clear()
            return n

    def queued_tracks(self) -> list[Track]:
        """Return a snapshot list of tracks currently in the Up-Next queue."""
        with self._lock:
            return [self.tracks[i] for i in self.queue if 0 <= i < len(self.tracks)]

    # ---- Search, Filter, Sort ---------------------------------------------

    def search_next(self, query: str, start_after_current: bool = True) -> int | None:
        """Cyclic substring search over filename/title/artist/album with fuzzy fallback.

        Returns the matching 0-based index in ``self.order``, or ``None``.
        """
        with self._lock:
            q = query.strip()
            if not q or not self.order:
                return None
            needle = q.lower()
            n = len(self.order)
            start = (self.pos + 1) % n if start_after_current else self.pos

            # Pass 1: exact backward-compatible cyclic substring search
            for offset in range(n):
                idx = (start + offset) % n
                tr = self.tracks[self.order[idx]]
                if _track_exact_match(needle, tr):
                    return idx

            # Pass 2: fuzzy fallback picking best score (ties broken by cyclic order)
            best_idx: int | None = None
            best_score = 0.0
            for offset in range(n):
                idx = (start + offset) % n
                tr = self.tracks[self.order[idx]]
                sc = _track_search_score(q, tr)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
            return best_idx

    def search_all(self, query: str, limit: int = 50) -> list[tuple[int, Track, float]]:
        """Return ranked fuzzy search matches as ``[(order_idx, track, score), ...]``."""
        with self._lock:
            q = query.strip()
            if not q or not self.order or limit <= 0:
                return []
            scored: list[tuple[int, Track, float]] = []
            for order_idx, tidx in enumerate(self.order):
                tr = self.tracks[tidx]
                sc = _track_search_score(q, tr)
                if sc > 0.0:
                    scored.append((order_idx, tr, sc))
            scored.sort(key=lambda item: (-item[2], item[0]))
            return scored[: int(limit)]

    def _sort_key_fn(self, key: SortKey) -> Callable[[int], object]:
        tracks = self.tracks
        if key is SortKey.NAME:
            return lambda tidx: tracks[tidx].filename.lower()
        if key is SortKey.TITLE:
            return lambda tidx: (
                tracks[tidx].display_title.lower(),
                tracks[tidx].filename.lower(),
            )
        if key is SortKey.ARTIST:
            return lambda tidx: (
                tracks[tidx].display_artist.lower(),
                tracks[tidx].meta.album.lower(),
                tracks[tidx].meta.disc_number or 0,
                tracks[tidx].meta.track_number or 0,
                tracks[tidx].display_title.lower(),
            )
        if key is SortKey.ALBUM:
            return lambda tidx: (
                tracks[tidx].meta.album.lower(),
                tracks[tidx].meta.disc_number or 0,
                tracks[tidx].meta.track_number or 0,
                tracks[tidx].display_title.lower(),
            )
        if key is SortKey.DURATION:
            return lambda tidx: (
                tracks[tidx].meta.duration_ns if tracks[tidx].meta.duration_ns is not None else -1,
                tracks[tidx].filename.lower(),
            )
        if key is SortKey.TRACK_NUM:
            return lambda tidx: (
                tracks[tidx].meta.disc_number or 0,
                tracks[tidx].meta.track_number if tracks[tidx].meta.track_number is not None else 10**9,
                tracks[tidx].filename.lower(),
            )
        if key is SortKey.YEAR:
            return lambda tidx: (
                tracks[tidx].meta.year,
                tracks[tidx].meta.album.lower(),
                tracks[tidx].meta.track_number or 0,
                tracks[tidx].filename.lower(),
            )
        if key is SortKey.PATH:
            return lambda tidx: tracks[tidx].path.lower()
        if key is SortKey.MODIFIED:
            return lambda tidx: (
                tracks[tidx].meta.mtime if tracks[tidx].meta.mtime > 0.0 else _safe_mtime(tracks[tidx].path),
                tracks[tidx].filename.lower(),
            )
        raise ValueError(f"unsupported sort key: {key!r}")

    def sort(self, key: SortKey, reverse: bool = False) -> None:
        """Sort the playlist by ``key`` while keeping ``pos`` on the currently playing track."""
        with self._lock:
            cur_tidx = self.order[self.pos] if self.order and 0 <= self.pos < len(self.order) else None
            if key is SortKey.RANDOM:
                if len(self.order) > 1:
                    self._shuffle_list(self.order)
                if self.unfiltered_order is not None and len(self.unfiltered_order) > 1:
                    self._shuffle_list(self.unfiltered_order)
            else:
                kfn = self._sort_key_fn(key)
                if len(self.order) > 1:
                    self.order.sort(key=kfn, reverse=bool(reverse))
                if self.unfiltered_order is not None and len(self.unfiltered_order) > 1:
                    self.unfiltered_order.sort(key=kfn, reverse=bool(reverse))
            if cur_tidx is not None and cur_tidx in self.order:
                self.pos = self.order.index(cur_tidx)

    def apply_filter(self, query: str) -> int:
        """Filter the visible playlist by ``query``; returns matching track count."""
        with self._lock:
            q = query.strip()
            if not q:
                return self.clear_filter()

            cur_tidx = self._current_track_idx_locked()
            if self.unfiltered_order is None:
                self.unfiltered_order = list(self.order)
            base = self.unfiltered_order

            needle = q.lower()
            filtered = [
                tidx
                for tidx in base
                if _track_exact_match(needle, self.tracks[tidx])
                or _track_search_score(q, self.tracks[tidx]) > 0.0
            ]
            self.filter_query = q
            self.order = filtered
            if cur_tidx is not None and cur_tidx in self.order:
                self.pos = self.order.index(cur_tidx)
                self._override_track_idx = None
            else:
                self.pos = 0
                self._override_track_idx = None
            return len(self.order)

    def filter_favorites(self) -> int:
        """Filter the visible playlist to favorite tracks only; returns matching count."""
        with self._lock:
            cur_tidx = self._current_track_idx_locked()
            if self.unfiltered_order is None:
                self.unfiltered_order = list(self.order)
            base = self.unfiltered_order

            self.filter_query = ":favorites"
            self.order = [tidx for tidx in base if self.tracks[tidx].favorite]
            if cur_tidx is not None and cur_tidx in self.order:
                self.pos = self.order.index(cur_tidx)
                self._override_track_idx = None
            else:
                self.pos = 0
                self._override_track_idx = None
            return len(self.order)

    def clear_filter(self) -> int:
        """Restore the full unfiltered playlist while preserving the current track."""
        with self._lock:
            if self.unfiltered_order is None:
                self.filter_query = ""
                return len(self.order)
            cur_tidx = self._current_track_idx_locked()
            self.order = self.unfiltered_order
            self.unfiltered_order = None
            self.filter_query = ""
            if cur_tidx is not None and cur_tidx in self.order:
                self.pos = self.order.index(cur_tidx)
                self._override_track_idx = None
            else:
                self.pos = min(self.pos, max(0, len(self.order) - 1))
                self._override_track_idx = None
            return len(self.order)

    # ---- Live mutation ----------------------------------------------------

    def add_tracks(self, new_tracks: Sequence[Track]) -> list[Track]:
        """Append ``Track`` objects live to the playlist."""
        with self._lock:
            added: list[Track] = []
            for tr in new_tracks:
                tidx = len(self.tracks)
                self.tracks.append(tr)
                added.append(tr)
                if self.unfiltered_order is not None:
                    self.unfiltered_order.append(tidx)
                    if self.filter_query == ":favorites":
                        if tr.favorite:
                            self.order.append(tidx)
                    elif self.filter_query:
                        q = self.filter_query
                        if _track_exact_match(q.lower(), tr) or _track_search_score(q, tr) > 0.0:
                            self.order.append(tidx)
                    else:
                        self.order.append(tidx)
                else:
                    self.order.append(tidx)
            return added

    def replace_tracks(self, new_tracks: Sequence[Track]) -> list[Track]:
        """Replace the entire playlist with ``new_tracks`` in the given order.

        Clears filter/queue/history and disables shuffle so provider playlist
        order is preserved from the first track.
        """
        with self._lock:
            self.tracks = list(new_tracks)
            self.order = list(range(len(self.tracks)))
            self.unfiltered_order = None
            self.filter_query = ""
            self.queue = deque()
            self._override_track_idx = None
            self.pos = 0
            self.history_stack.clear()
            self.shuffle = False
            return list(self.tracks)

    def add_paths(
        self,
        paths: Sequence[str | os.PathLike[str]] | str | os.PathLike[str],
        recursive: bool = False,
        *,
        exts: Sequence[str] = DEFAULT_SUPPORTED_EXTS,
        warn_cb: Callable[[str], None] | None = None,
    ) -> list[Track]:
        """Discover paths and append them live as ``Track`` objects."""
        discovered = collect_paths(paths, recursive=recursive, exts=exts, warn_cb=warn_cb)
        if not discovered:
            return []
        return self.add_tracks([Track(path=p) for p in discovered])

    def remove_at(self, order_idx: int) -> Track:
        """Remove and return the track at 0-based ``order_idx``, maintaining all indices."""
        with self._lock:
            if not self.order:
                raise IndexError("playlist is empty")
            idx = int(order_idx)
            if not (0 <= idx < len(self.order)):
                raise IndexError(f"order index {idx} out of range (0..{len(self.order) - 1})")

            tidx = self.order.pop(idx)
            removed = self.tracks.pop(tidx)

            # Re-index remaining track pointers across order, unfiltered_order, queue, override
            self.order = [i - 1 if i > tidx else i for i in self.order]
            if self.unfiltered_order is not None:
                self.unfiltered_order = [
                    i - 1 if i > tidx else i for i in self.unfiltered_order if i != tidx
                ]
            self.queue = deque(i - 1 if i > tidx else i for i in self.queue if i != tidx)

            if self._override_track_idx is not None:
                if self._override_track_idx == tidx:
                    self._override_track_idx = None
                elif self._override_track_idx > tidx:
                    self._override_track_idx -= 1

            # Adjust current position
            if not self.order:
                self.pos = 0
            elif idx < self.pos:
                self.pos -= 1
            elif idx == self.pos:
                self.pos = min(self.pos, len(self.order) - 1)

            # Adjust history stack positions
            new_hist: list[int] = []
            for h in self.history_stack:
                if h == idx:
                    continue
                nh = h - 1 if h > idx else h
                if 0 <= nh < len(self.order):
                    new_hist.append(nh)
            self.history_stack = new_hist

            return removed

    def move(self, from_idx: int, to_idx: int) -> None:
        """Reorder a track from ``from_idx`` to ``to_idx`` in ``self.order``, preserving current track."""
        with self._lock:
            n = len(self.order)
            if n == 0:
                raise IndexError("playlist is empty")
            src = int(from_idx)
            dst = int(to_idx)
            if not (0 <= src < n):
                raise IndexError(f"from_idx {src} out of range (0..{n - 1})")
            if not (0 <= dst < n):
                raise IndexError(f"to_idx {dst} out of range (0..{n - 1})")
            if src == dst:
                return
            cur_tidx = self.order[self.pos]
            item = self.order.pop(src)
            self.order.insert(dst, item)
            self.pos = self.order.index(cur_tidx)

    def deduplicate(self) -> int:
        """Remove duplicate tracks (by normalized absolute path), preserving first occurrence.

        Returns the number of duplicate tracks removed.
        """
        with self._lock:
            if len(self.tracks) <= 1:
                return 0

            cur_track = self.current()
            cur_norm = (
                os.path.abspath(os.path.expanduser(cur_track.path))
                if cur_track is not None
                else None
            )

            base_order = self.unfiltered_order if self.unfiltered_order is not None else self.order
            seen_paths: dict[str, int] = {}  # norm_path -> new_tidx
            old_to_new: dict[int, int] = {}
            new_tracks: list[Track] = []

            # Iterate in base play order first, then any stray track indices
            base_set = set(base_order)
            visit_order = list(base_order) + [
                i for i in range(len(self.tracks)) if i not in base_set
            ]
            for old_i in visit_order:
                if old_i in old_to_new:
                    continue
                tr = self.tracks[old_i]
                norm = os.path.abspath(os.path.expanduser(tr.path))
                if norm in seen_paths:
                    old_to_new[old_i] = seen_paths[norm]
                else:
                    new_i = len(new_tracks)
                    seen_paths[norm] = new_i
                    old_to_new[old_i] = new_i
                    new_tracks.append(tr)

            removed_count = len(self.tracks) - len(new_tracks)
            if removed_count == 0:
                return 0

            def _remap_unique(seq: list[int]) -> list[int]:
                seen_new: set[int] = set()
                out: list[int] = []
                for idx in seq:
                    ni = old_to_new.get(idx)
                    if ni is not None and ni not in seen_new:
                        seen_new.add(ni)
                        out.append(ni)
                return out

            self.tracks = new_tracks
            self.order = _remap_unique(self.order)
            if self.unfiltered_order is not None:
                self.unfiltered_order = _remap_unique(self.unfiltered_order)

            self.queue = deque(old_to_new[i] for i in self.queue if i in old_to_new)

            if self._override_track_idx is not None:
                self._override_track_idx = old_to_new.get(self._override_track_idx)

            if cur_norm is not None and cur_norm in seen_paths:
                canon_tidx = seen_paths[cur_norm]
                if canon_tidx in self.order:
                    self.pos = self.order.index(canon_tidx)
                else:
                    self.pos = min(self.pos, max(0, len(self.order) - 1))
            else:
                self.pos = min(self.pos, max(0, len(self.order) - 1))

            self.history_stack = [h for h in self.history_stack if 0 <= h < len(self.order)]
            return removed_count

    # ---- UI Windowing -----------------------------------------------------

    def get_window(self, start: int, count: int) -> list[tuple[int, Track, bool]]:
        """Return ``[(order_idx, track, is_queued), ...]`` for UI list rendering."""
        with self._lock:
            if count <= 0 or not self.order:
                return []
            s = max(0, int(start))
            e = min(len(self.order), s + int(count))
            if s >= e:
                return []
            queued_set = set(self.queue)
            return [
                (i, self.tracks[self.order[i]], self.order[i] in queued_set)
                for i in range(s, e)
            ]
