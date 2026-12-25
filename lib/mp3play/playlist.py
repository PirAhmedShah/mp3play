"""File discovery, playlist I/O, fuzzy search, and thread-safe Playlist management.

Preserves backward compatibility with original ``mp3play`` path collection,
shuffle prefix preservation, cyclic search, and step semantics while adding
M3U/M3U8/PLS import & export, multi-token fuzzy search, Up-Next priority
queueing, gapless playback coordination, sorting, live filtering, and mutation.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence
import heapq
import os
import random
import re
import sys
import threading
from typing import Any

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
_IS_POSIX: bool = os.name == "posix"
_CHAR_BIT: dict[str, int] = {chr(i): 1 << i for i in range(128)}


# ---- Path resolution & atomic writing helpers ----------------------------

def _fast_abspath(path: str) -> str:
    if (
        _IS_POSIX
        and path
        and path[0] == "/"
        and "//" not in path
        and "/." not in path
        and (len(path) == 1 or path[-1] != "/")
    ):
        return path
    return os.path.abspath(path)


def _fast_abspath_expanduser(path: str | os.PathLike[str]) -> str:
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
    return os.path.abspath(os.path.expanduser(raw))


def _fast_basename(path: str) -> str:
    if _IS_POSIX:
        idx = path.rfind("/")
        return path[idx + 1 :] if idx >= 0 else path
    return os.path.basename(path)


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
    c0 = entry[0]
    if (c0 == "f" or c0 == "F") and entry[:7].lower() == "file://":
        from urllib.parse import unquote, urlparse

        parsed = urlparse(entry)
        entry = unquote(parsed.path)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            entry = f"//{parsed.netloc}{entry}"
        c0 = entry[0] if entry else ""
    elif c0 == "~":
        entry = os.path.expanduser(entry)
        c0 = entry[0] if entry else ""

    if _IS_POSIX and entry:
        if c0 == "/":
            if "//" not in entry and "/." not in entry and (len(entry) == 1 or entry[-1] != "/"):
                return entry
            return os.path.abspath(os.path.normpath(entry))
        if (
            base_dir
            and base_dir[0] == "/"
            and c0 != "."
            and "//" not in entry
            and "/." not in entry
            and entry[-1] != "/"
            and "//" not in base_dir
            and "/." not in base_dir
        ):
            return f"/{entry}" if base_dir == "/" else f"{base_dir}/{entry}"
        return os.path.abspath(os.path.normpath(os.path.join(base_dir, entry)))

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
    import tempfile

    target = _fast_abspath(os.fspath(path))
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=parent or ".",
            prefix=f".{os.path.basename(target)}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _sanitize_single_line(text: str) -> str:
    if "\r" in text:
        text = text.replace("\r", " ")
    if "\n" in text:
        text = text.replace("\n", " ")
    return text.strip()


def _safe_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


# ---- Playlist file import / export ---------------------------------------

def load_m3u(path: str | os.PathLike[str]) -> list[str]:
    """Parse an ``.m3u`` or ``.m3u8`` playlist file into absolute file paths."""
    abs_pl = _fast_abspath_expanduser(path)
    base_dir = os.path.dirname(abs_pl)
    entries: list[str] = []
    append = entries.append
    resolve = _resolve_playlist_entry
    for line in _read_text_lines(abs_pl):
        s = line.strip()
        if not s or s[0] == "#":
            continue
        resolved = resolve(s, base_dir)
        if resolved:
            append(resolved)
    return entries


def load_pls(path: str | os.PathLike[str]) -> list[str]:
    """Parse a ``.pls`` playlist file into absolute file paths sorted by entry number."""
    abs_pl = _fast_abspath_expanduser(path)
    base_dir = os.path.dirname(abs_pl)
    indexed: list[tuple[int, int, str]] = []
    append = indexed.append
    resolve = _resolve_playlist_entry
    match_re = _PLS_FILE_RE.match
    for seq, line in enumerate(_read_text_lines(abs_pl)):
        s = line.strip()
        if not s:
            continue
        c0 = s[0]
        if c0 != "F" and c0 != "f":
            continue
        eq = s.find("=")
        if eq > 4 and s[1:4].lower() == "ile":
            lhs = s[4:eq].rstrip()
            if lhs.isascii() and lhs.isdigit():
                rhs = s[eq + 1 :].lstrip()
                if rhs:
                    resolved = resolve(rhs, base_dir)
                    if resolved:
                        append((int(lhs), seq, resolved))
                continue
        m = match_re(s)
        if not m:
            continue
        idx = int(m.group(1))
        resolved = resolve(m.group(2), base_dir)
        if resolved:
            append((idx, seq, resolved))
    indexed.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in indexed]


def export_m3u8(
    path: str | os.PathLike[str],
    tracks: Sequence[Track],
    relative: bool = False,
) -> int:
    """Export ``tracks`` as an extended UTF-8 ``.m3u8`` playlist; returns track count."""
    abs_out = _fast_abspath_expanduser(path)
    out_dir = os.path.dirname(abs_out)
    lines: list[str] = ["#EXTM3U"]
    append = lines.append
    fast_abs = _fast_abspath
    relpath = os.path.relpath
    gst_sec = GST_SECOND
    for tr in tracks:
        m = tr.meta
        dur_ns = m.duration_ns
        dur_sec = int(round(dur_ns / gst_sec)) if dur_ns is not None and dur_ns >= 0 else -1
        artist = m.artist.strip() or m.album_artist.strip()
        if "\r" in artist or "\n" in artist:
            artist = _sanitize_single_line(artist)
        title = m.title.strip()
        if not title:
            title = tr.stem
        if "\r" in title or "\n" in title:
            title = _sanitize_single_line(title)
        info = f"{artist} - {title}" if artist else title
        append(f"#EXTINF:{dur_sec},{info}")
        abs_track = fast_abs(tr.path)
        append(relpath(abs_track, start=out_dir) if relative else abs_track)
    _atomic_write_text(abs_out, "\n".join(lines) + "\n")
    return len(tracks)


def export_pls(
    path: str | os.PathLike[str],
    tracks: Sequence[Track],
    relative: bool = False,
) -> int:
    """Export ``tracks`` as a standard PLS v2 playlist; returns track count."""
    abs_out = _fast_abspath_expanduser(path)
    out_dir = os.path.dirname(abs_out)
    lines: list[str] = ["[playlist]"]
    append = lines.append
    fast_abs = _fast_abspath
    relpath = os.path.relpath
    gst_sec = GST_SECOND
    for i, tr in enumerate(tracks, start=1):
        abs_track = fast_abs(tr.path)
        entry_path = relpath(abs_track, start=out_dir) if relative else abs_track
        m = tr.meta
        artist = m.artist.strip() or m.album_artist.strip()
        if "\r" in artist or "\n" in artist:
            artist = _sanitize_single_line(artist)
        title = m.title.strip()
        if not title:
            title = tr.stem
        if "\r" in title or "\n" in title:
            title = _sanitize_single_line(title)
        label = f"{artist} - {title}" if artist else title
        dur_ns = m.duration_ns
        dur_sec = int(round(dur_ns / gst_sec)) if dur_ns is not None and dur_ns >= 0 else -1
        append(f"File{i}={entry_path}")
        append(f"Title{i}={label}")
        append(f"Length{i}={dur_sec}")
    append(f"NumberOfEntries={len(tracks)}")
    append("Version=2")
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
    single_dot_exts = all(e.count(".") == 1 for e in norm_exts)
    ext_set = frozenset(norm_exts) if single_dot_exts else None

    if isinstance(paths, (str, os.PathLike)):
        items: list[str | os.PathLike[str]] = [paths]
    else:
        items = list(paths)

    collected: list[str] = []
    seen_files: set[str] = set()
    seen_playlists: set[str] = set()
    add_collected = collected.append
    seen_add = seen_files.add

    def _add_file(abs_file: str) -> None:
        if abs_file not in seen_files:
            seen_add(abs_file)
            add_collected(abs_file)

    def _matches_ext(name: str) -> bool:
        if ext_set is not None:
            dot = name.rfind(".")
            return dot >= 0 and name[dot:].lower() in ext_set
        return name.lower().endswith(norm_exts)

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

    def _scan_dir_recursive(dir_path: str) -> None:
        subdirs: list[tuple[str, str]] = []
        files: list[str] = []
        try:
            with os.scandir(dir_path) as it:
                for entry in it:
                    name = entry.name
                    try:
                        is_dir = entry.is_dir(follow_symlinks=True)
                    except OSError:
                        is_dir = False
                    if is_dir:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                subdirs.append((name, entry.path))
                        except OSError:
                            pass
                    elif _matches_ext(name):
                        try:
                            if entry.is_file(follow_symlinks=True):
                                files.append(name)
                        except OSError:
                            pass
        except OSError as exc:
            warn(f"mp3play: skipping {getattr(exc, 'filename', dir_path) or dir_path}: {exc}")
            return

        if files:
            files.sort()
            prefix = dir_path if dir_path.endswith(os.sep) else dir_path + os.sep
            for name in files:
                _add_file(prefix + name)
        if subdirs:
            subdirs.sort()
            for _, sub_path in subdirs:
                _scan_dir_recursive(sub_path)

    for raw in items:
        p = os.path.expanduser(os.fspath(raw))
        if os.path.isfile(p):
            abs_p = _fast_abspath(p)
            if abs_p.lower().endswith(PLAYLIST_EXTS):
                _expand_playlist(abs_p)
            else:
                _add_file(abs_p)
        elif os.path.isdir(p):
            abs_dir = _fast_abspath(p)
            if recursive:
                _scan_dir_recursive(abs_dir)
            else:
                files_flat: list[str] = []
                try:
                    with os.scandir(abs_dir) as it:
                        for entry in it:
                            name = entry.name
                            if _matches_ext(name):
                                try:
                                    if entry.is_file(follow_symlinks=True):
                                        files_flat.append(name)
                                except OSError:
                                    pass
                except OSError as exc:
                    warn(f"mp3play: skipping {p}: {exc}")
                    continue
                if files_flat:
                    files_flat.sort()
                    prefix = abs_dir if abs_dir.endswith(os.sep) else abs_dir + os.sep
                    for name in files_flat:
                        _add_file(prefix + name)
        else:
            warn(f"mp3play: skipping {p}: no such file or directory")

    return collected


# ---- Fuzzy scoring -------------------------------------------------------

def _is_word_boundary(text: str, index: int) -> bool:
    return index == 0 or text[index - 1] in _WORD_BOUNDARY_CHARS


def _is_subsequence(tok: str, text: str) -> bool:
    """Fast boolean check whether ``tok`` is an ordered subsequence of ``text``."""
    tlen = len(tok)
    if tlen > len(text):
        return False
    if tok in text:
        return True
    find = text.find
    cur = 0
    for ch in tok:
        nxt = find(ch, cur)
        if nxt < 0:
            return False
        cur = nxt + 1
    return True


def _subsequence_score(tok: str, text: str) -> tuple[float, int]:
    """Score an ordered subsequence match of ``tok`` in ``text``; returns ``(score, first_pos)``."""
    tlen = len(tok)
    slen = len(text)
    if tlen > slen:
        return (0.0, -1)

    best_score = 0.0
    best_start = -1
    start_search = 0
    attempts = 0
    first_ch = tok[0]
    tok_rest = tok[1:]
    find = text.find
    wb = _WORD_BOUNDARY_CHARS
    inv_slen = 1.0 / slen if slen > 0 else 1.0
    inv_tlen = 1.0 / tlen
    inv_runs = 1.0 / (tlen - 1) if tlen > 1 else 0.0
    coverage_term = 4.0 * (tlen * inv_slen)

    while attempts < 16:
        first = find(first_ch, start_search)
        if first < 0:
            break
        start_search = first + 1
        attempts += 1

        prev = first
        consecutive = 0
        boundaries = 1 if (first == 0 or text[first - 1] in wb) else 0
        matched = True
        for ch in tok_rest:
            nxt = find(ch, prev + 1)
            if nxt < 0:
                matched = False
                break
            if nxt == prev + 1:
                consecutive += 1
            if text[nxt - 1] in wb:
                boundaries += 1
            prev = nxt
        if not matched:
            if attempts == 1:
                return (0.0, -1)
            break

        span = prev - first + 1
        tightness = tlen / span  # 1.0 when contiguous
        run_ratio = consecutive * inv_runs if tlen > 1 else 0.0
        boundary_ratio = boundaries * inv_tlen
        early_bonus = 1.0 - (first * inv_slen)
        if early_bonus < 0.0:
            early_bonus = 0.0

        score = (
            26.0
            + 20.0 * tightness
            + 12.0 * run_ratio
            + 10.0 * boundary_ratio
            + coverage_term
            + 3.0 * early_bonus
        )
        if score > best_score:
            best_score = score
            best_start = first

    return (71.0 if best_score > 71.0 else best_score, best_start)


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
        sc = 92.0 + 7.0 * coverage
        return (99.0 if sc > 99.0 else sc, 0)

    # Check for word-boundary exact substring match first
    best_sub = text.find(tok)
    if best_sub >= 0:
        wb = _WORD_BOUNDARY_CHARS
        wb_pos = -1
        scan = best_sub
        while scan >= 0:
            if scan == 0 or text[scan - 1] in wb:
                wb_pos = scan
                break
            scan = text.find(tok, scan + 1)
        if wb_pos >= 0:
            early = 1.0 - wb_pos / slen
            if early < 0.0:
                early = 0.0
            sc = 84.0 + 5.0 * coverage + 2.5 * early
            return (91.5 if sc > 91.5 else sc, wb_pos)
        early = 1.0 - best_sub / slen
        if early < 0.0:
            early = 0.0
        sc = 73.0 + 6.5 * coverage + 4.0 * early
        return (83.5 if sc > 83.5 else sc, best_sub)

    # Subsequence match
    sub_score, sub_pos = _subsequence_score(tok, text)
    if sub_score > 0.0:
        return (sub_score, sub_pos)

    # Optional typo tolerance via rapidfuzz if installed
    if HAS_RAPIDFUZZ and _rf_fuzz is not None and tlen >= 3:
        rf = float(_rf_fuzz.partial_ratio(tok, text))
        if rf >= 75.0:
            sc = (rf - 60.0) * 1.1
            return (45.0 if sc > 45.0 else sc, 0)

    return (0.0, -1)


def _fuzzy_score_preparsed(q_lower: str, tokens: tuple[str, ...], text_sl: str) -> float:
    """Fast internal fuzzy_score for pre-lowercased ``q_lower`` / ``tokens`` and ``text_sl``."""
    if not text_sl:
        return 0.0
    if q_lower == text_sl:
        return 100.0

    ntok = len(tokens)
    if ntok == 1:
        score, _ = _score_single_token(tokens[0], text_sl)
        if score <= 0.0:
            return 0.0
        return round(100.0 if score > 100.0 else score, 3)

    # Check all tokens BEFORE computing full_score so non-matches exit immediately
    score_sum = 0.0
    prev_pos = -1
    in_order = True
    first = True
    for tok in tokens:
        sc, pos = _score_single_token(tok, text_sl)
        if sc <= 0.0:
            return 0.0
        score_sum += sc
        if first:
            prev_pos = pos
            first = False
        else:
            if pos < prev_pos:
                in_order = False
            prev_pos = pos

    combined = (score_sum / ntok) + (2.0 if in_order else -2.0)
    full_score, _ = _score_single_token(q_lower, text_sl)
    if full_score > combined:
        combined = full_score
    if combined <= 0.0:
        return 0.0
    return round(99.5 if combined > 99.5 else combined, 3)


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

    tokens = tuple(q.split())
    return _fuzzy_score_preparsed(q, tokens, t)


# ---- Playlist class ------------------------------------------------------

def _track_from_item(item: Track | str | os.PathLike[str]) -> Track:
    if isinstance(item, Track):
        return item
    return Track(path=_fast_abspath_expanduser(item))


# Precomputed per-track search index entry:
# (raw_path, raw_title, raw_artist, raw_album, raw_album_artist,
#  exact_blob, combined_sl, album_artist_sl, char_mask, scored_fields)
_SearchEntry = tuple[
    str,
    str,
    str,
    str,
    str,
    str,
    str,
    str,
    int,
    tuple[tuple[str, float], ...],
]


def _ascii_char_mask(text: str) -> int:
    mask = 0
    char_bit = _CHAR_BIT
    for ch in set(text):
        bit = char_bit.get(ch)
        if bit is not None:
            mask |= bit
    return mask


def _query_ascii_mask(tokens: tuple[str, ...]) -> int:
    mask = 0
    char_bit = _CHAR_BIT
    for tok in tokens:
        for ch in tok:
            bit = char_bit.get(ch)
            if bit is not None:
                mask |= bit
    return mask


def _build_search_entry(track: Track) -> _SearchEntry:
    # Snapshot immutable string references once so validation tuples are always consistent.
    raw_path = track.path
    meta = track.meta
    raw_title = meta.title
    raw_artist = meta.artist
    raw_album = meta.album
    raw_album_artist = meta.album_artist

    fn = _fast_basename(raw_path)
    fn_l = fn.lower()
    ti_l = raw_title.lower()
    ar_l = raw_artist.lower()
    al_l = raw_album.lower()
    aa_l = raw_album_artist.lower()

    exact_blob = f"{fn_l}\x00{ti_l}\x00{ar_l}\x00{al_l}\x00{aa_l}"

    ti_sl = ti_l.strip()
    ar_sl = ar_l.strip()
    al_sl = al_l.strip()
    aa_sl = aa_l.strip()
    fn_sl = fn_l.strip()

    comb_parts = [p for p in (raw_artist, raw_title, raw_album, fn) if p]
    combined_sl = " ".join(comb_parts).strip().lower() if comb_parts else ""

    # Order fields by descending weight and deduplicate identical text_sl values:
    # a lower-weight duplicate can never exceed a higher-weight match's score.
    scored_list: list[tuple[str, float]] = []
    seen_texts: set[str] = set()
    for text_sl, weight in (
        (ti_sl, 1.0),
        (ar_sl, 0.98),
        (fn_sl, 0.96),
        (combined_sl, 0.95),
        (al_sl, 0.94),
        (aa_sl, 0.92),
    ):
        if text_sl and text_sl not in seen_texts:
            seen_texts.add(text_sl)
            scored_list.append((text_sl, weight))

    mask = _ascii_char_mask(exact_blob)
    return (
        raw_path,
        raw_title,
        raw_artist,
        raw_album,
        raw_album_artist,
        exact_blob,
        combined_sl,
        aa_sl,
        mask,
        tuple(scored_list),
    )


def _entry_exact_match(needle_lower: str, entry: _SearchEntry, track: Track) -> bool:
    if "\x00" not in needle_lower:
        return needle_lower in entry[5]
    return _track_exact_match(needle_lower, track)


def _entry_matches_tokens(
    tokens: tuple[str, ...],
    q_mask: int,
    entry: _SearchEntry,
    use_rf: bool,
    q_lower: str,
) -> bool:
    """Fast exact equivalence to ``_track_search_score(q, track) > 0.0``."""
    if not use_rf:
        if (entry[8] & q_mask) != q_mask:
            return False
        combined_sl = entry[6]
        if combined_sl:
            all_in_combined = True
            for tok in tokens:
                if not _is_subsequence(tok, combined_sl):
                    all_in_combined = False
                    break
            if all_in_combined:
                return True
        aa_sl = entry[7]
        if aa_sl:
            for tok in tokens:
                if not _is_subsequence(tok, aa_sl):
                    return False
            return True
        return False
    # Rapidfuzz active: fall back to exact scoring
    return _entry_search_score(q_lower, tokens, q_mask, entry, use_rf=True) > 0.0


def _entry_search_score(
    q_lower: str,
    tokens: tuple[str, ...],
    q_mask: int,
    entry: _SearchEntry,
    *,
    use_rf: bool,
    min_score: float = 0.0,
) -> float:
    """Score a precomputed ``_SearchEntry`` with mathematically airtight early exits."""
    ntok = len(tokens)
    if not use_rf:
        if (entry[8] & q_mask) != q_mask:
            return 0.0
        exact_blob = entry[5]
        if ntok == 1:
            if min_score >= 71.0:
                tok0 = tokens[0]
                if "\x00" not in tok0 and tok0 not in exact_blob:
                    return 0.0
        elif min_score >= 73.0:
            # Count how many tokens cannot be contiguous substrings in any field
            # (tokens have no spaces, so a substring of combined must be in exact_blob).
            miss_sub = 0
            for tok in tokens:
                if "\x00" not in tok and tok not in exact_blob:
                    miss_sub += 1
            if miss_sub == ntok:
                # All tokens subsequence-only => max score <= 71.0 + 2.0 = 73.0
                return 0.0
            if miss_sub > 0:
                max_ub = ((ntok - miss_sub) * 100.0 + miss_sub * 71.0) / ntok + 2.0
                if max_ub <= min_score:
                    return 0.0
        combined_sl = entry[6]
        aa_sl = entry[7]
        if combined_sl:
            in_comb = True
            for tok in tokens:
                if not _is_subsequence(tok, combined_sl):
                    in_comb = False
                    break
        else:
            in_comb = False
        if not in_comb:
            if not aa_sl:
                return 0.0
            for tok in tokens:
                if not _is_subsequence(tok, aa_sl):
                    return 0.0

    max_fuzzy = 100.0 if ntok == 1 else 99.5
    best = 0.0
    threshold = min_score
    tok0 = tokens[0]
    strict_prefix_only = ntok == 1 and threshold >= 91.5

    for text_sl, weight in entry[9]:
        max_possible = weight * max_fuzzy
        if max_possible <= best:
            break
        if threshold > 0.0 and round(max_possible, 3) <= threshold:
            break
        if strict_prefix_only and not text_sl.startswith(tok0):
            continue
        sc = _fuzzy_score_preparsed(q_lower, tokens, text_sl) * weight
        if sc > best:
            best = sc
    return round(best, 3)


def _track_search_score(query: str, track: Track) -> float:
    """Score a track across title, artist, album, filename, and combined label."""
    q_lower = query.strip().lower()
    if not q_lower:
        return 0.0
    tokens = tuple(q_lower.split())
    use_rf = HAS_RAPIDFUZZ and _rf_fuzz is not None and any(len(t) >= 3 for t in tokens)
    entry = _build_search_entry(track)
    q_mask = 0 if use_rf else _query_ascii_mask(tokens)
    return _entry_search_score(q_lower, tokens, q_mask, entry, use_rf=use_rf)


def _track_exact_match(needle_lower: str, track: Track) -> bool:
    return (
        needle_lower in _fast_basename(track.path).lower()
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

        self.tracks: list[Track] = [
            t if type(t) is Track or isinstance(t, Track) else Track(path=_fast_abspath_expanduser(t))
            for t in tracks
        ]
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

        # Internal O(1) indices & precomputed search cache (strictly synced under self._lock)
        self._version: int = 0
        self._is_identity_order: bool = True
        self._order_pos: dict[int, int] | None = None
        self._path_index: dict[str, int] | None = None
        self._obj_index: dict[int, int] | None = None
        self._norm_path_index: dict[str, int | list[int]] | None = None
        self._queue_counts: dict[int, int] = {}
        self._queue_count_total: int = 0
        self._search_entries: list[_SearchEntry | None] | None = None

        if self.shuffle and len(self.order) > 1:
            self._shuffle_list(self.order)
            self._is_identity_order = False

    def _invalidate_order_index_locked(self) -> None:
        self._order_pos = None
        self._version += 1

    def _invalidate_all_indices_locked(self) -> None:
        self._order_pos = None
        self._path_index = None
        self._obj_index = None
        self._norm_path_index = None
        self._version += 1

    def _get_order_pos_locked(self) -> dict[int, int]:
        op = self._order_pos
        if op is None or len(op) != len(self.order):
            op = {tidx: i for i, tidx in enumerate(self.order)}
            self._order_pos = op
        return op

    def _ensure_path_obj_indices_locked(self) -> tuple[dict[str, int], dict[int, int]]:
        pidx = self._path_index
        oidx = self._obj_index
        if pidx is None or oidx is None:
            pidx = {}
            oidx = {}
            for i, tr in enumerate(self.tracks):
                p = tr.path
                if p not in pidx:
                    pidx[p] = i
                tid = id(tr)
                if tid not in oidx:
                    oidx[tid] = i
            self._path_index = pidx
            self._obj_index = oidx
        return pidx, oidx

    def _ensure_norm_path_index_locked(self) -> dict[str, int | list[int]]:
        nidx = self._norm_path_index
        if nidx is None:
            nidx = {}
            fast_abs = _fast_abspath
            for i, tr in enumerate(self.tracks):
                np = fast_abs(tr.path)
                existing = nidx.get(np)
                if existing is None:
                    nidx[np] = i
                elif type(existing) is int:
                    nidx[np] = [existing, i]
                else:
                    existing.append(i)
            self._norm_path_index = nidx
        return nidx

    def _find_first_order_pos_by_norm_path_locked(self, norm_path: str) -> tuple[int, int] | None:
        """Return ``(order_idx, tidx)`` for the first visible track matching ``norm_path``."""
        nidx = self._ensure_norm_path_index_locked()
        entry = nidx.get(norm_path)
        if entry is None:
            return None
        op = self._get_order_pos_locked()
        if type(entry) is int:
            order_i = op.get(entry)
            return (order_i, entry) if order_i is not None else None
        best_order_i: int | None = None
        best_tidx = -1
        for tidx in entry:
            order_i = op.get(tidx)
            if order_i is not None and (best_order_i is None or order_i < best_order_i):
                best_order_i = order_i
                best_tidx = tidx
        return (best_order_i, best_tidx) if best_order_i is not None else None

    def _inc_queue_count_locked(self, tidx: int) -> None:
        self._queue_counts[tidx] = self._queue_counts.get(tidx, 0) + 1
        self._queue_count_total += 1

    def _dec_queue_count_locked(self, tidx: int) -> None:
        cnt = self._queue_counts.get(tidx)
        if cnt is not None:
            if cnt <= 1:
                del self._queue_counts[tidx]
            else:
                self._queue_counts[tidx] = cnt - 1
            self._queue_count_total -= 1

    def _rebuild_queue_counts_locked(self) -> None:
        counts: dict[int, int] = {}
        for tidx in self.queue:
            counts[tidx] = counts.get(tidx, 0) + 1
        self._queue_counts = counts
        self._queue_count_total = len(self.queue)

    def _get_queue_counts_locked(self) -> dict[int, int]:
        if self._queue_count_total != len(self.queue):
            self._rebuild_queue_counts_locked()
        return self._queue_counts

    def _ensure_search_entries_locked(self) -> list[_SearchEntry | None]:
        entries = self._search_entries
        n = len(self.tracks)
        if entries is None:
            entries = [None] * n
            self._search_entries = entries
        elif len(entries) < n:
            entries.extend([None] * (n - len(entries)))
        elif len(entries) > n:
            del entries[n:]
        return entries

    def _get_valid_search_entry_locked(
        self,
        tidx: int,
        tracks: list[Track],
        entries: list[_SearchEntry | None],
    ) -> _SearchEntry:
        tr = tracks[tidx]
        m = tr.meta
        entry = entries[tidx]
        if (
            entry is None
            or entry[0] is not tr.path
            or entry[1] is not m.title
            or entry[2] is not m.artist
            or entry[3] is not m.album
            or entry[4] is not m.album_artist
        ):
            entry = _build_search_entry(tr)
            entries[tidx] = entry
        return entry

    def index_of_path(self, path: str | os.PathLike[str]) -> int | None:
        """O(1) lookup returning the first 0-based order index matching ``path``, or ``None``."""
        norm = _fast_abspath_expanduser(path)
        with self._lock:
            res = self._find_first_order_pos_by_norm_path_locked(norm)
            return res[0] if res is not None else None

    def contains_path(self, path: str | os.PathLike[str]) -> bool:
        """O(1) membership check for ``path`` (normalized) in the playlist."""
        norm = _fast_abspath_expanduser(path)
        with self._lock:
            return norm in self._ensure_norm_path_index_locked()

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
                dropped = self.queue.popleft()
                self._dec_queue_count_locked(dropped)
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
                self._dec_queue_count_locked(track_idx)
                if not (0 <= track_idx < len(self.tracks)):
                    continue
                if self.order:
                    self._push_history(self.pos)
                order_pos = self._get_order_pos_locked().get(track_idx)
                if order_pos is not None:
                    self.pos = order_pos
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
                    self._is_identity_order = False
                    self._invalidate_order_index_locked()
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

            norm_expected = _fast_abspath(expected_path)
            peeked = self.peek_next()

            # Normal fast path: preloaded track still matches next-in-line
            if peeked is not None and _fast_abspath(peeked.path) == norm_expected:
                # If wrapping with shuffle=True, advance() reshuffles; pin expected at index 0
                will_wrap_shuffle = (
                    not self.queue
                    and self.repeat is RepeatMode.ALL
                    and self.shuffle
                    and self.pos + 1 >= len(self.order)
                    and len(self.order) > 1
                )
                advanced = self.advance()
                if will_wrap_shuffle and advanced is not None and _fast_abspath(advanced.path) != norm_expected:
                    found = self._find_first_order_pos_by_norm_path_locked(norm_expected)
                    if found is not None:
                        i, _tidx = found
                        t0 = self.order[0]
                        ti = self.order[i]
                        self.order[0], self.order[i] = ti, t0
                        if self._order_pos is not None:
                            self._order_pos[ti] = 0
                            self._order_pos[t0] = i
                        self._is_identity_order = False
                        self._version += 1
                        self.pos = 0
                        return self.tracks[ti]
                return advanced

            # Fallback: user mutated order/queue while track was preloaded -> sync pos to expected_path
            found = self._find_first_order_pos_by_norm_path_locked(norm_expected)
            if found is not None:
                order_i, tidx = found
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
                tail_start = self.pos + 1
                if tail_start < len(self.order) - 1:
                    rest = self.order[tail_start:]
                    if self.shuffle:
                        self._shuffle_list(rest)
                        self._is_identity_order = False
                    else:
                        rest.sort()
                        self._is_identity_order = False
                    self.order[tail_start:] = rest
                    self._invalidate_order_index_locked()

            if self.unfiltered_order is not None and len(self.unfiltered_order) > 1:
                cur_tidx = self._current_track_idx_locked()
                u_tail_start = 0
                if cur_tidx is not None:
                    try:
                        u_tail_start = self.unfiltered_order.index(cur_tidx) + 1
                    except ValueError:
                        u_tail_start = 0
                if u_tail_start < len(self.unfiltered_order) - 1:
                    u_rest = self.unfiltered_order[u_tail_start:]
                    if self.shuffle:
                        self._shuffle_list(u_rest)
                    else:
                        u_rest.sort()
                    self.unfiltered_order[u_tail_start:] = u_rest
                    self._is_identity_order = False
                    self._version += 1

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
            pidx, oidx = self._ensure_path_obj_indices_locked()
            n = len(self.tracks)
            o_i = oidx.get(id(target))
            p_i = pidx.get(target.path)
            cand: int | None = None
            if o_i is not None and o_i < n and self.tracks[o_i] is target:
                cand = o_i
            if p_i is not None and p_i < n and self.tracks[p_i].path == target.path:
                cand = p_i if cand is None or p_i < cand else cand
            if cand is not None:
                return cand
            # Rebuild once in case a Track.path was mutated externally
            self._path_index = None
            self._obj_index = None
            pidx, oidx = self._ensure_path_obj_indices_locked()
            o_i = oidx.get(id(target))
            p_i = pidx.get(target.path)
            if o_i is not None:
                cand = o_i
            if p_i is not None and (cand is None or p_i < cand):
                cand = p_i
            if cand is not None:
                return cand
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
            self._inc_queue_count_locked(tidx)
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
            self._inc_queue_count_locked(tidx)
            return self.tracks[tidx]

    def dequeue(self, queue_pos: int) -> Track:
        """Remove and return the track at ``queue_pos`` in the Up-Next queue."""
        with self._lock:
            qlen = len(self.queue)
            if qlen == 0:
                raise IndexError("queue is empty")
            idx = int(queue_pos)
            if not (0 <= idx < qlen):
                raise IndexError(f"queue index {idx} out of range (0..{qlen - 1})")
            if idx == 0:
                tidx = self.queue.popleft()
            elif idx == qlen - 1:
                tidx = self.queue.pop()
            else:
                tidx = self.queue[idx]
                del self.queue[idx]
            self._dec_queue_count_locked(tidx)
            return self.tracks[tidx]

    def clear_queue(self) -> int:
        """Clear the Up-Next queue and return how many entries were removed."""
        with self._lock:
            n = len(self.queue)
            self.queue.clear()
            self._queue_counts.clear()
            self._queue_count_total = 0
            return n

    def queued_tracks(self) -> list[Track]:
        """Return a snapshot list of tracks currently in the Up-Next queue."""
        with self._lock:
            tracks = self.tracks
            n = len(tracks)
            return [tracks[i] for i in self.queue if 0 <= i < n]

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
            order = self.order
            tracks = self.tracks
            n = len(order)
            start = (self.pos + 1) % n if start_after_current else self.pos
            entries = self._ensure_search_entries_locked()
            get_entry = self._get_valid_search_entry_locked
            no_nul = "\x00" not in needle

            # Pass 1: exact backward-compatible cyclic substring search
            if start == 0:
                for idx in range(n):
                    tidx = order[idx]
                    entry = get_entry(tidx, tracks, entries)
                    if (needle in entry[5]) if no_nul else _track_exact_match(needle, tracks[tidx]):
                        return idx
            else:
                for idx in range(start, n):
                    tidx = order[idx]
                    entry = get_entry(tidx, tracks, entries)
                    if (needle in entry[5]) if no_nul else _track_exact_match(needle, tracks[tidx]):
                        return idx
                for idx in range(0, start):
                    tidx = order[idx]
                    entry = get_entry(tidx, tracks, entries)
                    if (needle in entry[5]) if no_nul else _track_exact_match(needle, tracks[tidx]):
                        return idx

            # Pass 2: fuzzy fallback picking best score (ties broken by cyclic order)
            tokens = tuple(needle.split())
            use_rf = HAS_RAPIDFUZZ and _rf_fuzz is not None and any(len(t) >= 3 for t in tokens)
            q_mask = 0 if use_rf else _query_ascii_mask(tokens)
            best_idx: int | None = None
            best_score = 0.0
            score_fn = _entry_search_score
            # Entries are already validated & cached by Pass 1 above!
            if start == 0:
                for idx in range(n):
                    entry = entries[order[idx]]
                    assert entry is not None
                    if not use_rf and (entry[8] & q_mask) != q_mask:
                        continue
                    sc = score_fn(needle, tokens, q_mask, entry, use_rf=use_rf, min_score=best_score)
                    if sc > best_score:
                        best_score = sc
                        best_idx = idx
            else:
                for idx in range(start, n):
                    entry = entries[order[idx]]
                    assert entry is not None
                    if not use_rf and (entry[8] & q_mask) != q_mask:
                        continue
                    sc = score_fn(needle, tokens, q_mask, entry, use_rf=use_rf, min_score=best_score)
                    if sc > best_score:
                        best_score = sc
                        best_idx = idx
                for idx in range(0, start):
                    entry = entries[order[idx]]
                    assert entry is not None
                    if not use_rf and (entry[8] & q_mask) != q_mask:
                        continue
                    sc = score_fn(needle, tokens, q_mask, entry, use_rf=use_rf, min_score=best_score)
                    if sc > best_score:
                        best_score = sc
                        best_idx = idx
            return best_idx

    def search_all(self, query: str, limit: int = 50) -> list[tuple[int, Track, float]]:
        """Return ranked fuzzy search matches as ``[(order_idx, track, score), ...]``."""
        with self._lock:
            q = query.strip()
            lim = int(limit)
            if not q or not self.order or lim <= 0:
                return []
            q_lower = q.lower()
            tokens = tuple(q_lower.split())
            use_rf = HAS_RAPIDFUZZ and _rf_fuzz is not None and any(len(t) >= 3 for t in tokens)
            q_mask = 0 if use_rf else _query_ascii_mask(tokens)

            order = self.order
            tracks = self.tracks
            entries = self._ensure_search_entries_locked()
            get_entry = self._get_valid_search_entry_locked
            score_fn = _entry_search_score

            # Bounded min-heap storing (score, -order_idx, track):
            # heap[0] is the lowest score (and largest order_idx on ties) currently in top-lim.
            heap: list[tuple[float, int, Track]] = []
            heappush = heapq.heappush
            heapreplace = heapq.heapreplace
            cutoff = 0.0
            full = False

            for order_idx, tidx in enumerate(order):
                entry = get_entry(tidx, tracks, entries)
                if not use_rf and (entry[8] & q_mask) != q_mask:
                    continue
                sc = score_fn(q_lower, tokens, q_mask, entry, use_rf=use_rf, min_score=cutoff)
                if sc <= 0.0:
                    continue
                if not full:
                    heappush(heap, (sc, -order_idx, tracks[tidx]))
                    if len(heap) == lim:
                        full = True
                        cutoff = heap[0][0]
                elif sc > cutoff:
                    heapreplace(heap, (sc, -order_idx, tracks[tidx]))
                    cutoff = heap[0][0]

            heap.sort(key=lambda item: (-item[0], -item[1]))
            return [(-neg_idx, tr, sc) for sc, neg_idx, tr in heap]

    def _sort_key_fn(self, key: SortKey) -> Callable[[int], Any]:
        tracks = self.tracks
        is_posix = _IS_POSIX
        splitext = os.path.splitext

        if key is SortKey.NAME:
            if is_posix:
                def _key_name(tidx: int) -> str:
                    p = tracks[tidx].path
                    return p[p.rfind("/") + 1 :].lower()
                return _key_name
            return lambda tidx: os.path.basename(tracks[tidx].path).lower()

        if key is SortKey.TITLE:
            def _key_title(tidx: int) -> tuple[str, str]:
                tr = tracks[tidx]
                p = tr.path
                fn = p[p.rfind("/") + 1 :] if is_posix else os.path.basename(p)
                t = tr.meta.title.strip()
                if not t:
                    t = splitext(fn)[0]
                return (t.lower(), fn.lower())
            return _key_title

        if key is SortKey.ARTIST:
            def _key_artist(tidx: int) -> tuple[str, str, int, int, str]:
                tr = tracks[tidx]
                m = tr.meta
                a = m.artist.strip() or m.album_artist.strip()
                t = m.title.strip()
                if not t:
                    p = tr.path
                    fn = p[p.rfind("/") + 1 :] if is_posix else os.path.basename(p)
                    t = splitext(fn)[0]
                return (
                    a.lower(),
                    m.album.lower(),
                    m.disc_number or 0,
                    m.track_number or 0,
                    t.lower(),
                )
            return _key_artist

        if key is SortKey.ALBUM:
            def _key_album(tidx: int) -> tuple[str, int, int, str]:
                tr = tracks[tidx]
                m = tr.meta
                t = m.title.strip()
                if not t:
                    p = tr.path
                    fn = p[p.rfind("/") + 1 :] if is_posix else os.path.basename(p)
                    t = splitext(fn)[0]
                return (
                    m.album.lower(),
                    m.disc_number or 0,
                    m.track_number or 0,
                    t.lower(),
                )
            return _key_album

        if key is SortKey.DURATION:
            def _key_duration(tidx: int) -> tuple[int, str]:
                tr = tracks[tidx]
                d = tr.meta.duration_ns
                p = tr.path
                fn = p[p.rfind("/") + 1 :] if is_posix else os.path.basename(p)
                return (d if d is not None else -1, fn.lower())
            return _key_duration

        if key is SortKey.TRACK_NUM:
            def _key_track_num(tidx: int) -> tuple[int, int, str]:
                tr = tracks[tidx]
                m = tr.meta
                tn = m.track_number
                p = tr.path
                fn = p[p.rfind("/") + 1 :] if is_posix else os.path.basename(p)
                return (
                    m.disc_number or 0,
                    tn if tn is not None else 10**9,
                    fn.lower(),
                )
            return _key_track_num

        if key is SortKey.YEAR:
            def _key_year(tidx: int) -> tuple[str, str, int, str]:
                tr = tracks[tidx]
                m = tr.meta
                p = tr.path
                fn = p[p.rfind("/") + 1 :] if is_posix else os.path.basename(p)
                return (
                    m.year,
                    m.album.lower(),
                    m.track_number or 0,
                    fn.lower(),
                )
            return _key_year

        if key is SortKey.PATH:
            return lambda tidx: tracks[tidx].path.lower()

        if key is SortKey.MODIFIED:
            def _key_modified(tidx: int) -> tuple[float, str]:
                tr = tracks[tidx]
                mt = tr.meta.mtime
                p = tr.path
                fn = p[p.rfind("/") + 1 :] if is_posix else os.path.basename(p)
                return (mt if mt > 0.0 else _safe_mtime(p), fn.lower())
            return _key_modified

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
                rev = bool(reverse)
                if self.unfiltered_order is not None and len(self.unfiltered_order) > 1 and len(self.order) > 1:
                    # Compute keys once across unfiltered_order and reuse for both sorts
                    key_cache = {tidx: kfn(tidx) for tidx in self.unfiltered_order}
                    self.order.sort(key=key_cache.__getitem__, reverse=rev)
                    self.unfiltered_order.sort(key=key_cache.__getitem__, reverse=rev)
                else:
                    if len(self.order) > 1:
                        self.order.sort(key=kfn, reverse=rev)
                    if self.unfiltered_order is not None and len(self.unfiltered_order) > 1:
                        self.unfiltered_order.sort(key=kfn, reverse=rev)
            self._is_identity_order = False
            self._invalidate_order_index_locked()
            if cur_tidx is not None:
                try:
                    self.pos = self.order.index(cur_tidx)
                except ValueError:
                    pass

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
            tokens = tuple(needle.split())
            use_rf = HAS_RAPIDFUZZ and _rf_fuzz is not None and any(len(t) >= 3 for t in tokens)
            q_mask = 0 if use_rf else _query_ascii_mask(tokens)
            no_nul = "\x00" not in needle

            tracks = self.tracks
            entries = self._ensure_search_entries_locked()
            get_entry = self._get_valid_search_entry_locked
            match_tokens = _entry_matches_tokens

            filtered: list[int] = []
            append = filtered.append
            new_pos = -1

            for tidx in base:
                entry = get_entry(tidx, tracks, entries)
                if not use_rf and (entry[8] & q_mask) != q_mask:
                    continue
                matched = (
                    (needle in entry[5]) if no_nul else _track_exact_match(needle, tracks[tidx])
                ) or match_tokens(tokens, q_mask, entry, use_rf, needle)
                if matched:
                    if tidx == cur_tidx:
                        new_pos = len(filtered)
                    append(tidx)

            self.filter_query = q
            self.order = filtered
            self._is_identity_order = False
            self._invalidate_order_index_locked()
            self.pos = new_pos if new_pos >= 0 else 0
            self._override_track_idx = None
            return len(filtered)

    def filter_favorites(self) -> int:
        """Filter the visible playlist to favorite tracks only; returns matching count."""
        with self._lock:
            cur_tidx = self._current_track_idx_locked()
            if self.unfiltered_order is None:
                self.unfiltered_order = list(self.order)
            base = self.unfiltered_order
            tracks = self.tracks

            filtered: list[int] = []
            append = filtered.append
            new_pos = -1
            for tidx in base:
                if tracks[tidx].favorite:
                    if tidx == cur_tidx:
                        new_pos = len(filtered)
                    append(tidx)

            self.filter_query = ":favorites"
            self.order = filtered
            self._is_identity_order = False
            self._invalidate_order_index_locked()
            self.pos = new_pos if new_pos >= 0 else 0
            self._override_track_idx = None
            return len(filtered)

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
            self._is_identity_order = False
            self._invalidate_order_index_locked()
            if cur_tidx is not None:
                try:
                    self.pos = self.order.index(cur_tidx)
                except ValueError:
                    self.pos = min(self.pos, max(0, len(self.order) - 1))
            else:
                self.pos = min(self.pos, max(0, len(self.order) - 1))
            self._override_track_idx = None
            return len(self.order)

    # ---- Live mutation ----------------------------------------------------

    def add_tracks(self, new_tracks: Sequence[Track]) -> list[Track]:
        """Append ``Track`` objects live to the playlist."""
        with self._lock:
            added = list(new_tracks)
            if not added:
                return []
            start = len(self.tracks)
            count = len(added)
            self.tracks.extend(added)

            # Incrementally sync any already-built O(1) indices
            if self._path_index is not None:
                pidx = self._path_index
                for off, tr in enumerate(added):
                    p = tr.path
                    if p not in pidx:
                        pidx[p] = start + off
            if self._obj_index is not None:
                oidx = self._obj_index
                for off, tr in enumerate(added):
                    tid = id(tr)
                    if tid not in oidx:
                        oidx[tid] = start + off
            if self._norm_path_index is not None:
                nidx = self._norm_path_index
                fast_abs = _fast_abspath
                for off, tr in enumerate(added):
                    tidx = start + off
                    np = fast_abs(tr.path)
                    existing = nidx.get(np)
                    if existing is None:
                        nidx[np] = tidx
                    elif type(existing) is int:
                        nidx[np] = [existing, tidx]
                    else:
                        existing.append(tidx)
            if self._search_entries is not None:
                self._search_entries.extend([None] * count)

            if self.unfiltered_order is None:
                old_order_len = len(self.order)
                self.order.extend(range(start, start + count))
                if self._order_pos is not None:
                    op = self._order_pos
                    for off in range(count):
                        op[start + off] = old_order_len + off
            else:
                self.unfiltered_order.extend(range(start, start + count))
                fq = self.filter_query
                op = self._order_pos
                if fq == ":favorites":
                    for off, tr in enumerate(added):
                        if tr.favorite:
                            tidx = start + off
                            if op is not None:
                                op[tidx] = len(self.order)
                            self.order.append(tidx)
                elif fq:
                    needle = fq.lower()
                    tokens = tuple(needle.split())
                    use_rf = HAS_RAPIDFUZZ and _rf_fuzz is not None and any(len(t) >= 3 for t in tokens)
                    q_mask = 0 if use_rf else _query_ascii_mask(tokens)
                    no_nul = "\x00" not in needle
                    entries = self._ensure_search_entries_locked()
                    for off, tr in enumerate(added):
                        tidx = start + off
                        entry = _build_search_entry(tr)
                        entries[tidx] = entry
                        if not use_rf and (entry[8] & q_mask) != q_mask:
                            continue
                        if (
                            (needle in entry[5]) if no_nul else _track_exact_match(needle, tr)
                        ) or _entry_matches_tokens(tokens, q_mask, entry, use_rf, needle):
                            if op is not None:
                                op[tidx] = len(self.order)
                            self.order.append(tidx)
                else:
                    old_order_len = len(self.order)
                    self.order.extend(range(start, start + count))
                    if op is not None:
                        for off in range(count):
                            op[start + off] = old_order_len + off

            self._version += 1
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
            self._queue_counts.clear()
            self._queue_count_total = 0
            self._override_track_idx = None
            self.pos = 0
            self.history_stack.clear()
            self.shuffle = False
            self._is_identity_order = True
            self._search_entries = None
            self._invalidate_all_indices_locked()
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
            n_order = len(self.order)
            if n_order == 0:
                raise IndexError("playlist is empty")
            idx = int(order_idx)
            if not (0 <= idx < n_order):
                raise IndexError(f"order index {idx} out of range (0..{n_order - 1})")

            if self._is_identity_order and self.unfiltered_order is None:
                tidx = idx
                self.order.pop()
                removed = self.tracks.pop(tidx)
            else:
                tidx = self.order.pop(idx)
                removed = self.tracks.pop(tidx)
                if tidx < len(self.tracks):
                    self.order = [i - 1 if i > tidx else i for i in self.order]
                if self.unfiltered_order is not None:
                    self.unfiltered_order = [
                        i - 1 if i > tidx else i for i in self.unfiltered_order if i != tidx
                    ]

            if self._search_entries is not None and tidx < len(self._search_entries):
                self._search_entries.pop(tidx)

            if self.queue:
                self.queue = deque(i - 1 if i > tidx else i for i in self.queue if i != tidx)
                self._rebuild_queue_counts_locked()

            if self._override_track_idx is not None:
                if self._override_track_idx == tidx:
                    self._override_track_idx = None
                elif self._override_track_idx > tidx:
                    self._override_track_idx -= 1

            # Adjust current position
            new_n = len(self.order)
            if new_n == 0:
                self.pos = 0
            elif idx < self.pos:
                self.pos -= 1
            elif idx == self.pos:
                self.pos = min(self.pos, new_n - 1)

            # Adjust history stack positions
            if self.history_stack:
                new_hist: list[int] = []
                for h in self.history_stack:
                    if h == idx:
                        continue
                    nh = h - 1 if h > idx else h
                    if 0 <= nh < new_n:
                        new_hist.append(nh)
                self.history_stack = new_hist

            self._invalidate_all_indices_locked()
            return removed

    def remove_indices(self, order_indices: Iterable[int]) -> list[Track]:
        """Batch-remove multiple 0-based order indices in O(N), preserving all invariants.

        Returns removed ``Track`` objects in ascending order index.
        """
        with self._lock:
            n_order = len(self.order)
            unique_idxs = sorted({int(i) for i in order_indices})
            if not unique_idxs:
                return []
            if n_order == 0:
                raise IndexError("playlist is empty")
            if unique_idxs[0] < 0 or unique_idxs[-1] >= n_order:
                bad = unique_idxs[0] if unique_idxs[0] < 0 else unique_idxs[-1]
                raise IndexError(f"order index {bad} out of range (0..{n_order - 1})")

            if len(unique_idxs) == 1:
                return [self.remove_at(unique_idxs[0])]

            removed_order_set = set(unique_idxs)
            removed_tidxs = {self.order[i] for i in unique_idxs}
            removed_tracks = [self.tracks[self.order[i]] for i in unique_idxs]

            # Build O(N) old_tidx -> new_tidx mapping (-1 if removed)
            n_tracks = len(self.tracks)
            old_to_new = [-1] * n_tracks
            new_tracks: list[Track] = []
            new_search: list[_SearchEntry | None] | None = (
                [] if self._search_entries is not None else None
            )
            old_search = self._search_entries
            for old_i in range(n_tracks):
                if old_i in removed_tidxs:
                    continue
                old_to_new[old_i] = len(new_tracks)
                new_tracks.append(self.tracks[old_i])
                if new_search is not None and old_search is not None:
                    new_search.append(old_search[old_i] if old_i < len(old_search) else None)

            # Build O(N) old_order_idx -> new_order_idx mapping for history/pos adjustment
            old_order_to_new = [-1] * n_order
            new_order: list[int] = []
            for old_oi, old_tidx in enumerate(self.order):
                if old_oi in removed_order_set:
                    continue
                old_order_to_new[old_oi] = len(new_order)
                new_order.append(old_to_new[old_tidx])

            # Compute new pos
            new_n = len(new_order)
            if new_n == 0:
                new_pos = 0
            elif self.pos < n_order and old_order_to_new[self.pos] >= 0:
                new_pos = old_order_to_new[self.pos]
            else:
                # Current index was removed: count surviving items strictly before old pos
                kept_before = sum(1 for i in range(self.pos) if i not in removed_order_set)
                new_pos = min(kept_before, new_n - 1)

            self.tracks = new_tracks
            self.order = new_order
            self.pos = new_pos
            self._search_entries = new_search

            if self.unfiltered_order is not None:
                self.unfiltered_order = [
                    old_to_new[t] for t in self.unfiltered_order if old_to_new[t] >= 0
                ]
            if self.queue:
                self.queue = deque(old_to_new[t] for t in self.queue if 0 <= t < n_tracks and old_to_new[t] >= 0)
                self._rebuild_queue_counts_locked()

            if self._override_track_idx is not None:
                ov = self._override_track_idx
                mapped = old_to_new[ov] if 0 <= ov < n_tracks else -1
                self._override_track_idx = mapped if mapped >= 0 else None

            if self.history_stack:
                self.history_stack = [
                    old_order_to_new[h]
                    for h in self.history_stack
                    if 0 <= h < n_order and old_order_to_new[h] >= 0
                ]

            if not (self._is_identity_order and self.unfiltered_order is None):
                self._is_identity_order = False
            self._invalidate_all_indices_locked()
            return removed_tracks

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
            item = self.order.pop(src)
            self.order.insert(dst, item)
            # O(1) current position tracking (no O(N) list.index scan!)
            p = self.pos
            if p == src:
                self.pos = dst
            elif src < p <= dst:
                self.pos = p - 1
            elif dst <= p < src:
                self.pos = p + 1
            self._is_identity_order = False
            self._invalidate_order_index_locked()

    def deduplicate(self) -> int:
        """Remove duplicate tracks (by normalized absolute path), preserving first occurrence.

        Returns the number of duplicate tracks removed.
        """
        with self._lock:
            n_tracks = len(self.tracks)
            if n_tracks <= 1:
                return 0

            fast_abs_exp = _fast_abspath_expanduser
            cur_track = self.current()
            cur_norm = fast_abs_exp(cur_track.path) if cur_track is not None else None

            base_order = self.unfiltered_order if self.unfiltered_order is not None else self.order
            seen_paths: dict[str, int] = {}  # norm_path -> new_tidx
            old_to_new = [-1] * n_tracks
            new_tracks: list[Track] = []
            tracks = self.tracks

            # Iterate in base play order first, then any stray track indices
            for old_i in base_order:
                if old_to_new[old_i] >= 0:
                    continue
                tr = tracks[old_i]
                norm = fast_abs_exp(tr.path)
                existing = seen_paths.get(norm)
                if existing is not None:
                    old_to_new[old_i] = existing
                else:
                    new_i = len(new_tracks)
                    seen_paths[norm] = new_i
                    old_to_new[old_i] = new_i
                    new_tracks.append(tr)

            if len(seen_paths) < n_tracks:
                for old_i in range(n_tracks):
                    if old_to_new[old_i] >= 0:
                        continue
                    tr = tracks[old_i]
                    norm = fast_abs_exp(tr.path)
                    existing = seen_paths.get(norm)
                    if existing is not None:
                        old_to_new[old_i] = existing
                    else:
                        new_i = len(new_tracks)
                        seen_paths[norm] = new_i
                        old_to_new[old_i] = new_i
                        new_tracks.append(tr)

            removed_count = n_tracks - len(new_tracks)
            if removed_count == 0:
                return 0

            def _remap_unique(seq: list[int]) -> list[int]:
                seen_new: set[int] = set()
                seen_add = seen_new.add
                out: list[int] = []
                append = out.append
                for idx in seq:
                    if 0 <= idx < n_tracks:
                        ni = old_to_new[idx]
                        if ni >= 0 and ni not in seen_new:
                            seen_add(ni)
                            append(ni)
                return out

            self.tracks = new_tracks
            self.order = _remap_unique(self.order)
            if self.unfiltered_order is not None:
                self.unfiltered_order = _remap_unique(self.unfiltered_order)

            if self.queue:
                self.queue = deque(
                    old_to_new[i] for i in self.queue if 0 <= i < n_tracks and old_to_new[i] >= 0
                )
                self._rebuild_queue_counts_locked()

            if self._override_track_idx is not None:
                ov = self._override_track_idx
                mapped = old_to_new[ov] if 0 <= ov < n_tracks else -1
                self._override_track_idx = mapped if mapped >= 0 else None

            if cur_norm is not None and cur_norm in seen_paths:
                canon_tidx = seen_paths[cur_norm]
                try:
                    self.pos = self.order.index(canon_tidx)
                except ValueError:
                    self.pos = min(self.pos, max(0, len(self.order) - 1))
            else:
                self.pos = min(self.pos, max(0, len(self.order) - 1))

            if self.history_stack:
                new_n = len(self.order)
                self.history_stack = [h for h in self.history_stack if 0 <= h < new_n]

            self._is_identity_order = False
            self._search_entries = None
            self._invalidate_all_indices_locked()
            return removed_count

    # ---- UI Windowing -----------------------------------------------------

    def get_window(self, start: int, count: int) -> list[tuple[int, Track, bool]]:
        """Return ``[(order_idx, track, is_queued), ...]`` for UI list rendering."""
        with self._lock:
            order = self.order
            n = len(order)
            if count <= 0 or n == 0:
                return []
            s = 0 if start < 0 else int(start)
            e = s + int(count)
            if e > n:
                e = n
            if s >= e:
                return []
            tracks = self.tracks
            if not self.queue:
                return [(i, tracks[tidx], False) for i, tidx in enumerate(order[s:e], s)]
            q_counts = self._get_queue_counts_locked()
            return [(i, tracks[tidx], tidx in q_counts) for i, tidx in enumerate(order[s:e], s)]
