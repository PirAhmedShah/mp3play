"""Canonical, loose song identity hashing for library deduplication.

The key is intentionally tolerant to the ways the same recording is written
across metadata providers (case, punctuation, accents, ``feat.`` credits,
remaster/year suffixes, ``Official Video``/``Lyrics`` noise) while preserving
meaningful version qualifiers such as ``live``, ``acoustic`` and ``remix``.
"""

from __future__ import annotations

import os
import re
import unicodedata

__all__ = [
    "SONG_KEY_PREFIX",
    "canonical_artist",
    "canonical_title",
    "filename_artist_title",
    "is_song_key",
    "song_key",
    "song_key_from_filename",
]

SONG_KEY_PREFIX = "mp3play:v1:"

_COMBINING_RE = re.compile(r"[\u0300-\u036f]")
_PARENS_RE = re.compile(r"[\(\[\{]([^()\[\]{}]*)[\)\]\}]")
_FEAT_TAIL_RE = re.compile(
    r"\s+(?:feat\.?|ft\.?|featuring|with)\s+.*$",
    re.IGNORECASE,
)
_NOISE_PHRASES: tuple[str, ...] = (
    "official music video",
    "official lyric video",
    "official video",
    "official audio",
    "lyric video",
    "lyrics video",
    "lyrics",
    "visualizer",
    "audio only",
    "remastered",
    "remaster",
    "radio edit",
    "single version",
    "album version",
    "explicit",
    "clean version",
    "hd",
    "hq",
)
_VERSION_MARKERS: tuple[str, ...] = (
    "live",
    "acoustic",
    "unplugged",
    "remix",
    "instrumental",
    "demo",
    "karaoke",
    "acapella",
    "a cappella",
    "extended",
    "edit",
    "orchestral",
    "piano",
    "sped up",
    "slowed",
    "nightcore",
)
_ARTIST_SPLIT_RE = re.compile(
    r"\s*(?:,|;|/|\||&|\+|\b(?:feat|ft|featuring|with|vs|versus|x)\b\.?)\s*",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+", re.ASCII)
_WORD_SPLIT_RE = re.compile(r"[\s_\-]+")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return _COMBINING_RE.sub("", decomposed)


def _basic_clean(text: str) -> str:
    s = _strip_accents(str(text or "")).casefold()
    s = s.replace("’", "'").replace("`", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _remove_noise_phrases(text: str) -> str:
    out = text
    for phrase in _NOISE_PHRASES:
        out = re.sub(rf"\b{re.escape(phrase)}\b", " ", out, flags=re.IGNORECASE)
    # Remove standalone years left behind by "Remastered 2011" / "2015 Remaster"
    out = _YEAR_RE.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip()


def _has_version_marker(text: str) -> bool:
    low = text.casefold()
    return any(re.search(rf"\b{re.escape(mark)}\b", low) for mark in _VERSION_MARKERS)


def _normalize_words(text: str) -> str:
    s = _NON_ALNUM_RE.sub(" ", _basic_clean(text))
    return re.sub(r"\s+", " ", s).strip()


def canonical_title(title: str) -> str:
    """Return a loose canonical title while preserving meaningful version markers."""
    raw = _basic_clean(title)
    if not raw:
        return ""

    # Pull out bracketed segments. Noise-only segments are dropped; segments
    # containing version markers (live/remix/acoustic/...) are retained.
    kept_versions: list[str] = []

    def _replace_bracket(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return " "
        # Strip featured-artist credits even when they are the whole bracket.
        inner_no_feat = _FEAT_TAIL_RE.sub("", " " + inner).strip()
        if not inner_no_feat:
            return " "
        if _has_version_marker(inner_no_feat):
            cleaned = _remove_noise_phrases(inner_no_feat)
            cleaned = _FEAT_TAIL_RE.sub("", " " + cleaned).strip()
            if cleaned:
                kept_versions.append(cleaned)
            return " "
        # Drop common noise brackets such as "(Official Audio)" or "(2011 Remaster)".
        cleaned = _remove_noise_phrases(inner_no_feat)
        if not cleaned or not _normalize_words(cleaned):
            return " "
        # Unknown descriptive suffix (e.g. "- Bonus Track"): drop it to stay loose.
        return " "

    base = _PARENS_RE.sub(_replace_bracket, raw)
    base = _FEAT_TAIL_RE.sub("", " " + base).strip()
    base = _remove_noise_phrases(base)
    # Remove trailing separators left by dropped suffixes.
    base = re.sub(r"\s*[-–—]\s*$", "", base)
    base = _normalize_words(base)
    parts = [base] if base else []
    for ver in kept_versions:
        ver_norm = _normalize_words(ver)
        if ver_norm and ver_norm not in parts:
            parts.append(ver_norm)
    return " ".join(parts)


def canonical_artist(artist: str) -> str:
    """Return the primary canonical artist, ignoring featured collaborators."""
    raw = _basic_clean(artist)
    if not raw:
        return ""
    raw = raw.replace(" ft.", " ft ").replace("feat.", "feat ")
    # Keep the first credited artist for stable matching across provider styles.
    primary = _ARTIST_SPLIT_RE.split(raw, maxsplit=1)[0]
    primary = _remove_noise_phrases(primary)
    return _normalize_words(primary)


def _key_from_canonical(title_c: str, artist_c: str) -> str:
    import hashlib

    payload = f"{title_c}\x1f{artist_c}".encode("utf-8")
    return SONG_KEY_PREFIX + hashlib.sha256(payload).hexdigest()


def song_key(title: str, artist: str) -> str:
    """Compute the canonical song key for a title and singer/artist pair."""
    ct = canonical_title(title)
    ca = canonical_artist(artist)
    return _key_from_canonical(ct, ca)


def filename_artist_title(path: str | os.PathLike[str]) -> tuple[str, str]:
    """Extract an approximate ``(title, artist)`` pair from a filename stem."""
    stem = os.path.splitext(os.path.basename(os.fspath(path)))[0]
    for sep in (" - ", " – ", " — ", "_-_", "__"):
        if sep in stem:
            artist, title = stem.split(sep, 1)
            if artist.strip() and title.strip():
                return title.strip(), artist.strip()
    return stem.strip(), ""


def song_key_from_filename(path: str | os.PathLike[str]) -> str:
    title, artist = filename_artist_title(path)
    return song_key(title, artist)


def is_song_key(value: str) -> bool:
    """Return whether ``value`` looks like a generated mp3play song key."""
    if not value.startswith(SONG_KEY_PREFIX):
        return False
    digest = value[len(SONG_KEY_PREFIX) :]
    return len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)


def key_for_metadata(title: str, artist: str, path: str | os.PathLike[str]) -> str:
    """Compute a key from tags when present, falling back to filename components."""
    t = (title or "").strip()
    a = (artist or "").strip()
    if not t or not a:
        f_title, f_artist = filename_artist_title(path)
        t = t or f_title
        a = a or f_artist
    return song_key(t, a)


# Split helper retained for downloader/tests without exposing private regex state.
def title_words(text: str) -> tuple[str, ...]:
    """Return canonical normalized title words (used by candidate scoring)."""
    return tuple(w for w in _WORD_SPLIT_RE.split(canonical_title(text)) if w)
