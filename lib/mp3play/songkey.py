"""Canonical, loose song identity hashing for library deduplication.

The key is intentionally tolerant to the ways the same recording is written
across metadata providers (case, punctuation, accents, ``feat.`` credits,
remaster/year suffixes, ``Official Video``/``Lyrics`` noise) while preserving
meaningful version qualifiers such as ``live``, ``acoustic`` and ``remix``.
"""

from __future__ import annotations

import hashlib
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
_SONG_KEY_PREFIX_LEN = len(SONG_KEY_PREFIX)
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")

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
_NOISE_AND_YEAR_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(p) for p in _NOISE_PHRASES)
    + r"|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(m) for m in _VERSION_MARKERS) + r")\b",
    re.IGNORECASE,
)
_ARTIST_SPLIT_RE = re.compile(
    r"\s*(?:,|;|/|\||&|\+|\b(?:feat|ft|featuring|with|vs|versus|x)\b\.?)\s*",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+", re.ASCII)
_WORD_SPLIT_RE = re.compile(r"[\s_\-]+")
_TRAILING_SEP_RE = re.compile(r"\s*[-–—]\s*$")
_IS_POSIX = os.name == "posix"


def _strip_accents(text: str) -> str:
    if text.isascii():
        return text
    decomposed = unicodedata.normalize("NFKD", text)
    return _COMBINING_RE.sub("", decomposed)


def _basic_clean(text: str) -> str:
    if not text:
        return ""
    s = text if type(text) is str else str(text)
    if s.isascii():
        s = s.lower()
        if "`" in s:
            s = s.replace("`", "'")
    else:
        s = _strip_accents(s).casefold()
        if "’" in s:
            s = s.replace("’", "'")
        if "`" in s:
            s = s.replace("`", "'")
    return " ".join(s.split())


def _remove_noise_phrases(text: str) -> str:
    if not text:
        return ""
    out = _NOISE_AND_YEAR_RE.sub(" ", text)
    return " ".join(out.split())


def _has_version_marker(text: str) -> bool:
    low = text if text.isascii() else text.casefold()
    return _VERSION_RE.search(low) is not None


def _normalize_words(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", _basic_clean(text)).strip()


def _normalize_words_clean(cleaned_text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", cleaned_text).strip()


def canonical_title(title: str) -> str:
    """Return a loose canonical title while preserving meaningful version markers."""
    raw = _basic_clean(title)
    if not raw:
        return ""

    # Pull out bracketed segments. Noise-only segments are dropped; segments
    # containing version markers (live/remix/acoustic/...) are retained.
    kept_versions: list[str] = []

    if "(" in raw or "[" in raw or "{" in raw:

        def _replace_bracket(match: re.Match[str]) -> str:
            inner = match.group(1).strip()
            if not inner:
                return " "
            # Strip featured-artist credits even when they are the whole bracket.
            if "feat" in inner or "ft" in inner or "with" in inner:
                inner_no_feat = _FEAT_TAIL_RE.sub("", " " + inner).strip()
            else:
                inner_no_feat = inner
            if not inner_no_feat:
                return " "
            if _VERSION_RE.search(inner_no_feat) is not None:
                cleaned = _remove_noise_phrases(inner_no_feat)
                if "feat" in cleaned or "ft" in cleaned or "with" in cleaned:
                    cleaned = _FEAT_TAIL_RE.sub("", " " + cleaned).strip()
                if cleaned:
                    kept_versions.append(cleaned)
                return " "
            # Drop noise and unknown descriptive brackets to stay loose.
            return " "

        base = _PARENS_RE.sub(_replace_bracket, raw)
    else:
        base = raw

    if "feat" in base or "ft" in base or "with" in base:
        base = _FEAT_TAIL_RE.sub("", " " + base).strip()
    base = _remove_noise_phrases(base)
    # Remove trailing separators left by dropped suffixes.
    if base and base[-1] in "-–—":
        base = _TRAILING_SEP_RE.sub("", base)
    base = _normalize_words_clean(base)
    if not kept_versions:
        return base
    parts = [base] if base else []
    for ver in kept_versions:
        ver_norm = _normalize_words_clean(ver)
        if ver_norm and ver_norm not in parts:
            parts.append(ver_norm)
    return " ".join(parts)


def canonical_artist(artist: str) -> str:
    """Return the primary canonical artist, ignoring featured collaborators."""
    raw = _basic_clean(artist)
    if not raw:
        return ""
    if " ft." in raw:
        raw = raw.replace(" ft.", " ft ")
    if "feat." in raw:
        raw = raw.replace("feat.", "feat ")
    # Keep the first credited artist for stable matching across provider styles.
    primary = _ARTIST_SPLIT_RE.split(raw, maxsplit=1)[0]
    primary = _remove_noise_phrases(primary)
    return _normalize_words_clean(primary)


def _key_from_canonical(title_c: str, artist_c: str) -> str:
    payload = f"{title_c}\x1f{artist_c}".encode("utf-8")
    return SONG_KEY_PREFIX + hashlib.sha256(payload).hexdigest()


def song_key(title: str, artist: str) -> str:
    """Compute the canonical song key for a title and singer/artist pair."""
    return _key_from_canonical(canonical_title(title), canonical_artist(artist))


def filename_artist_title(path: str | os.PathLike[str]) -> tuple[str, str]:
    """Extract an approximate ``(title, artist)`` pair from a filename stem."""
    raw_path = path if type(path) is str else os.fspath(path)
    if _IS_POSIX:
        slash = raw_path.rfind("/")
        base = raw_path[slash + 1 :] if slash >= 0 else raw_path
        dot = base.rfind(".")
        stem = base[:dot] if dot > 0 else base
    else:
        stem = os.path.splitext(os.path.basename(raw_path))[0]
    for sep in (" - ", " – ", " — ", "_-_", "__"):
        if sep in stem:
            artist, title = stem.split(sep, 1)
            artist_s = artist.strip()
            title_s = title.strip()
            if artist_s and title_s:
                return title_s, artist_s
    return stem.strip(), ""


def song_key_from_filename(path: str | os.PathLike[str]) -> str:
    title, artist = filename_artist_title(path)
    return song_key(title, artist)


def is_song_key(value: str) -> bool:
    """Return whether ``value`` looks like a generated mp3play song key."""
    if not value.startswith(SONG_KEY_PREFIX):
        return False
    digest = value[_SONG_KEY_PREFIX_LEN:]
    return len(digest) == 64 and all(c in _HEX_CHARS for c in digest)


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
