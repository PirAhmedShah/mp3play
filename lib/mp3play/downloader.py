"""Audio acquisition via yt-dlp search + ffmpeg tagging.

Searches YouTube first and falls back to SoundCloud (both through yt-dlp).
Candidate results are scored against the canonical Spotify title/artist and
duration, then the best audio stream is transcoded to the configured format,
tagged with canonical metadata, and atomically moved into ``~/Music/``.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import math
import os
import re
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from concurrent.futures import Future, ThreadPoolExecutor
    import subprocess

from .models import (
    DEFAULT_DOWNLOAD_FORMAT,
    DEFAULT_DOWNLOAD_QUALITY,
    DownloadProgress,
)
from .songkey import SONG_KEY_PREFIX, canonical_artist, canonical_title, song_key
from .spotify import SpotifyTrack

__all__ = [
    "DownloadCancelledError",
    "DownloadError",
    "DownloadFailureInfo",
    "DownloadProgress",
    "DownloadResult",
    "SearchCandidate",
    "TrackDownloader",
    "classify_download_error",
    "recommended_concurrent_fragments",
    "score_candidate",
    "select_candidate",
    "select_candidates",
]

_LAZY_LOCK = threading.Lock()
_ORIG_URLOPEN: Any = None
_SEQ_MATCHER_CLS: Any = None
_UNSET = object()


def recommended_concurrent_fragments(max_workers: int) -> int:
    """Scale per-worker yt-dlp fragment concurrency down at high worker counts."""
    try:
        w = int(max_workers)
    except (TypeError, ValueError):
        return _DEFAULT_CONCURRENT_FRAGMENTS
    if w <= 4:
        return _DEFAULT_CONCURRENT_FRAGMENTS
    if w <= 8:
        return 2
    return 1


def _lower_proc_priority(pid: int) -> None:
    """Best-effort lower scheduling priority (nice +10) for background subprocesses."""
    if os.name != "posix":
        return
    try:
        os.setpriority(os.PRIO_PROCESS, pid, 10)
    except (AttributeError, OSError):
        pass


def _acquire_sem_cancellable(
    sem: threading.BoundedSemaphore,
    cancel_cb: Callable[[], bool] | None,
) -> None:
    if cancel_cb is None:
        sem.acquire()
        return
    while True:
        if cancel_cb():
            raise DownloadCancelledError("download cancelled")
        if sem.acquire(timeout=_CANCEL_POLL_INTERVAL):
            if cancel_cb():
                sem.release()
                raise DownloadCancelledError("download cancelled")
            return


def _ensure_urllib() -> Any:
    global _ORIG_URLOPEN
    g = globals()
    mod = g.get("urllib")
    if mod is not None:
        return mod
    import urllib.error
    import urllib.request

    with _LAZY_LOCK:
        if _ORIG_URLOPEN is None:
            _ORIG_URLOPEN = urllib.request.urlopen
        g["urllib"] = urllib
    return urllib


def _is_urlopen_patched() -> bool:
    req_mod = sys.modules.get("urllib.request")
    if req_mod is None:
        return False
    fn = getattr(req_mod, "urlopen", None)
    if fn is None:
        return True
    if _ORIG_URLOPEN is not None and fn is not _ORIG_URLOPEN:
        return True
    return (
        getattr(fn, "__module__", None) != "urllib.request"
        or getattr(fn, "__name__", None) != "urlopen"
    )


def _get_requests() -> tuple[Any, Any]:
    g = globals()
    if "_requests" in g:
        return g["_requests"], g.get("_HTTPAdapter")
    with _LAZY_LOCK:
        if "_requests" in g:
            return g["_requests"], g.get("_HTTPAdapter")
        try:
            import requests as req_mod  # type: ignore[import-not-found]
            from requests.adapters import HTTPAdapter as adapter_cls  # type: ignore[import-not-found]
        except ImportError:
            req_mod = None
            adapter_cls = None
        g["_requests"] = req_mod
        g["_HTTPAdapter"] = adapter_cls
        return req_mod, adapter_cls


def _get_sequence_matcher() -> Any:
    global _SEQ_MATCHER_CLS
    if _SEQ_MATCHER_CLS is None:
        from difflib import SequenceMatcher

        _SEQ_MATCHER_CLS = SequenceMatcher
    return _SEQ_MATCHER_CLS


def __getattr__(name: str) -> Any:
    if name == "urllib":
        return _ensure_urllib()
    if name == "_requests":
        return _get_requests()[0]
    if name == "_HTTPAdapter":
        return _get_requests()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) mp3play/2.1"
_UNSAFE_NAME_RE = re.compile(r"[^\w\s.\-,'()&]+", re.UNICODE)
_SPACES_RE = re.compile(r"\s+")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PCT_STR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_YTDLP_CLI_PCT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
_PROGRESS_THROTTLE_SECS = 0.10
_PROGRESS_MIN_DELTA = 2.0
_DEFAULT_CONCURRENT_FRAGMENTS = 4
_MAX_CONCURRENT_FRAGMENTS = 16
_DEFAULT_SOCKET_TIMEOUT = 20.0
_DEFAULT_RETRIES = 2
_COVER_CACHE_MAX_ENTRIES = 256
_CANCEL_POLL_INTERVAL = 0.05
_TRANSIENT_ERROR_RE = re.compile(
    r"\b(?:429|500|502|503|504|too many requests|timed?\s*out|"
    r"temporarily unavailable|connection reset|remote end closed|"
    r"read timeout|rate.?limit)\b",
    re.IGNORECASE,
)
_BOT_CHECK_RE = re.compile(
    r"sign in to confirm(?:\s+you(?:'|’)?re)?\s+not a bot|not a bot|captcha|confirm your identity",
    re.IGNORECASE,
)
_AGE_RESTRICTED_RE = re.compile(
    r"age.?restricted|sign in to confirm your age|inappropriate for some users",
    re.IGNORECASE,
)
_GEO_BLOCKED_RE = re.compile(
    r"not available in your country|geo.?restrict|blocked it in your country|"
    r"uploader has not made this video available",
    re.IGNORECASE,
)
_UNAVAILABLE_RE = re.compile(
    r"video unavailable|private video|members[- ]only|has been removed|"
    r"account associated with this video has been terminated|copyright claim|"
    r"no longer available|source unavailable|track unavailable|\b404\b",
    re.IGNORECASE,
)
_RATE_LIMIT_RE = re.compile(r"\b429\b|too many requests|rate.?limit", re.IGNORECASE)
_FORBIDDEN_RE = re.compile(r"\b403\b|\bforbidden\b", re.IGNORECASE)
_NETWORK_TIMEOUT_RE = re.compile(
    r"\b(?:500|502|503|504)\b|timed?\s*out|read timeout|connection reset|"
    r"remote end closed|temporarily unavailable|network is unreachable|"
    r"name or service not known|failed to resolve|urlopen error|"
    r"connection refused|sslerror|eof occurred",
    re.IGNORECASE,
)
_FFMPEG_ERR_RE = re.compile(
    r"ffmpeg|conversion/tagging failed|tagging failed|remux|invalid data found|"
    r"libmp3lame|libopus|encoder|transcod",
    re.IGNORECASE,
)
_MISSING_DEP_RE = re.compile(
    r"yt-dlp is not installed|ffmpeg is required|executable not found",
    re.IGNORECASE,
)
_DISK_ERR_RE = re.compile(
    r"no space left|permission denied|read-only file system|disk full|"
    r"file name too long|errno 28|errno 13|could not place final|"
    r"could not allocate destination",
    re.IGNORECASE,
)
_NO_MATCH_RE = re.compile(
    r"no good match|no matching audio source|produced no audio file",
    re.IGNORECASE,
)
_PREVIEW_ONLY_RE = re.compile(
    r"preview clip|is a preview",
    re.IGNORECASE,
)
_FORMAT_UNAVAILABLE_RE = re.compile(
    r"requested format is not available|only images are available|"
    r"signature solving failed|n challenge solving failed",
    re.IGNORECASE,
)
_DURATION_MISMATCH_RE = re.compile(
    r"duration\s+\d+(?:\.\d+)?s?\s+does not match expected",
    re.IGNORECASE,
)
_AUTH_COOKIE_ERR_RE = re.compile(
    r"could not find .+ cookies database|cannot find .+ cookies|"
    r"failed to decrypt .+ cookie|unsupported browser specified for cookies|"
    r"unsupported keyring specified for cookies|cookiefile .*not found|"
    r"invalid cookies from browser|secretstorage not available|"
    r"failed to load cookies|keyring .*not available",
    re.IGNORECASE,
)
_MAX_CANDIDATES_PER_SOURCE = 3
_CANDIDATE_FALLBACK_CATEGORIES = frozenset(
    (
        "unavailable",
        "geo_blocked",
        "age_restricted",
        "forbidden",
        "ffmpeg_encode_error",
        "preview_only",
        "format_unavailable",
        "duration_mismatch",
    )
)
_FATAL_LOCAL_CATEGORIES = frozenset(("missing_dependency", "disk_error", "auth_error"))
_TRANSIENT_CATEGORIES = frozenset(("rate_limited", "network_timeout"))
_SECONDARY_FAILURE_CATEGORIES = frozenset(("no_match", "preview_only", "duration_mismatch"))

SUPPORTED_COOKIE_BROWSERS = frozenset(
    ("brave", "chrome", "chromium", "edge", "firefox", "opera", "safari", "vivaldi", "whale")
)
_CHROMIUM_COOKIE_BROWSERS = frozenset(
    ("brave", "chrome", "chromium", "edge", "vivaldi", "whale")
)
_BROWSER_SPEC_RE = re.compile(
    r"""(?x)
    (?P<name>[^+:]+)
    (?:\s*\+\s*(?P<keyring>[^:]+))?
    (?:\s*:\s*(?!:)(?P<profile>.+?))?
    (?:\s*::\s*(?P<container>.+))?
    """
)


def parse_browser_cookie_spec(
    spec: str,
) -> tuple[str, str | None, str | None, str | None]:
    """Parse yt-dlp's ``BROWSER[+KEYRING][:PROFILE][::CONTAINER]`` syntax."""
    raw = str(spec or "").strip()
    mobj = _BROWSER_SPEC_RE.fullmatch(raw)
    if not mobj:
        raise ValueError(f"invalid browser cookie spec: {raw!r}")
    browser = (mobj.group("name") or "").strip().lower()
    if browser not in SUPPORTED_COOKIE_BROWSERS:
        allowed = ", ".join(sorted(SUPPORTED_COOKIE_BROWSERS))
        raise ValueError(
            f"unsupported browser '{browser}' (supported: {allowed})"
        )
    keyring = (mobj.group("keyring") or "").strip().upper() or None
    profile = (mobj.group("profile") or "").strip() or None
    container = (mobj.group("container") or "").strip() or None
    return (browser, profile, keyring, container)


def format_browser_cookie_spec(
    browser: str,
    profile: str | None = None,
    keyring: str | None = None,
    container: str | None = None,
) -> str:
    """Serialize a parsed browser cookie tuple back to yt-dlp CLI syntax."""
    out = browser.strip().lower()
    if keyring:
        out += f"+{keyring.strip().lower()}"
    if profile:
        out += f":{profile.strip()}"
    if container:
        out += f"::{container.strip()}"
    return out


def chromium_browser_data_dir(
    browser_name: str, *, home_dir: str | None = None
) -> str | None:
    """Return the platform default user-data directory for Chromium browsers."""
    b = browser_name.strip().lower()
    if b not in _CHROMIUM_COOKIE_BROWSERS:
        return None
    home = os.path.expanduser("~") if home_dir is None else os.path.abspath(home_dir)
    if sys.platform in ("cygwin", "win32"):
        local_app = os.environ.get("LOCALAPPDATA") or os.path.join(
            home, "AppData", "Local"
        )
        rel_map = {
            "brave": os.path.join("BraveSoftware", "Brave-Browser", "User Data"),
            "chrome": os.path.join("Google", "Chrome", "User Data"),
            "chromium": os.path.join("Chromium", "User Data"),
            "edge": os.path.join("Microsoft", "Edge", "User Data"),
            "vivaldi": os.path.join("Vivaldi", "User Data"),
            "whale": os.path.join("Naver", "Naver Whale", "User Data"),
        }
        return os.path.join(local_app, rel_map[b])
    if sys.platform == "darwin":
        app_support = os.path.join(home, "Library", "Application Support")
        rel_map = {
            "brave": os.path.join("BraveSoftware", "Brave-Browser"),
            "chrome": os.path.join("Google", "Chrome"),
            "chromium": "Chromium",
            "edge": "Microsoft Edge",
            "vivaldi": "Vivaldi",
            "whale": os.path.join("Naver", "Whale"),
        }
        return os.path.join(app_support, rel_map[b])
    xdg_cfg = (
        os.environ.get("XDG_CONFIG_HOME")
        if home_dir is None
        else None
    ) or os.path.join(home, ".config")
    rel_map = {
        "brave": os.path.join("BraveSoftware", "Brave-Browser"),
        "chrome": "google-chrome",
        "chromium": "chromium",
        "edge": "microsoft-edge",
        "vivaldi": "vivaldi",
        "whale": "naver-whale",
    }
    return os.path.join(xdg_cfg, rel_map[b])


def list_chromium_profiles(
    browser_name: str, *, home_dir: str | None = None
) -> list[tuple[str, str]]:
    """Return ``[(folder_name, display_name), ...]`` for a Chromium browser."""
    data_dir = chromium_browser_data_dir(browser_name, home_dir=home_dir)
    if not data_dir or not os.path.isdir(data_dir):
        return []
    display_by_folder: dict[str, str] = {}
    local_state = os.path.join(data_dir, "Local State")
    if os.path.isfile(local_state):
        try:
            import json

            with open(local_state, "r", encoding="utf-8", errors="replace") as fh:
                parsed = json.load(fh)
            info_cache = parsed.get("profile", {}).get("info_cache", {})
            if isinstance(info_cache, dict):
                for folder, meta in info_cache.items():
                    if isinstance(folder, str) and isinstance(meta, dict):
                        disp = str(meta.get("name") or "").strip()
                        display_by_folder[folder] = disp
        except Exception:
            pass
    folders: set[str] = set()
    try:
        for entry in os.scandir(data_dir):
            if not entry.is_dir():
                continue
            name = entry.name
            if (
                name in display_by_folder
                or name == "Default"
                or name.startswith("Profile ")
                or os.path.isfile(os.path.join(entry.path, "Cookies"))
                or os.path.isfile(os.path.join(entry.path, "Network", "Cookies"))
            ):
                folders.add(name)
    except OSError:
        pass
    out = [(folder, display_by_folder.get(folder, "")) for folder in sorted(folders)]
    return out


def resolve_browser_cookie_spec(
    spec: str, *, home_dir: str | None = None
) -> tuple[str, tuple[str, str | None, str | None, str | None], str | None]:
    """Normalize a browser cookie spec and map Chromium display names to folders.

    Chrome stores profiles in directories like ``Default`` or ``Profile 2``
    even when the UI shows a custom name like ``Addax3``. When a user passes
    ``chrome:addax3``, this looks up ``Local State`` and maps it to
    ``chrome:Profile 2``.
    """
    browser, profile, keyring, container = parse_browser_cookie_spec(spec)
    note: str | None = None
    if profile and browser in _CHROMIUM_COOKIE_BROWSERS:
        expanded = os.path.expanduser(profile)
        data_dir = chromium_browser_data_dir(browser, home_dir=home_dir)
        direct_exists = os.path.isdir(expanded) or (
            bool(data_dir) and os.path.isdir(os.path.join(data_dir, profile))
        )
        if not direct_exists and data_dir and os.path.isdir(data_dir):
            profiles = list_chromium_profiles(browser, home_dir=home_dir)
            low = profile.lower()
            # 1) Case-insensitive folder name match (e.g. "profile 2" -> "Profile 2")
            matched: tuple[str, str] | None = None
            for folder, disp in profiles:
                if folder.lower() == low:
                    matched = (folder, disp)
                    break
            # 2) Case-insensitive UI display name match (e.g. "addax3" -> "Profile 2")
            if matched is None:
                for folder, disp in profiles:
                    if disp and disp.lower() == low:
                        matched = (folder, disp)
                        break
            if matched is not None:
                folder, disp = matched
                old_profile = profile
                profile = folder
                disp_part = f" ({disp})" if disp else ""
                note = (
                    f"resolved {browser} profile '{old_profile}' -> "
                    f"'{folder}'{disp_part}"
                )
    normalized = format_browser_cookie_spec(browser, profile, keyring, container)
    return normalized, (browser, profile, keyring, container), note

_VERSION_WORDS = (
    "live",
    "acoustic",
    "unplugged",
    "remix",
    "instrumental",
    "demo",
    "karaoke",
    "acapella",
    "a cappella",
    "sped up",
    "slowed",
    "nightcore",
    "reaction",
    "cover",
)
_VERSION_WORDS_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _VERSION_WORDS) + r")\b"
)
_OFFICIAL_HINT_RE = re.compile(r"\b(?:topic|official audio|official)\b")
_DURATION_ABS_TOLERANCE_SECS = 25.0
_DURATION_REL_TOLERANCE = 0.22
_SOUNDCLOUD_PREVIEW_MAX_SECS = 35.0
_MIN_ARTIST_SCORE = 0.25


def _is_soundcloud_source(source: str = "", url: str = "") -> bool:
    if source and source.lower().startswith("scsearch"):
        return True
    if url and "soundcloud.com" in url.lower():
        return True
    return False


def _is_soundcloud_preview_duration(expected_s: float, actual_s: float) -> bool:
    """Return True when ``actual_s`` looks like SoundCloud's 30s Go+ preview clip."""
    if actual_s <= 0.0:
        return False
    if actual_s <= _SOUNDCLOUD_PREVIEW_MAX_SECS and (
        expected_s <= 0.0 or expected_s > 40.0
    ):
        return True
    return False


def _duration_mismatch_rejected(expected_s: float, actual_s: float) -> bool:
    """Return True when ``actual_s`` is far too different from ``expected_s``.

    Prevents short preview/sample clips (e.g. SoundCloud's 30-second preview
    streams) and long loops/compilations from being accepted as the track.
    """
    if expected_s <= 0.0 or actual_s <= 0.0:
        return False
    diff = abs(actual_s - expected_s)
    tolerance = expected_s * _DURATION_REL_TOLERANCE
    if tolerance < _DURATION_ABS_TOLERANCE_SECS:
        tolerance = _DURATION_ABS_TOLERANCE_SECS
    return diff > tolerance


@dataclass(frozen=True, slots=True)
class DownloadFailureInfo:
    """Structured, actionable diagnosis for a failed track download."""

    category: str
    reason: str
    hint: str = ""
    retryable: bool = True
    detail: str = ""

    @property
    def summary(self) -> str:
        return f"{self.reason} — {self.hint}" if self.hint else self.reason


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """Structured outcome for :meth:`TrackDownloader.download_with_result`."""

    track: SpotifyTrack
    status: str  # "downloaded", "failed", "cancelled"
    path: str | None = None
    error: str = ""
    category: str = ""
    reason: str = ""
    hint: str = ""
    retryable: bool = False
    attempts: int = 0


class DownloadError(RuntimeError):
    """Raised when a track cannot be searched, downloaded, or converted."""

    def __init__(
        self,
        message: str = "",
        *,
        category: str | None = None,
        reason: str | None = None,
        hint: str | None = None,
        retryable: bool | None = None,
        attempts: int = 0,
        failure_info: DownloadFailureInfo | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.reason = reason
        self.hint = hint
        self.retryable = retryable
        self.attempts = int(attempts)
        self.failure_info = failure_info


class DownloadCancelledError(DownloadError):
    """Raised when a download is cancelled before or during acquisition."""


def _clean_error_detail(text: str, *, max_len: int = 160) -> str:
    clean = " ".join(str(text or "").strip().split())
    if len(clean) > max_len:
        return clean[: max_len - 1].rstrip() + "…"
    return clean


def classify_download_error(error: BaseException | str) -> DownloadFailureInfo:
    """Classify a raw download/search/encode error into an actionable diagnosis."""
    if isinstance(error, DownloadCancelledError):
        return DownloadFailureInfo(
            category="cancelled",
            reason="Download cancelled",
            hint="",
            retryable=False,
            detail=_clean_error_detail(str(error)),
        )
    if isinstance(error, DownloadError) and error.failure_info is not None:
        return error.failure_info
    raw = _clean_error_detail(str(error))
    if isinstance(error, DownloadError) and error.category:
        return DownloadFailureInfo(
            category=error.category,
            reason=error.reason or raw or "Download failed",
            hint=error.hint or "",
            retryable=True if error.retryable is None else bool(error.retryable),
            detail=raw,
        )
    if _AUTH_COOKIE_ERR_RE.search(raw):
        if "secretstorage" in raw.lower():
            hint = (
                "Install `secretstorage` (`pip install secretstorage` or `apt install python3-secretstorage`) "
                "for Linux Chrome cookies, or use `auth cookies <cookies.txt>` / `auth browser firefox`"
            )
        else:
            hint = (
                "Check `auth status` or update `auth browser <browser>:<profile>` "
                "(Chrome uses folder names like `Profile 2`)"
            )
        return DownloadFailureInfo(
            category="auth_error",
            reason="Browser/cookie authentication error",
            hint=hint,
            retryable=False,
            detail=raw,
        )
    if _BOT_CHECK_RE.search(raw):
        return DownloadFailureInfo(
            category="bot_check",
            reason="YouTube bot check triggered",
            hint="Lower workers (`-j 2` / `spotify workers 2`), wait, or sign in via `--cookies-from-browser firefox` / `--cookies`",
            retryable=True,
            detail=raw,
        )
    if _RATE_LIMIT_RE.search(raw):
        return DownloadFailureInfo(
            category="rate_limited",
            reason="Rate limited (HTTP 429)",
            hint="Retry later or lower workers (`spotify workers 2`)",
            retryable=True,
            detail=raw,
        )
    if _AGE_RESTRICTED_RE.search(raw):
        return DownloadFailureInfo(
            category="age_restricted",
            reason="Age-restricted source",
            hint="Requires account sign-in or alternate upload",
            retryable=False,
            detail=raw,
        )
    if _GEO_BLOCKED_RE.search(raw):
        return DownloadFailureInfo(
            category="geo_blocked",
            reason="Region-blocked source",
            hint="Try retrying via alternate source or VPN",
            retryable=False,
            detail=raw,
        )
    if _UNAVAILABLE_RE.search(raw):
        return DownloadFailureInfo(
            category="unavailable",
            reason="Source video/track unavailable or private",
            hint="Try retrying or check track availability",
            retryable=False,
            detail=raw,
        )
    if _FORBIDDEN_RE.search(raw):
        return DownloadFailureInfo(
            category="forbidden",
            reason="Access forbidden (HTTP 403)",
            hint="Retry or update yt-dlp (`pip install -U yt-dlp`)",
            retryable=True,
            detail=raw,
        )
    if _NETWORK_TIMEOUT_RE.search(raw):
        return DownloadFailureInfo(
            category="network_timeout",
            reason="Network timeout or connection error",
            hint="Check connection and retry",
            retryable=True,
            detail=raw,
        )
    if _MISSING_DEP_RE.search(raw):
        return DownloadFailureInfo(
            category="missing_dependency",
            reason="Missing yt-dlp or ffmpeg",
            hint="Install yt-dlp and ffmpeg on PATH",
            retryable=False,
            detail=raw,
        )
    if _DISK_ERR_RE.search(raw):
        return DownloadFailureInfo(
            category="disk_error",
            reason="Filesystem/permission error",
            hint="Check music directory permissions and free disk space",
            retryable=False,
            detail=raw,
        )
    if _FFMPEG_ERR_RE.search(raw):
        return DownloadFailureInfo(
            category="ffmpeg_encode_error",
            reason="FFmpeg conversion/tagging failed",
            hint="Check ffmpeg codec support or retry another format",
            retryable=False,
            detail=raw,
        )
    if _PREVIEW_ONLY_RE.search(raw):
        return DownloadFailureInfo(
            category="preview_only",
            reason="Only a preview clip is available (rejected)",
            hint="Skipped preview stream; retry when a full source is available",
            retryable=False,
            detail=raw,
        )
    if _FORMAT_UNAVAILABLE_RE.search(raw):
        return DownloadFailureInfo(
            category="format_unavailable",
            reason="No downloadable audio format available",
            hint="Ensure a JS runtime (node/deno) + yt-dlp-ejs are available or update yt-dlp",
            retryable=False,
            detail=raw,
        )
    if _DURATION_MISMATCH_RE.search(raw):
        return DownloadFailureInfo(
            category="duration_mismatch",
            reason="Audio duration does not match track",
            hint="Skipped mismatched audio; retry later",
            retryable=False,
            detail=raw,
        )
    if _NO_MATCH_RE.search(raw):
        return DownloadFailureInfo(
            category="no_match",
            reason="No matching audio found",
            hint="Check title/artist or retry later",
            retryable=False,
            detail=raw,
        )
    return DownloadFailureInfo(
        category="unknown",
        reason=raw or "Download failed",
        hint="Retry download",
        retryable=True,
        detail=raw,
    )


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    """One candidate returned by a yt-dlp search."""

    url: str
    title: str
    uploader: str = ""
    duration_secs: float = 0.0
    source: str = ""
    score: float = 0.0

    @property
    def display_name(self) -> str:
        return self.title or self.url


def _words(text: str) -> tuple[str, ...]:
    c = canonical_title(text)
    return tuple(c.split()) if c else ()


def _coverage(expected: tuple[str, ...], actual: set[str]) -> float:
    n = len(expected)
    if n == 0:
        return 0.0
    hits = 0
    for w in expected:
        if w in actual:
            hits += 1
    return hits / n


class _PreparedTrack:
    """Track-side precomputed canonical forms shared across all candidates."""

    __slots__ = (
        "exp_title",
        "exp_artist_cf",
        "exp_t_words",
        "exp_a_words",
        "exp_low",
        "expected_s",
        "_exp_markers",
    )

    def __init__(self, track: SpotifyTrack) -> None:
        exp_title = canonical_title(track.title)
        self.exp_title = exp_title
        if not exp_title:
            self.exp_artist_cf = ""
            self.exp_t_words: tuple[str, ...] = ()
            self.exp_a_words: tuple[str, ...] = ()
            self.exp_low = ""
            self.expected_s = 0.0
            self._exp_markers: frozenset[str] | None = None
            return
        track_artist = track.artist
        exp_artist = canonical_artist(track_artist)
        self.exp_artist_cf = exp_artist.casefold() if exp_artist else ""
        self.exp_t_words = tuple(exp_title.split())
        if exp_artist:
            art_canon = canonical_title(exp_artist)
            self.exp_a_words = tuple(art_canon.split()) if art_canon else ()
        else:
            self.exp_a_words = ()
        self.exp_low = f"{track.title} {track_artist}".casefold()
        self.expected_s = track.duration_ms / 1000.0 if track.duration_ms > 0 else 0.0
        self._exp_markers = None

    def get_exp_markers(self) -> frozenset[str]:
        markers = self._exp_markers
        if markers is None:
            found = _VERSION_WORDS_RE.findall(self.exp_low)
            markers = frozenset(found) if found else frozenset()
            self._exp_markers = markers
        return markers


@lru_cache(maxsize=512)
def _uploader_words(uploader: str) -> tuple[str, ...]:
    up_canon = canonical_title(uploader)
    return tuple(up_canon.split()) if up_canon else ()


def _score_candidate_prepared(
    prep: _PreparedTrack,
    candidate: SearchCandidate,
) -> float:
    if not prep.exp_title:
        return 0.0
    cand_title = canonical_title(candidate.title)
    if not cand_title:
        return 0.0

    cand_all = f"{candidate.title} {candidate.uploader}".casefold()

    # Reject mismatched version qualifiers (live/karaoke/slowed/cover/...).
    vm = _VERSION_WORDS_RE.search(cand_all)
    if vm is not None:
        exp_markers = prep.get_exp_markers()
        if vm.group(0) not in exp_markers:
            return -1.0
        for marker in _VERSION_WORDS_RE.findall(cand_all, vm.end()):
            if marker not in exp_markers:
                return -1.0

    # Hard-reject SoundCloud 30s Go+ previews even when Spotify duration is unknown
    # or the track is relatively short, plus gross duration mismatches overall.
    if candidate.duration_secs > 0:
        if _is_soundcloud_source(candidate.source, candidate.url) and _is_soundcloud_preview_duration(
            prep.expected_s, candidate.duration_secs
        ):
            return -1.0
        if prep.expected_s > 0.0 and _duration_mismatch_rejected(
            prep.expected_s, candidate.duration_secs
        ):
            return -1.0

    cand_words = set(cand_title.split())
    uploader = candidate.uploader
    if uploader:
        up_words = _uploader_words(uploader)
        if up_words:
            cand_words.update(up_words)

    title_cov = _coverage(prep.exp_t_words, cand_words)
    if title_cov >= 1.0 or prep.exp_title == cand_title:
        title_score = 1.0
    else:
        sm = _get_sequence_matcher()(None, prep.exp_title, cand_title)
        if sm.quick_ratio() > title_cov:
            seq = sm.ratio()
            title_score = seq if seq > title_cov else title_cov
        else:
            title_score = title_cov

    artist_cov = _coverage(prep.exp_a_words, cand_words)
    if artist_cov >= 1.0:
        artist_score = 1.0
    elif not prep.exp_artist_cf:
        artist_score = artist_cov
    else:
        sm_a = _get_sequence_matcher()(None, prep.exp_artist_cf, cand_all)
        if sm_a.quick_ratio() * 1.15 > artist_cov:
            scaled = sm_a.ratio() * 1.15
            if scaled > 1.0:
                scaled = 1.0
            artist_score = scaled if scaled > artist_cov else artist_cov
        else:
            artist_score = artist_cov

    # When an expected artist is known, reject uploads with virtually no artist overlap
    # (prevents same-title tracks by unrelated artists from slipping in on fallback).
    if prep.exp_a_words and artist_score < _MIN_ARTIST_SCORE:
        return -1.0

    duration_score = 0.6
    duration_penalty = 0.0
    if prep.expected_s > 0.0 and candidate.duration_secs > 0:
        diff = abs(candidate.duration_secs - prep.expected_s)
        if diff <= 5:
            duration_score = 1.0
        elif diff <= 15:
            duration_score = 0.75
        elif diff <= 30:
            duration_score = 0.45
        else:
            duration_score = 0.0
            if diff > 90:
                duration_penalty = 0.25

    score = 0.58 * title_score + 0.30 * artist_score + 0.12 * duration_score

    # Mild preference for official/topic/audio uploads.
    if _OFFICIAL_HINT_RE.search(cand_all):
        score += 0.05
    if "vevo" in cand_all:
        score += 0.03
    if duration_penalty:
        score -= duration_penalty
    if score < -1.0:
        return -1.0
    if score > 1.3:
        return 1.3
    return score


def score_candidate(track: SpotifyTrack, candidate: SearchCandidate) -> float:
    """Return a 0..1+ match score for a search candidate (negative = rejected)."""
    return _score_candidate_prepared(_PreparedTrack(track), candidate)


_DEFAULT_SCORE_CANDIDATE = score_candidate


def select_candidates(
    track: SpotifyTrack,
    candidates: Sequence[SearchCandidate],
    *,
    min_score: float = 0.48,
    max_candidates: int = _MAX_CANDIDATES_PER_SOURCE,
) -> list[SearchCandidate]:
    """Return up to ``max_candidates`` passing candidates sorted best-first."""
    if not candidates or max_candidates <= 0:
        return []
    scored: list[tuple[float, int, SearchCandidate]] = []
    seen_urls: set[str] = set()
    if score_candidate is _DEFAULT_SCORE_CANDIDATE:
        prep = _PreparedTrack(track)
        if not prep.exp_title and min_score > 0.0:
            return []
        for idx, cand in enumerate(candidates):
            if cand.url in seen_urls:
                continue
            sc = _score_candidate_prepared(prep, cand)
            if sc >= min_score:
                seen_urls.add(cand.url)
                scored.append((sc, idx, cand))
    else:
        for idx, cand in enumerate(candidates):
            if cand.url in seen_urls:
                continue
            sc = score_candidate(track, cand)
            if sc >= min_score:
                seen_urls.add(cand.url)
                scored.append((sc, idx, cand))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        SearchCandidate(
            cand.url,
            cand.title,
            cand.uploader,
            cand.duration_secs,
            cand.source,
            sc,
        )
        for sc, _idx, cand in scored[:max_candidates]
    ]


def select_candidate(
    track: SpotifyTrack,
    candidates: Sequence[SearchCandidate],
    *,
    min_score: float = 0.48,
) -> SearchCandidate | None:
    if not candidates:
        return None
    best_cand: SearchCandidate | None = None
    best_score = -2.0
    if score_candidate is _DEFAULT_SCORE_CANDIDATE:
        prep = _PreparedTrack(track)
        if not prep.exp_title and min_score > 0.0:
            return None
        for cand in candidates:
            sc = _score_candidate_prepared(prep, cand)
            if sc >= min_score and sc > best_score:
                best_score = sc
                best_cand = cand
    else:
        for cand in candidates:
            sc = score_candidate(track, cand)
            if sc >= min_score and sc > best_score:
                best_score = sc
                best_cand = cand
    if best_cand is None:
        return None
    return SearchCandidate(
        best_cand.url,
        best_cand.title,
        best_cand.uploader,
        best_cand.duration_secs,
        best_cand.source,
        best_score,
    )


def _safe_component(text: str, *, max_len: int = 90) -> str:
    s = _UNSAFE_NAME_RE.sub(" ", str(text or ""))
    s = _SPACES_RE.sub(" ", s).strip(" .")
    return s[:max_len].strip(" .")


class _SilentYdlLogger:
    """Capture yt-dlp error messages silently without touching terminal stdout/stderr."""

    __slots__ = ("last_error",)

    def __init__(self) -> None:
        self.last_error: str = ""

    def debug(self, _msg: str) -> None:
        return

    def info(self, _msg: str) -> None:
        return

    def warning(self, _msg: str) -> None:
        return

    def error(self, msg: str) -> None:
        text = str(msg or "").strip()
        if text:
            self.last_error = text


class _YdlWorkerState:
    """Per-worker-thread reusable yt_dlp.YoutubeDL wrapper and hook state."""

    __slots__ = ("ydl", "opts", "logger", "cancel_cb", "progress_cb", "gen")

    def __init__(
        self,
        ydl: Any,
        opts: dict[str, Any],
        logger: _SilentYdlLogger,
        gen: int,
    ) -> None:
        self.ydl = ydl
        self.opts = opts
        self.logger = logger
        self.cancel_cb: Callable[[], bool] | None = None
        self.progress_cb: Callable[[dict[str, Any]], None] | None = None
        self.gen = gen


def _opt_pos_int(value: Any) -> int | None:
    if type(value) is int:
        return value if value >= 0 else None
    if value is None or isinstance(value, bool):
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


def _opt_nonneg_float(value: Any) -> float | None:
    t = type(value)
    if t is float:
        return value if (value >= 0.0 and value != float("inf")) else None
    if t is int:
        return float(value) if value >= 0 else None
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0:
        return None
    return num


def _extract_ytdlp_progress_fraction(
    status: dict[str, Any],
) -> tuple[float | None, int, int | None]:
    """Return ``(fraction_0_to_1, downloaded_bytes, total_bytes)`` from a yt-dlp status dict."""
    raw_dl = status.get("downloaded_bytes")
    if type(raw_dl) is int:
        dl_bytes = raw_dl if raw_dl >= 0 else 0
    else:
        dl_bytes = _opt_pos_int(raw_dl) or 0

    raw_tot = status.get("total_bytes")
    if type(raw_tot) is int:
        total_bytes: int | None = raw_tot if raw_tot > 0 else None
    else:
        total_bytes = _opt_pos_int(raw_tot)
        if total_bytes is not None and total_bytes <= 0:
            total_bytes = None
    if total_bytes is None:
        raw_est = status.get("total_bytes_estimate")
        if type(raw_est) is int:
            total_bytes = raw_est if raw_est > 0 else None
        else:
            total_bytes = _opt_pos_int(raw_est)
            if total_bytes is not None and total_bytes <= 0:
                total_bytes = None
    if total_bytes is not None:
        frac = dl_bytes / total_bytes
        if frac <= 0.0:
            return 0.0, dl_bytes, total_bytes
        if frac >= 1.0:
            return 1.0, dl_bytes, total_bytes
        return frac, dl_bytes, total_bytes

    frag_idx = _opt_pos_int(status.get("fragment_index"))
    frag_cnt = _opt_pos_int(status.get("fragment_count"))
    if frag_idx is not None and frag_cnt is not None and frag_cnt > 0:
        frac = frag_idx / frag_cnt
        return (0.0 if frac <= 0.0 else (1.0 if frac >= 1.0 else frac)), dl_bytes, None

    pct_raw = status.get("_percent_str")
    if isinstance(pct_raw, str) and pct_raw:
        clean = _ANSI_ESCAPE_RE.sub("", pct_raw) if "\x1b" in pct_raw else pct_raw
        match = _PCT_STR_RE.search(clean)
        if match:
            try:
                val = float(match.group(1))
            except ValueError:
                val = float("nan")
            if math.isfinite(val):
                return max(0.0, min(1.0, val / 100.0)), dl_bytes, None

    return None, dl_bytes, None


class _TrackProgressTracker:
    """Thread-safe, per-attempt monotonic and throttled DownloadProgress emitter."""

    __slots__ = (
        "_track",
        "_cb",
        "_lock",
        "_max_pct",
        "_last_stage",
        "_last_emitted_pct",
        "_last_emitted_rounded",
        "_last_emit_ts",
    )

    def __init__(
        self,
        track: SpotifyTrack,
        cb: Callable[[DownloadProgress], None] | None,
    ) -> None:
        self._track = track
        self._cb = cb
        self._lock = threading.Lock()
        self._max_pct: float = 0.0
        self._last_stage: str = ""
        self._last_emitted_pct: float = -1.0
        self._last_emitted_rounded: float = -1.0
        self._last_emit_ts: float = 0.0

    @property
    def enabled(self) -> bool:
        return self._cb is not None

    def reset_attempt(self) -> None:
        with self._lock:
            self._max_pct = 0.0
            self._last_stage = ""
            self._last_emitted_pct = -1.0
            self._last_emitted_rounded = -1.0
            self._last_emit_ts = 0.0

    def emit(
        self,
        stage: str,
        percent: float,
        *,
        downloaded_bytes: int = 0,
        total_bytes: int | None = None,
        speed_bps: Any = None,
        eta_secs: Any = None,
        detail: str | None = "",
        force: bool = False,
    ) -> None:
        cb = self._cb
        if cb is None:
            return
        clamped = float(percent)
        if clamped < 0.0:
            clamped = 0.0
        elif clamped > 100.0:
            clamped = 100.0
        with self._lock:
            pct = clamped if clamped > self._max_pct else self._max_pct
            self._max_pct = pct
            stage_changed = stage != self._last_stage
            rounded_pct = round(pct, 1)
            if not stage_changed and rounded_pct == self._last_emitted_rounded:
                return
            now = time.monotonic()
            if not force and not stage_changed:
                dt = now - self._last_emit_ts
                dp = pct - self._last_emitted_pct
                if dt < _PROGRESS_THROTTLE_SECS and dp < _PROGRESS_MIN_DELTA:
                    return
            self._last_stage = stage
            self._last_emitted_pct = pct
            self._last_emitted_rounded = rounded_pct
            self._last_emit_ts = now
            detail_s = f"{int(round(pct))}%" if detail is None else detail
            event = DownloadProgress(
                track=self._track,
                stage=stage,
                percent=rounded_pct,
                downloaded_bytes=downloaded_bytes if downloaded_bytes > 0 else 0,
                total_bytes=(
                    int(total_bytes)
                    if total_bytes is not None and total_bytes > 0
                    else None
                ),
                speed_bps=_opt_nonneg_float(speed_bps),
                eta_secs=_opt_nonneg_float(eta_secs),
                detail=detail_s,
            )
        try:
            cb(event)
        except Exception:
            pass

    def handle_ytdlp_hook(self, status: dict[str, Any]) -> None:
        if self._cb is None or not isinstance(status, dict):
            return
        raw_st = status.get("status")
        if raw_st == "downloading":
            frac, dl_b, tot_b = _extract_ytdlp_progress_fraction(status)
            if frac is None:
                return
            pct = 5.0 + 85.0 * frac
            self.emit(
                "downloading",
                pct,
                downloaded_bytes=dl_b,
                total_bytes=tot_b,
                speed_bps=status.get("speed"),
                eta_secs=status.get("eta"),
                detail=None,
                force=False,
            )
            return
        st = raw_st.strip().lower() if type(raw_st) is str else str(raw_st or "").strip().lower()
        if st == "finished":
            dl_b = (
                _opt_pos_int(status.get("downloaded_bytes"))
                or _opt_pos_int(status.get("total_bytes"))
                or 0
            )
            tot_b = (
                _opt_pos_int(status.get("total_bytes"))
                or _opt_pos_int(status.get("total_bytes_estimate"))
                or (dl_b if dl_b > 0 else None)
            )
            self.emit(
                "downloading",
                90.0,
                downloaded_bytes=dl_b,
                total_bytes=tot_b,
                detail="90%",
                force=True,
            )
            return
        if st != "downloading":
            return
        frac, dl_b, tot_b = _extract_ytdlp_progress_fraction(status)
        if frac is None:
            return
        pct = 5.0 + 85.0 * frac
        self.emit(
            "downloading",
            pct,
            downloaded_bytes=dl_b,
            total_bytes=tot_b,
            speed_bps=status.get("speed"),
            eta_secs=status.get("eta"),
            detail=None,
            force=False,
        )

    def handle_cli_line(self, line: str) -> None:
        if self._cb is None or not line or "%" not in line:
            return
        dl_idx = line.find("[download]")
        if dl_idx != -1:
            pct_idx = line.find("%", dl_idx + 10)
            if pct_idx != -1:
                seg = line[dl_idx + 10 : pct_idx]
                if "\x1b" in seg:
                    seg = _ANSI_ESCAPE_RE.sub("", seg)
                seg = seg.strip()
                if seg and " " not in seg and "\t" not in seg and seg[0].isdigit():
                    try:
                        raw_pct = float(seg)
                    except ValueError:
                        raw_pct = float("nan")
                    if math.isfinite(raw_pct):
                        frac = (
                            0.0
                            if raw_pct <= 0.0
                            else (1.0 if raw_pct >= 100.0 else raw_pct / 100.0)
                        )
                        self.emit(
                            "downloading",
                            5.0 + 85.0 * frac,
                            detail=None,
                            force=(raw_pct >= 100.0),
                        )
                        return
        clean = _ANSI_ESCAPE_RE.sub("", line) if "\x1b" in line else line
        if "[download]" not in clean:
            return
        match = _YTDLP_CLI_PCT_RE.search(clean)
        if not match:
            return
        try:
            raw_pct = float(match.group(1))
        except ValueError:
            return
        if not math.isfinite(raw_pct):
            return
        frac = 0.0 if raw_pct <= 0.0 else (1.0 if raw_pct >= 100.0 else raw_pct / 100.0)
        pct = 5.0 + 85.0 * frac
        self.emit(
            "downloading",
            pct,
            detail=None,
            force=(raw_pct >= 100.0),
        )


def _is_transient_error(exc: Exception) -> bool:
    return bool(_TRANSIENT_ERROR_RE.search(str(exc)))


def _cancellable_sleep(
    seconds: float, cancel_cb: Callable[[], bool] | None = None
) -> None:
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        if cancel_cb is not None and cancel_cb():
            raise DownloadCancelledError("download cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(_CANCEL_POLL_INTERVAL, remaining))


def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a child process (and its POSIX process group if isolated)."""
    import signal
    import subprocess

    if os.name == "posix" and proc.pid > 0:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
    else:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.communicate(timeout=1.0)
        return
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix" and proc.pid > 0:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
    else:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def _parse_search_entries(data: Any, source_prefix: str) -> list[SearchCandidate]:
    entries: list[Any]
    if isinstance(data, dict):
        raw_entries = data.get("entries")
        entries = raw_entries if isinstance(raw_entries, list) else [data]
    elif isinstance(data, list):
        entries = data
    else:
        return []

    is_yt = source_prefix.startswith("ytsearch")
    is_sc = not is_yt and source_prefix.startswith("scsearch")
    candidates: list[SearchCandidate] = []
    append = candidates.append
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_title = entry.get("title")
        if not raw_title:
            continue
        title = raw_title.strip() if type(raw_title) is str else str(raw_title).strip()
        if not title:
            continue
        raw_url = entry.get("webpage_url") or entry.get("url")
        url = (
            (raw_url.strip() if type(raw_url) is str else str(raw_url).strip())
            if raw_url
            else ""
        )
        if not url.startswith(("http://", "https://")):
            raw_vid = entry.get("id")
            vid = (
                (raw_vid.strip() if type(raw_vid) is str else str(raw_vid).strip())
                if raw_vid
                else ""
            )
            if vid and is_yt:
                url = f"https://www.youtube.com/watch?v={vid}"
            elif vid and is_sc:
                url = f"https://soundcloud.com/{vid}"
            else:
                url = ""
        if not url:
            continue
        dur_raw = entry.get("duration")
        dt = type(dur_raw)
        if dt is float:
            duration = dur_raw
        elif dt is int:
            duration = float(dur_raw)
        elif dur_raw is None:
            duration = 0.0
        else:
            try:
                duration = float(dur_raw)
            except (TypeError, ValueError):
                duration = 0.0
        raw_up = entry.get("channel") or entry.get("uploader") or entry.get("creator")
        uploader = (
            (raw_up.strip() if type(raw_up) is str else str(raw_up).strip())
            if raw_up
            else ""
        )
        append(SearchCandidate(url, title, uploader, duration, source_prefix))
    return candidates


def _can_stream_copy(raw_path: str, src_acodec: str, target_format: str) -> bool:
    """Return True when ``raw_path`` can be remuxed into ``target_format`` without re-encoding."""
    acodec = (src_acodec or "").strip().lower()
    if acodec == "none":
        acodec = ""
    src_ext = os.path.splitext(raw_path)[1].lstrip(".").lower()
    if target_format == "mp3":
        return acodec in ("mp3", "mp3float") or (not acodec and src_ext == "mp3")
    if target_format == "m4a":
        return acodec.startswith(("mp4a", "aac")) or (not acodec and src_ext == "m4a")
    if target_format == "opus":
        return acodec.startswith("opus") or (not acodec and src_ext == "opus")
    if target_format == "flac":
        return acodec == "flac" or (not acodec and src_ext == "flac")
    return False


_COVER_EMBED_FORMATS: frozenset[str] = frozenset(("mp3", "m4a", "opus", "flac"))


def _encode_flac_picture_b64(img_bytes: bytes) -> str:
    """Encode raw image bytes as a base64 FLAC METADATA_BLOCK_PICTURE payload."""
    import base64
    import struct

    if img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        mime_b = b"image/png"
    elif len(img_bytes) >= 12 and img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP":
        mime_b = b"image/webp"
    else:
        mime_b = b"image/jpeg"
    desc_b = b"Cover (front)"
    block = (
        struct.pack(">II", 3, len(mime_b))
        + mime_b
        + struct.pack(">I", len(desc_b))
        + desc_b
        + struct.pack(">IIIII", 0, 0, 0, 0, len(img_bytes))
        + img_bytes
    )
    return base64.b64encode(block).decode("ascii")


def _escape_ffmetadata_value(value: str) -> str:
    """Escape special characters per ffmpeg's FFMETADATA1 specification."""
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", "\\\n")
    )


def _write_opus_cover_ffmetadata(cover_path: str, tempdir: str) -> str | None:
    """Write an FFMETADATA1 file with ``METADATA_BLOCK_PICTURE`` for Ogg/Opus cover embedding."""
    try:
        with open(cover_path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    if not data:
        return None
    pic_b64 = _encode_flac_picture_b64(data)
    escaped = _escape_ffmetadata_value(pic_b64)
    meta_path = os.path.join(tempdir, "cover.ffmetadata")
    try:
        with open(meta_path, "w", encoding="utf-8") as fh:
            fh.write(";FFMETADATA1\n")
            fh.write(f"METADATA_BLOCK_PICTURE={escaped}\n")
    except OSError:
        return None
    return meta_path


class TrackDownloader:
    """Search and download Spotify track metadata into a local music directory."""

    def __init__(
        self,
        music_dir: str | os.PathLike[str],
        *,
        audio_format: str = DEFAULT_DOWNLOAD_FORMAT,
        audio_quality: str = DEFAULT_DOWNLOAD_QUALITY,
        yt_dlp_cmd: Sequence[str] | None = None,
        ffmpeg_bin: str | None = None,
        runner: Callable[[Sequence[str], float], Any] | None = None,
        opener: Callable[[str], bytes] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        concurrent_fragments: int = _DEFAULT_CONCURRENT_FRAGMENTS,
        use_python_api: bool | None = None,
        socket_timeout: float = _DEFAULT_SOCKET_TIMEOUT,
        retries: int = _DEFAULT_RETRIES,
        cookies_from_browser: str | None = None,
        cookies_file: str | None = None,
    ) -> None:
        self.music_dir = os.path.abspath(os.path.expanduser(os.fspath(music_dir)))
        self.audio_format = (
            (audio_format or DEFAULT_DOWNLOAD_FORMAT).strip().lstrip(".").lower()
            or DEFAULT_DOWNLOAD_FORMAT
        )
        self.audio_quality = str(audio_quality or DEFAULT_DOWNLOAD_QUALITY).strip()
        self._yt_dlp_cmd = list(yt_dlp_cmd) if yt_dlp_cmd else None
        self._ffmpeg_bin = ffmpeg_bin
        self._runner = runner
        self._opener = opener
        self._which = which_fn
        self.concurrent_fragments = max(
            1, min(_MAX_CONCURRENT_FRAGMENTS, int(concurrent_fragments))
        )
        self._use_python_api = use_python_api
        self.socket_timeout = max(1.0, float(socket_timeout))
        self.retries = max(0, int(retries))
        raw_cfb = (cookies_from_browser or "").strip()
        if raw_cfb:
            try:
                norm_cfb, cfb_tuple, _ = resolve_browser_cookie_spec(raw_cfb)
                self.cookies_from_browser = norm_cfb
                self._cookies_from_browser_tuple: tuple[
                    str, str | None, str | None, str | None
                ] | None = cfb_tuple
            except ValueError:
                self.cookies_from_browser = raw_cfb
                self._cookies_from_browser_tuple = None
        else:
            self.cookies_from_browser = ""
            self._cookies_from_browser_tuple = None
        self.cookies_file = (
            os.path.expanduser((cookies_file or "").strip())
            if (cookies_file or "").strip()
            else ""
        )

        # Per-worker-thread reusable yt_dlp.YoutubeDL tracking + clean teardown.
        self._tls = threading.local()
        self._ydl_lock = threading.Lock()
        self._ydl_instances: list[Any] = []
        self._ydl_gen: int = 0
        self._cookiejar_lock = threading.Lock()
        self._shared_cookiejar: Any = _UNSET
        self._jsc_acquired: bool = False

        # Cover art HTTP keep-alive session, single-flight cache, and async fetcher.
        self._http_lock = threading.Lock()
        self._http_session: Any = None
        self._cover_lock = threading.Lock()
        self._cover_cache: OrderedDict[str, bytes] = OrderedDict()
        self._cover_inflight: dict[str, threading.Event] = {}
        self._cover_pool_lock = threading.Lock()
        self._cover_pool: ThreadPoolExecutor | None = None

        # Atomic final destination placement lock & CPU-bounded real transcode/subprocess limiters.
        self._dest_lock = threading.Lock()
        self._encode_sem = threading.BoundedSemaphore(max(1, os.cpu_count() or 2))
        self._subproc_sem = threading.BoundedSemaphore(
            max(2, min(8, (os.cpu_count() or 2) * 2))
        )
        self._resolved_ffmpeg: str | None = None
        self._resolved_ffprobe: str | None = None
        self._ffprobe_checked: bool = False
        self._has_yt_dlp_spec: bool | None = None
        self._has_yt_dlp_ejs_spec: bool | None = None

    def __enter__(self) -> TrackDownloader:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all per-thread yt-dlp instances, HTTP sessions, and helper executors."""
        with self._ydl_lock:
            self._ydl_gen += 1
            instances = list(self._ydl_instances)
            self._ydl_instances.clear()
            jsc_was_acquired = self._jsc_acquired
            self._jsc_acquired = False
        with self._cookiejar_lock:
            self._shared_cookiejar = _UNSET
        for idx, ydl in enumerate(instances):
            if idx > 0 and isinstance(getattr(ydl, "params", None), dict):
                ydl.params.pop("cookiefile", None)
            close_fn = getattr(ydl, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if jsc_was_acquired:
            try:
                from .yt_jsc import release_persistent_worker

                release_persistent_worker()
            except Exception:
                pass

        with self._http_lock:
            session = self._http_session
            self._http_session = None
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

        with self._cover_pool_lock:
            pool = self._cover_pool
            self._cover_pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    # ---- Backend selection & tool discovery -----------------------------

    def _has_yt_dlp(self) -> bool:
        cached = self._has_yt_dlp_spec
        if cached is None:
            import importlib.util

            cached = importlib.util.find_spec("yt_dlp") is not None
            self._has_yt_dlp_spec = cached
        return cached

    def _has_yt_dlp_ejs(self) -> bool:
        cached = self._has_yt_dlp_ejs_spec
        if cached is None:
            import importlib.util

            cached = importlib.util.find_spec("yt_dlp_ejs") is not None
            self._has_yt_dlp_ejs_spec = cached
        return cached

    def _detect_js_runtimes(self) -> dict[str, dict[str, str]]:
        """Detect installed JS runtimes (deno/node/bun/quickjs) for yt-dlp EJS."""
        import shutil

        which_fn = self._which or shutil.which
        found: dict[str, dict[str, str]] = {}
        for rt_name, exe_name in (
            ("deno", "deno"),
            ("node", "node"),
            ("bun", "bun"),
            ("quickjs", "qjs"),
        ):
            path = which_fn(exe_name)
            if path:
                found[rt_name] = {"path": str(path)}
        return found

    def _ytdlp_js_cli_args(self) -> list[str]:
        """CLI flags enabling detected JS runtimes + EJS fallback when running real yt-dlp."""
        if self._runner is not None:
            return []
        args: list[str] = []
        for rt_name, cfg in self._detect_js_runtimes().items():
            rt_path = cfg.get("path")
            args += ["--js-runtimes", f"{rt_name}:{rt_path}" if rt_path else rt_name]
        if not self._has_yt_dlp_ejs():
            args += ["--remote-components", "ejs:github"]
        return args

    def _should_use_python_api(self) -> bool:
        if self._use_python_api is False:
            return False
        if self._use_python_api is True:
            return True
        if self._runner is not None or self._yt_dlp_cmd is not None:
            return False
        return self._has_yt_dlp()

    @staticmethod
    def _import_yt_dlp() -> Any:
        try:
            import yt_dlp

            return yt_dlp
        except ImportError as exc:
            raise DownloadError(
                "yt-dlp is not installed; install it with `pip install yt-dlp` "
                "(or `pip install 'mp3play[download]'`)"
            ) from exc

    def _which_bin(self, name: str) -> str | None:
        if self._which is not None:
            return self._which(name)
        import shutil

        return shutil.which(name)

    def _ytdlp_base(self) -> list[str]:
        if self._yt_dlp_cmd:
            return list(self._yt_dlp_cmd)
        if self._has_yt_dlp():
            return [sys.executable, "-m", "yt_dlp"]
        exe = self._which_bin("yt-dlp")
        if exe:
            return [exe]
        raise DownloadError(
            "yt-dlp is not installed; install it with `pip install yt-dlp` "
            "(or `pip install 'mp3play[download]'`)"
        )

    def _ffmpeg(self) -> str:
        if self._ffmpeg_bin:
            return self._ffmpeg_bin
        if self._resolved_ffmpeg:
            return self._resolved_ffmpeg
        exe = self._which_bin("ffmpeg")
        if not exe:
            raise DownloadError("ffmpeg is required for audio conversion/tagging")
        self._resolved_ffmpeg = exe
        return exe

    def _ffprobe(self) -> str | None:
        if self._ffprobe_checked:
            return self._resolved_ffprobe
        self._ffprobe_checked = True
        exe: str | None = None
        if self._ffmpeg_bin:
            cand = os.path.join(os.path.dirname(self._ffmpeg_bin), "ffprobe")
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                exe = cand
        if exe is None:
            exe = self._which_bin("ffprobe")
        self._resolved_ffprobe = exe
        return exe

    def _probe_audio_duration(
        self,
        path: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> float | None:
        """Probe actual downloaded audio duration in seconds via ffprobe."""
        if self._runner is not None:
            return None
        ffprobe = self._ffprobe()
        if not ffprobe or not os.path.isfile(path):
            return None
        try:
            _acquire_sem_cancellable(self._subproc_sem, cancel_cb)
        except DownloadCancelledError:
            raise
        try:
            res = self._run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=nw=1:nk=1",
                    path,
                ],
                15.0,
                cancel_cb=cancel_cb,
            )
        except DownloadCancelledError:
            raise
        except Exception:
            return None
        finally:
            self._subproc_sem.release()
        if self._returncode(res) != 0:
            return None
        raw = self._stdout(res).strip().splitlines()
        if not raw:
            return None
        try:
            val = float(raw[0].strip())
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val) or val <= 0.0:
            return None
        return val

    def _validate_downloaded_file(
        self,
        raw_path: str,
        track: SpotifyTrack,
        candidate: SearchCandidate,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> None:
        """Verify actual downloaded audio duration to block disguised previews/loops."""
        actual_s = self._probe_audio_duration(raw_path, cancel_cb=cancel_cb)
        if actual_s is None:
            return
        expected_s = track.duration_ms / 1000.0 if track.duration_ms > 0 else 0.0
        if _is_soundcloud_source(candidate.source, candidate.url) and _is_soundcloud_preview_duration(
            expected_s, actual_s
        ):
            raise DownloadError(
                f"downloaded SoundCloud audio is a {actual_s:.0f}s preview clip",
                category="preview_only",
                reason="Only a preview clip is available (rejected)",
                hint="Skipped preview stream; retry when a full source is available",
                retryable=False,
            )
        if expected_s > 0.0 and _duration_mismatch_rejected(expected_s, actual_s):
            raise DownloadError(
                f"downloaded audio duration {actual_s:.0f}s does not match expected "
                f"{expected_s:.0f}s",
                category="duration_mismatch",
                reason="Audio duration does not match track",
                hint="Skipped mismatched audio; retry later",
                retryable=False,
            )

    def _format_selector(self) -> str:
        # Exclude preview/sample formats (e.g. SoundCloud's unauthenticated
        # 30-second 128k MP3 preview streams) so a preview-only URL fails
        # instead of silently producing a clipped track.
        np = "format_id!*=?preview][format_id!*=?Preview][format_note!*=?preview][url!*=?preview"
        fallback = f"bestaudio[{np}]/best[{np}]"
        if self.audio_format == "m4a":
            return (
                f"bestaudio[{np}][ext=m4a]/"
                f"bestaudio[{np}][acodec^=mp4a]/"
                f"{fallback}"
            )
        if self.audio_format == "opus":
            return f"bestaudio[{np}][acodec^=opus]/{fallback}"
        if self.audio_format == "mp3":
            return (
                f"bestaudio[{np}][ext=mp3]/"
                f"bestaudio[{np}][acodec^=mp3]/"
                f"{fallback}"
            )
        if self.audio_format == "flac":
            return (
                f"bestaudio[{np}][ext=flac]/"
                f"bestaudio[{np}][acodec=flac]/"
                f"{fallback}"
            )
        return fallback

    def _get_ydl_state(self) -> _YdlWorkerState:
        with self._ydl_lock:
            cur_gen = self._ydl_gen
        state: _YdlWorkerState | None = getattr(self._tls, "ydl_state", None)
        if state is not None and state.gen == cur_gen:
            return state

        yt_dlp_mod = self._import_yt_dlp()
        dl_cancelled_cls = getattr(
            getattr(yt_dlp_mod, "utils", None), "DownloadCancelled", DownloadCancelledError
        )
        logger = _SilentYdlLogger()
        holder: list[_YdlWorkerState] = []

        def _progress_hook(status: dict[str, Any]) -> None:
            if holder:
                st = holder[0]
                cb = st.cancel_cb
                if cb is not None and cb():
                    raise dl_cancelled_cls("download cancelled")
                prog = st.progress_cb
                if prog is not None:
                    try:
                        prog(status)
                    except Exception:
                        pass

        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "noplaylist": True,
            "format": self._format_selector(),
            "outtmpl": "source.%(ext)s",
            "concurrent_fragment_downloads": self.concurrent_fragments,
            "socket_timeout": self.socket_timeout,
            "retries": self.retries,
            "fragment_retries": max(3, self.retries),
            "extractor_retries": max(2, self.retries),
            "logger": logger,
            "progress_hooks": [_progress_hook],
            "ignoreerrors": False,
            "no_color": True,
        }
        if self.cookies_file:
            opts["cookiefile"] = self.cookies_file
        if self._cookies_from_browser_tuple is not None:
            opts["cookiesfrombrowser"] = self._cookies_from_browser_tuple
        elif self.cookies_from_browser:
            raw_spec = self.cookies_from_browser
            if ":" in raw_spec:
                browser, profile = raw_spec.split(":", 1)
                opts["cookiesfrombrowser"] = (
                    browser.strip(),
                    profile.strip() or None,
                    None,
                    None,
                )
            else:
                opts["cookiesfrombrowser"] = (raw_spec, None, None, None)
        js_runtimes = self._detect_js_runtimes()
        if js_runtimes:
            opts["js_runtimes"] = js_runtimes
            if self._runner is None and "node" in js_runtimes:
                try:
                    from .yt_jsc import (
                        acquire_persistent_worker,
                        register_persistent_node_jcp,
                    )

                    if register_persistent_node_jcp():
                        with self._ydl_lock:
                            if not self._jsc_acquired and self._ydl_gen == cur_gen:
                                acquire_persistent_worker()
                                self._jsc_acquired = True
                except Exception:
                    pass
        if not self._has_yt_dlp_ejs():
            opts["remote_components"] = ["ejs:github"]
        ydl_cls = yt_dlp_mod.YoutubeDL
        ydl = ydl_cls(opts)
        if (self.cookies_file or self.cookies_from_browser) and hasattr(ydl_cls, "cookiejar"):
            with self._cookiejar_lock:
                if self._shared_cookiejar is _UNSET:
                    try:
                        self._shared_cookiejar = ydl.cookiejar
                    except Exception:
                        # Let normal yt-dlp error reporting handle cookie load failures per call.
                        pass
                else:
                    ydl.__dict__["cookiejar"] = self._shared_cookiejar
        state = _YdlWorkerState(ydl=ydl, opts=opts, logger=logger, gen=cur_gen)
        holder.append(state)

        with self._ydl_lock:
            if self._ydl_gen == cur_gen:
                self._ydl_instances.append(ydl)
                self._tls.ydl_state = state
            else:
                close_fn = getattr(ydl, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                return self._get_ydl_state()
        return state

    @staticmethod
    def _reset_ydl_state(
        state: _YdlWorkerState,
        *,
        extract_flat: Any,
        noplaylist: bool,
        paths: dict[str, str] | None = None,
    ) -> None:
        state.logger.last_error = ""
        ydl = state.ydl
        params = getattr(ydl, "params", None)
        target_params = params if isinstance(params, dict) else state.opts
        target_params["extract_flat"] = extract_flat
        target_params["noplaylist"] = noplaylist
        if paths is not None:
            target_params["paths"] = dict(paths)
        elif "paths" in target_params:
            target_params["paths"] = {}

        if hasattr(ydl, "_playlist_level"):
            ydl._playlist_level = 0
        playlist_urls = getattr(ydl, "_playlist_urls", None)
        if isinstance(playlist_urls, set):
            playlist_urls.clear()
        if hasattr(ydl, "_download_retcode"):
            ydl._download_retcode = 0
        if hasattr(ydl, "_num_downloads"):
            ydl._num_downloads = 0
        printed = getattr(ydl, "_printed_messages", None)
        if isinstance(printed, set):
            printed.clear()

    # ---- Subprocess helper ----------------------------------------------

    def _run_streaming(
        self,
        cmd: Sequence[str],
        timeout: float,
        *,
        cancel_cb: Callable[[], bool] | None = None,
        line_cb: Callable[[str], None],
    ) -> subprocess.CompletedProcess[str]:
        import select
        import subprocess

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(list(cmd), **popen_kwargs)
        except FileNotFoundError as exc:
            raise DownloadError(f"executable not found: {cmd[0]}") from exc
        _lower_proc_priority(proc.pid)

        assert proc.stdout is not None and proc.stderr is not None
        out_fd = proc.stdout.fileno()
        err_fd = proc.stderr.fileno()
        open_fds: dict[int, str] = {out_fd: "out", err_fd: "err"}
        stdout_all = bytearray()
        stderr_all = bytearray()
        line_buf = bytearray()

        def _emit_line(raw_line: bytes) -> None:
            if not raw_line:
                return
            try:
                line_cb(raw_line.decode("utf-8", errors="replace"))
            except Exception:
                pass

        deadline = time.monotonic() + float(timeout)
        try:
            while open_fds or proc.poll() is None:
                if cancel_cb is not None and cancel_cb():
                    _terminate_process_tree(proc)
                    raise DownloadCancelledError("download cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_process_tree(proc)
                    raise DownloadError(f"command timed out after {int(timeout)}s")

                wait_slice = min(_CANCEL_POLL_INTERVAL, remaining)
                if open_fds:
                    try:
                        ready, _, _ = select.select(
                            list(open_fds.keys()), [], [], wait_slice
                        )
                    except (OSError, ValueError):
                        ready = []
                    for fd in ready:
                        kind = open_fds.get(fd)
                        if kind is None:
                            continue
                        try:
                            chunk = os.read(fd, 8192)
                        except OSError:
                            chunk = b""
                        if not chunk:
                            open_fds.pop(fd, None)
                            continue
                        if kind == "out":
                            stdout_all.extend(chunk)
                            line_buf.extend(chunk)
                            pos = 0
                            buf_len = len(line_buf)
                            while pos < buf_len:
                                idx_n = line_buf.find(b"\n", pos)
                                idx_r = line_buf.find(b"\r", pos)
                                if idx_n == -1:
                                    cut = idx_r
                                elif idx_r == -1:
                                    cut = idx_n
                                else:
                                    cut = idx_n if idx_n < idx_r else idx_r
                                if cut == -1:
                                    break
                                if cut > pos:
                                    _emit_line(bytes(line_buf[pos:cut]))
                                pos = cut + 1
                            if pos:
                                del line_buf[:pos]
                        else:
                            stderr_all.extend(chunk)
                else:
                    try:
                        proc.wait(timeout=wait_slice)
                    except subprocess.TimeoutExpired:
                        continue

            if line_buf:
                _emit_line(bytes(line_buf))
                line_buf.clear()

            return subprocess.CompletedProcess(
                list(cmd),
                proc.returncode if proc.returncode is not None else 1,
                stdout_all.decode("utf-8", errors="replace"),
                stderr_all.decode("utf-8", errors="replace"),
            )
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass
            try:
                proc.stderr.close()
            except OSError:
                pass

    def _run(
        self,
        cmd: Sequence[str],
        timeout: float,
        *,
        cancel_cb: Callable[[], bool] | None = None,
        line_cb: Callable[[str], None] | None = None,
    ) -> Any:
        if self._runner is not None:
            return self._runner(list(cmd), timeout)
        if line_cb is not None and os.name == "posix":
            return self._run_streaming(
                cmd, timeout, cancel_cb=cancel_cb, line_cb=line_cb
            )
        import subprocess

        if cancel_cb is None:
            try:
                return subprocess.run(
                    list(cmd),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise DownloadError(f"executable not found: {cmd[0]}") from exc
            except subprocess.TimeoutExpired as exc:
                raise DownloadError(f"command timed out after {int(timeout)}s") from exc

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(list(cmd), **popen_kwargs)
        except FileNotFoundError as exc:
            raise DownloadError(f"executable not found: {cmd[0]}") from exc
        _lower_proc_priority(proc.pid)

        deadline = time.monotonic() + float(timeout)
        while True:
            if cancel_cb():
                _terminate_process_tree(proc)
                raise DownloadCancelledError("download cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_process_tree(proc)
                raise DownloadError(f"command timed out after {int(timeout)}s")
            try:
                stdout, stderr = proc.communicate(
                    timeout=min(_CANCEL_POLL_INTERVAL, remaining)
                )
                return subprocess.CompletedProcess(
                    list(cmd),
                    proc.returncode if proc.returncode is not None else 1,
                    stdout,
                    stderr,
                )
            except subprocess.TimeoutExpired:
                continue

    @staticmethod
    def _returncode(res: Any) -> int:
        rc = getattr(res, "returncode", 0)
        try:
            return int(rc)
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def _stdout(res: Any) -> str:
        out = getattr(res, "stdout", "")
        return out if isinstance(out, str) else ""

    @staticmethod
    def _stderr(res: Any) -> str:
        err = getattr(res, "stderr", "")
        return err if isinstance(err, str) else ""

    # ---- Search ----------------------------------------------------------

    def _search_api(
        self,
        track: SpotifyTrack,
        source_prefix: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[SearchCandidate]:
        if cancel_cb is not None and cancel_cb():
            raise DownloadCancelledError("download cancelled")
        yt_dlp_mod = self._import_yt_dlp()
        dl_cancelled_cls = getattr(
            getattr(yt_dlp_mod, "utils", None), "DownloadCancelled", ()
        )
        state = self._get_ydl_state()
        self._reset_ydl_state(state, extract_flat="in_playlist", noplaylist=False)
        query = f"{track.artist} - {track.title}".strip(" -")
        state.cancel_cb = cancel_cb
        try:
            data = state.ydl.extract_info(f"{source_prefix}:{query}", download=False)
        except DownloadCancelledError:
            raise
        except BaseException as exc:
            if dl_cancelled_cls and isinstance(exc, dl_cancelled_cls):
                raise DownloadCancelledError("download cancelled") from exc
            if cancel_cb is not None and cancel_cb():
                raise DownloadCancelledError("download cancelled") from exc
            if isinstance(exc, Exception):
                detail = str(exc).strip() or state.logger.last_error or "yt-dlp search failed"
                raise DownloadError(f"search failed: {detail}") from exc
            raise
        finally:
            state.cancel_cb = None
        return _parse_search_entries(data, source_prefix)

    def _ytdlp_cookie_cli_args(self) -> list[str]:
        args: list[str] = []
        if self.cookies_file:
            args += ["--cookies", self.cookies_file]
        if self.cookies_from_browser:
            args += ["--cookies-from-browser", self.cookies_from_browser]
        return args

    def _search_cli(
        self,
        track: SpotifyTrack,
        source_prefix: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[SearchCandidate]:
        base = self._ytdlp_base()
        query = f"{track.artist} - {track.title}".strip(" -")
        cmd = base + [
            "--no-warnings",
            "--socket-timeout",
            str(int(round(self.socket_timeout))),
            "--retries",
            str(self.retries),
            *self._ytdlp_cookie_cli_args(),
            "--dump-single-json",
            "--flat-playlist",
            f"{source_prefix}:{query}",
        ]
        res = self._run(cmd, 90.0, cancel_cb=cancel_cb)
        if self._returncode(res) != 0:
            err = self._stderr(res).strip().splitlines()
            detail = err[-1] if err else "yt-dlp search failed"
            raise DownloadError(f"search failed: {detail}")
        raw = self._stdout(res).strip()
        if not raw:
            return []
        import json

        try:
            data = json.loads(raw)
        except ValueError:
            return []
        return _parse_search_entries(data, source_prefix)

    def _search(
        self,
        track: SpotifyTrack,
        source_prefix: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[SearchCandidate]:
        if self._should_use_python_api():
            return self._search_api(track, source_prefix, cancel_cb=cancel_cb)
        return self._search_cli(track, source_prefix, cancel_cb=cancel_cb)

    def find_candidates(self, track: SpotifyTrack) -> list[SearchCandidate]:
        return self._search(track, "ytsearch5")

    # ---- Cover art (keep-alive session + single-flight cache + overlap) -

    def _get_http_session(self) -> Any:
        if _is_urlopen_patched():
            return None
        req_mod, adapter_cls = _get_requests()
        if req_mod is None:
            return None
        sess = self._http_session
        if sess is not None:
            return sess
        with self._http_lock:
            if self._http_session is None:
                sess = req_mod.Session()
                sess.headers.update({"User-Agent": _USER_AGENT})
                if adapter_cls is not None:
                    adapter = adapter_cls(pool_connections=8, pool_maxsize=16)
                    sess.mount("http://", adapter)
                    sess.mount("https://", adapter)
                self._http_session = sess
            return self._http_session

    def _get_cover_pool(self) -> ThreadPoolExecutor:
        with self._cover_pool_lock:
            if self._cover_pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self._cover_pool = ThreadPoolExecutor(
                    max_workers=4, thread_name_prefix="mp3play-cover"
                )
            return self._cover_pool

    def _fetch_bytes(self, url: str) -> bytes:
        if self._opener is not None:
            return self._opener(url)
        session = self._get_http_session()
        if session is not None:
            try:
                with session.get(url, timeout=min(20.0, self.socket_timeout)) as resp:
                    resp.raise_for_status()
                    return bytes(resp.content)
            except Exception as exc:
                raise DownloadError(f"cover download failed: {exc}") from exc
        urllib_mod = _ensure_urllib()
        req = urllib_mod.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib_mod.request.urlopen(req, timeout=min(20.0, self.socket_timeout)) as resp:
                return resp.read()
        except (urllib_mod.error.URLError, OSError, TimeoutError) as exc:
            raise DownloadError(f"cover download failed: {exc}") from exc

    def _get_cover_bytes_cached(
        self,
        url: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> bytes | None:
        if not url:
            return None
        while True:
            if cancel_cb is not None and cancel_cb():
                return None
            with self._cover_lock:
                cached = self._cover_cache.get(url)
                if cached is not None:
                    self._cover_cache.move_to_end(url)
                    return cached
                inflight = self._cover_inflight.get(url)
                if inflight is None:
                    inflight = threading.Event()
                    self._cover_inflight[url] = inflight
                    is_leader = True
                else:
                    is_leader = False

            if not is_leader:
                while not inflight.wait(timeout=_CANCEL_POLL_INTERVAL):
                    if cancel_cb is not None and cancel_cb():
                        return None
                with self._cover_lock:
                    cached = self._cover_cache.get(url)
                    if cached is not None:
                        self._cover_cache.move_to_end(url)
                        return cached
                return None

            data: bytes | None = None
            try:
                raw = self._fetch_bytes(url)
                if raw:
                    data = bytes(raw)
            except Exception:
                data = None
            finally:
                with self._cover_lock:
                    if data:
                        self._cover_cache[url] = data
                        self._cover_cache.move_to_end(url)
                        while len(self._cover_cache) > _COVER_CACHE_MAX_ENTRIES:
                            self._cover_cache.popitem(last=False)
                    self._cover_inflight.pop(url, None)
                    inflight.set()
            return data

    def _start_cover_prefetch(
        self,
        track: SpotifyTrack,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> tuple[bytes | None, Future[bytes | None] | None]:
        if not track.cover_url or self.audio_format not in _COVER_EMBED_FORMATS:
            return None, None
        with self._cover_lock:
            cached = self._cover_cache.get(track.cover_url)
            if cached is not None:
                self._cover_cache.move_to_end(track.cover_url)
                return cached, None
        try:
            pool = self._get_cover_pool()
            fut = pool.submit(
                self._get_cover_bytes_cached, track.cover_url, cancel_cb=cancel_cb
            )
            return None, fut
        except RuntimeError:
            return self._get_cover_bytes_cached(track.cover_url, cancel_cb=cancel_cb), None

    @staticmethod
    def _write_cover_file(data: bytes | None, tempdir: str) -> str | None:
        if not data:
            return None
        ext = ".png" if data.startswith(b"\x89PNG") else ".jpg"
        path = os.path.join(tempdir, "cover" + ext)
        try:
            with open(path, "wb") as fh:
                fh.write(data)
        except OSError:
            return None
        return path

    def _fetch_cover(self, track: SpotifyTrack, tempdir: str) -> str | None:
        if not track.cover_url or self.audio_format not in _COVER_EMBED_FORMATS:
            return None
        data = self._get_cover_bytes_cached(track.cover_url)
        return self._write_cover_file(data, tempdir)

    def _resolve_cover_prefetch(
        self,
        cached_bytes: bytes | None,
        cover_future: Future[bytes | None] | None,
        tempdir: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> str | None:
        if cached_bytes is not None:
            return self._write_cover_file(cached_bytes, tempdir)
        if cover_future is None:
            return None
        while True:
            if cancel_cb is not None and cancel_cb():
                cover_future.cancel()
                raise DownloadCancelledError("download cancelled")
            try:
                data = cover_future.result(timeout=_CANCEL_POLL_INTERVAL)
                return self._write_cover_file(data, tempdir)
            except TimeoutError:
                continue
            except Exception:
                return None

    # ---- Download / conversion / single-pass ffmpeg ---------------------

    def _audio_encode_args(self) -> list[str]:
        q = self.audio_quality
        if self.audio_format == "flac":
            return ["-c:a", "flac", "-compression_level", "1"]
        if self.audio_format == "mp3":
            if q == "0":
                return ["-c:a", "libmp3lame", "-q:a", "0", "-compression_level", "7"]
            br = f"{q}k" if q in {"128", "192", "256", "320"} else "320k"
            return ["-c:a", "libmp3lame", "-b:a", br, "-compression_level", "7"]
        if self.audio_format == "m4a":
            if q == "0":
                return ["-c:a", "aac", "-q:a", "2", "-aac_coder", "fast"]
            br = f"{q}k" if q in {"128", "192", "256", "320"} else "256k"
            return ["-c:a", "aac", "-b:a", br, "-aac_coder", "fast"]
        if self.audio_format == "opus":
            if q == "0":
                return ["-c:a", "libopus", "-b:a", "192k", "-compression_level", "5"]
            br = f"{q}k" if q in {"128", "192", "256", "320"} else "192k"
            return ["-c:a", "libopus", "-b:a", br, "-compression_level", "5"]
        if q in {"128", "192", "256", "320"}:
            return ["-b:a", f"{q}k"]
        return []

    def _run_ffmpeg_transcode(
        self,
        cmd: Sequence[str],
        timeout: float,
        *,
        cancel_cb: Callable[[], bool] | None = None,
        is_transcode: bool = True,
    ) -> Any:
        """Run ffmpeg, bounding real transcodes to cpu_count() and remuxes to _subproc_sem."""
        if self._runner is not None:
            return self._run(cmd, timeout, cancel_cb=cancel_cb)
        sem = self._encode_sem if is_transcode else self._subproc_sem
        _acquire_sem_cancellable(sem, cancel_cb)
        try:
            return self._run(cmd, timeout, cancel_cb=cancel_cb)
        finally:
            sem.release()

    def _build_ffmpeg_cmd(
        self,
        ffmpeg: str,
        raw_path: str,
        tagged_path: str,
        track: SpotifyTrack,
        key: str,
        *,
        cover_path: str | None,
        stream_copy: bool,
    ) -> list[str]:
        cmd: list[str] = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            raw_path,
        ]
        fmt = self.audio_format
        has_video_cover = False
        if cover_path:
            if fmt == "opus":
                meta_dir = os.path.dirname(cover_path) or os.path.dirname(tagged_path)
                ffmeta_path = _write_opus_cover_ffmetadata(cover_path, meta_dir)
                if ffmeta_path:
                    cmd += ["-i", ffmeta_path, "-map", "0:a", "-map_metadata", "1"]
                else:
                    cmd += ["-map", "0:a"]
            elif fmt in ("mp3", "m4a", "flac"):
                cmd += ["-i", cover_path, "-map", "0:a", "-map", "1:v"]
                has_video_cover = True
            else:
                cmd += ["-map", "0:a"]
        else:
            cmd += ["-map", "0:a"]
        if stream_copy:
            cmd += ["-c:a", "copy"]
        else:
            cmd += self._audio_encode_args()
        if has_video_cover:
            if fmt == "mp3":
                cmd += [
                    "-c:v",
                    "copy",
                    "-id3v2_version",
                    "3",
                    "-metadata:s:v",
                    "title=Album cover",
                    "-metadata:s:v",
                    "comment=Cover (front)",
                ]
            elif fmt == "m4a":
                cmd += [
                    "-c:v",
                    "copy",
                    "-disposition:v:0",
                    "attached_pic",
                ]
            elif fmt == "flac":
                cmd += [
                    "-c:v",
                    "copy",
                    "-disposition:v:0",
                    "attached_pic",
                    "-metadata:s:v",
                    "title=Album cover",
                    "-metadata:s:v",
                    "comment=Cover (front)",
                ]
        if fmt == "m4a":
            cmd += ["-movflags", "+faststart"]
        cmd += [
            "-metadata",
            f"title={track.title}",
            "-metadata",
            f"artist={track.artist}",
            "-metadata",
            f"album={track.album}",
            "-metadata",
            f"comment={key}",
            tagged_path,
        ]
        return cmd

    def _find_downloaded_file(
        self,
        tempdir: str,
        *,
        info: Any = None,
        ydl: Any = None,
        prefer_ext: str | None = None,
    ) -> tuple[str, str]:
        acodec = ""
        if isinstance(info, dict):
            acodec = str(info.get("acodec") or "").strip()
            req_dls = info.get("requested_downloads")
            if isinstance(req_dls, list):
                for item in req_dls:
                    if not isinstance(item, dict):
                        continue
                    item_codec = str(item.get("acodec") or "").strip()
                    if item_codec:
                        acodec = item_codec
                    fp = str(item.get("filepath") or item.get("_filename") or "").strip()
                    if fp:
                        if os.path.isfile(fp):
                            return fp, acodec
                        if not os.path.isabs(fp):
                            rel_fp = os.path.join(tempdir, fp)
                            if os.path.isfile(rel_fp):
                                return rel_fp, acodec
            if ydl is not None:
                prep_fn = getattr(ydl, "prepare_filename", None)
                if callable(prep_fn):
                    try:
                        prepared = str(prep_fn(info) or "").strip()
                        if prepared:
                            if os.path.isfile(prepared):
                                return prepared, acodec
                            if not os.path.isabs(prepared):
                                rel_prep = os.path.join(tempdir, prepared)
                                if os.path.isfile(rel_prep):
                                    return rel_prep, acodec
                    except Exception:
                        pass

        if prefer_ext:
            preferred = os.path.join(tempdir, f"source.{prefer_ext}")
            if os.path.isfile(preferred):
                return preferred, acodec

        matches = sorted(
            os.path.join(tempdir, name)
            for name in os.listdir(tempdir)
            if name.startswith("source.")
            and not name.endswith((".part", ".ytdl", ".temp"))
            and os.path.isfile(os.path.join(tempdir, name))
        )
        if not matches:
            raise DownloadError("yt-dlp produced no audio file")
        return matches[0], acodec

    @staticmethod
    def _validate_download_info(
        info: Any,
        track: SpotifyTrack,
        *,
        is_soundcloud: bool = False,
    ) -> None:
        """Reject preview/sample streams and gross duration mismatches from yt-dlp info."""
        if not isinstance(info, dict):
            return
        items: list[dict[str, Any]] = []
        req_dls = info.get("requested_downloads")
        if isinstance(req_dls, list):
            for item in req_dls:
                if isinstance(item, dict):
                    items.append(item)
        if not items:
            items.append(info)

        if str(info.get("policy") or "").strip().upper() == "SNIP":
            raise DownloadError(
                "selected audio source is a preview clip",
                category="preview_only",
                reason="Only a preview clip is available (rejected)",
                hint="Skipped preview stream; retry when a full source is available",
                retryable=False,
            )

        for item in items:
            fmt_id = str(item.get("format_id") or "").casefold()
            fmt_note = str(item.get("format_note") or "").casefold()
            fmt_url = str(item.get("url") or "").casefold()
            manifest_url = str(item.get("manifest_url") or "").casefold()
            policy = str(item.get("policy") or "").strip().upper()
            if (
                "preview" in fmt_id
                or "preview" in fmt_note
                or "/preview" in fmt_url
                or "/preview" in manifest_url
                or policy == "SNIP"
            ):
                raise DownloadError(
                    "selected audio source is a preview clip",
                    category="preview_only",
                    reason="Only a preview clip is available (rejected)",
                    hint="Skipped preview stream; retry when a full source is available",
                    retryable=False,
                )

        actual_s: float | None = None
        for item in (info, *items):
            raw_dur = item.get("duration")
            if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool):
                if raw_dur > 0:
                    actual_s = float(raw_dur)
                    break
            dur_str = item.get("duration_string")
            if isinstance(dur_str, str) and dur_str.strip():
                parts = dur_str.strip().split(":")
                if 2 <= len(parts) <= 3 and all(part.isdigit() for part in parts):
                    secs = 0
                    for part in parts:
                        secs = secs * 60 + int(part)
                    if secs > 0:
                        actual_s = float(secs)
                        break
        if actual_s is None:
            return
        expected_s = track.duration_ms / 1000.0 if track.duration_ms > 0 else 0.0
        if is_soundcloud and _is_soundcloud_preview_duration(expected_s, actual_s):
            raise DownloadError(
                f"selected SoundCloud source is a {actual_s:.0f}s preview clip",
                category="preview_only",
                reason="Only a preview clip is available (rejected)",
                hint="Skipped preview stream; retry when a full source is available",
                retryable=False,
            )
        if expected_s > 0.0 and _duration_mismatch_rejected(expected_s, actual_s):
            raise DownloadError(
                f"audio source duration {actual_s:.0f}s does not match expected "
                f"{expected_s:.0f}s",
                category="duration_mismatch",
                reason="Audio duration does not match track",
                hint="Skipped mismatched audio; retry later",
                retryable=False,
            )

    def _download_raw_api(
        self,
        candidate: SearchCandidate,
        tempdir: str,
        *,
        track: SpotifyTrack | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        tracker: _TrackProgressTracker | None = None,
    ) -> tuple[str, str]:
        if cancel_cb is not None and cancel_cb():
            raise DownloadCancelledError("download cancelled")
        yt_dlp_mod = self._import_yt_dlp()
        dl_cancelled_cls = getattr(
            getattr(yt_dlp_mod, "utils", None), "DownloadCancelled", ()
        )
        state = self._get_ydl_state()
        self._reset_ydl_state(
            state,
            extract_flat=False,
            noplaylist=True,
            paths={"home": tempdir, "temp": tempdir},
        )
        state.cancel_cb = cancel_cb
        state.progress_cb = (
            tracker.handle_ytdlp_hook if (tracker is not None and tracker.enabled) else None
        )
        try:
            info = state.ydl.extract_info(candidate.url, download=True)
        except DownloadCancelledError:
            raise
        except BaseException as exc:
            if dl_cancelled_cls and isinstance(exc, dl_cancelled_cls):
                raise DownloadCancelledError("download cancelled") from exc
            if cancel_cb is not None and cancel_cb():
                raise DownloadCancelledError("download cancelled") from exc
            if isinstance(exc, Exception):
                detail = str(exc).strip() or state.logger.last_error or "yt-dlp download failed"
                if (
                    _is_soundcloud_source(candidate.source, candidate.url)
                    and "requested format is not available" in detail.lower()
                ):
                    raise DownloadError(
                        f"SoundCloud preview clip only ({detail})",
                        category="preview_only",
                        retryable=False,
                    ) from exc
                raise DownloadError(detail) from exc
            raise
        finally:
            state.cancel_cb = None
            state.progress_cb = None

        if cancel_cb is not None and cancel_cb():
            raise DownloadCancelledError("download cancelled")
        if track is not None:
            self._validate_download_info(
                info,
                track,
                is_soundcloud=_is_soundcloud_source(candidate.source, candidate.url),
            )
        return self._find_downloaded_file(tempdir, info=info, ydl=state.ydl)

    def _download_candidate_api(
        self,
        track: SpotifyTrack,
        candidate: SearchCandidate,
        tempdir: str,
        key: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
        tracker: _TrackProgressTracker | None = None,
    ) -> str:
        ffmpeg = self._ffmpeg()
        if tracker is not None:
            tracker.emit("downloading", 5.0, detail="Downloading…", force=True)
        cached_cover, cover_future = self._start_cover_prefetch(
            track, cancel_cb=cancel_cb
        )
        try:
            raw_path, src_acodec = self._download_raw_api(
                candidate, tempdir, track=track, cancel_cb=cancel_cb, tracker=tracker
            )
            self._validate_downloaded_file(
                raw_path, track, candidate, cancel_cb=cancel_cb
            )
            cover_path = self._resolve_cover_prefetch(
                cached_cover, cover_future, tempdir, cancel_cb=cancel_cb
            )
        except BaseException:
            if cover_future is not None:
                cover_future.cancel()
            raise

        tagged_path = os.path.join(tempdir, f"tagged.{self.audio_format}")
        can_copy = _can_stream_copy(raw_path, src_acodec, self.audio_format)
        if tracker is not None:
            ff_stage = "tagging" if can_copy else "converting"
            tracker.emit(
                ff_stage,
                92.0,
                detail="Tagging…" if can_copy else "Converting…",
                force=True,
            )
        tag_cmd = self._build_ffmpeg_cmd(
            ffmpeg,
            raw_path,
            tagged_path,
            track,
            key,
            cover_path=cover_path,
            stream_copy=can_copy,
        )
        tag_res = self._run_ffmpeg_transcode(
            tag_cmd, 180.0, cancel_cb=cancel_cb, is_transcode=not can_copy
        )
        if (self._returncode(tag_res) != 0 or not os.path.isfile(tagged_path)) and can_copy:
            # Fallback to full transcode if stream-copy remuxing fails on exotic input.
            if cancel_cb is not None and cancel_cb():
                raise DownloadCancelledError("download cancelled")
            if tracker is not None:
                tracker.emit("converting", 92.0, detail="Converting…", force=True)
            tag_cmd = self._build_ffmpeg_cmd(
                ffmpeg,
                raw_path,
                tagged_path,
                track,
                key,
                cover_path=cover_path,
                stream_copy=False,
            )
            tag_res = self._run_ffmpeg_transcode(
                tag_cmd, 180.0, cancel_cb=cancel_cb, is_transcode=True
            )

        if self._returncode(tag_res) != 0 or not os.path.isfile(tagged_path):
            err = self._stderr(tag_res).strip().splitlines()
            detail = err[-1] if err else "ffmpeg conversion/tagging failed"
            raise DownloadError(detail)

        final_path = self._place_final_file(tagged_path, track, key)
        if tracker is not None:
            tracker.emit("done", 100.0, detail="Done", force=True)
        return final_path

    def _download_candidate_cli(
        self,
        track: SpotifyTrack,
        candidate: SearchCandidate,
        tempdir: str,
        key: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
        tracker: _TrackProgressTracker | None = None,
    ) -> str:
        base = self._ytdlp_base()
        ffmpeg = self._ffmpeg()
        out_template = os.path.join(tempdir, "source.%(ext)s")
        quality = self.audio_quality
        if self.audio_format == "flac":
            quality = "0"
        elif quality in {"128", "192", "256", "320"}:
            quality = quality + "K"
        stream_cli_progress = (
            self._runner is None and tracker is not None and tracker.enabled
        )
        progress_flag = "--newline" if stream_cli_progress else "--no-progress"
        cmd = base + [
            "--no-playlist",
            "--no-warnings",
            progress_flag,
            "--concurrent-fragments",
            str(self.concurrent_fragments),
            "--socket-timeout",
            str(int(round(self.socket_timeout))),
            "--retries",
            str(self.retries),
            "--fragment-retries",
            str(max(3, self.retries)),
            *self._ytdlp_cookie_cli_args(),
            *self._ytdlp_js_cli_args(),
            "-f",
            self._format_selector(),
            "-x",
            "--audio-format",
            self.audio_format,
            "--audio-quality",
            quality,
            "--ffmpeg-location",
            ffmpeg,
            "-o",
            out_template,
            candidate.url,
        ]

        if tracker is not None:
            tracker.emit("downloading", 5.0, detail="Downloading…", force=True)
        cached_cover, cover_future = self._start_cover_prefetch(
            track, cancel_cb=cancel_cb
        )
        try:
            res = self._run(
                cmd,
                300.0,
                cancel_cb=cancel_cb,
                line_cb=(tracker.handle_cli_line if stream_cli_progress and tracker is not None else None),
            )
            if self._returncode(res) != 0:
                err = self._stderr(res).strip().splitlines()
                detail = err[-1] if err else "yt-dlp download failed"
                if (
                    _is_soundcloud_source(candidate.source, candidate.url)
                    and "requested format is not available" in detail.lower()
                ):
                    raise DownloadError(
                        f"SoundCloud preview clip only ({detail})",
                        category="preview_only",
                        retryable=False,
                    )
                raise DownloadError(detail)

            raw_path, _ = self._find_downloaded_file(
                tempdir, prefer_ext=self.audio_format
            )
            self._validate_downloaded_file(
                raw_path, track, candidate, cancel_cb=cancel_cb
            )
            cover_path = self._resolve_cover_prefetch(
                cached_cover, cover_future, tempdir, cancel_cb=cancel_cb
            )
        except BaseException:
            if cover_future is not None:
                cover_future.cancel()
            raise

        if tracker is not None:
            tracker.emit("tagging", 92.0, detail="Tagging…", force=True)
        tagged_path = os.path.join(tempdir, f"tagged.{self.audio_format}")
        tag_cmd = self._build_ffmpeg_cmd(
            ffmpeg,
            raw_path,
            tagged_path,
            track,
            key,
            cover_path=cover_path,
            stream_copy=True,
        )
        tag_res = self._run(tag_cmd, 120.0, cancel_cb=cancel_cb)
        if self._returncode(tag_res) != 0 or not os.path.isfile(tagged_path):
            err = self._stderr(tag_res).strip().splitlines()
            detail = err[-1] if err else "ffmpeg tagging failed"
            raise DownloadError(detail)

        final_path = self._place_final_file(tagged_path, track, key)
        if tracker is not None:
            tracker.emit("done", 100.0, detail="Done", force=True)
        return final_path

    def _download_candidate(
        self,
        track: SpotifyTrack,
        candidate: SearchCandidate,
        tempdir: str,
        key: str,
        *,
        cancel_cb: Callable[[], bool] | None = None,
        tracker: _TrackProgressTracker | None = None,
    ) -> str:
        if self._should_use_python_api():
            return self._download_candidate_api(
                track, candidate, tempdir, key, cancel_cb=cancel_cb, tracker=tracker
            )
        return self._download_candidate_cli(
            track, candidate, tempdir, key, cancel_cb=cancel_cb, tracker=tracker
        )

    def _candidate_final_paths(self, track: SpotifyTrack, key: str):
        artist = _safe_component(track.artist)
        title = _safe_component(track.title) or "Unknown Title"
        stem = f"{artist} - {title}" if artist else title
        ext = "." + self.audio_format
        yield os.path.join(self.music_dir, stem + ext)
        short = key.rsplit(":", 1)[-1][:8]
        yield os.path.join(self.music_dir, f"{stem} [{short}]{ext}")
        n = 2
        while True:
            yield os.path.join(self.music_dir, f"{stem} [{short}-{n}]{ext}")
            n += 1

    def _final_path(self, track: SpotifyTrack, key: str) -> str:
        for target in self._candidate_final_paths(track, key):
            if not os.path.exists(target):
                return target
        raise DownloadError("could not allocate destination filename")

    def _place_final_file(
        self, tagged_path: str, track: SpotifyTrack, key: str
    ) -> str:
        """Atomically move ``tagged_path`` to a collision-free final path in ``music_dir``."""
        with self._dest_lock:
            for target in self._candidate_final_paths(track, key):
                try:
                    os.link(tagged_path, target)
                except FileExistsError:
                    continue
                except OSError:
                    # Fallback for filesystems without hardlink support (e.g. FAT32/exFAT/EXDEV).
                    try:
                        fd = os.open(
                            target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666
                        )
                    except FileExistsError:
                        continue
                    os.close(fd)
                    try:
                        os.replace(tagged_path, target)
                    except Exception:
                        try:
                            os.unlink(target)
                        except OSError:
                            pass
                        raise
                    return target
                try:
                    os.unlink(tagged_path)
                except OSError:
                    pass
                return target
        raise DownloadError("could not place final audio file")

    @staticmethod
    def _clear_tempdir(tempdir: str) -> None:
        import shutil

        try:
            for name in os.listdir(tempdir):
                path = os.path.join(tempdir, name)
                try:
                    if os.path.isdir(path) and not os.path.islink(path):
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        os.unlink(path)
                except OSError:
                    pass
        except OSError:
            pass

    def download(
        self,
        track: SpotifyTrack,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        track_progress_cb: Callable[[DownloadProgress], None] | None = None,
    ) -> str:
        """Download ``track`` and return its final path inside the music dir."""
        self._ffmpeg()
        if self._should_use_python_api():
            self._import_yt_dlp()
        else:
            self._ytdlp_base()
        os.makedirs(self.music_dir, exist_ok=True)
        key = song_key(track.title, track.artist)
        errors: list[str] = []
        failure_infos: list[DownloadFailureInfo] = []
        total_attempts = 0
        tracker = (
            _TrackProgressTracker(track, track_progress_cb)
            if track_progress_cb is not None
            else None
        )
        import tempfile

        tempdir = tempfile.mkdtemp(prefix=".mp3play-", dir=self.music_dir)
        try:
            max_transient_attempts = 1 + min(3, self.retries)
            fatal_abort = False
            for source_prefix in ("ytsearch5", "scsearch3"):
                if fatal_abort:
                    break
                label = (
                    "YouTube"
                    if source_prefix.startswith("ytsearch")
                    else "SoundCloud"
                )
                candidates: list[SearchCandidate] = []
                search_ok = False
                for s_attempt in range(max_transient_attempts):
                    if cancel_cb is not None and cancel_cb():
                        raise DownloadCancelledError("download cancelled")
                    if tracker is not None:
                        tracker.reset_attempt()
                    total_attempts += 1
                    try:
                        if tracker is not None:
                            tracker.emit(
                                "searching",
                                2.0,
                                detail=(
                                    f"Searching {label}…"
                                    if s_attempt == 0
                                    else f"Retrying {label} search ({s_attempt + 1}/{max_transient_attempts})…"
                                ),
                                force=True,
                            )
                        if progress_cb is not None:
                            if s_attempt == 0:
                                progress_cb(f"Searching {label} for {track.title}…")
                            else:
                                progress_cb(
                                    f"Retrying {label} search for {track.title} "
                                    f"(attempt {s_attempt + 1}/{max_transient_attempts})…"
                                )
                        candidates = self._search(
                            track, source_prefix, cancel_cb=cancel_cb
                        )
                        search_ok = True
                        break
                    except DownloadCancelledError:
                        raise
                    except DownloadError as exc:
                        if cancel_cb is not None and cancel_cb():
                            raise DownloadCancelledError("download cancelled") from exc
                        info = classify_download_error(exc)
                        if (
                            s_attempt + 1 < max_transient_attempts
                            and (info.category in _TRANSIENT_CATEGORIES or _is_transient_error(exc))
                        ):
                            import random

                            self._clear_tempdir(tempdir)
                            _cancellable_sleep(
                                random.uniform(0.4, 1.0) * (s_attempt + 1),
                                cancel_cb=cancel_cb,
                            )
                            continue
                        self._clear_tempdir(tempdir)
                        errors.append(f"{source_prefix}: {exc}")
                        failure_infos.append(info)
                        if info.category in _FATAL_LOCAL_CATEGORIES:
                            fatal_abort = True
                        break

                if not search_ok:
                    continue
                if cancel_cb is not None and cancel_cb():
                    raise DownloadCancelledError("download cancelled")

                ranked = select_candidates(
                    track, candidates, max_candidates=_MAX_CANDIDATES_PER_SOURCE
                )
                if not ranked:
                    no_match_msg = f"{source_prefix}: no good match"
                    errors.append(no_match_msg)
                    failure_infos.append(classify_download_error(no_match_msg))
                    continue

                source_blocked = False
                for c_idx, cand in enumerate(ranked):
                    if fatal_abort or source_blocked:
                        break
                    has_more_candidates = (c_idx + 1) < len(ranked)
                    for d_attempt in range(max_transient_attempts):
                        if cancel_cb is not None and cancel_cb():
                            raise DownloadCancelledError("download cancelled")
                        if c_idx > 0 or d_attempt > 0:
                            if tracker is not None:
                                tracker.reset_attempt()
                            total_attempts += 1
                        try:
                            if tracker is not None:
                                if d_attempt > 0:
                                    det = (
                                        f"Retrying {label} "
                                        f"({d_attempt + 1}/{max_transient_attempts})…"
                                    )
                                elif c_idx == 0:
                                    det = f"Found on {label}"
                                else:
                                    det = f"Trying alternate #{c_idx + 1} on {label}"
                                tracker.emit(
                                    "searching",
                                    5.0,
                                    detail=det,
                                    force=True,
                                )
                            if progress_cb is not None:
                                if d_attempt > 0:
                                    progress_cb(
                                        f"Retrying {track.artist} - {track.title} "
                                        f"(attempt {d_attempt + 1}/{max_transient_attempts})…"
                                    )
                                else:
                                    suffix = f" (alt #{c_idx + 1})" if c_idx > 0 else ""
                                    progress_cb(
                                        f"Downloading {track.artist} - {track.title}{suffix}…"
                                    )
                            return self._download_candidate(
                                track,
                                cand,
                                tempdir,
                                key,
                                cancel_cb=cancel_cb,
                                tracker=tracker,
                            )
                        except DownloadCancelledError:
                            raise
                        except DownloadError as exc:
                            if cancel_cb is not None and cancel_cb():
                                raise DownloadCancelledError("download cancelled") from exc
                            info = classify_download_error(exc)
                            self._clear_tempdir(tempdir)
                            # On bot checks, stop hammering additional URLs on the same source.
                            if info.category == "bot_check":
                                errors.append(f"{source_prefix}[#{c_idx + 1}]: {exc}")
                                failure_infos.append(info)
                                source_blocked = True
                                break
                            # On video-specific errors, try next candidate immediately without sleep.
                            # For HTTP 403 on the final candidate, allow transient backoff retry.
                            if info.category in _CANDIDATE_FALLBACK_CATEGORIES:
                                if (
                                    info.category == "forbidden"
                                    and not has_more_candidates
                                    and d_attempt + 1 < max_transient_attempts
                                ):
                                    import random

                                    _cancellable_sleep(
                                        random.uniform(0.4, 1.0) * (d_attempt + 1),
                                        cancel_cb=cancel_cb,
                                    )
                                    continue
                                errors.append(f"{source_prefix}[#{c_idx + 1}]: {exc}")
                                failure_infos.append(info)
                                break
                            if info.category in _FATAL_LOCAL_CATEGORIES:
                                errors.append(f"{source_prefix}: {exc}")
                                failure_infos.append(info)
                                fatal_abort = True
                                break
                            if (
                                d_attempt + 1 < max_transient_attempts
                                and (info.category in _TRANSIENT_CATEGORIES or _is_transient_error(exc))
                            ):
                                import random

                                _cancellable_sleep(
                                    random.uniform(0.4, 1.0) * (d_attempt + 1),
                                    cancel_cb=cancel_cb,
                                )
                                continue
                            errors.append(f"{source_prefix}[#{c_idx + 1}]: {exc}")
                            failure_infos.append(info)
                            break
        finally:
            import shutil

            shutil.rmtree(tempdir, ignore_errors=True)

        # Pick the most informative diagnosis (prefer primary/retryable failure over secondary fallback rejection).
        best_info: DownloadFailureInfo | None = None
        for fi in failure_infos:
            if best_info is None:
                best_info = fi
            elif (
                best_info.category in _SECONDARY_FAILURE_CATEGORIES
                and fi.category not in _SECONDARY_FAILURE_CATEGORIES
            ):
                best_info = fi
            elif not best_info.retryable and fi.retryable:
                best_info = fi
        detail = "; ".join(errors) if errors else "no matching audio source found"
        if best_info is None:
            best_info = classify_download_error(detail)
        else:
            best_info = DownloadFailureInfo(
                category=best_info.category,
                reason=best_info.reason,
                hint=best_info.hint,
                retryable=best_info.retryable,
                detail=_clean_error_detail(detail),
            )
        raise DownloadError(
            f"failed to download {track.title}: {best_info.summary}",
            category=best_info.category,
            reason=best_info.reason,
            hint=best_info.hint,
            retryable=best_info.retryable,
            attempts=max(1, total_attempts),
            failure_info=best_info,
        )

    def download_with_result(
        self,
        track: SpotifyTrack,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        track_progress_cb: Callable[[DownloadProgress], None] | None = None,
    ) -> DownloadResult:
        """Download ``track`` and return a structured :class:`DownloadResult`."""
        try:
            path = self.download(
                track,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                track_progress_cb=track_progress_cb,
            )
            return DownloadResult(
                track=track,
                status="downloaded",
                path=path,
                attempts=1,
            )
        except DownloadCancelledError as exc:
            return DownloadResult(
                track=track,
                status="cancelled",
                error=str(exc),
                category="cancelled",
                reason="Download cancelled",
                retryable=False,
                attempts=exc.attempts,
            )
        except DownloadError as exc:
            info = classify_download_error(exc)
            return DownloadResult(
                track=track,
                status="failed",
                error=str(exc),
                category=info.category,
                reason=info.reason,
                hint=info.hint,
                retryable=info.retryable,
                attempts=max(1, exc.attempts),
            )
