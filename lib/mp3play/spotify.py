"""Spotify track/album/playlist link resolution (Web API + public embed fallback).

Uses the official Spotify Web API Client Credentials flow when
``SPOTIFY_CLIENT_ID`` / ``SPOTIFY_CLIENT_SECRET`` (or config credentials) are
available, including full album and playlist pagination. Without credentials it
falls back to the public embed page metadata for zero-config track, album, and
playlist imports (best-effort; large playlists may be limited to the first 100
entries by Spotify).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import os
import re
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from concurrent.futures import Future

__all__ = [
    "SpotifyCancelledError",
    "SpotifyError",
    "SpotifyTrack",
    "SpotifyResolver",
    "is_spotify_url",
    "parse_spotify_url",
]

_SPOTIFY_URL_RE = re.compile(
    r"https?://open\.spotify\.com/(?:intl-[a-z]{2}(?:-[a-z]{2})?/)?"
    r"(?:embed/)?(?:user/[^/\s]+/)?(track|album|playlist)/([A-Za-z0-9]+)",
    re.IGNORECASE,
)
_SPOTIFY_URI_RE = re.compile(
    r"spotify:(?:user:[^:\s]+:)?(track|album|playlist):([A-Za-z0-9]+)",
    re.IGNORECASE,
)
_NEXT_DATA_RE = re.compile(
    r"<script[^>]*\bid=[\"']__NEXT_DATA__[\"'][^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)
_CLOSING_SCRIPT_RE = re.compile(r"</script>", re.IGNORECASE)
_ALNUM_PREFIX_RE = re.compile(r"[A-Za-z0-9]+")

_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36 mp3play/2.1"
)
_VALID_KINDS = frozenset(("track", "album", "playlist"))
_RETRYABLE_STATUS_CODES = frozenset((429, 500, 502, 503, 504))
_MAX_RETRY_AFTER_SECS = 10.0

# Lazy-loaded heavy stdlib/third-party modules (avoid startup import overhead
# when callers only need URL detection via is_spotify_url / parse_spotify_url).
_LAZY_LOCK = threading.Lock()
_ORIG_URLOPEN: Any = None
_JSON_MOD: Any = None
_JSON_DECODER: Any = None
_HTML_UNESCAPE: Any = None


def _ensure_urllib() -> Any:
    global _ORIG_URLOPEN
    g = globals()
    mod = g.get("urllib")
    if mod is not None:
        return mod
    import urllib.error
    import urllib.parse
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
            import requests as req_mod
            from requests.adapters import HTTPAdapter as adapter_cls
        except ImportError:
            req_mod = None
            adapter_cls = None
        g["_requests"] = req_mod
        g["_HTTPAdapter"] = adapter_cls
        return req_mod, adapter_cls


def _get_json() -> tuple[Any, Any]:
    global _JSON_MOD, _JSON_DECODER
    if _JSON_MOD is None:
        import json as json_mod

        _JSON_MOD = json_mod
        _JSON_DECODER = json_mod.JSONDecoder()
    return _JSON_MOD, _JSON_DECODER


def _get_html_unescape() -> Any:
    global _HTML_UNESCAPE
    if _HTML_UNESCAPE is None:
        import html as html_mod

        _HTML_UNESCAPE = html_mod.unescape
    return _HTML_UNESCAPE


def __getattr__(name: str) -> Any:
    if name == "urllib":
        return _ensure_urllib()
    if name == "_requests":
        return _get_requests()[0]
    if name == "_HTTPAdapter":
        return _get_requests()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class SpotifyError(RuntimeError):
    """Raised when a Spotify link cannot be resolved."""


class SpotifyCancelledError(SpotifyError):
    """Raised when Spotify link resolution is cancelled."""


class _SpotifyHTTPError(SpotifyError):
    """Internal SpotifyError carrying HTTP status metadata for retry/refresh."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class _InFlightResolve:
    """Single-flight coordination record for concurrent resolve() calls."""

    __slots__ = ("event", "tracks", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.tracks: tuple[SpotifyTrack, ...] | None = None
        self.error: SpotifyError | None = None


@dataclass(frozen=True, slots=True)
class SpotifyTrack:
    """Provider-neutral track metadata resolved from Spotify."""

    spotify_id: str
    title: str
    artists: tuple[str, ...] = ()
    album: str = ""
    duration_ms: int = 0
    isrc: str = ""
    cover_url: str = ""

    @property
    def artist(self) -> str:
        artists = self.artists
        n = len(artists)
        if n == 0:
            return ""
        if n == 1:
            return artists[0] or ""
        if n == 2:
            a0, a1 = artists
            if a0 and a1:
                return f"{a0}, {a1}"
            return a0 or a1 or ""
        return ", ".join([a for a in artists if a])

    @property
    def primary_artist(self) -> str:
        return self.artists[0] if self.artists else ""

    @property
    def display_label(self) -> str:
        art = self.artist
        return f"{art} - {self.title}" if art else self.title


def _extract_alnum_prefix(s: str) -> str:
    """Return leading ASCII alphanumeric run of ``s`` (empty if none)."""
    if s.isascii() and s.isalnum():
        return s
    m = _ALNUM_PREFIX_RE.match(s)
    return m.group(0) if m is not None else ""


@lru_cache(maxsize=256)
def _parse_spotify_candidate(text: str) -> tuple[str, str] | None:
    """Parse a string already known to contain 'spotify' (case-insensitive)."""
    # Fast path 1: plain spotify:<kind>:<id> URI with no URL present.
    # (URL takes precedence over URI when both appear in the same string.)
    if "://" not in text:
        if text.startswith("spotify:"):
            rest = text[8:]
            colon = rest.find(":")
            if colon != -1:
                kind = rest[:colon]
                if kind in _VALID_KINDS:
                    item_id = _extract_alnum_prefix(rest[colon + 1 :])
                    if item_id:
                        return kind, item_id
        m = _SPOTIFY_URI_RE.search(text)
        return (m.group(1).lower(), m.group(2)) if m is not None else None

    # Fast path 2: canonical https://open.spotify.com/<kind>/<id>[?...]
    if text.startswith("https://open.spotify.com/"):
        rest = text[25:]
        slash = rest.find("/")
        if slash != -1:
            kind = rest[:slash]
            if kind in _VALID_KINDS:
                tail = rest[slash + 1 :]
                q = tail.find("?")
                if q != -1:
                    tail = tail[:q]
                item_id = _extract_alnum_prefix(tail)
                if item_id:
                    return kind, item_id

    m = _SPOTIFY_URL_RE.search(text)
    if m is not None:
        return m.group(1).lower(), m.group(2)
    m = _SPOTIFY_URI_RE.search(text)
    if m is not None:
        return m.group(1).lower(), m.group(2)
    return None


def parse_spotify_url(raw: str) -> tuple[str, str] | None:
    """Parse a Spotify track/album/playlist URL or URI into ``(kind, id)``."""
    if type(raw) is not str:
        raw = str(raw or "")
    if not raw:
        return None
    # Fast negative rejection: both URL and URI patterns require 'spotify'.
    if "spotify" not in raw:
        if "spotify" not in raw.lower():
            return None
    # Ultra-fast uncached path for bare spotify:track:<id> URIs (e.g. 500+
    # unique URIs inside embed playlists), avoiding LRU eviction churn.
    if raw.startswith("spotify:track:") and "://" not in raw:
        cand = raw[14:]
        if cand.isascii() and cand.isalnum():
            return ("track", cand)
    text = raw.strip()
    if not text:
        return None
    return _parse_spotify_candidate(text)


def is_spotify_url(raw: str) -> bool:
    if type(raw) is str:
        if not raw:
            return False
        if "spotify" not in raw and "spotify" not in raw.lower():
            return False
    return parse_spotify_url(raw) is not None


def _normalize_duration_ms(value: Any) -> int:
    if type(value) is int:
        if value <= 0:
            return 0
        return value * 1000 if value < 10_000 else value
    if isinstance(value, bool) or value is None:
        return 0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0
    # Guard <= 0, NaN, and Inf.
    if num <= 0 or num != num or num == float("inf"):
        return 0
    # Some embed payloads use integer seconds; API always uses milliseconds.
    if num < 10_000:
        num *= 1000.0
    return int(round(num))


def _first_image_url(images: Any) -> str:
    if not images:
        return ""
    t = type(images)
    if t is list or isinstance(images, list):
        for item in images:
            if isinstance(item, dict):
                url = item.get("url")
                if isinstance(url, str) and url:
                    return url
        return ""
    if t is dict or isinstance(images, dict):
        for key in ("sources", "image", "images"):
            sub = images.get(key)
            if sub:
                found = _first_image_url(sub)
                if found:
                    return found
        url = images.get("url")
        return url if isinstance(url, str) and url else ""
    return ""


def _split_artists_text(text: str) -> list[str]:
    if "\xa0" in text:
        text = text.replace("\xa0", " ")
    clean = text.strip()
    if not clean:
        return []
    if "," not in clean:
        return [clean]
    return [p for part in clean.split(",") if (p := part.strip())]


def _split_artists_tuple(text: str) -> tuple[str, ...]:
    if "\xa0" in text:
        text = text.replace("\xa0", " ")
    clean = text.strip()
    if not clean:
        return ()
    if "," not in clean:
        return (clean,)
    parts = clean.split(",")
    if len(parts) == 2:
        a = parts[0].strip()
        b = parts[1].strip()
        if a and b:
            return (a, b)
        if a:
            return (a,)
        if b:
            return (b,)
        return ()
    return tuple([p for part in parts if (p := part.strip())])


def _parse_retry_after(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        secs = float(raw)
    except ValueError:
        return None
    if secs != secs or secs < 0.0:
        return None
    return secs


def _same_hooks(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is not y:
            return False
    return True


def _find_next_data_span(page: str) -> tuple[int, int] | None:
    """Locate the inner ``(start, end)`` slice of ``<script id="__NEXT_DATA__">``."""
    for needle in ('id="__NEXT_DATA__"', "id='__NEXT_DATA__'"):
        nlen = len(needle)
        pos = 0
        while True:
            idx = page.find(needle, pos)
            if idx == -1:
                break
            # Enforce \b word boundary before "id=".
            if idx > 0:
                prev = page[idx - 1]
                if prev.isalnum() or prev == "_":
                    pos = idx + nlen
                    continue
            lt = page.rfind("<", 0, idx)
            if (
                lt != -1
                and page[lt : lt + 7].lower() == "<script"
                and page.find(">", lt + 7, idx) == -1
            ):
                gt = page.find(">", idx + nlen)
                if gt != -1:
                    start = gt + 1
                    end = page.find("</script>", start)
                    if end != -1 and page.find("</", start, end) == -1:
                        return start, end
                    cm = _CLOSING_SCRIPT_RE.search(page, start)
                    if cm is not None:
                        return start, cm.start()
            pos = idx + nlen
    m = _NEXT_DATA_RE.search(page)
    if m is None:
        return None
    return m.start(1), m.end(1)


def _parse_embed_entry_fast(
    entry: dict[str, Any],
    default_album: str,
    default_cover_url: str,
) -> SpotifyTrack | None:
    """Fast positional parser for Spotify embed track dicts (default_album pre-stripped)."""
    get = entry.get
    raw_title = get("title")
    if not raw_title:
        raw_title = get("name") or get("trackName")
    if not raw_title:
        return None
    title = raw_title.strip() if type(raw_title) is str else str(raw_title).strip()
    if not title:
        return None

    artists: tuple[str, ...] = ()
    raw_artists = get("artists")
    if raw_artists is not None and (
        type(raw_artists) is list or isinstance(raw_artists, list)
    ):
        a_list: list[str] = []
        for art in raw_artists:
            if type(art) is dict or isinstance(art, dict):
                nm = art.get("name")
                if nm:
                    nm_s = nm.strip() if type(nm) is str else str(nm).strip()
                    if nm_s:
                        a_list.append(nm_s)
            elif type(art) is str:
                nm_s = art.strip()
                if nm_s:
                    a_list.append(nm_s)
        if a_list:
            artists = tuple(a_list)
    if not artists:
        subtitle = get("subtitle")
        if not subtitle:
            subtitle = get("artist") or get("artistName")
        if subtitle:
            artists = _split_artists_tuple(
                subtitle if type(subtitle) is str else str(subtitle)
            )

    raw_album = get("album")
    if raw_album is None:
        album = default_album
    elif type(raw_album) is dict or isinstance(raw_album, dict):
        alb_name = raw_album.get("name")
        if alb_name:
            album = alb_name.strip() if type(alb_name) is str else str(alb_name).strip()
        else:
            album = default_album
    elif type(raw_album) is str:
        album = raw_album.strip() or default_album
    else:
        album = str(raw_album or default_album).strip()

    spotify_id = ""
    raw_uri = get("uri")
    if raw_uri:
        if type(raw_uri) is str and raw_uri.startswith("spotify:track:"):
            cand = raw_uri[14:]
            if cand.isascii() and cand.isalnum():
                spotify_id = cand
        if not spotify_id:
            uri = raw_uri.strip() if type(raw_uri) is str else str(raw_uri).strip()
            if uri.startswith("spotify:track:"):
                cand = uri[14:]
                if cand.isascii() and cand.isalnum():
                    spotify_id = cand
            if not spotify_id and uri:
                parsed = parse_spotify_url(uri)
                if parsed is not None and parsed[0] == "track":
                    spotify_id = parsed[1]
    if not spotify_id:
        raw_id = get("id") or get("uid")
        if raw_id:
            spotify_id = raw_id.strip() if type(raw_id) is str else str(raw_id).strip()

    raw_cover = get("coverUrl")
    if not raw_cover:
        raw_cover = get("cover_url")
    if raw_cover:
        cover_url = (
            raw_cover.strip() if type(raw_cover) is str else str(raw_cover).strip()
        )
    else:
        cover_url = ""
    if not cover_url:
        vis = get("visualIdentity")
        if vis:
            cover_url = _first_image_url(vis)
        if not cover_url:
            ca = get("coverArt")
            if ca:
                cover_url = _first_image_url(ca)
        if not cover_url:
            cover_url = default_cover_url

    raw_dur = get("duration_ms")
    if not raw_dur:
        raw_dur = get("duration")
    if type(raw_dur) is int:
        duration_ms = (
            0 if raw_dur <= 0 else (raw_dur * 1000 if raw_dur < 10_000 else raw_dur)
        )
    else:
        duration_ms = _normalize_duration_ms(raw_dur)

    raw_isrc = get("isrc")
    isrc = (
        (raw_isrc.strip() if type(raw_isrc) is str else str(raw_isrc).strip())
        if raw_isrc
        else ""
    )

    return SpotifyTrack(
        spotify_id,
        title,
        artists,
        album,
        duration_ms,
        isrc,
        cover_url,
    )


class SpotifyResolver:
    """Resolve Spotify links into ordered :class:`SpotifyTrack` entries."""

    TOKEN_URL = "https://accounts.spotify.com/api/token"
    API_BASE = "https://api.spotify.com/v1"
    EMBED_BASE = "https://open.spotify.com/embed"
    _MAX_PAGE_WORKERS = 4

    def __init__(
        self,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        timeout: float = 20.0,
        opener: Callable[..., Any] | None = None,
        cache_maxsize: int = 64,
        cache_ttl: float = 300.0,
        max_retries: int = 2,
        retry_backoff: float = 0.25,
    ) -> None:
        self.client_id = (
            client_id
            if client_id is not None
            else os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
        )
        self.client_secret = (
            client_secret
            if client_secret is not None
            else os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()
        )
        self.timeout = float(timeout)
        self._opener = opener
        self._opener_accepts_headers = self._detect_opener_headers(opener)
        self._token: str | None = None
        self._bearer_header: str | None = None
        self._token_expires_at: float = float("inf")
        self._token_lock = threading.Lock()
        self._session: Any = None
        self._session_lock = threading.Lock()
        self._cache_maxsize = max(0, int(cache_maxsize))
        self._cache_ttl = max(0.0, float(cache_ttl))
        self._cache_lock = threading.Lock()
        self._resolve_cache: OrderedDict[
            tuple[str, str, bool],
            tuple[float, tuple[SpotifyTrack, ...], tuple[Any, ...]],
        ] = OrderedDict()
        self._in_flight: dict[
            tuple[str, str, bool], tuple[_InFlightResolve, tuple[Any, ...]]
        ] = {}
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff = max(0.0, float(retry_backoff))
        self._tls = threading.local()

    @staticmethod
    def _detect_opener_headers(opener: Callable[..., Any] | None) -> bool:
        if opener is None:
            return False
        import inspect

        try:
            sig = inspect.signature(opener)
        except (TypeError, ValueError):
            return False
        positional = 0
        for param in sig.parameters.values():
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                return True
            if param.name == "headers":
                return True
            if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                positional += 1
        return positional >= 2

    @property
    def has_credentials(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def _get_session(self) -> Any | None:
        if self._opener is not None or _is_urlopen_patched():
            return None
        req_mod, adapter_cls = _get_requests()
        if req_mod is None:
            return None
        sess = self._session
        if sess is not None:
            return sess
        with self._session_lock:
            if self._session is None:
                sess = req_mod.Session()
                sess.headers.update({"User-Agent": _USER_AGENT})
                if adapter_cls is not None:
                    pool_size = max(8, self._MAX_PAGE_WORKERS * 2)
                    adapter = adapter_cls(
                        pool_connections=pool_size,
                        pool_maxsize=pool_size,
                    )
                    sess.mount("https://", adapter)
                    sess.mount("http://", adapter)
                self._session = sess
            return self._session

    def clear_cache(self) -> None:
        """Evict all cached resolution results."""
        with self._cache_lock:
            self._resolve_cache.clear()

    def close(self) -> None:
        """Close the underlying HTTP keep-alive session (idempotent)."""
        with self._session_lock:
            sess = self._session
            self._session = None
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass

    def __enter__(self) -> SpotifyResolver:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @staticmethod
    def _check_cancelled(cancel_cb: Callable[[], bool] | None) -> None:
        if cancel_cb is not None and cancel_cb():
            raise SpotifyCancelledError("Spotify resolution cancelled")

    @classmethod
    def _sleep_cancellable(
        cls,
        seconds: float,
        cancel_cb: Callable[[], bool] | None,
    ) -> None:
        cls._check_cancelled(cancel_cb)
        if seconds <= 0.0:
            return
        if cancel_cb is None:
            time.sleep(seconds)
            return
        deadline = time.monotonic() + seconds
        while True:
            cls._check_cancelled(cancel_cb)
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return
            time.sleep(0.05 if rem > 0.05 else rem)

    def _hook_signature(self) -> tuple[Any, ...]:
        d = self.__dict__
        req_mod = sys.modules.get("urllib.request")
        urlopen_fn = getattr(req_mod, "urlopen", None) if req_mod is not None else None
        return (
            self._opener,
            d.get("_http_get"),
            d.get("_http_post_token"),
            d.get("_api_get_json"),
            d.get("_resolve_api"),
            d.get("_resolve_embed"),
            urlopen_fn,
        )

    # ---- HTTP primitives (overridable in tests) --------------------------

    def _http_get_once(self, url: str, headers: dict[str, str] | None = None) -> str:
        if self._opener is not None:
            urllib_mod = _ensure_urllib()
            try:
                if self._opener_accepts_headers:
                    raw = self._opener(url, headers)
                else:
                    raw = self._opener(url)
            except SpotifyError:
                raise
            except urllib_mod.error.HTTPError as exc:
                retry_after = (
                    _parse_retry_after(exc.headers.get("Retry-After"))
                    if exc.headers is not None
                    else None
                )
                raise _SpotifyHTTPError(
                    f"Spotify request failed ({exc.code})",
                    status_code=exc.code,
                    retry_after=retry_after,
                ) from exc
            except (urllib_mod.error.URLError, OSError, TimeoutError) as exc:
                raise SpotifyError(f"Spotify request failed: {exc}") from exc
            if isinstance(raw, (bytes, bytearray)):
                return bytes(raw).decode("utf-8", errors="replace")
            return str(raw)

        session = self._get_session()
        if session is not None:
            try:
                with session.get(url, headers=headers or None, timeout=self.timeout) as resp:
                    status = resp.status_code
                    if status >= 400:
                        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                        raise _SpotifyHTTPError(
                            f"Spotify request failed ({status})",
                            status_code=status,
                            retry_after=retry_after,
                        )
                    content = resp.content
                    encoding = resp.encoding or "utf-8"
            except SpotifyError:
                raise
            except Exception as exc:
                raise SpotifyError(f"Spotify request failed: {exc}") from exc
            return content.decode(encoding, errors="replace")

        urllib_mod = _ensure_urllib()
        req_headers = {"User-Agent": _USER_AGENT, "Accept-Encoding": "gzip"}
        if headers:
            req_headers.update(headers)
        req = urllib_mod.request.Request(url, headers=req_headers, method="GET")
        try:
            with urllib_mod.request.urlopen(req, timeout=self.timeout) as resp:
                raw_bytes = resp.read()
                resp_headers = getattr(resp, "headers", None)
        except urllib_mod.error.HTTPError as exc:
            retry_after = (
                _parse_retry_after(exc.headers.get("Retry-After"))
                if exc.headers is not None
                else None
            )
            raise _SpotifyHTTPError(
                f"Spotify request failed ({exc.code})",
                status_code=exc.code,
                retry_after=retry_after,
            ) from exc
        except (urllib_mod.error.URLError, OSError, TimeoutError) as exc:
            raise SpotifyError(f"Spotify request failed: {exc}") from exc

        content_encoding = ""
        charset = "utf-8"
        if resp_headers is not None:
            get_hdr = getattr(resp_headers, "get", None)
            if callable(get_hdr):
                ce = get_hdr("Content-Encoding")
                if isinstance(ce, str):
                    content_encoding = ce.strip().lower()
            get_cs = getattr(resp_headers, "get_content_charset", None)
            if callable(get_cs):
                cs = get_cs()
                if isinstance(cs, str) and cs:
                    charset = cs
        if content_encoding == "gzip" and raw_bytes:
            import gzip

            raw_bytes = gzip.decompress(raw_bytes)
        if isinstance(raw_bytes, (bytes, bytearray)):
            return bytes(raw_bytes).decode(charset, errors="replace")
        return str(raw_bytes)

    def _http_get(self, url: str, headers: dict[str, str] | None = None) -> str:
        cancel_cb = getattr(self._tls, "cancel_cb", None)
        max_retries = self._max_retries
        attempt = 0
        while True:
            self._check_cancelled(cancel_cb)
            try:
                return self._http_get_once(url, headers)
            except _SpotifyHTTPError as exc:
                if (
                    exc.status_code not in _RETRYABLE_STATUS_CODES
                    or attempt >= max_retries
                ):
                    raise
                if exc.status_code == 429 and exc.retry_after is not None:
                    cap = min(self.timeout, _MAX_RETRY_AFTER_SECS)
                    if exc.retry_after > cap:
                        raise
                    delay = exc.retry_after
                else:
                    delay = self._retry_backoff * (1 << attempt)
                self._sleep_cancellable(delay, cancel_cb)
                attempt += 1

    def _http_post_token(self, data: dict[str, str], headers: dict[str, str]) -> dict[str, Any]:
        session = self._get_session()
        if session is not None:
            try:
                with session.post(
                    self.TOKEN_URL,
                    data=data,
                    headers=headers,
                    timeout=self.timeout,
                ) as resp:
                    if resp.status_code >= 400:
                        raise SpotifyError(
                            "Spotify authentication failed — check SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET"
                        )
                    raw_payload: bytes | str = resp.content
            except SpotifyError:
                raise
            except Exception as exc:
                raise SpotifyError(f"Spotify authentication request failed: {exc}") from exc
        else:
            urllib_mod = _ensure_urllib()
            body = urllib_mod.parse.urlencode(data).encode("utf-8")
            req = urllib_mod.request.Request(
                self.TOKEN_URL,
                data=body,
                headers={"User-Agent": _USER_AGENT, **headers},
                method="POST",
            )
            try:
                with urllib_mod.request.urlopen(req, timeout=self.timeout) as resp:
                    raw_payload = resp.read()
            except urllib_mod.error.HTTPError as exc:
                raise SpotifyError(
                    "Spotify authentication failed — check SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET"
                ) from exc
            except (urllib_mod.error.URLError, OSError, TimeoutError) as exc:
                raise SpotifyError(f"Spotify authentication request failed: {exc}") from exc

        json_mod, _ = _get_json()
        try:
            parsed = json_mod.loads(raw_payload)
        except UnicodeDecodeError:
            try:
                parsed = json_mod.loads(bytes(raw_payload).decode("utf-8", errors="replace"))
            except ValueError as exc:
                raise SpotifyError("Spotify returned an invalid authentication response") from exc
        except ValueError as exc:
            raise SpotifyError("Spotify returned an invalid authentication response") from exc
        if not isinstance(parsed, dict) or not parsed.get("access_token"):
            raise SpotifyError("Spotify authentication did not return an access token")
        return parsed

    # ---- Public API ------------------------------------------------------

    def _resolve_uncached(
        self,
        kind: str,
        item_id: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[SpotifyTrack]:
        prev_cancel = getattr(self._tls, "cancel_cb", None)
        self._tls.cancel_cb = cancel_cb
        try:
            if self.has_credentials:
                try:
                    tracks = self._resolve_api(
                        kind,
                        item_id,
                        progress_cb=progress_cb,
                        cancel_cb=cancel_cb,
                    )
                    if tracks:
                        return tracks
                except SpotifyCancelledError:
                    raise
                except SpotifyError as api_exc:
                    self._check_cancelled(cancel_cb)
                    if progress_cb is not None:
                        progress_cb("Spotify API failed; trying public embed fallback…")
                    try:
                        return self._resolve_embed(
                            kind,
                            item_id,
                            progress_cb=progress_cb,
                            cancel_cb=cancel_cb,
                        )
                    except SpotifyCancelledError:
                        raise
                    except SpotifyError:
                        raise api_exc
            return self._resolve_embed(
                kind,
                item_id,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
        finally:
            self._tls.cancel_cb = prev_cancel

    def resolve(
        self,
        link: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[SpotifyTrack]:
        self._check_cancelled(cancel_cb)
        parsed = parse_spotify_url(link)
        if parsed is None:
            raise SpotifyError(f"not a valid Spotify track, album, or playlist link: {link}")
        kind, item_id = parsed

        if self._cache_maxsize <= 0 or self._cache_ttl <= 0.0:
            return self._resolve_uncached(
                kind,
                item_id,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )

        cache_key = (kind, item_id, self.has_credentials)
        hooks = self._hook_signature()
        flight: _InFlightResolve | None = None

        while True:
            self._check_cancelled(cancel_cb)
            wait_flight: _InFlightResolve | None = None
            with self._cache_lock:
                entry = self._resolve_cache.get(cache_key)
                if entry is not None:
                    exp, cached_tracks, entry_hooks = entry
                    if time.monotonic() < exp and _same_hooks(entry_hooks, hooks):
                        self._resolve_cache.move_to_end(cache_key)
                        if progress_cb is not None:
                            progress_cb(
                                f"Resolved {len(cached_tracks)} track(s) from Spotify"
                            )
                        return list(cached_tracks)
                    self._resolve_cache.pop(cache_key, None)

                existing = self._in_flight.get(cache_key)
                if existing is not None and _same_hooks(existing[1], hooks):
                    wait_flight = existing[0]
                else:
                    flight = _InFlightResolve()
                    self._in_flight[cache_key] = (flight, hooks)
                    break

            wait_slice = 0.05 if cancel_cb is not None else 0.5
            while not wait_flight.event.wait(wait_slice):
                self._check_cancelled(cancel_cb)
            self._check_cancelled(cancel_cb)
            if wait_flight.tracks is not None:
                if progress_cb is not None:
                    progress_cb(
                        f"Resolved {len(wait_flight.tracks)} track(s) from Spotify"
                    )
                return list(wait_flight.tracks)
            if wait_flight.error is not None:
                raise wait_flight.error
            # Leader was cancelled; loop back and resolve cleanly.

        assert flight is not None
        try:
            tracks = self._resolve_uncached(
                kind,
                item_id,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
            frozen = tuple(tracks)
            flight.tracks = frozen
            if frozen:
                with self._cache_lock:
                    self._resolve_cache[cache_key] = (
                        time.monotonic() + self._cache_ttl,
                        frozen,
                        hooks,
                    )
                    self._resolve_cache.move_to_end(cache_key)
                    while len(self._resolve_cache) > self._cache_maxsize:
                        self._resolve_cache.popitem(last=False)
            return tracks
        except SpotifyCancelledError:
            raise
        except SpotifyError as exc:
            flight.error = exc
            raise
        finally:
            with self._cache_lock:
                cur = self._in_flight.get(cache_key)
                if cur is not None and cur[0] is flight:
                    self._in_flight.pop(cache_key, None)
            flight.event.set()

    # ---- Official Web API path ------------------------------------------

    def _get_access_token(
        self,
        *,
        force_refresh: bool = False,
        failed_token: str | None = None,
    ) -> str:
        if not force_refresh:
            tok = self._token
            if tok and time.monotonic() < self._token_expires_at:
                return tok
        with self._token_lock:
            now = time.monotonic()
            if force_refresh:
                if failed_token is None or self._token == failed_token:
                    self._token = None
                    self._bearer_header = None
                    self._token_expires_at = float("inf")
            if self._token and now < self._token_expires_at:
                return self._token
            if not self.has_credentials:
                raise SpotifyError(
                    "Spotify credentials are not configured "
                    "(set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET)"
                )
            import base64

            basic = base64.b64encode(
                f"{self.client_id}:{self.client_secret}".encode("utf-8")
            ).decode("ascii")
            payload = self._http_post_token(
                {"grant_type": "client_credentials"},
                {
                    "Authorization": f"Basic {basic}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            token = str(payload.get("access_token", ""))
            if not token:
                raise SpotifyError("Spotify authentication did not return an access token")
            exp = float("inf")
            expires_in = payload.get("expires_in")
            if expires_in is not None and not isinstance(expires_in, bool):
                try:
                    exp_secs = float(expires_in)
                    if exp_secs > 0 and exp_secs != float("inf"):
                        margin = min(30.0, exp_secs * 0.1)
                        exp = time.monotonic() + max(0.0, exp_secs - margin)
                except (TypeError, ValueError):
                    pass
            self._token = token
            self._bearer_header = f"Bearer {token}"
            self._token_expires_at = exp
            return token

    def _api_get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if params:
            sep = "&" if "?" in url else "?"
            if (
                len(params) == 2
                and "limit" in params
                and "offset" in params
                and type(params["limit"]) is int
                and type(params["offset"]) is int
            ):
                url = f"{url}{sep}limit={params['limit']}&offset={params['offset']}"
            else:
                urllib_mod = _ensure_urllib()
                url = f"{url}{sep}{urllib_mod.parse.urlencode(params)}"
        token = self._get_access_token()
        bearer = (
            self._bearer_header
            if self._token == token and self._bearer_header
            else f"Bearer {token}"
        )
        try:
            raw = self._http_get(url, headers={"Authorization": bearer})
        except _SpotifyHTTPError as exc:
            if exc.status_code == 401 and self.has_credentials:
                token = self._get_access_token(force_refresh=True, failed_token=token)
                bearer = (
                    self._bearer_header
                    if self._token == token and self._bearer_header
                    else f"Bearer {token}"
                )
                raw = self._http_get(url, headers={"Authorization": bearer})
            else:
                raise

        json_mod, _ = _get_json()
        try:
            parsed = json_mod.loads(raw)
        except ValueError as exc:
            raise SpotifyError("Spotify API returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise SpotifyError("Spotify API returned an unexpected response")
        if parsed.get("error") and not parsed.get("id"):
            err = parsed.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("status") or "unknown error")
            else:
                msg = str(err)
            raise SpotifyError(f"Spotify API error: {msg}")
        return parsed

    @staticmethod
    def _compute_remaining_offsets(
        page: dict[str, Any],
        items_count: int,
        default_limit: int,
    ) -> tuple[int, list[int]]:
        offset = int(page.get("offset", 0) or 0)
        total = int(page.get("total", 0) or 0)
        if items_count <= 0 or offset + items_count >= total:
            return default_limit, []
        raw_limit = int(page.get("limit", 0) or 0)
        step = raw_limit if raw_limit > 0 else items_count
        if step <= 0:
            step = default_limit
        first_next = offset + items_count
        return step, list(range(first_next, total, step))

    def _fetch_pages_parallel(
        self,
        base_url: str,
        offsets: list[int],
        step: int,
        *,
        cancel_cb: Callable[[], bool] | None = None,
        page_parser: Callable[[dict[str, Any]], Any] | None = None,
    ) -> list[Any]:
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

        abort_event = threading.Event()

        def _is_cancelled() -> bool:
            if abort_event.is_set():
                return True
            if cancel_cb is not None and cancel_cb():
                abort_event.set()
                return True
            return False

        def _fetch_one(off: int) -> tuple[int, Any]:
            if _is_cancelled():
                raise SpotifyCancelledError("Spotify resolution cancelled")
            prev_cancel = getattr(self._tls, "cancel_cb", None)
            self._tls.cancel_cb = _is_cancelled
            try:
                page = self._api_get_json(base_url, {"limit": step, "offset": off})
                if _is_cancelled():
                    raise SpotifyCancelledError("Spotify resolution cancelled")
                if page_parser is not None:
                    return off, page_parser(page)
                return off, page
            finally:
                self._tls.cancel_cb = prev_cancel

        pages_by_offset: dict[int, Any] = {}
        workers = min(self._MAX_PAGE_WORKERS, len(offsets))
        offset_iter = iter(offsets)
        pending: dict[Future[tuple[int, Any]], int] = {}
        cancelled = False
        first_error: BaseException | None = None
        wait_timeout = 0.05 if cancel_cb is not None else None

        executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="mp3play-spotify-page",
        )
        try:
            while len(pending) < workers:
                if _is_cancelled():
                    cancelled = True
                    break
                nxt = next(offset_iter, None)
                if nxt is None:
                    break
                pending[executor.submit(_fetch_one, nxt)] = nxt

            while pending:
                if _is_cancelled():
                    cancelled = True
                    break
                done_set, _ = wait(
                    pending.keys(),
                    timeout=wait_timeout,
                    return_when=FIRST_COMPLETED,
                )
                if not done_set:
                    continue
                for fut in done_set:
                    pending.pop(fut, None)
                    try:
                        off, page_data = fut.result()
                    except SpotifyCancelledError:
                        abort_event.set()
                        cancelled = True
                        continue
                    except BaseException as exc:
                        abort_event.set()
                        if first_error is None:
                            first_error = exc
                        continue
                    pages_by_offset[off] = page_data
                if cancelled or first_error is not None or _is_cancelled():
                    if _is_cancelled():
                        cancelled = True
                    break
                while len(pending) < workers:
                    if _is_cancelled():
                        cancelled = True
                        break
                    nxt = next(offset_iter, None)
                    if nxt is None:
                        break
                    pending[executor.submit(_fetch_one, nxt)] = nxt
        finally:
            if pending or cancelled or first_error is not None or _is_cancelled():
                abort_event.set()
                for fut in list(pending):
                    fut.cancel()
            executor.shutdown(wait=True, cancel_futures=True)

        if cancelled or _is_cancelled():
            raise SpotifyCancelledError("Spotify resolution cancelled")
        if first_error is not None:
            raise first_error
        return [pages_by_offset[off] for off in offsets if off in pages_by_offset]

    def _resolve_api(
        self,
        kind: str,
        item_id: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[SpotifyTrack]:
        self._check_cancelled(cancel_cb)
        parse_track = self._parse_api_track
        if kind == "track":
            data = self._api_get_json(f"{self.API_BASE}/tracks/{item_id}")
            self._check_cancelled(cancel_cb)
            track = parse_track(data)
            return [track] if track is not None else []
        if kind == "album":
            if progress_cb is not None:
                progress_cb("Fetching Spotify album tracks…")
            album_data = self._api_get_json(f"{self.API_BASE}/albums/{item_id}")
            self._check_cancelled(cancel_cb)
            raw_alb_name = album_data.get("name")
            album_name = (
                raw_alb_name.strip()
                if type(raw_alb_name) is str
                else str(raw_alb_name or "").strip()
            )
            album_cover = _first_image_url(album_data.get("images"))
            tracks: list[SpotifyTrack] = []
            raw_tracks_page = album_data.get("tracks")
            page = raw_tracks_page if isinstance(raw_tracks_page, dict) else {}

            def _parse_album_page(page_obj: Any) -> list[SpotifyTrack]:
                items = page_obj.get("items") if isinstance(page_obj, dict) else None
                if not isinstance(items, list) or not items:
                    return []
                out: list[SpotifyTrack] = []
                out_append = out.append
                for item in items:
                    tr = parse_track(
                        item,
                        default_album=album_name,
                        default_cover_url=album_cover,
                    )
                    if tr is not None:
                        out_append(tr)
                return out

            first_items_raw = page.get("items")
            first_items_len = len(first_items_raw) if isinstance(first_items_raw, list) else 0
            tracks.extend(_parse_album_page(page))
            step, remaining_offsets = self._compute_remaining_offsets(
                page,
                first_items_len,
                50,
            )
            if self._opener is None and len(remaining_offsets) >= 2:
                extra_track_lists = self._fetch_pages_parallel(
                    f"{self.API_BASE}/albums/{item_id}/tracks",
                    remaining_offsets,
                    step,
                    cancel_cb=cancel_cb,
                    page_parser=_parse_album_page,
                )
                for chunk in extra_track_lists:
                    tracks.extend(chunk)
                return tracks

            url: str | None = None
            params: dict[str, Any] | None = None
            seen_pages: set[tuple[str, tuple[tuple[str, Any], ...] | None]] = set()
            items_len = first_items_len
            album_tracks_url = f"{self.API_BASE}/albums/{item_id}/tracks"
            while True:
                offset = int(page.get("offset", 0) or 0) if isinstance(page, dict) else 0
                total = int(page.get("total", 0) or 0) if isinstance(page, dict) else 0
                next_url = page.get("next") if isinstance(page, dict) else None
                if isinstance(next_url, str) and next_url:
                    url = next_url
                    params = None
                elif items_len and offset + items_len < total:
                    url = album_tracks_url
                    params = {"limit": 50, "offset": offset + items_len}
                else:
                    break
                page_key = (url, None if params is None else tuple(params.items()))
                if page_key in seen_pages:
                    break
                seen_pages.add(page_key)
                self._check_cancelled(cancel_cb)
                page = self._api_get_json(url, params)
                self._check_cancelled(cancel_cb)
                raw_items = page.get("items") if isinstance(page, dict) else None
                items_len = len(raw_items) if isinstance(raw_items, list) else 0
                tracks.extend(_parse_album_page(page))
            return tracks

        if progress_cb is not None:
            progress_cb("Fetching Spotify playlist tracks…")
        tracks = []
        base_url = f"{self.API_BASE}/playlists/{item_id}/tracks"

        def _parse_playlist_page(page_obj: Any) -> list[SpotifyTrack]:
            items = page_obj.get("items") if isinstance(page_obj, dict) else None
            if not isinstance(items, list) or not items:
                return []
            out: list[SpotifyTrack] = []
            out_append = out.append
            for item in items:
                if not isinstance(item, dict):
                    continue
                raw_track = item.get("track")
                if not isinstance(raw_track, dict):
                    raw_track = item.get("item")
                if raw_track is not None:
                    tr = parse_track(raw_track)
                    if tr is not None:
                        out_append(tr)
            return out

        self._check_cancelled(cancel_cb)
        first_params: dict[str, Any] = {"limit": 100, "offset": 0}
        data = self._api_get_json(base_url, first_params)
        self._check_cancelled(cancel_cb)
        first_raw_items = data.get("items")
        first_items_len = len(first_raw_items) if isinstance(first_raw_items, list) else 0
        tracks.extend(_parse_playlist_page(data))

        step, remaining_offsets = self._compute_remaining_offsets(
            data,
            first_items_len,
            100,
        )
        if self._opener is None and len(remaining_offsets) >= 2:
            extra_track_lists = self._fetch_pages_parallel(
                base_url,
                remaining_offsets,
                step,
                cancel_cb=cancel_cb,
                page_parser=_parse_playlist_page,
            )
            for chunk in extra_track_lists:
                tracks.extend(chunk)
            return tracks

        seen_pages = {(base_url, tuple(first_params.items()))}
        items_len = first_items_len
        while True:
            offset = int(data.get("offset", 0) or 0)
            total = int(data.get("total", 0) or 0)
            next_url = data.get("next")
            if isinstance(next_url, str) and next_url:
                url = next_url
                params = None
            elif items_len and offset + items_len < total:
                url = base_url
                params = {"limit": 100, "offset": offset + items_len}
            else:
                break
            page_key = (url, None if params is None else tuple(params.items()))
            if page_key in seen_pages:
                break
            seen_pages.add(page_key)
            self._check_cancelled(cancel_cb)
            data = self._api_get_json(url, params)
            self._check_cancelled(cancel_cb)
            raw_items = data.get("items") if isinstance(data, dict) else None
            items_len = len(raw_items) if isinstance(raw_items, list) else 0
            tracks.extend(_parse_playlist_page(data))
        return tracks

    @staticmethod
    def _parse_api_track(
        raw: Any,
        *,
        default_album: str = "",
        default_cover_url: str = "",
    ) -> SpotifyTrack | None:
        if type(raw) is not dict and not isinstance(raw, dict):
            return None
        raw_title = raw.get("name")
        if not raw_title:
            raw_title = raw.get("title")
        if not raw_title:
            return None
        title = raw_title.strip() if type(raw_title) is str else str(raw_title).strip()
        if not title:
            return None

        artists: tuple[str, ...] = ()
        raw_artists = raw.get("artists")
        if raw_artists is not None and (
            type(raw_artists) is list or isinstance(raw_artists, list)
        ):
            n_art = len(raw_artists)
            if n_art == 1:
                art0 = raw_artists[0]
                if type(art0) is dict or isinstance(art0, dict):
                    nm = art0.get("name")
                    if nm:
                        nm_s = nm.strip() if type(nm) is str else str(nm).strip()
                        if nm_s:
                            artists = (nm_s,)
            elif n_art == 2:
                art0, art1 = raw_artists
                nm0 = (
                    art0.get("name")
                    if (type(art0) is dict or isinstance(art0, dict))
                    else None
                )
                nm1 = (
                    art1.get("name")
                    if (type(art1) is dict or isinstance(art1, dict))
                    else None
                )
                s0 = (
                    (nm0.strip() if type(nm0) is str else str(nm0).strip())
                    if nm0
                    else ""
                )
                s1 = (
                    (nm1.strip() if type(nm1) is str else str(nm1).strip())
                    if nm1
                    else ""
                )
                if s0 and s1:
                    artists = (s0, s1)
                elif s0:
                    artists = (s0,)
                elif s1:
                    artists = (s1,)
            elif n_art > 2:
                a_list: list[str] = []
                for art in raw_artists:
                    if type(art) is dict or isinstance(art, dict):
                        nm = art.get("name")
                        if nm:
                            nm_s = nm.strip() if type(nm) is str else str(nm).strip()
                            if nm_s:
                                a_list.append(nm_s)
                if a_list:
                    artists = tuple(a_list)
        if not artists:
            artist_raw = raw.get("artist") or raw.get("subtitle")
            if artist_raw:
                artists = _split_artists_tuple(
                    artist_raw if type(artist_raw) is str else str(artist_raw)
                )

        raw_album = raw.get("album")
        if type(raw_album) is dict or isinstance(raw_album, dict):
            alb_name = raw_album.get("name")
            if alb_name:
                album = alb_name.strip() if type(alb_name) is str else str(alb_name).strip()
            else:
                album = default_album.strip() if default_album else ""
            imgs = raw_album.get("images")
            cover_url = (_first_image_url(imgs) if imgs else "") or default_cover_url
        elif type(raw_album) is str and raw_album:
            album = raw_album.strip()
            cover_url = default_cover_url
        else:
            album = default_album.strip() if default_album else ""
            cover_url = default_cover_url

        ext_ids = raw.get("external_ids")
        if ext_ids is not None and (type(ext_ids) is dict or isinstance(ext_ids, dict)):
            raw_isrc = ext_ids.get("isrc")
            isrc = (
                (raw_isrc.strip() if type(raw_isrc) is str else str(raw_isrc).strip())
                if raw_isrc
                else ""
            )
        else:
            isrc = ""

        raw_id = raw.get("id")
        spotify_id = (
            (raw_id.strip() if type(raw_id) is str else str(raw_id).strip())
            if raw_id
            else ""
        )

        raw_dur = raw.get("duration_ms")
        if not raw_dur:
            raw_dur = raw.get("duration")
        if type(raw_dur) is int:
            duration_ms = (
                0 if raw_dur <= 0 else (raw_dur * 1000 if raw_dur < 10_000 else raw_dur)
            )
        else:
            duration_ms = _normalize_duration_ms(raw_dur)

        return SpotifyTrack(
            spotify_id,
            title,
            artists,
            album,
            duration_ms,
            isrc,
            cover_url,
        )

    # ---- Public embed fallback ------------------------------------------

    def _resolve_embed(
        self,
        kind: str,
        item_id: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[SpotifyTrack]:
        self._check_cancelled(cancel_cb)
        if progress_cb is not None:
            progress_cb("Fetching public Spotify embed metadata…")
        url = f"{self.EMBED_BASE}/{kind}/{item_id}"
        page = self._http_get(url)
        self._check_cancelled(cancel_cb)
        span = _find_next_data_span(page)
        if span is None:
            raise SpotifyError(
                "could not read public Spotify metadata; configure "
                "SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET for reliable access"
            )
        start, end = span
        json_mod, json_decoder = _get_json()
        if page.find("&", start, end) == -1:
            # Zero-copy JSON parse directly from the HTML buffer.
            s = start
            while s < end and page[s].isspace():
                s += 1
            if s >= end:
                raise SpotifyError("Spotify embed returned invalid metadata")
            try:
                data, decode_end = json_decoder.raw_decode(page, s)
            except ValueError as exc:
                raise SpotifyError("Spotify embed returned invalid metadata") from exc
            if decode_end > end or (
                decode_end < end and not page[decode_end:end].isspace()
            ):
                raise SpotifyError("Spotify embed returned invalid metadata")
        else:
            raw_json = _get_html_unescape()(page[start:end].strip())
            try:
                data = json_mod.loads(raw_json)
            except ValueError as exc:
                raise SpotifyError("Spotify embed returned invalid metadata") from exc

        tracks = self._extract_embed_tracks(data)
        if not tracks:
            raise SpotifyError("no playable tracks found in Spotify link")
        if progress_cb is not None:
            progress_cb(f"Resolved {len(tracks)} track(s) from Spotify")
        return tracks

    @classmethod
    def _extract_embed_tracks(cls, data: Any) -> list[SpotifyTrack]:
        # Known structure: props.pageProps.state.data.entity
        if isinstance(data, dict):
            cur: Any = data
            for key in ("props", "pageProps", "state", "data", "entity"):
                cur = cur.get(key)
                if not isinstance(cur, dict):
                    cur = None
                    break
            if cur is not None:
                tracks = cls._tracks_from_entity(cur)
                if tracks:
                    return tracks

        # Single-pass generic fallback: prefer any embedded trackList,
        # otherwise return the first valid node with type == "track".
        first_track: SpotifyTrack | None = None
        for node in cls._walk_dicts(data):
            tl = node.get("trackList")
            if isinstance(tl, list) and tl:
                tracks = cls._tracks_from_track_list(tl)
                if tracks:
                    return tracks
            if first_track is None and node.get("type") == "track":
                first_track = cls._track_from_embed_entry(node)
        return [first_track] if first_track is not None else []

    @classmethod
    def _tracks_from_entity(cls, entity: dict[str, Any]) -> list[SpotifyTrack]:
        raw_type = entity.get("type")
        entity_type = (
            raw_type.strip().lower()
            if type(raw_type) is str
            else str(raw_type or "").strip().lower()
        )
        if entity_type == "album":
            raw_alb = entity.get("name") or entity.get("title")
            default_album = (
                raw_alb.strip() if type(raw_alb) is str else str(raw_alb or "").strip()
            )
        else:
            default_album = ""
        vis = entity.get("visualIdentity")
        default_cover = _first_image_url(vis) if vis else ""
        if not default_cover:
            ca = entity.get("coverArt")
            if ca:
                default_cover = _first_image_url(ca)
        if not default_cover:
            raw_cov = entity.get("coverUrl") or entity.get("cover_url")
            if raw_cov:
                default_cover = (
                    raw_cov.strip()
                    if type(raw_cov) is str
                    else str(raw_cov).strip()
                )
        inherited_cover = default_cover if entity_type == "album" else ""

        track_list = entity.get("trackList")
        if isinstance(track_list, list) and track_list:
            return cls._tracks_from_track_list(
                track_list,
                default_album=default_album,
                default_cover_url=inherited_cover,
            )
        parse_entry = cls._track_from_embed_entry
        for key in ("tracks", "items"):
            items = entity.get(key)
            if isinstance(items, list) and items:
                tracks: list[SpotifyTrack] = []
                append = tracks.append
                for item in items:
                    if isinstance(item, dict):
                        sub = item.get("track")
                        raw = sub if isinstance(sub, dict) else item
                    else:
                        raw = item
                    tr = parse_entry(
                        raw,
                        default_album=default_album,
                        default_cover_url=inherited_cover,
                    )
                    if tr is not None:
                        append(tr)
                if tracks:
                    return tracks
        tr = parse_entry(
            entity,
            default_album=default_album,
            default_cover_url=default_cover,
        )
        return [tr] if tr is not None else []

    @classmethod
    def _tracks_from_track_list(
        cls,
        entries: list[Any],
        *,
        default_album: str = "",
        default_cover_url: str = "",
    ) -> list[SpotifyTrack]:
        tracks: list[SpotifyTrack] = []
        append = tracks.append
        alb = default_album.strip() if default_album else ""
        if cls._track_from_embed_entry is SpotifyResolver._track_from_embed_entry:
            parse_fast = _parse_embed_entry_fast
            for entry in entries:
                if type(entry) is dict or isinstance(entry, dict):
                    tr = parse_fast(entry, alb, default_cover_url)
                    if tr is not None:
                        append(tr)
            return tracks
        parse_entry = cls._track_from_embed_entry
        for entry in entries:
            if type(entry) is not dict and not isinstance(entry, dict):
                continue
            tr = parse_entry(
                entry,
                default_album=alb,
                default_cover_url=default_cover_url,
            )
            if tr is not None:
                append(tr)
        return tracks

    @staticmethod
    def _track_from_embed_entry(
        entry: Any,
        *,
        default_album: str = "",
        default_cover_url: str = "",
    ) -> SpotifyTrack | None:
        if type(entry) is not dict and not isinstance(entry, dict):
            return None
        alb = default_album.strip() if default_album else ""
        return _parse_embed_entry_fast(entry, alb, default_cover_url)

    @staticmethod
    def _walk_dicts(node: Any) -> Iterable[dict[str, Any]]:
        stack: list[Any] = [node]
        pop = stack.pop
        extend = stack.extend
        while stack:
            cur = pop()
            t = type(cur)
            if t is dict:
                yield cur
                extend(cur.values())
            elif t is list:
                extend(cur)
            elif t is str or t is int or t is bool or cur is None or t is float:
                continue
            elif isinstance(cur, dict):
                yield cur
                extend(cur.values())
            elif isinstance(cur, list):
                extend(cur)
