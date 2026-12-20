"""Spotify track/playlist link resolution (Web API + public embed fallback).

Uses the official Spotify Web API Client Credentials flow when
``SPOTIFY_CLIENT_ID`` / ``SPOTIFY_CLIENT_SECRET`` (or config credentials) are
available, including full playlist pagination. Without credentials it falls
back to the public embed page metadata for zero-config track and playlist
imports (best-effort, typically limited to the first 100 playlist entries).
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import html
import json
import os
import re
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

__all__ = [
    "SpotifyError",
    "SpotifyTrack",
    "SpotifyResolver",
    "is_spotify_url",
    "parse_spotify_url",
]

_SPOTIFY_URL_RE = re.compile(
    r"https?://open\.spotify\.com/(?:intl-[a-z]{2}(?:-[a-z]{2})?/)?"
    r"(?:embed/)?(track|playlist)/([A-Za-z0-9]+)",
    re.IGNORECASE,
)
_SPOTIFY_URI_RE = re.compile(r"spotify:(track|playlist):([A-Za-z0-9]+)", re.IGNORECASE)
_NEXT_DATA_RE = re.compile(
    r"<script[^>]*\bid=[\"']__NEXT_DATA__[\"'][^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36 mp3play/2.1"
)


class SpotifyError(RuntimeError):
    """Raised when a Spotify link cannot be resolved."""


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
        return ", ".join(a for a in self.artists if a)

    @property
    def primary_artist(self) -> str:
        return self.artists[0] if self.artists else ""

    @property
    def display_label(self) -> str:
        return f"{self.artist} - {self.title}" if self.artist else self.title


def parse_spotify_url(raw: str) -> tuple[str, str] | None:
    """Parse a Spotify track/playlist URL or URI into ``(kind, id)``."""
    text = str(raw or "").strip()
    if not text:
        return None
    # Accept full share-message text containing a URL as well as bare links.
    m = _SPOTIFY_URL_RE.search(text) or _SPOTIFY_URI_RE.search(text)
    if not m:
        return None
    return m.group(1).lower(), m.group(2)


def is_spotify_url(raw: str) -> bool:
    return parse_spotify_url(raw) is not None


def _normalize_duration_ms(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0
    if num <= 0:
        return 0
    # Some embed payloads use integer seconds; API always uses milliseconds.
    if num < 10_000:
        num *= 1000.0
    return int(round(num))


def _first_image_url(images: Any) -> str:
    if not isinstance(images, list):
        return ""
    for item in images:
        if isinstance(item, dict):
            url = item.get("url")
            if isinstance(url, str) and url:
                return url
    return ""


class SpotifyResolver:
    """Resolve Spotify links into ordered :class:`SpotifyTrack` entries."""

    TOKEN_URL = "https://accounts.spotify.com/api/token"
    API_BASE = "https://api.spotify.com/v1"
    EMBED_BASE = "https://open.spotify.com/embed"

    def __init__(
        self,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        timeout: float = 20.0,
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
        self._token: str | None = None

    @property
    def has_credentials(self) -> bool:
        return bool(self.client_id and self.client_secret)

    # ---- HTTP primitives (overridable in tests) --------------------------

    def _http_get(self, url: str, headers: dict[str, str] | None = None) -> str:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": _USER_AGENT, **(headers or {})},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                charset = resp.headers.get_content_charset() or "utf-8"
                return resp.read().decode(charset, errors="replace")
        except urllib.error.HTTPError as exc:
            raise SpotifyError(f"Spotify request failed ({exc.code})") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise SpotifyError(f"Spotify request failed: {exc}") from exc

    def _http_post_token(self, data: dict[str, str], headers: dict[str, str]) -> dict[str, Any]:
        body = urllib.parse.urlencode(data).encode("utf-8")
        req = urllib.request.Request(
            self.TOKEN_URL,
            data=body,
            headers={"User-Agent": _USER_AGENT, **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise SpotifyError(
                "Spotify authentication failed — check SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET"
            ) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise SpotifyError(f"Spotify authentication request failed: {exc}") from exc
        try:
            parsed = json.loads(payload)
        except ValueError as exc:
            raise SpotifyError("Spotify returned an invalid authentication response") from exc
        if not isinstance(parsed, dict) or not parsed.get("access_token"):
            raise SpotifyError("Spotify authentication did not return an access token")
        return parsed

    # ---- Public API ------------------------------------------------------

    def resolve(
        self,
        link: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> list[SpotifyTrack]:
        parsed = parse_spotify_url(link)
        if parsed is None:
            raise SpotifyError(f"not a valid Spotify track or playlist link: {link}")
        kind, item_id = parsed
        if self.has_credentials:
            try:
                tracks = self._resolve_api(kind, item_id, progress_cb=progress_cb)
                if tracks:
                    return tracks
            except SpotifyError as api_exc:
                if progress_cb is not None:
                    progress_cb("Spotify API failed; trying public embed fallback…")
                try:
                    return self._resolve_embed(kind, item_id, progress_cb=progress_cb)
                except SpotifyError:
                    raise api_exc
        return self._resolve_embed(kind, item_id, progress_cb=progress_cb)

    # ---- Official Web API path ------------------------------------------

    def _get_access_token(self) -> str:
        if self._token:
            return self._token
        if not self.has_credentials:
            raise SpotifyError(
                "Spotify credentials are not configured "
                "(set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET)"
            )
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
        self._token = token
        return token

    def _api_get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if params:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{urllib.parse.urlencode(params)}"
        token = self._get_access_token()
        raw = self._http_get(url, headers={"Authorization": f"Bearer {token}"})
        try:
            parsed = json.loads(raw)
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

    def _resolve_api(
        self,
        kind: str,
        item_id: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> list[SpotifyTrack]:
        if kind == "track":
            data = self._api_get_json(f"{self.API_BASE}/tracks/{item_id}")
            track = self._parse_api_track(data)
            return [track] if track is not None else []
        if progress_cb is not None:
            progress_cb("Fetching Spotify playlist tracks…")
        tracks: list[SpotifyTrack] = []
        url = f"{self.API_BASE}/playlists/{item_id}/tracks"
        params: dict[str, Any] | None = {"limit": 100, "offset": 0}
        seen_pages: set[tuple[str, str]] = set()
        while url:
            page_key = (url, repr(params))
            if page_key in seen_pages:
                break
            seen_pages.add(page_key)
            data = self._api_get_json(url, params)
            items = data.get("items")
            if not isinstance(items, list):
                items = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                raw_track = item.get("track") if isinstance(item.get("track"), dict) else item.get("item")
                tr = self._parse_api_track(raw_track)
                if tr is not None:
                    tracks.append(tr)
            offset = int(data.get("offset", 0) or 0)
            total = int(data.get("total", 0) or 0)
            next_url = data.get("next")
            if isinstance(next_url, str) and next_url:
                url = next_url
                params = None
            elif items and offset + len(items) < total:
                url = f"{self.API_BASE}/playlists/{item_id}/tracks"
                params = {"limit": 100, "offset": offset + len(items)}
            else:
                break
        return tracks

    @staticmethod
    def _parse_api_track(raw: Any) -> SpotifyTrack | None:
        if not isinstance(raw, dict):
            return None
        title = str(raw.get("name") or raw.get("title") or "").strip()
        if not title:
            return None
        artists: list[str] = []
        raw_artists = raw.get("artists")
        if isinstance(raw_artists, list):
            for art in raw_artists:
                if isinstance(art, dict):
                    name = str(art.get("name") or "").strip()
                    if name:
                        artists.append(name)
        if not artists:
            artist_s = str(raw.get("artist") or raw.get("subtitle") or "").strip()
            if artist_s:
                artists = [a.strip() for a in artist_s.split(",") if a.strip()]
        album_obj = raw.get("album") if isinstance(raw.get("album"), dict) else {}
        album = str(album_obj.get("name") or raw.get("album") or "").strip()
        ext_ids = raw.get("external_ids") if isinstance(raw.get("external_ids"), dict) else {}
        isrc = str(ext_ids.get("isrc") or "").strip()
        return SpotifyTrack(
            spotify_id=str(raw.get("id") or "").strip(),
            title=title,
            artists=tuple(artists),
            album=album,
            duration_ms=_normalize_duration_ms(raw.get("duration_ms") or raw.get("duration")),
            isrc=isrc,
            cover_url=_first_image_url(album_obj.get("images")),
        )

    # ---- Public embed fallback ------------------------------------------

    def _resolve_embed(
        self,
        kind: str,
        item_id: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> list[SpotifyTrack]:
        if progress_cb is not None:
            progress_cb("Fetching public Spotify embed metadata…")
        url = f"{self.EMBED_BASE}/{kind}/{item_id}"
        page = self._http_get(url)
        m = _NEXT_DATA_RE.search(page)
        if not m:
            raise SpotifyError(
                "could not read public Spotify metadata; configure "
                "SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET for reliable access"
            )
        raw_json = html.unescape(m.group(1).strip())
        try:
            data = json.loads(raw_json)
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
        entity = (
            data.get("props", {}).get("pageProps", {}).get("state", {})
            .get("data", {}).get("entity")
            if isinstance(data, dict)
            else None
        )
        if isinstance(entity, dict):
            tracks = cls._tracks_from_entity(entity)
            if tracks:
                return tracks

        # Generic fallback: find any embedded playlist entity with trackList.
        for node in cls._walk_dicts(data):
            if isinstance(node.get("trackList"), list) and node.get("trackList"):
                tracks = cls._tracks_from_track_list(node["trackList"])
                if tracks:
                    return tracks
        for node in cls._walk_dicts(data):
            tr = cls._track_from_embed_entry(node)
            if tr is not None and node.get("type") == "track":
                return [tr]
        return []

    @classmethod
    def _tracks_from_entity(cls, entity: dict[str, Any]) -> list[SpotifyTrack]:
        track_list = entity.get("trackList")
        if isinstance(track_list, list) and track_list:
            return cls._tracks_from_track_list(track_list)
        for key in ("tracks", "items"):
            items = entity.get(key)
            if isinstance(items, list) and items:
                tracks: list[SpotifyTrack] = []
                for item in items:
                    raw = item.get("track") if isinstance(item, dict) and isinstance(item.get("track"), dict) else item
                    tr = cls._track_from_embed_entry(raw)
                    if tr is not None:
                        tracks.append(tr)
                if tracks:
                    return tracks
        tr = cls._track_from_embed_entry(entity)
        return [tr] if tr is not None else []

    @classmethod
    def _tracks_from_track_list(cls, entries: list[Any]) -> list[SpotifyTrack]:
        tracks: list[SpotifyTrack] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            tr = cls._track_from_embed_entry(entry)
            if tr is not None:
                tracks.append(tr)
        return tracks

    @staticmethod
    def _track_from_embed_entry(entry: Any) -> SpotifyTrack | None:
        if not isinstance(entry, dict):
            return None
        title = str(
            entry.get("title")
            or entry.get("name")
            or entry.get("trackName")
            or ""
        ).strip()
        if not title:
            return None
        artists: list[str] = []
        raw_artists = entry.get("artists")
        if isinstance(raw_artists, list):
            for art in raw_artists:
                if isinstance(art, dict):
                    name = str(art.get("name") or "").strip()
                    if name:
                        artists.append(name)
                elif isinstance(art, str) and art.strip():
                    artists.append(art.strip())
        if not artists:
            subtitle = str(
                entry.get("subtitle") or entry.get("artist") or entry.get("artistName") or ""
            ).strip()
            if subtitle:
                artists = [a.strip() for a in subtitle.split(",") if a.strip()]
        album = str(entry.get("album") or "").strip()
        raw_album = entry.get("album")
        if isinstance(raw_album, dict):
            album = str(raw_album.get("name") or "").strip()
        uri = str(entry.get("uri") or "").strip()
        spotify_id = str(entry.get("id") or entry.get("uid") or "").strip()
        if uri:
            parsed = parse_spotify_url(uri)
            if parsed is not None and parsed[0] == "track":
                spotify_id = parsed[1]
        if not artists and not title:
            return None
        return SpotifyTrack(
            spotify_id=spotify_id,
            title=title,
            artists=tuple(artists),
            album=album,
            duration_ms=_normalize_duration_ms(
                entry.get("duration_ms") or entry.get("duration")
            ),
            isrc=str(entry.get("isrc") or "").strip(),
            cover_url=str(entry.get("coverUrl") or entry.get("cover_url") or "").strip(),
        )

    @staticmethod
    def _walk_dicts(node: Any) -> Iterable[dict[str, Any]]:
        stack: list[Any] = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                yield cur
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
