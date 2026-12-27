"""Local mp3play tracklist JSON import/export helpers.

Allows importing arbitrary-length Spotify playlists (100+, 500+, 1000+ tracks)
exported from the mp3play Chrome extension or compatible JSON files directly
into ``SpotifyImporter`` without hitting Spotify's 100-track public embed cap.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import os
import tempfile
from typing import Any

from .spotify import SpotifyTrack, _normalize_duration_ms, _split_artists_tuple, parse_spotify_url

__all__ = [
    "TRACKLIST_FORMAT",
    "TRACKLIST_VERSION",
    "TRACKLIST_EXT",
    "is_tracklist_file",
    "parse_tracklist_payload",
    "load_tracklist_file",
    "save_tracklist_file",
]

TRACKLIST_FORMAT = "mp3play-tracklist"
TRACKLIST_VERSION = 1
TRACKLIST_EXT = ".mp3play.json"


def _clean_path_str(raw: str | os.PathLike[str]) -> str:
    text = os.fspath(raw) if isinstance(raw, os.PathLike) else str(raw or "")
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


def is_tracklist_file(raw: str | os.PathLike[str]) -> bool:
    """Return True if ``raw`` points to an existing ``.mp3play.json`` tracklist file."""
    s = _clean_path_str(raw)
    if not s or "://" in s:
        return False
    low = s.lower()
    is_dedicated = low.endswith(TRACKLIST_EXT)
    if not is_dedicated and not low.endswith(".json"):
        return False
    expanded = os.path.expanduser(s)
    if not os.path.isfile(expanded):
        return False
    if is_dedicated:
        return True
    try:
        with open(expanded, "rb") as fh:
            head = fh.read(4096).decode("utf-8", errors="ignore")
    except OSError:
        return False
    return TRACKLIST_FORMAT in head


def _extract_artists(item: dict[str, Any]) -> tuple[str, ...]:
    raw_artists = item.get("artists")
    if isinstance(raw_artists, list):
        out: list[str] = []
        for entry in raw_artists:
            if isinstance(entry, dict):
                nm = entry.get("name")
                if nm is not None:
                    s = str(nm).strip()
                    if s:
                        out.append(s)
            elif isinstance(entry, str):
                s = entry.strip()
                if s:
                    out.append(s)
        if out:
            return tuple(out)
    elif isinstance(raw_artists, str) and raw_artists.strip():
        return _split_artists_tuple(raw_artists)

    raw_artist = item.get("artist") or item.get("artistName") or item.get("subtitle")
    if raw_artist is not None:
        return _split_artists_tuple(str(raw_artist))
    return ()


def _extract_spotify_id(item: dict[str, Any]) -> str:
    for key in ("spotify_id", "spotifyId", "id"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raw_uri = item.get("uri") or item.get("url")
    if isinstance(raw_uri, str) and raw_uri.strip():
        parsed = parse_spotify_url(raw_uri.strip())
        if parsed is not None and parsed[0] == "track":
            return parsed[1]
    return ""


def _parse_track_dict(item: Any) -> SpotifyTrack | None:
    if not isinstance(item, dict):
        return None
    raw_title = item.get("title") or item.get("name") or item.get("trackName")
    if raw_title is None:
        return None
    title = str(raw_title).strip()
    if not title:
        return None

    artists = _extract_artists(item)

    raw_album = item.get("album")
    if isinstance(raw_album, dict):
        alb_val = raw_album.get("name") or raw_album.get("title")
        album = str(alb_val).strip() if alb_val is not None else ""
    elif raw_album is not None:
        album = str(raw_album).strip()
    else:
        album = ""

    raw_dur = item.get("duration_ms")
    if not raw_dur:
        raw_dur = item.get("duration")
    duration_ms = _normalize_duration_ms(raw_dur)

    spotify_id = _extract_spotify_id(item)

    raw_isrc = item.get("isrc")
    isrc = str(raw_isrc).strip() if raw_isrc else ""

    raw_cover = item.get("cover_url") or item.get("coverUrl")
    cover_url = str(raw_cover).strip() if raw_cover else ""

    return SpotifyTrack(
        spotify_id=spotify_id,
        title=title,
        artists=artists,
        album=album,
        duration_ms=duration_ms,
        isrc=isrc,
        cover_url=cover_url,
    )


def parse_tracklist_payload(payload: Any) -> tuple[list[SpotifyTrack], dict[str, Any]]:
    """Parse an ``mp3play-tracklist`` dict or raw list of track dicts."""
    meta: dict[str, Any] = {
        "playlist_name": "",
        "source_url": "",
        "exported_at": "",
    }
    raw_tracks: Any
    if isinstance(payload, dict):
        fmt = payload.get("format")
        if fmt is not None and str(fmt).strip() != TRACKLIST_FORMAT:
            raise ValueError(
                f"unsupported tracklist format: {fmt!r} (expected {TRACKLIST_FORMAT!r})"
            )
        raw_tracks = payload.get("tracks")
        if not isinstance(raw_tracks, list):
            raise ValueError("tracklist payload must contain a 'tracks' list")
        meta["playlist_name"] = str(payload.get("playlist_name") or "").strip()
        meta["source_url"] = str(payload.get("source_url") or "").strip()
        meta["exported_at"] = str(payload.get("exported_at") or "").strip()
    elif isinstance(payload, list):
        raw_tracks = payload
    else:
        raise ValueError("tracklist payload must be a JSON object or list")

    tracks: list[SpotifyTrack] = []
    for entry in raw_tracks:
        tr = _parse_track_dict(entry)
        if tr is not None:
            tracks.append(tr)

    if not tracks:
        raise ValueError("no valid tracks found in tracklist payload")
    return tracks, meta


def load_tracklist_file(
    path: str | os.PathLike[str],
) -> tuple[list[SpotifyTrack], dict[str, Any]]:
    """Read and parse a local ``.mp3play.json`` tracklist file."""
    import json

    cleaned = _clean_path_str(path)
    if not cleaned:
        raise ValueError("empty tracklist file path")
    expanded = os.path.abspath(os.path.expanduser(cleaned))
    try:
        with open(expanded, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except OSError as exc:
        raise ValueError(f"could not read tracklist file '{expanded}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in tracklist file '{expanded}': {exc}") from exc
    return parse_tracklist_payload(payload)


def _track_to_dict(track: SpotifyTrack | dict[str, Any]) -> dict[str, Any]:
    if isinstance(track, SpotifyTrack):
        return {
            "spotify_id": track.spotify_id,
            "title": track.title,
            "artists": list(track.artists),
            "album": track.album,
            "duration_ms": int(track.duration_ms),
            "isrc": track.isrc,
            "cover_url": track.cover_url,
        }
    parsed = _parse_track_dict(track)
    if parsed is None:
        raise ValueError("track entry is missing a title")
    return _track_to_dict(parsed)


def save_tracklist_file(
    tracks: Sequence[SpotifyTrack | dict[str, Any]],
    dest_path: str | os.PathLike[str],
    *,
    playlist_name: str = "",
    source_url: str = "",
) -> str:
    """Atomically write an ``mp3play-tracklist`` JSON file and return its absolute path."""
    import json

    serialized = [_track_to_dict(tr) for tr in tracks]
    if not serialized:
        raise ValueError("cannot save an empty tracklist")

    envelope = {
        "format": TRACKLIST_FORMAT,
        "version": TRACKLIST_VERSION,
        "playlist_name": str(playlist_name or "").strip(),
        "source_url": str(source_url or "").strip(),
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tracks": serialized,
    }

    target = os.path.abspath(os.path.expanduser(_clean_path_str(dest_path)))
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
            json.dump(envelope, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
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
    return target
