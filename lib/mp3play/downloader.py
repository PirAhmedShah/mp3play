"""Audio acquisition via yt-dlp search + ffmpeg tagging.

Searches YouTube first and falls back to SoundCloud (both through yt-dlp).
Candidate results are scored against the canonical Spotify title/artist and
duration, then the best audio stream is transcoded to the configured format,
tagged with canonical metadata, and atomically moved into ``~/Music/``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import difflib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Any

from .songkey import SONG_KEY_PREFIX, canonical_artist, canonical_title, song_key
from .spotify import SpotifyTrack

__all__ = [
    "DownloadError",
    "SearchCandidate",
    "TrackDownloader",
    "score_candidate",
    "select_candidate",
]

_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) mp3play/2.1"
_UNSAFE_NAME_RE = re.compile(r"[^\w\s.\-,'()&]+", re.UNICODE)
_SPACES_RE = re.compile(r"\s+")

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


class DownloadError(RuntimeError):
    """Raised when a track cannot be searched, downloaded, or converted."""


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
    return tuple(w for w in c.split() if w)


def _coverage(expected: tuple[str, ...], actual: set[str]) -> float:
    if not expected:
        return 0.0
    return sum(1 for w in expected if w in actual) / len(expected)


def score_candidate(track: SpotifyTrack, candidate: SearchCandidate) -> float:
    """Return a 0..1+ match score for a search candidate (negative = rejected)."""
    exp_title = canonical_title(track.title)
    exp_artist = canonical_artist(track.artist)
    cand_title = canonical_title(candidate.title)
    if not exp_title or not cand_title:
        return 0.0

    cand_all = f"{candidate.title} {candidate.uploader}".casefold()
    cand_words = set(_words(candidate.title)) | set(_words(candidate.uploader))

    # Reject mismatched version qualifiers (live/karaoke/slowed/cover/...).
    exp_low = f"{track.title} {track.artist}".casefold()
    cand_low = f"{candidate.title} {candidate.uploader}".casefold()
    for marker in _VERSION_WORDS:
        if re.search(rf"\b{re.escape(marker)}\b", cand_low) and not re.search(
            rf"\b{re.escape(marker)}\b", exp_low
        ):
            return -1.0

    seq = difflib.SequenceMatcher(None, exp_title, cand_title).ratio()
    exp_t_words = _words(track.title)
    title_cov = _coverage(exp_t_words, cand_words)
    title_score = max(seq, title_cov)

    exp_a_words = _words(exp_artist) if exp_artist else ()
    artist_cov = _coverage(exp_a_words, cand_words)
    artist_seq = difflib.SequenceMatcher(None, exp_artist.casefold(), cand_all).ratio()
    artist_score = max(artist_cov, min(1.0, artist_seq * 1.15))

    duration_score = 0.6
    if track.duration_ms > 0 and candidate.duration_secs > 0:
        expected_s = track.duration_ms / 1000.0
        diff = abs(candidate.duration_secs - expected_s)
        if diff <= 5:
            duration_score = 1.0
        elif diff <= 15:
            duration_score = 0.75
        elif diff <= 30:
            duration_score = 0.45
        else:
            duration_score = 0.0

    score = 0.58 * title_score + 0.30 * artist_score + 0.12 * duration_score

    # Mild preference for official/topic/audio uploads.
    if re.search(r"\b(topic|official audio|official)\b", cand_all):
        score += 0.05
    if "vevo" in cand_all:
        score += 0.03
    # Hard penalty for wildly mismatched durations.
    if track.duration_ms > 0 and candidate.duration_secs > 0:
        if abs(candidate.duration_secs - track.duration_ms / 1000.0) > 90:
            score -= 0.25
    return max(-1.0, min(1.3, score))


def select_candidate(
    track: SpotifyTrack,
    candidates: Sequence[SearchCandidate],
    *,
    min_score: float = 0.48,
) -> SearchCandidate | None:
    scored: list[SearchCandidate] = []
    for cand in candidates:
        sc = score_candidate(track, cand)
        if sc >= min_score:
            scored.append(
                SearchCandidate(
                    url=cand.url,
                    title=cand.title,
                    uploader=cand.uploader,
                    duration_secs=cand.duration_secs,
                    source=cand.source,
                    score=sc,
                )
            )
    if not scored:
        return None
    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[0]


def _safe_component(text: str, *, max_len: int = 90) -> str:
    s = _UNSAFE_NAME_RE.sub(" ", str(text or ""))
    s = _SPACES_RE.sub(" ", s).strip(" .")
    return s[:max_len].strip(" .")


class TrackDownloader:
    """Search and download Spotify track metadata into a local music directory."""

    def __init__(
        self,
        music_dir: str | os.PathLike[str],
        *,
        audio_format: str = "mp3",
        audio_quality: str = "320",
        yt_dlp_cmd: Sequence[str] | None = None,
        ffmpeg_bin: str | None = None,
        runner: Callable[[Sequence[str], float], Any] | None = None,
        opener: Callable[[str], bytes] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        self.music_dir = os.path.abspath(os.path.expanduser(os.fspath(music_dir)))
        self.audio_format = (audio_format or "mp3").strip().lstrip(".").lower() or "mp3"
        self.audio_quality = str(audio_quality or "320").strip()
        self._yt_dlp_cmd = list(yt_dlp_cmd) if yt_dlp_cmd else None
        self._ffmpeg_bin = ffmpeg_bin
        self._runner = runner
        self._opener = opener
        self._which = which_fn if which_fn is not None else shutil.which

    # ---- Tool discovery / subprocess helpers ----------------------------

    def _ytdlp_base(self) -> list[str]:
        if self._yt_dlp_cmd:
            return list(self._yt_dlp_cmd)
        if importlib.util.find_spec("yt_dlp") is not None:
            return [sys.executable, "-m", "yt_dlp"]
        exe = self._which("yt-dlp")
        if exe:
            return [exe]
        raise DownloadError(
            "yt-dlp is not installed; install it with `pip install yt-dlp` "
            "(or `pip install 'mp3play[download]'`)"
        )

    def _ffmpeg(self) -> str:
        if self._ffmpeg_bin:
            return self._ffmpeg_bin
        exe = self._which("ffmpeg")
        if not exe:
            raise DownloadError("ffmpeg is required for audio conversion/tagging")
        return exe

    def _run(self, cmd: Sequence[str], timeout: float) -> Any:
        if self._runner is not None:
            return self._runner(list(cmd), timeout)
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

    def _search(self, track: SpotifyTrack, source_prefix: str) -> list[SearchCandidate]:
        base = self._ytdlp_base()
        query = f"{track.artist} - {track.title}".strip(" -")
        cmd = base + [
            "--no-warnings",
            "--dump-single-json",
            "--flat-playlist",
            f"{source_prefix}:{query}",
        ]
        res = self._run(cmd, 90.0)
        if self._returncode(res) != 0:
            err = self._stderr(res).strip().splitlines()
            detail = err[-1] if err else "yt-dlp search failed"
            raise DownloadError(f"search failed: {detail}")
        raw = self._stdout(res).strip()
        if not raw:
            return []
        try:
            import json

            data = json.loads(raw)
        except ValueError:
            return []
        entries: list[Any]
        if isinstance(data, dict):
            raw_entries = data.get("entries")
            entries = list(raw_entries) if isinstance(raw_entries, list) else [data]
        elif isinstance(data, list):
            entries = data
        else:
            return []

        candidates: list[SearchCandidate] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                vid = str(entry.get("id") or "").strip()
                if vid and source_prefix.startswith("ytsearch"):
                    url = f"https://www.youtube.com/watch?v={vid}"
                elif vid and source_prefix.startswith("scsearch"):
                    url = f"https://soundcloud.com/{vid}"
                else:
                    url = ""
            if not url:
                continue
            dur_raw = entry.get("duration")
            try:
                duration = float(dur_raw) if dur_raw is not None else 0.0
            except (TypeError, ValueError):
                duration = 0.0
            uploader = str(
                entry.get("channel")
                or entry.get("uploader")
                or entry.get("creator")
                or ""
            ).strip()
            candidates.append(
                SearchCandidate(
                    url=url,
                    title=title,
                    uploader=uploader,
                    duration_secs=duration,
                    source=source_prefix,
                )
            )
        return candidates

    def find_candidates(self, track: SpotifyTrack) -> list[SearchCandidate]:
        return self._search(track, "ytsearch5")

    # ---- Download / conversion ------------------------------------------

    def _fetch_bytes(self, url: str) -> bytes:
        if self._opener is not None:
            return self._opener(url)
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise DownloadError(f"cover download failed: {exc}") from exc

    def _fetch_cover(self, track: SpotifyTrack, tempdir: str) -> str | None:
        if not track.cover_url or self.audio_format != "mp3":
            return None
        try:
            data = self._fetch_bytes(track.cover_url)
        except Exception:
            return None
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

    def _download_candidate(
        self,
        track: SpotifyTrack,
        candidate: SearchCandidate,
        tempdir: str,
        key: str,
    ) -> str:
        base = self._ytdlp_base()
        ffmpeg = self._ffmpeg()
        out_template = os.path.join(tempdir, "source.%(ext)s")
        quality = self.audio_quality
        if self.audio_format == "mp3" and quality in {"128", "192", "256", "320"}:
            quality = quality + "K"
        cmd = base + [
            "--no-playlist",
            "--no-warnings",
            "--no-progress",
            "-f",
            "bestaudio/best",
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
        res = self._run(cmd, 300.0)
        if self._returncode(res) != 0:
            err = self._stderr(res).strip().splitlines()
            detail = err[-1] if err else "yt-dlp download failed"
            raise DownloadError(detail)

        raw_path = os.path.join(tempdir, f"source.{self.audio_format}")
        if not os.path.isfile(raw_path):
            matches = [
                os.path.join(tempdir, name)
                for name in os.listdir(tempdir)
                if name.startswith("source.") and not name.endswith((".part", ".ytdl"))
            ]
            if not matches:
                raise DownloadError("yt-dlp produced no audio file")
            raw_path = matches[0]

        cover_path = self._fetch_cover(track, tempdir)
        tagged_path = os.path.join(tempdir, f"tagged.{self.audio_format}")
        tag_cmd: list[str] = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            raw_path,
        ]
        if cover_path:
            tag_cmd += ["-i", cover_path]
            tag_cmd += [
                "-map",
                "0:a",
                "-map",
                "1:v",
                "-c:a",
                "copy",
                "-c:v",
                "copy",
                "-id3v2_version",
                "3",
                "-metadata:s:v",
                "title=Album cover",
                "-metadata:s:v",
                "comment=Cover (front)",
            ]
        else:
            tag_cmd += ["-map", "0:a", "-c:a", "copy"]
        tag_cmd += [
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
        tag_res = self._run(tag_cmd, 120.0)
        if self._returncode(tag_res) != 0 or not os.path.isfile(tagged_path):
            err = self._stderr(tag_res).strip().splitlines()
            detail = err[-1] if err else "ffmpeg tagging failed"
            raise DownloadError(detail)

        final_path = self._final_path(track, key)
        os.replace(tagged_path, final_path)
        return final_path

    def _final_path(self, track: SpotifyTrack, key: str) -> str:
        artist = _safe_component(track.artist)
        title = _safe_component(track.title) or "Unknown Title"
        stem = f"{artist} - {title}" if artist else title
        ext = "." + self.audio_format
        target = os.path.join(self.music_dir, stem + ext)
        if not os.path.exists(target):
            return target
        short = key.rsplit(":", 1)[-1][:8]
        target = os.path.join(self.music_dir, f"{stem} [{short}]{ext}")
        n = 2
        while os.path.exists(target):
            target = os.path.join(self.music_dir, f"{stem} [{short}-{n}]{ext}")
            n += 1
        return target

    def download(
        self,
        track: SpotifyTrack,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> str:
        """Download ``track`` and return its final path inside the music dir."""
        self._ffmpeg()
        self._ytdlp_base()
        os.makedirs(self.music_dir, exist_ok=True)
        key = song_key(track.title, track.artist)
        errors: list[str] = []
        tempdir = tempfile.mkdtemp(prefix=".mp3play-", dir=self.music_dir)
        try:
            for source_prefix in ("ytsearch5", "scsearch3"):
                if cancel_cb is not None and cancel_cb():
                    raise DownloadError("download cancelled")
                try:
                    if progress_cb is not None:
                        label = "YouTube" if source_prefix.startswith("ytsearch") else "SoundCloud"
                        progress_cb(f"Searching {label} for {track.title}…")
                    candidates = self._search(track, source_prefix)
                    best = select_candidate(track, candidates)
                    if best is None:
                        errors.append(f"{source_prefix}: no good match")
                        continue
                    if progress_cb is not None:
                        progress_cb(f"Downloading {track.artist} - {track.title}…")
                    return self._download_candidate(track, best, tempdir, key)
                except DownloadError as exc:
                    errors.append(f"{source_prefix}: {exc}")
                    continue
        finally:
            shutil.rmtree(tempdir, ignore_errors=True)
        detail = "; ".join(errors) if errors else "no matching audio source found"
        raise DownloadError(f"failed to download {track.title}: {detail}")
