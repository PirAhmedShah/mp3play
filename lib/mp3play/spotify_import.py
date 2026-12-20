"""End-to-end Spotify link importing: resolve, match ~/Music, download missing.

Shared by the CLI (``mp3play <spotify-link>``) and the in-player MENU import
flow. Playlist order is preserved exactly; existing local files are reused via
canonical song-key matching and only unavailable tracks are downloaded.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import os
from typing import Any

from .downloader import DownloadError, TrackDownloader
from .library import SongLibrary
from .models import AppConfig, DEFAULT_SUPPORTED_EXTS
from .songkey import song_key
from .spotify import SpotifyError, SpotifyResolver, SpotifyTrack

__all__ = [
    "ImportFailure",
    "ImportResult",
    "SpotifyImportCancelled",
    "SpotifyImporter",
    "build_importer",
]


class SpotifyImportCancelled(RuntimeError):
    """Raised when an in-progress import is cancelled by the user."""


@dataclass(frozen=True, slots=True)
class ImportFailure:
    track: SpotifyTrack
    reason: str


@dataclass(slots=True)
class ImportResult:
    paths: list[str] = field(default_factory=list)
    requested: int = 0
    downloaded: int = 0
    existing: int = 0
    missing: list[SpotifyTrack] = field(default_factory=list)
    failures: list[ImportFailure] = field(default_factory=list)

    @property
    def resolved_count(self) -> int:
        return len(self.paths)

    @property
    def had_warnings(self) -> bool:
        return bool(self.missing or self.failures)


class SpotifyImporter:
    """Resolve a Spotify link and produce ordered local audio paths."""

    def __init__(
        self,
        music_dir: str | os.PathLike[str],
        *,
        resolver: SpotifyResolver | None = None,
        downloader: TrackDownloader | None = None,
        library: SongLibrary | None = None,
        supported_exts: tuple[str, ...] = DEFAULT_SUPPORTED_EXTS,
        audio_format: str = "mp3",
        audio_quality: str = "320",
        download_missing: bool = True,
        cache_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.music_dir = os.path.abspath(os.path.expanduser(os.fspath(music_dir)))
        self.download_missing = bool(download_missing)
        self.resolver = resolver if resolver is not None else SpotifyResolver()
        self.library = (
            library
            if library is not None
            else SongLibrary(
                self.music_dir,
                cache_path=cache_path,
                supported_exts=supported_exts,
            )
        )
        self.downloader = (
            downloader
            if downloader is not None
            else TrackDownloader(
                self.music_dir,
                audio_format=audio_format,
                audio_quality=audio_quality,
            )
        )

    def import_url(
        self,
        url: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> ImportResult:
        if progress_cb is not None:
            progress_cb("Resolving Spotify link…")
        entries = self.resolver.resolve(url, progress_cb=progress_cb)
        result = ImportResult(requested=len(entries))
        if not entries:
            return result

        if progress_cb is not None:
            progress_cb(f"Scanning {self.music_dir} for existing tracks…")
        local_map = self.library.scan()
        total = len(entries)

        for idx, entry in enumerate(entries, start=1):
            if cancel_cb is not None and cancel_cb():
                raise SpotifyImportCancelled("Spotify import cancelled")
            key = song_key(entry.title, entry.artist)
            existing_path = local_map.get(key)
            if existing_path and os.path.isfile(existing_path):
                result.paths.append(existing_path)
                result.existing += 1
                continue

            if not self.download_missing:
                result.missing.append(entry)
                continue

            if progress_cb is not None:
                progress_cb(
                    f"[{idx}/{total}] {entry.artist} - {entry.title}"
                )
            try:
                path = self.downloader.download(
                    entry,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                )
            except SpotifyImportCancelled:
                raise
            except DownloadError as exc:
                result.failures.append(ImportFailure(entry, str(exc)))
                continue
            except Exception as exc:  # defensive: never abort whole playlist
                result.failures.append(ImportFailure(entry, str(exc)))
                continue

            if cancel_cb is not None and cancel_cb():
                # Keep the completed file registered so a future import reuses it,
                # then abort the rest of the playlist.
                try:
                    self.library.register_file(path, entry.title, entry.artist)
                except Exception:
                    pass
                raise SpotifyImportCancelled("Spotify import cancelled")

            abs_path = os.path.abspath(path)
            self.library.register_file(abs_path, entry.title, entry.artist)
            local_map[key] = abs_path
            result.paths.append(abs_path)
            result.downloaded += 1

        return result


def build_importer(
    config: AppConfig,
    *,
    xdg_cache_dir: str | os.PathLike[str] | None = None,
    music_dir: str | os.PathLike[str] | None = None,
    download_missing: bool = True,
    supported_exts: tuple[str, ...] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> SpotifyImporter:
    """Create a production importer wired from config/XDG paths."""
    resolved_music = (
        os.path.abspath(os.path.expanduser(os.fspath(music_dir)))
        if music_dir is not None
        else os.path.abspath(os.path.expanduser(config.music_dir))
    )
    cache_path = None
    if xdg_cache_dir is not None:
        cache_path = os.path.join(
            os.path.abspath(os.path.expanduser(os.fspath(xdg_cache_dir))),
            "library.sqlite3",
        )
    resolver = SpotifyResolver(
        client_id=config.spotify_client_id or None,
        client_secret=config.spotify_client_secret or None,
    )
    downloader = TrackDownloader(
        resolved_music,
        audio_format=config.download_format,
        audio_quality=config.download_quality,
    )
    library = SongLibrary(
        resolved_music,
        cache_path=cache_path,
        supported_exts=supported_exts or config.supported_exts,
    )
    return SpotifyImporter(
        resolved_music,
        resolver=resolver,
        downloader=downloader,
        library=library,
        supported_exts=supported_exts or config.supported_exts,
        audio_format=config.download_format,
        audio_quality=config.download_quality,
        download_missing=download_missing,
    )
