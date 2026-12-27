"""End-to-end Spotify link importing: resolve, match ~/Music, download missing.

Shared by the CLI (``mp3play <spotify-link>``) and the in-player MENU import
flow. Playlist order is preserved exactly; existing local files are reused via
canonical song-key matching and only unavailable tracks are downloaded (in
parallel via a bounded worker pool).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from concurrent.futures import Future

from .downloader import (
    DownloadCancelledError,
    DownloadError,
    DownloadFailureInfo,
    TrackDownloader,
    classify_download_error,
    recommended_concurrent_fragments,
)
from .library import SongLibrary
from .models import (
    ActiveDownloadItem,
    AppConfig,
    DEFAULT_DOWNLOAD_FORMAT,
    DEFAULT_DOWNLOAD_QUALITY,
    DEFAULT_DOWNLOAD_WORKERS,
    DEFAULT_SUPPORTED_EXTS,
    DownloadProgress,
    ImportProgress,
    MAX_DOWNLOAD_WORKERS,
)
from .songkey import song_key
from .spotify import (
    SpotifyCancelledError,
    SpotifyError,
    SpotifyResolver,
    SpotifyTrack,
)

__all__ = [
    "ActiveDownloadItem",
    "ImportEntry",
    "ImportFailure",
    "ImportProgress",
    "ImportResult",
    "SpotifyImportCancelled",
    "SpotifyImporter",
    "build_importer",
]

_ENV_DOWNLOAD_WORKERS = "MP3PLAY_DOWNLOAD_WORKERS"
_ENV_COOKIES_FROM_BROWSER = "MP3PLAY_COOKIES_FROM_BROWSER"
_ENV_COOKIES_FILE = "MP3PLAY_COOKIES"
_PROGRESS_THROTTLE_SECS = 0.10
_MAX_INLINE_ACTIVE_LABELS = 2


def _clamp_percent(value: Any, *, lo: float = 0.0, hi: float = 100.0) -> float:
    if isinstance(value, bool):
        return lo
    try:
        val = float(value)
    except (TypeError, ValueError):
        return lo
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, val))


def _format_active_summary(
    active_items: tuple[ActiveDownloadItem, ...],
    *,
    max_shown: int = _MAX_INLINE_ACTIVE_LABELS,
) -> str:
    if not active_items:
        return ""
    shown = active_items[:max_shown]
    parts = [f"{item.label} {int(round(item.percent))}%" for item in shown]
    extra = len(active_items) - len(shown)
    summary = " · ".join(parts)
    if extra > 0:
        summary += f" +{extra}"
    return summary


def _format_downloading_message(
    overall_pct: float,
    done: int,
    total: int,
    active_items: tuple[ActiveDownloadItem, ...],
    *,
    parallel_mode: bool,
    last_label: str = "",
    last_succeeded: bool = True,
) -> str:
    overall_int = int(round(overall_pct))
    n_active = len(active_items)
    if n_active > 0:
        summary = _format_active_summary(active_items)
        if parallel_mode:
            return (
                f"Downloading {overall_int}% [{done}/{total}] "
                f"({n_active} active): {summary}"
            )
        return f"Downloading {overall_int}% [{min(done + 1, total)}/{total}]: {summary}"
    if done >= total and total > 0:
        if last_label:
            verb = "Downloaded" if last_succeeded else "Finished"
            return f"{verb} 100% [{done}/{total}]: {last_label}"
        return f"Downloaded 100% [{done}/{total}]"
    return f"Downloading {overall_int}% [{done}/{total}]…"


def _clamp_workers(value: Any, default: int = DEFAULT_DOWNLOAD_WORKERS) -> int:
    fallback = max(1, min(MAX_DOWNLOAD_WORKERS, int(default)))
    if value is None or isinstance(value, bool):
        return fallback
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return fallback
    return max(1, min(MAX_DOWNLOAD_WORKERS, parsed))


def _resolve_workers(config: AppConfig, max_workers: int | None = None) -> int:
    if max_workers is not None:
        return _clamp_workers(max_workers)
    env_raw = os.environ.get(_ENV_DOWNLOAD_WORKERS, "").strip()
    if env_raw:
        try:
            env_val = int(env_raw)
        except ValueError:
            env_val = 0
        if env_val >= 1:
            return min(MAX_DOWNLOAD_WORKERS, env_val)
    cfg_val = getattr(config, "download_workers", DEFAULT_DOWNLOAD_WORKERS)
    if isinstance(cfg_val, int) and not isinstance(cfg_val, bool) and cfg_val >= 1:
        return min(MAX_DOWNLOAD_WORKERS, cfg_val)
    return DEFAULT_DOWNLOAD_WORKERS


def _callable_accepted_kwargs(
    fn: Callable[..., Any],
    names: tuple[str, ...],
) -> frozenset[str]:
    func = getattr(fn, "__func__", fn)
    if func is SpotifyResolver.resolve:
        return frozenset(n for n in names if n in ("progress_cb", "cancel_cb"))
    if func is TrackDownloader.download:
        return frozenset(
            n for n in names if n in ("progress_cb", "cancel_cb", "track_progress_cb")
        )
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return frozenset()
    found: set[str] = set()
    wanted = set(names)
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return frozenset(names)
        if param.name in wanted and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            found.add(param.name)
    return frozenset(found)


def _callable_accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    return name in _callable_accepted_kwargs(fn, (name,))


class SpotifyImportCancelled(RuntimeError):
    """Raised when an in-progress import is cancelled by the user."""


@dataclass(frozen=True, slots=True)
class ImportFailure:
    track: SpotifyTrack
    reason: str
    category: str = "unknown"
    hint: str = ""
    attempts: int = 1
    retryable: bool = True
    detail: str = ""

    @property
    def actionable_summary(self) -> str:
        return f"{self.reason} — {self.hint}" if self.hint else self.reason


@dataclass(frozen=True, slots=True)
class ImportEntry:
    """Ordered per-track outcome for UI preview and diagnostics."""

    track: SpotifyTrack
    status: str  # "existing", "downloaded", "missing", "failed"
    path: str | None = None
    detail: str = ""


@dataclass(slots=True)
class ImportResult:
    paths: list[str] = field(default_factory=list)
    requested: int = 0
    downloaded: int = 0
    existing: int = 0
    missing: list[SpotifyTrack] = field(default_factory=list)
    failures: list[ImportFailure] = field(default_factory=list)
    items: list[ImportEntry] = field(default_factory=list)

    @property
    def resolved_count(self) -> int:
        return len(self.paths)

    @property
    def had_warnings(self) -> bool:
        return bool(self.missing or self.failures)

    @property
    def retryable_failures(self) -> list[ImportFailure]:
        return [f for f in self.failures if f.retryable]

    @property
    def permanent_failures(self) -> list[ImportFailure]:
        return [f for f in self.failures if not f.retryable]

    def failure_breakdown(self) -> dict[str, list[ImportFailure]]:
        """Group failed tracks by structured failure category (in encounter order)."""
        groups: dict[str, list[ImportFailure]] = {}
        for failure in self.failures:
            cat = failure.category or "unknown"
            groups.setdefault(cat, []).append(failure)
        return groups

    def format_failure_summary(self) -> str:
        """Return a concise, actionable breakdown of failed tracks and next steps."""
        if not self.failures:
            return ""
        groups = self.failure_breakdown()
        parts: list[str] = []
        for cat, items in groups.items():
            label = cat.replace("_", " ")
            parts.append(f"{len(items)} {label}")
        retryable_n = sum(1 for f in self.failures if f.retryable)
        if retryable_n > 0:
            action = f"retry {retryable_n} retryable track(s) or skip failed"
        else:
            action = "skip failed tracks or inspect reasons"
        return f"{len(self.failures)} failed ({', '.join(parts)}) — {action}"


class SpotifyImporter:
    """Resolve Spotify links and produce ordered local audio paths."""

    def __init__(
        self,
        music_dir: str | os.PathLike[str],
        *,
        resolver: SpotifyResolver | None = None,
        downloader: TrackDownloader | None = None,
        library: SongLibrary | None = None,
        supported_exts: tuple[str, ...] = DEFAULT_SUPPORTED_EXTS,
        audio_format: str = DEFAULT_DOWNLOAD_FORMAT,
        audio_quality: str = DEFAULT_DOWNLOAD_QUALITY,
        download_missing: bool = True,
        cache_path: str | os.PathLike[str] | None = None,
        max_workers: int = DEFAULT_DOWNLOAD_WORKERS,
    ) -> None:
        self.music_dir = os.path.abspath(os.path.expanduser(os.fspath(music_dir)))
        self.download_missing = bool(download_missing)
        self.max_workers = _clamp_workers(max_workers)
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
                concurrent_fragments=recommended_concurrent_fragments(self.max_workers),
            )
        )

    def close(self) -> None:
        """Close underlying downloader and resolver resources (idempotent)."""
        for component in (self.downloader, self.resolver):
            close_fn = getattr(component, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def __enter__(self) -> SpotifyImporter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def import_url(
        self,
        url: str,
        *,
        download: bool | None = None,
        progress_cb: Callable[[str], None] | None = None,
        status_cb: Callable[[ImportProgress], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> ImportResult:
        should_download = self.download_missing if download is None else bool(download)
        return self._import_batch(
            [url],
            download=should_download,
            progress_cb=progress_cb,
            status_cb=status_cb,
            cancel_cb=cancel_cb,
        )[0]

    def import_urls(
        self,
        urls: Sequence[str],
        *,
        download: bool | None = None,
        progress_cb: Callable[[str], None] | None = None,
        status_cb: Callable[[ImportProgress], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> list[ImportResult]:
        if not urls:
            return []
        should_download = self.download_missing if download is None else bool(download)
        return self._import_batch(
            list(urls),
            download=should_download,
            progress_cb=progress_cb,
            status_cb=status_cb,
            cancel_cb=cancel_cb,
        )

    def import_tracks(
        self,
        tracks: Sequence[SpotifyTrack],
        *,
        download: bool | None = None,
        progress_cb: Callable[[str], None] | None = None,
        status_cb: Callable[[ImportProgress], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> ImportResult:
        """Match and download an explicit sequence of tracks without URL resolution."""
        if not tracks:
            return ImportResult(requested=0)
        should_download = self.download_missing if download is None else bool(download)
        return self._process_entries(
            [list(tracks)],
            download=should_download,
            progress_cb=progress_cb,
            status_cb=status_cb,
            cancel_cb=cancel_cb,
        )[0]

    def retry_failed(
        self,
        previous: ImportResult,
        *,
        only_retryable: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        status_cb: Callable[[ImportProgress], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> ImportResult:
        """Retry failed tracks from ``previous`` and return a merged, order-preserving result."""
        targets = (
            previous.retryable_failures if only_retryable else list(previous.failures)
        )
        if not targets:
            return ImportResult(
                paths=list(previous.paths),
                requested=previous.requested,
                downloaded=previous.downloaded,
                existing=previous.existing,
                missing=list(previous.missing),
                failures=list(previous.failures),
                items=list(previous.items),
            )

        retry_tracks = [f.track for f in targets]
        retry_res = self.import_tracks(
            retry_tracks,
            download=True,
            progress_cb=progress_cb,
            status_cb=status_cb,
            cancel_cb=cancel_cb,
        )

        # Map song_key -> retried outcome so original playlist order is preserved.
        retried_paths: dict[str, str] = {}
        retried_failures: dict[str, ImportFailure] = {}
        retried_keys = {song_key(t.title, t.artist) for t in retry_tracks}
        for item in retry_res.items:
            k = song_key(item.track.title, item.track.artist)
            if item.status in ("downloaded", "existing") and item.path:
                retried_paths[k] = item.path
        for fail in retry_res.failures:
            k = song_key(fail.track.title, fail.track.artist)
            retried_failures[k] = fail

        merged = ImportResult(requested=previous.requested)
        newly_downloaded_keys: set[str] = set()
        prev_fail_by_key = {
            song_key(f.track.title, f.track.artist): f for f in previous.failures
        }

        if previous.items:
            for item in previous.items:
                if item.status == "failed":
                    k = song_key(item.track.title, item.track.artist)
                    if k in retried_paths:
                        abs_p = retried_paths[k]
                        merged.paths.append(abs_p)
                        if k not in newly_downloaded_keys:
                            newly_downloaded_keys.add(k)
                            merged.downloaded += 1
                            merged.items.append(
                                ImportEntry(item.track, "downloaded", abs_p)
                            )
                        else:
                            merged.existing += 1
                            merged.items.append(
                                ImportEntry(item.track, "existing", abs_p)
                            )
                    elif k in retried_keys and k in retried_failures:
                        nf = retried_failures[k]
                        prev_f = prev_fail_by_key.get(k)
                        combined_attempts = (
                            (prev_f.attempts if prev_f is not None else 0) + nf.attempts
                        )
                        updated_f = ImportFailure(
                            track=item.track,
                            reason=nf.reason,
                            category=nf.category,
                            hint=nf.hint,
                            attempts=combined_attempts,
                            retryable=nf.retryable,
                            detail=nf.detail,
                        )
                        merged.failures.append(updated_f)
                        entry_detail = (
                            updated_f.actionable_summary
                            if updated_f.category != "unknown"
                            else updated_f.reason
                        )
                        merged.items.append(
                            ImportEntry(item.track, "failed", None, entry_detail)
                        )
                    else:
                        orig_f = prev_fail_by_key.get(k)
                        if orig_f is not None:
                            merged.failures.append(orig_f)
                        merged.items.append(item)
                elif item.status == "existing" and item.path:
                    merged.paths.append(item.path)
                    merged.existing += 1
                    merged.items.append(item)
                elif item.status == "downloaded" and item.path:
                    merged.paths.append(item.path)
                    merged.downloaded += 1
                    merged.items.append(item)
                elif item.status == "missing":
                    merged.missing.append(item.track)
                    merged.items.append(item)
        else:
            merged.paths = list(previous.paths) + list(retry_res.paths)
            merged.downloaded = previous.downloaded + retry_res.downloaded
            merged.existing = previous.existing + retry_res.existing
            merged.missing = list(previous.missing)
            for f in previous.failures:
                k = song_key(f.track.title, f.track.artist)
                if k in retried_paths:
                    continue
                if k in retried_failures:
                    nf = retried_failures[k]
                    merged.failures.append(
                        ImportFailure(
                            track=f.track,
                            reason=nf.reason,
                            category=nf.category,
                            hint=nf.hint,
                            attempts=f.attempts + nf.attempts,
                            retryable=nf.retryable,
                            detail=nf.detail,
                        )
                    )
                else:
                    merged.failures.append(f)
        return merged

    def _import_batch(
        self,
        urls: list[str],
        *,
        download: bool,
        progress_cb: Callable[[str], None] | None,
        status_cb: Callable[[ImportProgress], None] | None,
        cancel_cb: Callable[[], bool] | None,
    ) -> list[ImportResult]:
        abort_event = threading.Event()
        progress_lock = threading.Lock()
        last_emitted_seq = -1

        def _is_cancelled() -> bool:
            if abort_event.is_set():
                return True
            if cancel_cb is not None and cancel_cb():
                abort_event.set()
                return True
            return False

        def _emit_callbacks(
            msg: str,
            snap: ImportProgress | None = None,
            *,
            emit_text: bool = True,
            seq: int | None = None,
        ) -> None:
            nonlocal last_emitted_seq
            if abort_event.is_set():
                return
            if (not emit_text or progress_cb is None) and (snap is None or status_cb is None):
                return
            with progress_lock:
                if abort_event.is_set():
                    return
                if seq is not None:
                    if seq <= last_emitted_seq:
                        return
                    last_emitted_seq = seq
                if emit_text and progress_cb is not None:
                    try:
                        progress_cb(msg)
                    except Exception:
                        pass
                if snap is not None and status_cb is not None:
                    try:
                        status_cb(snap)
                    except Exception:
                        pass

        def _emit_phase(
            phase: str,
            msg: str,
            *,
            overall_percent: float = 0.0,
            completed: int = 0,
            total: int = 0,
            existing: int = 0,
            failed: int = 0,
            active: tuple[ActiveDownloadItem, ...] = (),
            emit_text: bool = True,
        ) -> None:
            snap = ImportProgress(
                phase=phase,
                message=msg,
                overall_percent=overall_percent,
                completed=completed,
                total=total,
                existing=existing,
                failed=failed,
                active=active,
            )
            _emit_callbacks(msg, snap, emit_text=emit_text)

        def _emit_resolving_progress(msg: str) -> None:
            _emit_phase("resolving", str(msg))

        if _is_cancelled():
            raise SpotifyImportCancelled("Spotify import cancelled")

        res_kwargs = _callable_accepted_kwargs(
            self.resolver.resolve, ("progress_cb", "cancel_cb")
        )
        resolver_has_progress = "progress_cb" in res_kwargs
        resolver_has_cancel = "cancel_cb" in res_kwargs

        def _resolve_one(link: str) -> list[SpotifyTrack]:
            if _is_cancelled():
                raise SpotifyImportCancelled("Spotify import cancelled")
            kwargs: dict[str, Any] = {}
            if resolver_has_progress:
                kwargs["progress_cb"] = _emit_resolving_progress
            if resolver_has_cancel:
                kwargs["cancel_cb"] = _is_cancelled
            try:
                resolved = self.resolver.resolve(link, **kwargs)
            except (SpotifyImportCancelled, SpotifyCancelledError, DownloadCancelledError) as exc:
                abort_event.set()
                raise SpotifyImportCancelled("Spotify import cancelled") from exc
            if _is_cancelled():
                raise SpotifyImportCancelled("Spotify import cancelled")
            return list(resolved)

        # ---- Step 1: Resolve all URLs (parallel when > 1 URL & workers > 1) ----
        entries_per_url: list[list[SpotifyTrack]]
        if len(urls) == 1:
            _emit_phase("resolving", "Resolving Spotify link…")
            entries_per_url = [_resolve_one(urls[0])]
        elif self.max_workers <= 1:
            _emit_phase("resolving", f"Resolving {len(urls)} Spotify links…")
            entries_per_url = [_resolve_one(link) for link in urls]
        else:
            from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

            _emit_phase("resolving", f"Resolving {len(urls)} Spotify links…")
            entries_per_url = [[] for _ in urls]
            resolve_workers = min(self.max_workers, len(urls))
            idx_iter = iter(range(len(urls)))
            pending_res: dict[Future[tuple[int, list[SpotifyTrack]]], int] = {}
            res_cancelled = False
            res_error: BaseException | None = None
            res_wait_timeout = 0.05 if cancel_cb is not None else None

            def _resolve_indexed(u_idx: int) -> tuple[int, list[SpotifyTrack]]:
                return u_idx, _resolve_one(urls[u_idx])

            res_exec = ThreadPoolExecutor(
                max_workers=resolve_workers,
                thread_name_prefix="mp3play-resolve",
            )
            try:
                while len(pending_res) < resolve_workers:
                    if _is_cancelled():
                        res_cancelled = True
                        break
                    nxt_idx = next(idx_iter, None)
                    if nxt_idx is None:
                        break
                    pending_res[res_exec.submit(_resolve_indexed, nxt_idx)] = nxt_idx

                while pending_res:
                    if _is_cancelled():
                        res_cancelled = True
                        break
                    done_set, _ = wait(
                        pending_res.keys(),
                        timeout=res_wait_timeout,
                        return_when=FIRST_COMPLETED,
                    )
                    if not done_set:
                        continue
                    for fut in done_set:
                        pending_res.pop(fut, None)
                        try:
                            u_idx, resolved_tracks = fut.result()
                        except (SpotifyImportCancelled, SpotifyCancelledError, DownloadCancelledError):
                            abort_event.set()
                            res_cancelled = True
                            continue
                        except BaseException as exc:
                            abort_event.set()
                            if res_error is None:
                                res_error = exc
                            continue
                        entries_per_url[u_idx] = resolved_tracks
                    if res_cancelled or res_error is not None or _is_cancelled():
                        if _is_cancelled():
                            res_cancelled = True
                        break
                    while len(pending_res) < resolve_workers:
                        if _is_cancelled():
                            res_cancelled = True
                            break
                        nxt_idx = next(idx_iter, None)
                        if nxt_idx is None:
                            break
                        pending_res[res_exec.submit(_resolve_indexed, nxt_idx)] = nxt_idx
            finally:
                if pending_res or res_cancelled or res_error is not None or _is_cancelled():
                    abort_event.set()
                    for fut in list(pending_res):
                        fut.cancel()
                res_exec.shutdown(wait=True, cancel_futures=True)

            if res_cancelled or _is_cancelled():
                raise SpotifyImportCancelled("Spotify import cancelled")
            if res_error is not None:
                raise res_error

        if not any(entries_per_url):
            _emit_phase("done", "No tracks found", overall_percent=100.0, emit_text=False)
            return [ImportResult(requested=0) for _ in urls]

        return self._process_entries(
            entries_per_url,
            download=download,
            progress_cb=progress_cb,
            status_cb=status_cb,
            cancel_cb=cancel_cb,
            abort_event=abort_event,
            progress_lock=progress_lock,
        )

    def _process_entries(
        self,
        entries_per_url: list[list[SpotifyTrack]],
        *,
        download: bool,
        progress_cb: Callable[[str], None] | None,
        status_cb: Callable[[ImportProgress], None] | None,
        cancel_cb: Callable[[], bool] | None,
        abort_event: threading.Event | None = None,
        progress_lock: threading.Lock | None = None,
    ) -> list[ImportResult]:
        if abort_event is None:
            abort_event = threading.Event()
        if progress_lock is None:
            progress_lock = threading.Lock()
        last_emitted_seq = -1

        def _is_cancelled() -> bool:
            if abort_event.is_set():
                return True
            if cancel_cb is not None and cancel_cb():
                abort_event.set()
                return True
            return False

        def _emit_callbacks(
            msg: str,
            snap: ImportProgress | None = None,
            *,
            emit_text: bool = True,
            seq: int | None = None,
        ) -> None:
            nonlocal last_emitted_seq
            if abort_event.is_set():
                return
            if (not emit_text or progress_cb is None) and (snap is None or status_cb is None):
                return
            with progress_lock:
                if abort_event.is_set():
                    return
                if seq is not None:
                    if seq <= last_emitted_seq:
                        return
                    last_emitted_seq = seq
                if emit_text and progress_cb is not None:
                    try:
                        progress_cb(msg)
                    except Exception:
                        pass
                if snap is not None and status_cb is not None:
                    try:
                        status_cb(snap)
                    except Exception:
                        pass

        def _emit_phase(
            phase: str,
            msg: str,
            *,
            overall_percent: float = 0.0,
            completed: int = 0,
            total: int = 0,
            existing: int = 0,
            failed: int = 0,
            active: tuple[ActiveDownloadItem, ...] = (),
            emit_text: bool = True,
        ) -> None:
            snap = ImportProgress(
                phase=phase,
                message=msg,
                overall_percent=overall_percent,
                completed=completed,
                total=total,
                existing=existing,
                failed=failed,
                active=active,
            )
            _emit_callbacks(msg, snap, emit_text=emit_text)

        # ---- Step 2: Single library scan across all URLs ----
        if _is_cancelled():
            raise SpotifyImportCancelled("Spotify import cancelled")
        _emit_phase("scanning", f"Scanning {self.music_dir} for existing tracks…")
        local_map = self.library.scan()
        if _is_cancelled():
            raise SpotifyImportCancelled("Spotify import cancelled")

        # ---- Step 3: Pre-classify slots & deduplicate unique missing song keys ----
        # Each slot is (entry, kind, key, pre_existing_path) where kind is one of:
        # "existing", "missing", "download_primary", "download_alias"
        slot_plans: list[list[tuple[SpotifyTrack, str, str, str | None]]] = []
        unique_jobs: list[tuple[int, str, SpotifyTrack]] = []
        queued_keys: set[str] = set()
        key_cache: dict[tuple[str, str], str] = {}
        verified_paths: dict[str, bool] = {}
        pre_existing_count = 0
        isfile = os.path.isfile

        for entries in entries_per_url:
            slots: list[tuple[SpotifyTrack, str, str, str | None]] = []
            slots_append = slots.append
            for entry in entries:
                ta = (entry.title, entry.artist)
                key = key_cache.get(ta)
                if key is None:
                    key = song_key(ta[0], ta[1])
                    key_cache[ta] = key
                existing_path = local_map.get(key)
                if existing_path:
                    exists = verified_paths.get(existing_path)
                    if exists is None:
                        exists = isfile(existing_path)
                        verified_paths[existing_path] = exists
                else:
                    exists = False
                if exists and existing_path:
                    slots_append((entry, "existing", key, existing_path))
                    pre_existing_count += 1
                elif not download:
                    slots_append((entry, "missing", key, None))
                elif key not in queued_keys:
                    queued_keys.add(key)
                    slot_idx = len(unique_jobs)
                    unique_jobs.append((slot_idx, key, entry))
                    slots_append((entry, "download_primary", key, None))
                else:
                    slots_append((entry, "download_alias", key, None))
            slot_plans.append(slots)

        # ---- Step 4: Download unique missing tracks (inline or worker pool) ----
        total_jobs = len(unique_jobs)
        outcomes: dict[str, tuple[str, str | None, str, DownloadFailureInfo | None, int]] = {}
        failed_jobs = 0

        if total_jobs > 0:
            effective_workers = min(self.max_workers, total_jobs)
            parallel_mode = effective_workers > 1
            dl_accepted = _callable_accepted_kwargs(
                self.downloader.download,
                ("progress_cb", "track_progress_cb", "cancel_cb"),
            )
            dl_has_progress = "progress_cb" in dl_accepted
            dl_has_track_progress = "track_progress_cb" in dl_accepted
            dl_has_cancel = "cancel_cb" in dl_accepted

            state_lock = threading.Lock()
            completed_jobs = 0
            active_map: dict[int, ActiveDownloadItem] = {}
            pending_registrations: list[tuple[str, str, str]] = []
            high_water_overall = 0.0
            last_emit_ts = 0.0
            state_seq = 0

            def _flush_registrations(*, ignore_errors: bool = False) -> None:
                with state_lock:
                    if not pending_registrations:
                        return
                    batch = list(pending_registrations)
                    pending_registrations.clear()
                try:
                    register_batch = getattr(self.library, "register_files", None)
                    if callable(register_batch):
                        register_batch(batch)
                    else:
                        for abs_p, tr_title, tr_artist in batch:
                            self.library.register_file(abs_p, tr_title, tr_artist)
                except Exception:
                    if not ignore_errors:
                        raise

            def _publish_download_state(
                *,
                force: bool,
                last_label: str = "",
                last_succeeded: bool = True,
            ) -> None:
                nonlocal high_water_overall, last_emit_ts, state_seq
                if abort_event.is_set():
                    return
                now = time.monotonic()
                if not force and (now - last_emit_ts) < _PROGRESS_THROTTLE_SECS:
                    return
                with state_lock:
                    if abort_event.is_set():
                        return
                    if not force and (now - last_emit_ts) < _PROGRESS_THROTTLE_SECS:
                        return
                    last_emit_ts = now
                    n_act = len(active_map)
                    if n_act == 0:
                        ordered_active: tuple[ActiveDownloadItem, ...] = ()
                        active_sum = 0.0
                    elif n_act == 1:
                        only = next(iter(active_map.values()))
                        ordered_active = (only,)
                        active_sum = only.percent
                    else:
                        ordered_active = tuple(
                            active_map[idx] for idx in sorted(active_map)
                        )
                        active_sum = 0.0
                        for item in ordered_active:
                            active_sum += item.percent
                    if completed_jobs >= total_jobs:
                        high_water_overall = 100.0
                        overall = 100.0
                    else:
                        raw_overall = (completed_jobs * 100.0 + active_sum) / total_jobs
                        if raw_overall < 0.0:
                            raw_overall = 0.0
                        elif raw_overall > 99.9:
                            raw_overall = 99.9
                        if raw_overall > high_water_overall:
                            high_water_overall = raw_overall
                        overall = 99.9 if high_water_overall > 99.9 else high_water_overall
                    done_now = completed_jobs
                    failed_now = failed_jobs
                    state_seq += 1
                    my_seq = state_seq

                msg = _format_downloading_message(
                    overall,
                    done_now,
                    total_jobs,
                    ordered_active,
                    parallel_mode=parallel_mode,
                    last_label=last_label,
                    last_succeeded=last_succeeded,
                )
                snap = ImportProgress(
                    phase="downloading",
                    message=msg,
                    overall_percent=overall,
                    completed=done_now,
                    total=total_jobs,
                    existing=pre_existing_count,
                    failed=failed_now,
                    active=ordered_active,
                )
                _emit_callbacks(msg, snap, emit_text=True, seq=my_seq)

            def _download_one(
                slot_idx: int, key: str, entry: SpotifyTrack
            ) -> tuple[str, str, str | None, str, DownloadFailureInfo | None, int]:
                nonlocal completed_jobs, failed_jobs
                if _is_cancelled():
                    raise SpotifyImportCancelled("Spotify import cancelled")

                label = entry.display_label
                saw_track_progress = False

                with state_lock:
                    active_map[slot_idx] = ActiveDownloadItem(
                        label=label,
                        percent=0.0,
                        stage="searching",
                    )
                _publish_download_state(force=True)

                succeeded = False
                try:

                    def _on_track_progress(tp: DownloadProgress) -> None:
                        nonlocal saw_track_progress
                        if _is_cancelled():
                            return
                        saw_track_progress = True
                        raw_stage = str(getattr(tp, "stage", "") or "downloading").strip().lower()
                        pct = _clamp_percent(getattr(tp, "percent", 0.0), lo=0.0, hi=100.0)
                        display_stage = "tagging" if raw_stage == "done" else raw_stage
                        display_pct = 100.0 if raw_stage == "done" else min(99.9, pct)
                        stage_changed = False
                        with state_lock:
                            prev = active_map.get(slot_idx)
                            if prev is None:
                                return
                            stage_changed = display_stage != prev.stage
                            active_map[slot_idx] = ActiveDownloadItem(
                                label=label,
                                percent=display_pct,
                                stage=display_stage,
                            )
                        _publish_download_state(force=stage_changed)

                    def _worker_progress(detail: str) -> None:
                        if _is_cancelled() or saw_track_progress:
                            return
                        low = str(detail or "").lower()
                        inferred_stage: str | None = None
                        if "search" in low:
                            inferred_stage = "searching"
                        elif "download" in low:
                            inferred_stage = "downloading"
                        elif "convert" in low or "transcod" in low:
                            inferred_stage = "converting"
                        elif "tag" in low:
                            inferred_stage = "tagging"
                        stage_changed = False
                        if inferred_stage is not None:
                            with state_lock:
                                prev = active_map.get(slot_idx)
                                if prev is not None and prev.stage != inferred_stage:
                                    stage_changed = True
                                    active_map[slot_idx] = ActiveDownloadItem(
                                        label=prev.label,
                                        percent=prev.percent,
                                        stage=inferred_stage,
                                    )
                        _publish_download_state(force=stage_changed)

                    dl_kwargs: dict[str, Any] = {}
                    if dl_has_progress:
                        dl_kwargs["progress_cb"] = _worker_progress
                    if dl_has_track_progress:
                        dl_kwargs["track_progress_cb"] = _on_track_progress
                    if dl_has_cancel:
                        dl_kwargs["cancel_cb"] = _is_cancelled

                    try:
                        path = self.downloader.download(entry, **dl_kwargs)
                    except (
                        SpotifyImportCancelled,
                        DownloadCancelledError,
                        SpotifyCancelledError,
                    ) as exc:
                        abort_event.set()
                        raise SpotifyImportCancelled("Spotify import cancelled") from exc
                    except DownloadError as exc:
                        if _is_cancelled():
                            raise SpotifyImportCancelled("Spotify import cancelled") from exc
                        info = classify_download_error(exc)
                        attempts = max(1, getattr(exc, "attempts", 0) or 1)
                        reason_s = (
                            info.summary if info.category != "unknown" else str(exc)
                        )
                        return key, "failed", None, reason_s, info, attempts
                    except Exception as exc:  # defensive: never abort whole playlist
                        if _is_cancelled():
                            raise SpotifyImportCancelled("Spotify import cancelled") from exc
                        info = classify_download_error(exc)
                        reason_s = (
                            info.summary if info.category != "unknown" else str(exc)
                        )
                        return key, "failed", None, reason_s, info, 1

                    abs_path = os.path.abspath(path)
                    # Record completed file for single-transaction batch registration
                    # (flushed in finally: even if cancelled immediately afterward).
                    with state_lock:
                        pending_registrations.append(
                            (abs_path, entry.title, entry.artist)
                        )
                    if _is_cancelled():
                        raise SpotifyImportCancelled("Spotify import cancelled")

                    succeeded = True
                    return key, "ok", abs_path, "", None, 1
                finally:
                    with state_lock:
                        active_map.pop(slot_idx, None)
                        if not abort_event.is_set():
                            completed_jobs += 1
                            if not succeeded:
                                failed_jobs += 1
                    if not abort_event.is_set():
                        _publish_download_state(
                            force=True,
                            last_label=label,
                            last_succeeded=succeeded,
                        )

            step4_failed = False
            try:
                if not parallel_mode:
                    for slot_idx, key, entry in unique_jobs:
                        if _is_cancelled():
                            raise SpotifyImportCancelled("Spotify import cancelled")
                        res_key, status, abs_path, reason, f_info, attempts = _download_one(
                            slot_idx, key, entry
                        )
                        outcomes[res_key] = (status, abs_path, reason, f_info, attempts)
                else:
                    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

                    job_iter = iter(unique_jobs)
                    pending: dict[
                        Future[
                            tuple[
                                str,
                                str,
                                str | None,
                                str,
                                DownloadFailureInfo | None,
                                int,
                            ]
                        ],
                        str,
                    ] = {}
                    cancelled = False
                    dl_wait_timeout = 0.05 if cancel_cb is not None else None
                    executor = ThreadPoolExecutor(
                        max_workers=effective_workers,
                        thread_name_prefix="mp3play-dl",
                    )
                    try:
                        while len(pending) < effective_workers:
                            if _is_cancelled():
                                cancelled = True
                                break
                            nxt = next(job_iter, None)
                            if nxt is None:
                                break
                            s_idx, k, tr = nxt
                            pending[executor.submit(_download_one, s_idx, k, tr)] = k

                        while pending:
                            if _is_cancelled():
                                cancelled = True
                                break
                            done_set, _ = wait(
                                pending.keys(),
                                timeout=dl_wait_timeout,
                                return_when=FIRST_COMPLETED,
                            )
                            if not done_set:
                                continue
                            for fut in done_set:
                                pending.pop(fut, None)
                                try:
                                    res_key, status, abs_path, reason, f_info, attempts = (
                                        fut.result()
                                    )
                                except (
                                    SpotifyImportCancelled,
                                    DownloadCancelledError,
                                    SpotifyCancelledError,
                                ):
                                    abort_event.set()
                                    cancelled = True
                                    continue
                                outcomes[res_key] = (
                                    status,
                                    abs_path,
                                    reason,
                                    f_info,
                                    attempts,
                                )
                            if cancelled or _is_cancelled():
                                cancelled = True
                                break
                            while len(pending) < effective_workers:
                                if _is_cancelled():
                                    cancelled = True
                                    break
                                nxt = next(job_iter, None)
                                if nxt is None:
                                    break
                                s_idx, k, tr = nxt
                                pending[executor.submit(_download_one, s_idx, k, tr)] = k
                    finally:
                        if pending or cancelled or _is_cancelled():
                            abort_event.set()
                            for fut in list(pending):
                                fut.cancel()
                        executor.shutdown(wait=True, cancel_futures=True)

                    if cancelled or _is_cancelled():
                        raise SpotifyImportCancelled("Spotify import cancelled")
            except BaseException:
                step4_failed = True
                raise
            finally:
                _flush_registrations(ignore_errors=step4_failed or abort_event.is_set())

        if _is_cancelled():
            raise SpotifyImportCancelled("Spotify import cancelled")

        # ---- Step 5: Reconstruct ImportResults in exact input & playlist order ----
        results: list[ImportResult] = []
        for slots in slot_plans:
            result = ImportResult(requested=len(slots))
            for entry, kind, key, pre_path in slots:
                if kind == "existing":
                    assert pre_path is not None
                    result.paths.append(pre_path)
                    result.existing += 1
                    result.items.append(ImportEntry(entry, "existing", pre_path))
                elif kind == "missing":
                    result.missing.append(entry)
                    result.items.append(
                        ImportEntry(entry, "missing", None, "not in library")
                    )
                else:
                    status, abs_path, reason, f_info, attempts = outcomes[key]
                    if status == "ok" and abs_path is not None:
                        result.paths.append(abs_path)
                        if kind == "download_primary":
                            result.downloaded += 1
                            result.items.append(
                                ImportEntry(entry, "downloaded", abs_path)
                            )
                        else:
                            result.existing += 1
                            result.items.append(
                                ImportEntry(entry, "existing", abs_path)
                            )
                    else:
                        if f_info is not None:
                            failure_obj = ImportFailure(
                                track=entry,
                                reason=(
                                    f_info.reason
                                    if f_info.category != "unknown"
                                    else reason
                                ),
                                category=f_info.category,
                                hint=f_info.hint if f_info.category != "unknown" else "",
                                attempts=attempts,
                                retryable=f_info.retryable,
                                detail=f_info.detail,
                            )
                            entry_detail = (
                                failure_obj.actionable_summary
                                if f_info.category != "unknown"
                                else reason
                            )
                        else:
                            failure_obj = ImportFailure(
                                track=entry,
                                reason=reason,
                                attempts=attempts,
                            )
                            entry_detail = reason
                        result.failures.append(failure_obj)
                        result.items.append(
                            ImportEntry(entry, "failed", None, entry_detail)
                        )
            results.append(result)

        if total_jobs > 0:
            if failed_jobs > 0:
                all_failures = [f for r in results for f in r.failures]
                top_note = (
                    all_failures[0].reason if all_failures else "download error"
                )
                done_msg = (
                    f"Finished 100% [{total_jobs - failed_jobs}/{total_jobs}] "
                    f"({failed_jobs} failed: {top_note})"
                )
            else:
                done_msg = f"Downloaded 100% [{total_jobs}/{total_jobs}]"
        elif pre_existing_count > 0:
            done_msg = f"Ready: {pre_existing_count} existing track(s)"
        else:
            done_msg = "Done"
        _emit_phase(
            "done",
            done_msg,
            overall_percent=100.0,
            completed=total_jobs,
            total=total_jobs,
            existing=pre_existing_count,
            failed=failed_jobs,
            active=(),
            emit_text=False,
        )
        return results


def build_importer(
    config: AppConfig,
    *,
    xdg_cache_dir: str | os.PathLike[str] | None = None,
    music_dir: str | os.PathLike[str] | None = None,
    download_missing: bool = True,
    supported_exts: tuple[str, ...] | None = None,
    progress_cb: Callable[[str], None] | None = None,
    max_workers: int | None = None,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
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
    resolved_workers = _resolve_workers(config, max_workers)
    resolved_cfb = (
        (cookies_from_browser or "").strip()
        or os.environ.get(_ENV_COOKIES_FROM_BROWSER, "").strip()
        or str(getattr(config, "ytdlp_cookies_from_browser", "") or "").strip()
        or None
    )
    resolved_cf = (
        (cookies_file or "").strip()
        or os.environ.get(_ENV_COOKIES_FILE, "").strip()
        or str(getattr(config, "ytdlp_cookies_file", "") or "").strip()
        or None
    )
    resolver = SpotifyResolver(
        client_id=config.spotify_client_id or None,
        client_secret=config.spotify_client_secret or None,
    )
    downloader = TrackDownloader(
        resolved_music,
        audio_format=config.download_format,
        audio_quality=config.download_quality,
        concurrent_fragments=recommended_concurrent_fragments(resolved_workers),
        cookies_from_browser=resolved_cfb,
        cookies_file=resolved_cf,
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
        max_workers=resolved_workers,
    )
