"""Persistent single-process Node.js JS challenge solver for yt-dlp.

Replaces yt-dlp's default per-video ``NodeJCP`` subprocess spawning (which
spawns a fresh V8 process and re-parses YouTube's ~3.4 MB ``base.js`` AST on
every single track, causing >6 GB OOM spikes at 24–32 workers) with a single
long-lived, sandboxed Node.js worker that compiles and caches each player's
solver functions in memory.

Key properties:
- **1 persistent Node process total** across all concurrent download workers
  (warm solves take ~0.5 ms -> ~1,900 solves/sec).
- **Single-flight player fetch & compile:** when many workers hit the same
  ``player_url`` simultaneously, only 1 thread fetches ``base.js`` and compiles
  the solver once; the other threads wait on an ``Event`` and then hit the
  in-memory compiled solver cache.
- **LRU-bounded compiled solver cache** (max 4 player URLs) with explicit drop
  of raw/preprocessed source strings + ``global.gc()`` after compile.
- **Transparent auto-restart** if the Node process exits unexpectedly, with
  automatic fallback to yt-dlp's built-in ``NodeJCP`` if persistent solving
  fails.
- **Reference-counted lifecycle + atexit:** shuts down the Node process as soon
  as all ``TrackDownloader`` instances close so idle playback uses 0 MB.
"""

from __future__ import annotations

import atexit
import collections
import json
import os
import select
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

__all__ = [
    "PersistentNodeWorker",
    "get_persistent_worker",
    "acquire_persistent_worker",
    "release_persistent_worker",
    "shutdown_persistent_worker",
    "register_persistent_node_jcp",
    "set_thread_progress_cb",
]

_TLS = threading.local()


def set_thread_progress_cb(
    cb: Callable[[str, float, str], None] | None,
) -> None:
    """Register (or clear) a per-thread callback for JS challenge solver progress."""
    _TLS.progress_cb = cb


def _emit_thread_progress(stage: str, percent: float, detail: str) -> None:
    cb = getattr(_TLS, "progress_cb", None)
    if cb is None:
        return
    try:
        cb(stage, percent, detail)
    except Exception:
        pass

_COLD_TIMEOUT_SECS: float = 45.0
_WARM_TIMEOUT_SECS: float = 15.0
_BOOT_TIMEOUT_SECS: float = 15.0
_INFLIGHT_WAIT_SECS: float = 60.0
_MAX_CACHED_PLAYERS: int = 4

# Minimal inline bootstrap script passed via ``node -e``.
# Reads newline-delimited JSON commands from stdin and writes single-line JSON
# responses to stdout. Uses ``require("readline")`` before booting yt-dlp's
# EJS bundle (which defines its own ``require`` shim for meriyah/astring).
_NODE_WORKER_BOOTSTRAP_JS = r"""
const _rl = require("readline").createInterface({ input: process.stdin, crlfDelay: Infinity });
let _jsc = null;
const _fnCache = new Map();
const _MAX_PLAYERS = 4;

function _compilePrepared(code) {
  const obj = { n: null, sig: null };
  Function("_result", code)(obj);
  return obj;
}

function _touchCache(key, val) {
  if (_fnCache.has(key)) _fnCache.delete(key);
  _fnCache.set(key, val);
  while (_fnCache.size > _MAX_PLAYERS) {
    _fnCache.delete(_fnCache.keys().next().value);
  }
}

_rl.on("line", (line) => {
  if (!line) return;
  try {
    const msg = JSON.parse(line);
    if (msg.cmd === "boot") {
      _jsc = (new Function(msg.boot + "\nreturn jsc;"))();
      process.stdout.write(JSON.stringify({ ok: true }) + "\n");
      return;
    }
    if (msg.cmd !== "solve") {
      process.stdout.write(JSON.stringify({ type: "error", error: "unknown cmd" }) + "\n");
      return;
    }
    if (!_jsc) {
      process.stdout.write(JSON.stringify({ type: "error", error: "worker not booted" }) + "\n");
      return;
    }
    const key = String(msg.player_url || "");
    let solvers = _fnCache.get(key);
    if (solvers) {
      _touchCache(key, solvers);
      const responses = msg.requests.map((req) => {
        if (req.type !== "n" && req.type !== "sig") {
          return { type: "error", error: "Unknown request type: " + req.type };
        }
        const fn = solvers[req.type];
        if (!fn) {
          return { type: "error", error: "Failed to extract " + req.type + " function" };
        }
        try {
          const data = {};
          for (const ch of req.challenges) {
            data[ch] = fn(ch);
          }
          return { type: "result", data };
        } catch (err) {
          return { type: "error", error: err instanceof Error ? (err.message + "\n" + err.stack) : String(err) };
        }
      });
      process.stdout.write(JSON.stringify({ type: "result", responses }) + "\n");
      return;
    }
    if (!msg.player) {
      process.stdout.write(JSON.stringify({ type: "need_player" }) + "\n");
      return;
    }
    const out = _jsc.default({
      type: "player",
      player: msg.player,
      requests: msg.requests,
      output_preprocessed: true,
    });
    if (out && out.type === "result" && out.preprocessed_player) {
      try {
        const compiled = _compilePrepared(out.preprocessed_player);
        _touchCache(key, compiled);
      } catch (_compileErr) {
        // Still return out.responses even if caching compiled solver fails
      }
      delete out.preprocessed_player;
    }
    msg.player = null;
    if (typeof global.gc === "function") {
      try { global.gc(); } catch (_gcErr) {}
    }
    process.stdout.write(JSON.stringify({
      type: out ? out.type : "error",
      responses: out ? out.responses : undefined,
      error: out ? out.error : "empty solver output",
    }) + "\n");
  } catch (e) {
    process.stdout.write(JSON.stringify({ type: "error", error: e instanceof Error ? e.message : String(e) }) + "\n");
  }
});
""".strip()


def _terminate_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except OSError:
        pass
    try:
        if proc.poll() is None:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                else:
                    proc.kill()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    pass
    except OSError:
        pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _readline_with_timeout(proc: subprocess.Popen[bytes], timeout_secs: float) -> str:
    """Read a single UTF-8 line from ``proc.stdout`` with a hard wall-clock timeout."""
    stdout = proc.stdout
    if stdout is None:
        raise RuntimeError("node worker stdout is closed")
    if os.name != "posix":
        raw = stdout.readline()
        if not raw:
            raise RuntimeError("node worker exited unexpectedly")
        return raw.decode("utf-8", errors="replace")

    fd = stdout.fileno()
    buf = bytearray()
    deadline = time.monotonic() + max(0.5, float(timeout_secs))
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"node worker timed out after {timeout_secs:.1f}s")
        ready, _, _ = select.select([fd], [], [], min(0.25, remaining))
        if not ready:
            if proc.poll() is not None:
                raise RuntimeError(f"node worker exited (rc={proc.returncode})")
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            if buf:
                break
            raise RuntimeError(f"node worker closed stdout (rc={proc.poll()})")
        nl = chunk.find(b"\n")
        if nl >= 0:
            buf.extend(chunk[:nl])
            break
        buf.extend(chunk)
    return buf.decode("utf-8", errors="replace")


class PersistentNodeWorker:
    """Thread-safe single persistent Node.js worker with compiled solver cache."""

    def __init__(self) -> None:
        self._state_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._runtime_sig: tuple[str, tuple[int, ...], bool] | None = None
        self._known_players: set[str] = set()
        self._inflight_players: dict[str, threading.Event] = {}
        self._boot_code_cache: dict[str, str] = {}
        self._active_refs: int = 0
        self._spawns: int = 0
        self._cold_solves: int = 0
        self._warm_solves: int = 0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            pid = self._proc.pid if (self._proc is not None and self._proc.poll() is None) else None
            return {
                "spawns": self._spawns,
                "cold_solves": self._cold_solves,
                "warm_solves": self._warm_solves,
                "known_players": len(self._known_players),
                "active_refs": self._active_refs,
                "pid": pid,
            }

    def acquire(self) -> None:
        with self._state_lock:
            self._active_refs += 1

    def release(self) -> None:
        should_shutdown = False
        with self._state_lock:
            if self._active_refs > 0:
                self._active_refs -= 1
            if self._active_refs == 0 and self._proc is not None:
                should_shutdown = True
        if should_shutdown:
            self.shutdown()

    def shutdown(self) -> None:
        """Terminate the persistent Node.js process and clear cached state."""
        with self._io_lock:
            with self._state_lock:
                proc = self._proc
                self._proc = None
                self._runtime_sig = None
                self._known_players.clear()
            _terminate_proc(proc)

    def get_or_cache_boot_code(self, cache_key: str, builder: Callable[[], str]) -> str:
        with self._state_lock:
            cached = self._boot_code_cache.get(cache_key)
            if cached is not None:
                return cached
        code = builder()
        with self._state_lock:
            self._boot_code_cache[cache_key] = code
        return code

    def _build_node_cmd(
        self,
        node_path: str,
        version_tuple: tuple[int, ...],
        jitless: bool,
    ) -> list[str]:
        args: list[str] = []
        if jitless:
            args.append("--v8-flags=--jitless")
        if version_tuple and version_tuple < (23, 5, 0):
            args.append("--experimental-permission")
            args.append("--no-warnings=ExperimentalWarning")
        else:
            args.append("--permission")
        args.append("--expose-gc")
        return [node_path, *args, "-e", _NODE_WORKER_BOOTSTRAP_JS]

    def _ensure_proc_locked(
        self,
        node_path: str,
        version_tuple: tuple[int, ...],
        jitless: bool,
        get_boot_fn: Callable[[], str],
    ) -> subprocess.Popen[bytes]:
        """Ensure a booted persistent Node worker is running (caller holds ``_io_lock``)."""
        sig = (node_path, tuple(version_tuple), bool(jitless))
        with self._state_lock:
            proc = self._proc
            cur_sig = self._runtime_sig
        if proc is not None and proc.poll() is None and cur_sig == sig:
            return proc

        if proc is not None:
            with self._state_lock:
                self._proc = None
                self._runtime_sig = None
                self._known_players.clear()
            _terminate_proc(proc)

        boot_code = get_boot_fn()
        cmd = self._build_node_cmd(node_path, version_tuple, jitless)
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        new_proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            assert new_proc.stdin is not None
            boot_line = (json.dumps({"cmd": "boot", "boot": boot_code}) + "\n").encode("utf-8")
            new_proc.stdin.write(boot_line)
            new_proc.stdin.flush()
            resp_raw = _readline_with_timeout(new_proc, _BOOT_TIMEOUT_SECS)
            resp = json.loads(resp_raw)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error") or "node worker boot failed")
        except Exception:
            _terminate_proc(new_proc)
            raise

        with self._state_lock:
            self._proc = new_proc
            self._runtime_sig = sig
            self._known_players.clear()
            self._spawns += 1
        return new_proc

    def _reset_proc_locked(self) -> None:
        with self._state_lock:
            proc = self._proc
            self._proc = None
            self._runtime_sig = None
            self._known_players.clear()
        _terminate_proc(proc)

    def _send_and_recv_locked(
        self,
        payload: dict[str, Any],
        *,
        node_path: str,
        version_tuple: tuple[int, ...],
        jitless: bool,
        get_boot_fn: Callable[[], str],
        timeout_secs: float,
    ) -> dict[str, Any]:
        proc = self._ensure_proc_locked(node_path, version_tuple, jitless, get_boot_fn)
        assert proc.stdin is not None
        raw_req = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            proc.stdin.write(raw_req)
            proc.stdin.flush()
            resp_line = _readline_with_timeout(proc, timeout_secs)
            data = json.loads(resp_line)
            if not isinstance(data, dict):
                raise RuntimeError("invalid response from node worker")
            return data
        except Exception:
            self._reset_proc_locked()
            raise

    def solve(
        self,
        *,
        player_url: str,
        requests_payload: list[dict[str, Any]],
        get_player_fn: Callable[[], str],
        get_boot_fn: Callable[[], str],
        node_path: str,
        version_tuple: tuple[int, ...],
        jitless: bool = False,
    ) -> dict[str, Any]:
        """Solve JS challenges for ``player_url``, reusing compiled solvers across threads."""
        sig = (node_path, tuple(version_tuple), bool(jitless))

        for attempt in range(2):
            # 1. Warm fast path: player_url already compiled in the persistent Node worker.
            with self._state_lock:
                is_known = (
                    player_url in self._known_players
                    and self._proc is not None
                    and self._proc.poll() is None
                    and self._runtime_sig == sig
                )
            if is_known:
                _emit_thread_progress("resolving", 17.0, "Solving YouTube JS…")
                try:
                    with self._io_lock:
                        resp = self._send_and_recv_locked(
                            {
                                "cmd": "solve",
                                "player_url": player_url,
                                "requests": requests_payload,
                            },
                            node_path=node_path,
                            version_tuple=version_tuple,
                            jitless=jitless,
                            get_boot_fn=get_boot_fn,
                            timeout_secs=_WARM_TIMEOUT_SECS,
                        )
                    if resp.get("type") == "need_player":
                        with self._state_lock:
                            self._known_players.discard(player_url)
                    else:
                        with self._state_lock:
                            self._warm_solves += 1
                        return resp
                except Exception:
                    if attempt > 0:
                        raise
                    # Worker died or restarted; fall through to cold path.

            # 2. Single-flight cold path: only 1 thread downloads base.js and compiles it.
            leader_event: threading.Event | None = None
            wait_event: threading.Event | None = None
            with self._state_lock:
                if (
                    player_url in self._known_players
                    and self._proc is not None
                    and self._proc.poll() is None
                    and self._runtime_sig == sig
                ):
                    continue
                existing_ev = self._inflight_players.get(player_url)
                if existing_ev is not None:
                    wait_event = existing_ev
                else:
                    leader_event = threading.Event()
                    self._inflight_players[player_url] = leader_event

            if wait_event is not None:
                _emit_thread_progress("resolving", 14.0, "Waiting for YouTube JS solver…")
                wait_event.wait(timeout=_INFLIGHT_WAIT_SECS)
                continue

            assert leader_event is not None
            try:
                _emit_thread_progress("resolving", 14.0, "Fetching YouTube JS player…")
                player_js = get_player_fn()
                _emit_thread_progress("resolving", 16.0, "Compiling YouTube JS solver…")
                with self._io_lock:
                    resp = self._send_and_recv_locked(
                        {
                            "cmd": "solve",
                            "player_url": player_url,
                            "player": player_js,
                            "requests": requests_payload,
                        },
                        node_path=node_path,
                        version_tuple=version_tuple,
                        jitless=jitless,
                        get_boot_fn=get_boot_fn,
                        timeout_secs=_COLD_TIMEOUT_SECS,
                    )
                if resp.get("type") == "result":
                    with self._state_lock:
                        self._known_players.add(player_url)
                        while len(self._known_players) > _MAX_CACHED_PLAYERS:
                            # Keep set bounded; Node handles exact LRU eviction.
                            self._known_players.pop()
                        self._cold_solves += 1
                return resp
            except Exception:
                if attempt > 0:
                    raise
            finally:
                with self._state_lock:
                    if self._inflight_players.get(player_url) is leader_event:
                        self._inflight_players.pop(player_url, None)
                leader_event.set()

        raise RuntimeError("persistent node worker failed after retry")


_GLOBAL_WORKER = PersistentNodeWorker()
_REGISTER_LOCK = threading.Lock()
_REGISTERED = False
_ATEXIT_REGISTERED = False


def get_persistent_worker() -> PersistentNodeWorker:
    return _GLOBAL_WORKER


def acquire_persistent_worker() -> None:
    global _ATEXIT_REGISTERED
    with _REGISTER_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(shutdown_persistent_worker)
            _ATEXIT_REGISTERED = True
    _GLOBAL_WORKER.acquire()


def release_persistent_worker() -> None:
    _GLOBAL_WORKER.release()


def shutdown_persistent_worker() -> None:
    _GLOBAL_WORKER.shutdown()


def register_persistent_node_jcp() -> bool:
    """Register mp3play's persistent Node.js JSC provider with yt-dlp (idempotent).

    Returns ``True`` when registered (or already registered), ``False`` when
    the installed ``yt_dlp`` version does not expose the JSC provider API.
    """
    global _REGISTERED
    if _REGISTERED:
        return True
    with _REGISTER_LOCK:
        if _REGISTERED:
            return True
        try:
            from yt_dlp.extractor.youtube.jsc._builtin.ejs import EJSBaseJCP
            from yt_dlp.extractor.youtube.jsc._registry import _jsc_providers
            from yt_dlp.extractor.youtube.jsc.provider import (
                JsChallengeProvider,
                JsChallengeProviderError,
                JsChallengeProviderRejectedRequest,
                JsChallengeProviderResponse,
                JsChallengeRequest,
                JsChallengeResponse,
                JsChallengeType,
                NChallengeOutput,
                SigChallengeOutput,
                register_preference,
                register_provider,
            )
            from yt_dlp.extractor.youtube.pot._provider import BuiltinIEContentProvider
        except Exception:
            return False

        class Mp3PlayNodeJCP(EJSBaseJCP, BuiltinIEContentProvider):
            PROVIDER_KEY = "Mp3PlayNode"
            PROVIDER_NAME = "mp3play-node"
            JS_RUNTIME_NAME = "node"

            def _build_boot_code(self) -> str:
                return (
                    f"{self._lib_script.code}\n"
                    "function require(name) {\n"
                    "  const result = (lib?.lib ?? lib)[name];\n"
                    "  if (!result) { throw `Missing library: ${name}`; }\n"
                    "  return result;\n"
                    "}\n"
                    'if (typeof structuredClone !== "function") {\n'
                    "  function structuredClone(x) { return JSON.parse(JSON.stringify(x)); }\n"
                    "}\n"
                    f"{self._core_script.code}\n"
                )

            def _real_bulk_solve(self, /, requests: list[JsChallengeRequest]):
                rt = self.runtime_info
                if not rt or not rt.path:
                    raise JsChallengeProviderRejectedRequest(
                        "Node.js runtime not available for persistent solver"
                    )

                grouped: dict[str, list[JsChallengeRequest]] = collections.defaultdict(list)
                for req in requests:
                    grouped[req.input.player_url].append(req)

                worker = _GLOBAL_WORKER
                jitless = self.ejs_setting("jitless", ["false"]) != ["false"]
                ver_tuple = tuple(getattr(rt, "version_tuple", ()) or ())
                boot_key = f"{self._SCRIPT_VERSION}:{getattr(self, 'is_dev', False)}"

                def _get_boot() -> str:
                    return worker.get_or_cache_boot_code(boot_key, self._build_boot_code)

                for player_url, grouped_requests in grouped.items():
                    json_requests = [
                        {
                            "type": req.type.value,
                            "challenges": list(req.input.challenges),
                        }
                        for req in grouped_requests
                    ]
                    video_id = next((req.video_id for req in grouped_requests), None)

                    try:
                        output = worker.solve(
                            player_url=player_url,
                            requests_payload=json_requests,
                            get_player_fn=lambda vid=video_id, purl=player_url: self._get_player(
                                vid, purl
                            ),
                            get_boot_fn=_get_boot,
                            node_path=str(rt.path),
                            version_tuple=ver_tuple,
                            jitless=jitless,
                        )
                    except Exception as exc:
                        # Reject so yt-dlp's director falls back cleanly to built-in NodeJCP.
                        raise JsChallengeProviderRejectedRequest(
                            f"persistent node solver failed: {exc}"
                        ) from exc

                    if output.get("type") == "error":
                        raise JsChallengeProviderError(
                            str(output.get("error") or "persistent node solver error")
                        )

                    raw_responses = output.get("responses") or []
                    for req, resp_data in zip(grouped_requests, raw_responses, strict=True):
                        if resp_data.get("type") == "error":
                            yield JsChallengeProviderResponse(
                                req,
                                None,
                                JsChallengeProviderError(str(resp_data.get("error") or "solve error")),
                            )
                        else:
                            yield JsChallengeProviderResponse(
                                req,
                                JsChallengeResponse(
                                    req.type,
                                    (
                                        NChallengeOutput(resp_data["data"])
                                        if req.type is JsChallengeType.N
                                        else SigChallengeOutput(resp_data["data"])
                                    ),
                                ),
                            )

        if Mp3PlayNodeJCP.PROVIDER_KEY not in _jsc_providers.value:
            register_provider(Mp3PlayNodeJCP)

            @register_preference(Mp3PlayNodeJCP)
            def _mp3play_node_preference(
                provider: JsChallengeProvider,
                requests: list[JsChallengeRequest],
            ) -> int:
                return 1000

        _REGISTERED = True
        return True
