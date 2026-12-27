/* mp3play Chrome extension — popup controller */

const hostPill = document.getElementById("host-pill");
const pageKindEl = document.getElementById("page-kind");
const pageCountEl = document.getElementById("page-count");
const pageTitleEl = document.getElementById("page-title");
const pageHintEl = document.getElementById("page-hint");
const progressBox = document.getElementById("progress-box");
const progressLabel = document.getElementById("progress-label");
const progressPct = document.getElementById("progress-pct");
const progressBar = document.getElementById("progress-bar");
const optNoDownload = document.getElementById("opt-no-download");
const btnSend = document.getElementById("btn-send");
const btnSave = document.getElementById("btn-save");
const btnCancel = document.getElementById("btn-cancel");
const statusBox = document.getElementById("status-box");
const setupBox = document.getElementById("setup-box");

let activeTabId = null;
let pageSupported = false;
let hostConnected = false;
let busy = false;

function setStatus(text, kind) {
  if (!text) {
    statusBox.classList.add("hidden");
    statusBox.textContent = "";
    statusBox.className = "status hidden";
    return;
  }
  statusBox.textContent = text;
  statusBox.className =
    "status " + (kind === "ok" ? "status-ok" : kind === "err" ? "status-err" : "");
}

function setProgress(visible, label, pct) {
  if (!visible) {
    progressBox.classList.add("hidden");
    return;
  }
  progressBox.classList.remove("hidden");
  progressLabel.textContent = label || "Reading tracks…";
  const clamped = Math.max(0, Math.min(100, Math.round(pct || 0)));
  progressPct.textContent = `${clamped}%`;
  progressBar.style.width = `${clamped}%`;
}

function refreshButtons() {
  btnSend.disabled = busy || !pageSupported;
  btnSave.disabled = busy || !pageSupported;
  if (busy) {
    btnCancel.classList.remove("hidden");
  } else {
    btnCancel.classList.add("hidden");
  }
}

async function getActiveTab() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  return tabs && tabs.length ? tabs[0] : null;
}

async function injectNetHook(tabId) {
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      world: "MAIN",
      files: ["net_hook.js"],
    });
  } catch (_) {
    // Best-effort; content.js still falls back cleanly to DOM scanning.
  }
}

async function ensureScriptsInjected(tabId) {
  await injectNetHook(tabId);
  await chrome.scripting.executeScript({
    target: { tabId },
    files: ["content.js"],
  });
}

async function sendTabMessageWithInject(tabId, message) {
  try {
    return await chrome.tabs.sendMessage(tabId, message);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    if (!/receiving end does not exist|could not establish connection/i.test(msg)) {
      throw err;
    }
    // Tab was already open before the extension was installed/reloaded; inject now.
    await ensureScriptsInjected(tabId);
    return await chrome.tabs.sendMessage(tabId, message);
  }
}

async function pingNativeHost() {
  try {
    const res = await chrome.runtime.sendMessage({ type: "mp3play_ping_host" });
    if (res && res.ok) {
      hostConnected = true;
      const term = res.terminal ? ` (${res.terminal})` : "";
      hostPill.textContent = `Host ready${term}`;
      hostPill.className = "pill pill-ok";
      setupBox.classList.add("hidden");
    } else {
      hostConnected = false;
      hostPill.textContent = "Host not installed";
      hostPill.className = "pill pill-warn";
      setupBox.classList.remove("hidden");
    }
  } catch (_) {
    hostConnected = false;
    hostPill.textContent = "Host unavailable";
    hostPill.className = "pill pill-warn";
    setupBox.classList.remove("hidden");
  }
}

async function inspectCurrentTab() {
  const tab = await getActiveTab();
  if (!tab || !tab.id || !tab.url) {
    pageSupported = false;
    pageKindEl.textContent = "INACTIVE";
    pageTitleEl.textContent = "No active tab";
    pageHintEl.textContent = "Open open.spotify.com in Chrome first.";
    refreshButtons();
    return;
  }

  activeTabId = tab.id;
  if (!/^https:\/\/open\.spotify\.com\//i.test(tab.url)) {
    pageSupported = false;
    pageKindEl.textContent = "NOT SPOTIFY";
    pageTitleEl.textContent = "Open a Spotify playlist or album";
    pageHintEl.textContent = "Navigate to open.spotify.com/playlist/..., /album/..., or Liked Songs.";
    refreshButtons();
    return;
  }

  try {
    let res = await sendTabMessageWithInject(tab.id, { type: "mp3play_get_page_info" });
    if (res && res.ok && res.info && !res.info.hasNetHook) {
      await injectNetHook(tab.id);
      res = await sendTabMessageWithInject(tab.id, { type: "mp3play_get_page_info" });
    }
    if (res && res.ok && res.info) {
      const info = res.info;
      pageSupported = Boolean(info.isSupported);
      const kindLabels = {
        playlist: "PLAYLIST",
        album: "ALBUM",
        liked: "LIKED SONGS",
        track: "TRACK",
        other: "SPOTIFY",
      };
      pageKindEl.textContent = kindLabels[info.kind] || "SPOTIFY";
      pageTitleEl.textContent = info.playlistName || "Spotify";
      pageCountEl.textContent =
        info.estimatedTotal > 0 ? `${info.estimatedTotal} track(s)` : "";
      pageHintEl.textContent = !pageSupported
        ? "Open a playlist, album, Liked Songs, or track page."
        : info.netReady
          ? "Instant network mode ready (no scrolling needed)."
          : "Reads all tracks via network / tab (no 100-song cap).";
    } else {
      pageSupported = false;
      pageTitleEl.textContent = "Could not inspect Spotify tab";
      pageHintEl.textContent = "Reload the Spotify tab and try again.";
    }
  } catch (err) {
    pageSupported = false;
    pageTitleEl.textContent = "Spotify tab not ready";
    pageHintEl.textContent = err && err.message ? err.message : String(err);
  }
  refreshButtons();
}

function downloadJsonFile(scanResult) {
  const envelope = {
    format: "mp3play-tracklist",
    version: 1,
    playlist_name: scanResult.playlistName || "Spotify Playlist",
    source_url: scanResult.sourceUrl || "",
    exported_at: new Date().toISOString(),
    tracks: scanResult.tracks,
  };
  const slug = (scanResult.playlistName || "playlist")
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48) || "playlist";
  const blob = new Blob([JSON.stringify(envelope, null, 2) + "\n"], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${slug}.mp3play.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

async function runImport(mode) {
  if (busy || !activeTabId || !pageSupported) return;
  busy = true;
  setStatus("", "");
  setProgress(true, "Scanning Spotify playlist…", 2);
  refreshButtons();

  try {
    const scanRes = await sendTabMessageWithInject(activeTabId, {
      type: "mp3play_scan_tracks",
    });

    if (!scanRes || !scanRes.ok) {
      setProgress(false);
      setStatus(
        (scanRes && scanRes.error) || "Failed to read tracks from Spotify tab.",
        scanRes && scanRes.cancelled ? "" : "err"
      );
      return;
    }

    const count = Array.isArray(scanRes.tracks) ? scanRes.tracks.length : 0;
    const skippedNote =
      scanRes.skippedCount > 0 ? ` (${scanRes.skippedCount} unavailable skipped)` : "";
    setProgress(true, `Read ${count} track(s)`, 100);

    if (mode === "save") {
      downloadJsonFile(scanRes);
      setStatus(
        `Saved ${count} track(s)${skippedNote}. Run: mp3play --tui-import <downloaded-file.mp3play.json>`,
        "ok"
      );
      return;
    }

    setProgress(true, `Launching mp3play TUI (${count} tracks)…`, 100);
    const nativeRes = await chrome.runtime.sendMessage({
      type: "mp3play_send_native",
      payload: {
        format: "mp3play-tracklist",
        version: 1,
        playlist_name: scanRes.playlistName || "Spotify Playlist",
        source_url: scanRes.sourceUrl || "",
        tracks: scanRes.tracks,
        launch_mode: "tui",
        no_download: Boolean(optNoDownload.checked),
      },
    });

    if (nativeRes && nativeRes.ok) {
      const term = nativeRes.terminal ? ` in ${nativeRes.terminal}` : "";
      setStatus(
        `Opened mp3play TUI${term} with ${nativeRes.count} track(s)${skippedNote}!`,
        "ok"
      );
    } else {
      if (nativeRes && nativeRes.hostMissing) {
        setupBox.classList.remove("hidden");
      }
      setStatus(
        (nativeRes && nativeRes.error) ||
          "Could not launch mp3play via Native Messaging.",
        "err"
      );
    }
  } catch (err) {
    setProgress(false);
    setStatus(err && err.message ? err.message : String(err), "err");
  } finally {
    busy = false;
    refreshButtons();
  }
}

chrome.runtime.onMessage.addListener((message) => {
  if (!message || message.type !== "mp3play_scan_progress") return;
  const { collected, expected, percent, stage } = message;
  const label =
    stage === "network"
      ? expected > 0
        ? `Fetching via network: ${collected} / ${expected}`
        : `Fetching via network: ${collected}…`
      : stage === "recovering"
        ? `Checking missing rows (${collected}${expected ? ` / ${expected}` : ""})…`
        : expected > 0
          ? `Reading tracks (UI): ${collected} / ${expected}`
          : `Reading tracks (UI): ${collected}…`;
  setProgress(true, label, percent);
});

btnSend.addEventListener("click", () => runImport("native"));
btnSave.addEventListener("click", () => runImport("save"));
btnCancel.addEventListener("click", async () => {
  if (!activeTabId) return;
  try {
    await chrome.tabs.sendMessage(activeTabId, { type: "mp3play_cancel_scan" });
  } catch (_) {
    // Ignore
  }
});

Promise.all([pingNativeHost(), inspectCurrentTab()]);
