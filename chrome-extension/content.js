/* mp3play Chrome extension — Spotify Web Player network-first + DOM-fallback tracklist extractor */
(() => {
  if (window.__mp3playContentLoaded) {
    return;
  }
  window.__mp3playContentLoaded = true;

  const CHANNEL = "mp3play_v1";
  let activeAbort = { cancelled: false };
  let activeNetRequestId = null;
  let reqSeq = 0;

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function nextReqId() {
    reqSeq += 1;
    return `mp3play_${Date.now()}_${reqSeq}`;
  }

  function parseDurationMs(raw) {
    if (!raw) return 0;
    const text = String(raw).trim();
    const m = text.match(/^(\d{1,2}):(\d{2})(?::(\d{2}))?$/);
    if (!m) return 0;
    if (m[3] !== undefined) {
      const h = parseInt(m[1], 10);
      const min = parseInt(m[2], 10);
      const sec = parseInt(m[3], 10);
      return ((h * 60 + min) * 60 + sec) * 1000;
    }
    const min = parseInt(m[1], 10);
    const sec = parseInt(m[2], 10);
    return (min * 60 + sec) * 1000;
  }

  function upgradeCoverUrl(url) {
    if (!url || typeof url !== "string") return "";
    const trimmed = url.trim();
    if (!trimmed.startsWith("http")) return "";
    return trimmed.replace("ab67616d00004851", "ab67616d0000b273");
  }

  function getPageKind(pathname) {
    const clean = (pathname || "").replace(/^\/intl-[a-z]{2}(?:-[a-z]{2})?\//i, "/");
    if (/^\/(?:user\/[^/]+\/)?playlist\/[A-Za-z0-9]+/i.test(clean)) return "playlist";
    if (/^\/album\/[A-Za-z0-9]+/i.test(clean)) return "album";
    if (/^\/collection\/tracks\/?$/i.test(clean)) return "liked";
    if (/^\/track\/[A-Za-z0-9]+/i.test(clean)) return "track";
    return "other";
  }

  function getEntityKey(pathname) {
    const clean = (pathname || "").replace(/^\/intl-[a-z]{2}(?:-[a-z]{2})?\//i, "/");
    let m = clean.match(/^\/(?:user\/[^/]+\/)?playlist\/([A-Za-z0-9]+)/i);
    if (m) return `spotify:playlist:${m[1]}`;
    m = clean.match(/^\/album\/([A-Za-z0-9]+)/i);
    if (m) return `spotify:album:${m[1]}`;
    if (/^\/collection\/tracks\/?$/i.test(clean)) return "liked";
    m = clean.match(/^\/track\/([A-Za-z0-9]+)/i);
    if (m) return `spotify:track:${m[1]}`;
    return "";
  }

  function getEntityTitle(kind) {
    const selectors = [
      '[data-testid="entityTitle"] h1',
      '[data-testid="entityTitle"]',
      "main h1",
      "h1",
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el && el.textContent && el.textContent.trim()) {
        return el.textContent.trim();
      }
    }
    const docTitle = (document.title || "")
      .replace(/\s*\|\s*Spotify\s*$/i, "")
      .replace(/\s*-\s*playlist by .*$/i, "")
      .trim();
    if (docTitle) return docTitle;
    if (kind === "liked") return "Liked Songs";
    return "Spotify Playlist";
  }

  function getPageCoverUrl() {
    const selectors = [
      '[data-testid="entityImage"] img[src]',
      'main [data-testid="playlist-image"] img[src]',
      'main section img[src*="i.scdn.co"]',
      'main img[src*="i.scdn.co"]',
    ];
    for (const sel of selectors) {
      const img = document.querySelector(sel);
      if (img && img.src) {
        const up = upgradeCoverUrl(img.src);
        if (up) return up;
      }
    }
    return "";
  }

  function findTracklistGrid() {
    const selectors = [
      '[data-testid="playlist-tracklist"] [role="grid"]',
      '[data-testid="track-list"] [role="grid"]',
      'main [role="grid"][aria-rowcount]',
      '[role="grid"][aria-rowcount]',
      'main [role="grid"]',
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el) return el;
    }
    return null;
  }

  function gridHasHeader(grid) {
    if (!grid) return false;
    return Boolean(
      grid.querySelector('[role="row"][aria-rowindex="1"] [role="columnheader"]') ||
        grid.querySelector('[role="columnheader"]')
    );
  }

  function estimateTotalTracks(kind, grid) {
    if (kind === "track") return 1;
    if (grid) {
      const rawCount = parseInt(grid.getAttribute("aria-rowcount") || "", 10);
      if (Number.isFinite(rawCount) && rawCount > 0) {
        return Math.max(0, rawCount - (gridHasHeader(grid) ? 1 : 0));
      }
    }
    const main = document.querySelector("main") || document.body;
    if (main) {
      const text = (main.innerText || "").slice(0, 2500);
      const m = text.match(/(\d[\d,.\s]*)\s+(?:songs?|tracks?)\b/i);
      if (m) {
        const n = parseInt(m[1].replace(/[^\d]/g, ""), 10);
        if (Number.isFinite(n) && n > 0) return n;
      }
    }
    return 0;
  }

  // ---- MAIN-world net_hook.js RPC bridge ----

  function queryNetStatus(entityKey, kind, timeoutMs = 180) {
    return new Promise((resolve) => {
      const requestId = nextReqId();
      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        window.removeEventListener("message", onMessage);
        resolve(val);
      };
      const onMessage = (event) => {
        if (event.source !== window) return;
        const msg = event.data;
        if (
          !msg ||
          msg.channel !== CHANNEL ||
          msg.dir !== "from_net" ||
          msg.requestId !== requestId ||
          msg.type !== "mp3play_net_status_result"
        ) {
          return;
        }
        finish(msg);
      };
      window.addEventListener("message", onMessage);
      const timer = setTimeout(() => finish({ ok: false, hasNetHook: false }), timeoutMs);
      try {
        window.postMessage(
          {
            channel: CHANNEL,
            dir: "to_net",
            type: "mp3play_net_status",
            requestId,
            entityKey,
            kind,
          },
          "*"
        );
      } catch (_) {
        finish({ ok: false, hasNetHook: false });
      }
    });
  }

  function cancelNetFetch(targetRequestId) {
    if (!targetRequestId) return;
    try {
      window.postMessage(
        {
          channel: CHANNEL,
          dir: "to_net",
          type: "mp3play_net_cancel",
          targetRequestId,
        },
        "*"
      );
    } catch (_) {
      // Ignore
    }
  }

  function fetchAllViaNetHook(entityKey, kind, token, timeoutMs = 120000) {
    return new Promise((resolve) => {
      const requestId = nextReqId();
      activeNetRequestId = requestId;
      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        if (activeNetRequestId === requestId) activeNetRequestId = null;
        clearTimeout(timer);
        window.removeEventListener("message", onMessage);
        resolve(val);
      };
      const onMessage = (event) => {
        if (event.source !== window) return;
        const msg = event.data;
        if (!msg || msg.channel !== CHANNEL || msg.dir !== "from_net" || msg.requestId !== requestId) {
          return;
        }
        if (msg.type === "mp3play_net_progress") {
          sendProgress(msg.collected || 0, msg.expected || 0, "network");
          return;
        }
        if (msg.type === "mp3play_net_result") {
          finish(msg);
        }
      };
      window.addEventListener("message", onMessage);
      const timer = setTimeout(
        () => finish({ ok: false, reason: "timeout" }),
        timeoutMs
      );
      if (token.cancelled) {
        cancelNetFetch(requestId);
        finish({ ok: false, cancelled: true, reason: "cancelled" });
        return;
      }
      try {
        window.postMessage(
          {
            channel: CHANNEL,
            dir: "to_net",
            type: "mp3play_net_fetch_all",
            requestId,
            entityKey,
            kind,
          },
          "*"
        );
      } catch (_) {
        finish({ ok: false, reason: "post_failed" });
      }
    });
  }

  function detectPage() {
    const url = window.location.href;
    const kind = getPageKind(window.location.pathname);
    const entityKey = getEntityKey(window.location.pathname);
    const grid = findTracklistGrid();
    const playlistName = getEntityTitle(kind);
    const estimatedTotal = estimateTotalTracks(kind, grid);
    return {
      url,
      kind,
      entityKey,
      playlistName,
      estimatedTotal,
      isSupported: kind !== "other",
      hasGrid: Boolean(grid),
      hasNetHook: false,
      netReady: false,
      netTotalCount: 0,
    };
  }

  async function detectPageAsync() {
    const info = detectPage();
    if (!info.isSupported) return info;
    const netStatus = await queryNetStatus(info.entityKey, info.kind, 180);
    if (netStatus && netStatus.hasNetHook) {
      info.hasNetHook = true;
      info.netReady = Boolean(
        netStatus.isComplete || (netStatus.hasTemplate && netStatus.hasHeaders)
      );
      info.netTotalCount = netStatus.totalCount || 0;
      if (netStatus.playlistName && (!info.playlistName || info.playlistName === "Spotify Playlist")) {
        info.playlistName = netStatus.playlistName;
      }
      if (netStatus.totalCount > 0 && info.estimatedTotal === 0) {
        info.estimatedTotal = netStatus.totalCount;
      }
    }
    return info;
  }

  function findScrollContainer(grid) {
    let el = grid ? grid.parentElement : null;
    while (el && el !== document.body && el !== document.documentElement) {
      const style = window.getComputedStyle(el);
      const oy = style.overflowY;
      if (
        (oy === "auto" || oy === "scroll" || oy === "overlay") &&
        el.scrollHeight > el.clientHeight + 20
      ) {
        return el;
      }
      el = el.parentElement;
    }
    el = grid ? grid.parentElement : null;
    while (el && el !== document.body && el !== document.documentElement) {
      if (
        el.hasAttribute("data-overlayscrollbars-viewport") ||
        el.classList.contains("main-view-container__scroll-node")
      ) {
        return el;
      }
      el = el.parentElement;
    }
    return document.scrollingElement || document.documentElement;
  }

  function extractArtistsFromRow(inner, titleEl) {
    const artistLinks = inner.querySelectorAll('a[href*="/artist/"]');
    const seen = new Set();
    const artists = [];
    for (const a of artistLinks) {
      const txt = (a.textContent || "").trim();
      if (txt && !seen.has(txt)) {
        seen.add(txt);
        artists.push(txt);
      }
    }
    if (artists.length > 0) return artists;

    const titleCell =
      inner.querySelector('[aria-colindex="2"]') ||
      (titleEl ? titleEl.parentElement : null);
    if (titleCell) {
      const titleText = titleEl ? (titleEl.textContent || "").trim() : "";
      const candidates = titleCell.querySelectorAll("span, a");
      for (const node of candidates) {
        if (titleEl && (node === titleEl || titleEl.contains(node) || node.contains(titleEl))) {
          continue;
        }
        const txt = (node.textContent || "").trim();
        if (!txt || txt === titleText || txt === "E" || /^explicit$/i.test(txt)) {
          continue;
        }
        if (node.querySelector("span, a")) continue;
        const parts = txt
          .split(",")
          .map((p) => p.trim())
          .filter(Boolean);
        if (parts.length > 0) return parts;
      }
    }
    return [];
  }

  function extractDurationFromRow(inner) {
    const cells = inner.querySelectorAll('[role="gridcell"]');
    for (let i = cells.length - 1; i >= 0; i--) {
      const raw = (cells[i].textContent || "").trim();
      const m = raw.match(/(\d{1,2}:\d{2}(?::\d{2})?)/);
      if (m) {
        const ms = parseDurationMs(m[1]);
        if (ms > 0) return ms;
      }
    }
    const allText = (inner.textContent || "").trim();
    const m = allText.match(/\b(\d{1,2}:\d{2}(?::\d{2})?)\b/);
    return m ? parseDurationMs(m[1]) : 0;
  }

  function extractRow(rowEl, context) {
    if (!rowEl) return { status: "skip", rowIndex: -1 };
    const rawIdx = parseInt(rowEl.getAttribute("aria-rowindex") || "", 10);
    const rowIndex = Number.isFinite(rawIdx) ? rawIdx : -1;

    if (rowEl.querySelector('[role="columnheader"]')) {
      return { status: "skip", rowIndex };
    }
    const inner = rowEl.querySelector('[data-testid="tracklist-row"]') || rowEl;

    // Skip podcast episodes / show items cleanly so they never stall as skeletons
    if (inner.querySelector('a[href*="/episode/"], a[href*="/show/"]')) {
      return { status: "skip", rowIndex };
    }

    const trackLink =
      inner.querySelector('a[data-testid="internal-track-link"]') ||
      inner.querySelector('a[href*="/track/"]');

    let spotifyId = "";
    if (trackLink) {
      const href = trackLink.getAttribute("href") || "";
      const m = href.match(/\/track\/([A-Za-z0-9]+)/i);
      if (m) spotifyId = m[1];
    }

    let titleEl = trackLink;
    let title = trackLink ? (trackLink.textContent || "").trim() : "";
    if (!title) {
      const col2 = inner.querySelector('[aria-colindex="2"]');
      if (col2) {
        const titleCandidate = col2.querySelector('[dir="auto"]');
        if (titleCandidate && !titleCandidate.closest('a[href*="/artist/"]')) {
          titleEl = titleCandidate;
          title = (titleCandidate.textContent || "").trim();
        }
      }
    }

    const durationMs = extractDurationFromRow(inner);

    if (!title) {
      const text = (inner.textContent || "").trim();
      if (/^disc\s+\d+$/i.test(text)) {
        return { status: "skip", rowIndex };
      }
      const isLoadingSkeleton =
        !text ||
        rowEl.getAttribute("aria-busy") === "true" ||
        Boolean(inner.querySelector('[aria-busy="true"]'));
      if (isLoadingSkeleton) {
        return { status: "skeleton", rowIndex };
      }
      // Non-empty non-track row (e.g., unavailable/restricted notice) -> skip
      return { status: "skip", rowIndex };
    }

    const artists = extractArtistsFromRow(inner, titleEl);
    const albumLink = inner.querySelector('a[href*="/album/"]');
    const album = albumLink
      ? (albumLink.textContent || "").trim()
      : context.kind === "album"
        ? context.playlistName
        : "";

    const img = inner.querySelector("img[src]");
    const coverUrl =
      (img && img.src ? upgradeCoverUrl(img.src) : "") ||
      (context.kind === "album" ? context.defaultCoverUrl : "");

    return {
      status: "track",
      rowIndex,
      track: {
        spotify_id: spotifyId,
        title,
        artists,
        album,
        duration_ms: durationMs,
        isrc: "",
        cover_url: coverUrl,
      },
    };
  }

  function extractSingleTrackPage(info) {
    const m = window.location.pathname.match(/\/track\/([A-Za-z0-9]+)/i);
    const spotifyId = m ? m[1] : "";
    const title = info.playlistName;
    const artistLinks = document.querySelectorAll('main a[href*="/artist/"]');
    const seen = new Set();
    const artists = [];
    for (const a of artistLinks) {
      const txt = (a.textContent || "").trim();
      if (txt && !seen.has(txt)) {
        seen.add(txt);
        artists.push(txt);
      }
    }
    const albumLink = document.querySelector('main a[href*="/album/"]');
    const album = albumLink ? (albumLink.textContent || "").trim() : "";
    const coverUrl = getPageCoverUrl();
    const mainText = (document.querySelector("main")?.innerText || "").slice(0, 1500);
    const dm = mainText.match(/\b(\d{1,2}:\d{2}(?::\d{2})?)\b/);
    const durationMs = dm ? parseDurationMs(dm[1]) : 0;

    return {
      ok: true,
      source: "dom",
      playlistName: title,
      sourceUrl: window.location.href,
      kind: "track",
      expectedTotal: 1,
      skippedCount: 0,
      tracks: title
        ? [
            {
              spotify_id: spotifyId,
              title,
              artists,
              album,
              duration_ms: durationMs,
              isrc: "",
              cover_url: coverUrl,
            },
          ]
        : [],
    };
  }

  function sendProgress(collected, expected, stage) {
    const pct =
      expected > 0
        ? Math.min(99, Math.round((collected / expected) * 100))
        : 0;
    try {
      chrome.runtime.sendMessage(
        {
          type: "mp3play_scan_progress",
          collected,
          expected,
          percent: pct,
          stage: stage || "scanning",
        },
        () => {
          void chrome.runtime.lastError;
        }
      );
    } catch (_) {
      // Popup may have closed; ignore.
    }
  }

  function waitForMutationOrTimeout(target, timeoutMs) {
    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        observer.disconnect();
        resolve();
      };
      const observer = new MutationObserver(() => {
        setTimeout(finish, 45);
      });
      try {
        observer.observe(target, { childList: true, subtree: true });
      } catch (_) {
        resolve();
        return;
      }
      const timer = setTimeout(finish, timeoutMs);
    });
  }

  function collectVisibleRows(grid, context, collected) {
    const rows = grid.querySelectorAll('[role="row"][aria-rowindex]');
    const rowList =
      rows.length > 0 ? rows : grid.querySelectorAll('[data-testid="tracklist-row"]');
    let added = 0;
    let skeletonCount = 0;
    let minVisibleIdx = Infinity;
    let maxVisibleIdx = -1;

    for (const rowEl of rowList) {
      const res = extractRow(rowEl, context);
      if (res.rowIndex > 0) {
        if (res.rowIndex < minVisibleIdx) minVisibleIdx = res.rowIndex;
        if (res.rowIndex > maxVisibleIdx) maxVisibleIdx = res.rowIndex;
      }
      if (res.status === "skip") continue;
      if (res.status === "skeleton") {
        skeletonCount += 1;
        continue;
      }
      const key =
        res.rowIndex > 0
          ? res.rowIndex
          : -(collected.size + 1);
      if (!collected.has(key)) {
        collected.set(key, res.track);
        added += 1;
      } else {
        const prev = collected.get(key);
        if (
          (!prev.artists.length && res.track.artists.length) ||
          (!prev.cover_url && res.track.cover_url) ||
          (!prev.duration_ms && res.track.duration_ms)
        ) {
          collected.set(key, res.track);
        }
      }
    }
    return { added, skeletonCount, minVisibleIdx, maxVisibleIdx };
  }

  async function tryTriggerNetworkCapture(entityKey, kind, grid, token) {
    if (!grid) return false;
    const scroller = findScrollContainer(grid);
    if (!scroller || scroller.scrollHeight <= scroller.clientHeight + 20) {
      return false;
    }
    const origScrollTop = scroller.scrollTop;
    const viewportH = Math.max(300, scroller.clientHeight || window.innerHeight || 600);
    const step = Math.max(500, Math.floor(viewportH * 1.4));

    try {
      for (let i = 1; i <= 3; i++) {
        if (token.cancelled) return false;
        const maxTop = Math.max(0, scroller.scrollHeight - viewportH);
        const target = Math.min(maxTop, origScrollTop + step * i);
        scroller.scrollTop = target;
        await sleep(350);
        if (token.cancelled) return false;
        const st = await queryNetStatus(entityKey, kind, 180);
        if (st && st.hasNetHook && (st.isComplete || (st.hasTemplate && st.hasHeaders))) {
          return true;
        }
        if (target >= maxTop - 10) break;
      }
      return false;
    } finally {
      scroller.scrollTop = origScrollTop;
    }
  }

  async function scanAllTracks() {
    activeAbort.cancelled = true;
    const token = { cancelled: false };
    activeAbort = token;

    const info = await detectPageAsync();
    if (!info.isSupported) {
      return {
        ok: false,
        error: "Open a Spotify playlist, album, Liked Songs, or track page first.",
      };
    }

    const entityKey = info.entityKey;

    // Single track page: try network cache first (exact ms & 640px art), else instant DOM
    if (info.kind === "track") {
      if (info.hasNetHook && entityKey) {
        const netSingle = await fetchAllViaNetHook(entityKey, "track", token, 2000);
        if (netSingle && netSingle.ok && Array.isArray(netSingle.tracks) && netSingle.tracks.length > 0) {
          sendProgress(1, 1, "done");
          return {
            ok: true,
            source: netSingle.source || "network",
            playlistName: netSingle.playlistName || info.playlistName,
            sourceUrl: window.location.href,
            kind: "track",
            expectedTotal: 1,
            totalCount: 1,
            skippedCount: 0,
            tracks: netSingle.tracks,
          };
        }
      }
      return extractSingleTrackPage(info);
    }

    // ---- TIER 1: Pure Network Pagination (zero scrolling) ----
    if (info.hasNetHook && entityKey) {
      sendProgress(0, info.netTotalCount || info.estimatedTotal || 0, "network");
      const netRes = await fetchAllViaNetHook(entityKey, info.kind, token);
      if (token.cancelled || (netRes && netRes.cancelled)) {
        return { ok: false, cancelled: true, error: "Scan cancelled." };
      }
      if (netRes && netRes.ok && Array.isArray(netRes.tracks) && netRes.tracks.length > 0) {
        sendProgress(netRes.tracks.length, netRes.tracks.length, "done");
        return {
          ok: true,
          source: netRes.source || "network",
          playlistName: netRes.playlistName || info.playlistName,
          sourceUrl: window.location.href,
          kind: info.kind,
          expectedTotal: netRes.tracks.length,
          totalCount: netRes.totalCount || netRes.tracks.length,
          skippedCount: netRes.skippedCount || 0,
          tracks: netRes.tracks,
        };
      }

      // ---- TIER 2: Smart Trigger (already-open tab before extension reloaded) ----
      if (netRes && netRes.reason === "no_template") {
        const grid = findTracklistGrid();
        const triggered = await tryTriggerNetworkCapture(entityKey, info.kind, grid, token);
        if (token.cancelled) {
          return { ok: false, cancelled: true, error: "Scan cancelled." };
        }
        if (triggered) {
          const retryRes = await fetchAllViaNetHook(entityKey, info.kind, token);
          if (token.cancelled || (retryRes && retryRes.cancelled)) {
            return { ok: false, cancelled: true, error: "Scan cancelled." };
          }
          if (retryRes && retryRes.ok && Array.isArray(retryRes.tracks) && retryRes.tracks.length > 0) {
            sendProgress(retryRes.tracks.length, retryRes.tracks.length, "done");
            return {
              ok: true,
              source: retryRes.source || "network",
              playlistName: retryRes.playlistName || info.playlistName,
              sourceUrl: window.location.href,
              kind: info.kind,
              expectedTotal: retryRes.tracks.length,
              totalCount: retryRes.totalCount || retryRes.tracks.length,
              skippedCount: retryRes.skippedCount || 0,
              tracks: retryRes.tracks,
            };
          }
        }
      }
    }

    // ---- TIER 3: Fixed DOM Scanner Fallback ----
    const grid = findTracklistGrid();
    if (!grid) {
      return {
        ok: false,
        error: "Could not find the Spotify tracklist on this page. Wait for the playlist to finish loading and try again.",
      };
    }

    const scroller = findScrollContainer(grid);
    const origScrollTop = scroller.scrollTop;
    const context = {
      kind: info.kind,
      playlistName: info.playlistName,
      defaultCoverUrl: getPageCoverUrl(),
    };

    const collected = new Map();
    let expected = info.estimatedTotal;
    const hasHeader = gridHasHeader(grid);
    let maxSeenRowIndex = -1;

    const refreshExpected = () => {
      const latest = estimateTotalTracks(info.kind, grid);
      if (latest > expected) expected = latest;
    };

    try {
      scroller.scrollTop = 0;
      await sleep(140);
      if (token.cancelled) return { ok: false, cancelled: true, error: "Scan cancelled." };

      const initRes = collectVisibleRows(grid, context, collected);
      if (initRes.maxVisibleIdx > maxSeenRowIndex) maxSeenRowIndex = initRes.maxVisibleIdx;
      refreshExpected();
      sendProgress(collected.size, expected, "scanning");

      let stallCycles = 0;
      let snappedToBottom = false;
      const maxLoops = 2500;

      for (let loop = 0; loop < maxLoops; loop++) {
        if (token.cancelled) {
          return { ok: false, cancelled: true, error: "Scan cancelled." };
        }

        const prevSize = collected.size;
        const prevScrollTop = scroller.scrollTop;
        const prevScrollHeight = scroller.scrollHeight;
        const viewportH = Math.max(300, scroller.clientHeight || window.innerHeight || 600);
        const step = Math.max(220, Math.floor(viewportH * 0.55));

        const maxScrollTop = Math.max(0, scroller.scrollHeight - viewportH);
        const nextTop = Math.min(maxScrollTop, prevScrollTop + step);
        let atBottom = prevScrollTop >= maxScrollTop - 12;

        // Ensure we explicitly snap to the very bottom pixel at least once
        if (atBottom && !snappedToBottom && prevScrollTop < maxScrollTop) {
          scroller.scrollTop = scroller.scrollHeight;
          snappedToBottom = true;
          await waitForMutationOrTimeout(grid, 160);
          await sleep(45);
        } else if (!atBottom) {
          snappedToBottom = false;
          scroller.scrollTop = nextTop;
          await waitForMutationOrTimeout(grid, 130);
          await sleep(45);
        } else {
          await waitForMutationOrTimeout(grid, 200);
        }

        if (token.cancelled) {
          return { ok: false, cancelled: true, error: "Scan cancelled." };
        }

        let scanRes = collectVisibleRows(grid, context, collected);
        if (scanRes.maxVisibleIdx > maxSeenRowIndex) maxSeenRowIndex = scanRes.maxVisibleIdx;

        let hydrateTries = 0;
        while (scanRes.skeletonCount > 0 && hydrateTries < 3 && !token.cancelled) {
          hydrateTries += 1;
          await sleep(100);
          scanRes = collectVisibleRows(grid, context, collected);
          if (scanRes.maxVisibleIdx > maxSeenRowIndex) maxSeenRowIndex = scanRes.maxVisibleIdx;
        }

        refreshExpected();
        if (collected.size !== prevSize || loop % 3 === 0) {
          sendProgress(collected.size, expected, "scanning");
        }

        const grewCount = collected.size > prevSize;
        const grewHeight = scroller.scrollHeight > prevScrollHeight + 10;
        const movedScroll = Math.abs(scroller.scrollTop - prevScrollTop) > 4;

        if (expected > 0 && collected.size >= expected) {
          break;
        }

        if (grewCount || grewHeight || (!atBottom && movedScroll)) {
          stallCycles = 0;
        } else {
          stallCycles += 1;
          const expectedLastRowIndex = expected > 0 ? expected + (hasHeader ? 1 : 0) : 0;
          const reachedFinalRow =
            atBottom &&
            expectedLastRowIndex > 0 &&
            maxSeenRowIndex >= expectedLastRowIndex &&
            scanRes.skeletonCount === 0;

          if (reachedFinalRow && stallCycles >= 2) {
            break;
          }

          const needMore = expected > 0 && collected.size < expected;
          const maxStalls = needMore ? 6 : 3;
          if (stallCycles >= maxStalls) {
            break;
          }

          // At most two gentle nudges to wake up lazy-loading chunks
          if (needMore && (stallCycles === 2 || stallCycles === 4)) {
            scroller.scrollTop = Math.max(0, scroller.scrollTop - 80);
            await sleep(80);
            scroller.scrollTop = scroller.scrollHeight;
            await sleep(150);
          }
        }
      }

      // Fast targeted recovery pass (capped at 5 jumps so RestrictedContent gaps don't stall)
      if (!token.cancelled && collected.size > 0) {
        const numericKeys = Array.from(collected.keys())
          .filter((k) => k > 0)
          .sort((a, b) => a - b);
        if (numericKeys.length >= 2) {
          const minK = numericKeys[0];
          const maxK = numericKeys[numericKeys.length - 1];
          const keySet = new Set(numericKeys);
          const missing = [];
          for (let k = minK; k <= maxK; k++) {
            if (!keySet.has(k)) missing.push(k);
          }
          if (missing.length > 0 && missing.length <= 25) {
            sendProgress(collected.size, expected, "recovering");
            const totalHeight = Math.max(1, scroller.scrollHeight);
            const span = Math.max(1, maxK - minK + 1);
            let lastTarget = -9999;
            for (const missIdx of missing.slice(0, 5)) {
              if (token.cancelled) break;
              const ratio = (missIdx - minK) / span;
              const targetY = Math.max(0, Math.floor(ratio * totalHeight) - 180);
              if (Math.abs(targetY - lastTarget) < 120) continue;
              lastTarget = targetY;
              scroller.scrollTop = targetY;
              await waitForMutationOrTimeout(grid, 120);
              await sleep(60);
              collectVisibleRows(grid, context, collected);
            }
          }
        }
      }
    } finally {
      scroller.scrollTop = origScrollTop;
    }

    if (token.cancelled) {
      return { ok: false, cancelled: true, error: "Scan cancelled." };
    }

    const ordered = Array.from(collected.entries())
      .sort((a, b) => {
        if (a[0] > 0 && b[0] > 0) return a[0] - b[0];
        if (a[0] > 0) return -1;
        if (b[0] > 0) return 1;
        return b[0] - a[0];
      })
      .map(([, tr]) => tr);

    if (ordered.length === 0) {
      return {
        ok: false,
        error: "No playable tracks were detected on this Spotify page.",
      };
    }

    sendProgress(ordered.length, Math.max(expected, ordered.length), "done");
    return {
      ok: true,
      source: "dom",
      playlistName: info.playlistName,
      sourceUrl: window.location.href,
      kind: info.kind,
      expectedTotal: ordered.length,
      totalCount: Math.max(expected, ordered.length),
      skippedCount: expected > ordered.length ? expected - ordered.length : 0,
      tracks: ordered,
    };
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (!message || typeof message !== "object") return false;
    if (message.type === "mp3play_get_page_info") {
      detectPageAsync()
        .then((info) => sendResponse({ ok: true, info }))
        .catch(() => sendResponse({ ok: true, info: detectPage() }));
      return true;
    }
    if (message.type === "mp3play_cancel_scan") {
      activeAbort.cancelled = true;
      cancelNetFetch(activeNetRequestId);
      sendResponse({ ok: true });
      return false;
    }
    if (message.type === "mp3play_scan_tracks") {
      scanAllTracks()
        .then((result) => sendResponse(result))
        .catch((err) =>
          sendResponse({
            ok: false,
            error: err && err.message ? err.message : String(err),
          })
        );
      return true;
    }
    return false;
  });
})();
