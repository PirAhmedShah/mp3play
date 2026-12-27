/* mp3play Chrome extension — MAIN-world Spotify Pathfinder v2 network tap & paginator */
(() => {
  const PATHFINDER_RE = /^https:\/\/api-partner\.spotify\.com\/pathfinder\/v\d+\/query/i;
  const CHANNEL = "mp3play_v1";
  const ALLOWED_HEADERS = new Set([
    "authorization",
    "client-token",
    "app-platform",
    "spotify-app-version",
    "accept",
    "accept-language",
    "content-type",
  ]);

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function extractEntityKeyFromPath(pathname) {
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

  function upgradeCoverUrl(url) {
    if (!url || typeof url !== "string") return "";
    const trimmed = url.trim();
    if (!trimmed.startsWith("http")) return "";
    return trimmed.replace("ab67616d00004851", "ab67616d0000b273");
  }

  function pickBestCoverUrl(sources) {
    if (!Array.isArray(sources) || sources.length === 0) return "";
    let bestUrl = "";
    let bestWidth = -1;
    let firstHttp = "";
    for (const s of sources) {
      if (!s || typeof s.url !== "string") continue;
      const u = s.url.trim();
      if (!u.startsWith("http")) continue;
      if (!firstHttp) firstHttp = u;
      const w = Number(s.width || s.maxWidth || 0);
      if (w > bestWidth) {
        bestWidth = w;
        bestUrl = u;
      }
    }
    return upgradeCoverUrl(bestUrl || firstHttp);
  }

  function extractTrackIdFromUri(uri) {
    if (!uri || typeof uri !== "string") return "";
    const m = uri.match(/spotify:track:([A-Za-z0-9]+)/i);
    return m ? m[1] : "";
  }

  function extractArtistsFromTrackObj(d) {
    const seen = new Set();
    const out = [];
    const pushName = (raw) => {
      const name = typeof raw === "string" ? raw.trim() : "";
      if (name && !seen.has(name)) {
        seen.add(name);
        out.push(name);
      }
    };
    const lists = [];
    if (Array.isArray(d?.artists?.items)) lists.push(d.artists.items);
    if (Array.isArray(d?.artists)) lists.push(d.artists);
    if (Array.isArray(d?.firstArtist?.items)) lists.push(d.firstArtist.items);
    if (Array.isArray(d?.otherArtists?.items)) lists.push(d.otherArtists.items);
    for (const list of lists) {
      for (const a of list) {
        pushName(a?.profile?.name || a?.name);
      }
    }
    return out;
  }

  function parseTrackData(d, defaults = {}) {
    if (!d || typeof d !== "object") return null;
    const typename = d.__typename || "";

    if (typename === "LocalTrack") {
      const title = (d.name || "").trim();
      if (!title) return null;
      const artists = [];
      if (typeof d.artistName === "string" && d.artistName.trim()) {
        artists.push(d.artistName.trim());
      }
      const album = (d.albumName || defaults.album || "").trim();
      const durationMs = Number(
        d.localTrackDuration?.totalMilliseconds ||
          d.trackDuration?.totalMilliseconds ||
          d.duration?.totalMilliseconds ||
          0
      );
      return {
        spotify_id: "",
        title,
        artists,
        album,
        duration_ms: Number.isFinite(durationMs) && durationMs > 0 ? durationMs : 0,
        isrc: "",
        cover_url: defaults.coverUrl || "",
      };
    }

    if (
      typename === "RestrictedContent" ||
      typename === "NotFound" ||
      typename === "Episode" ||
      typename === "Chapter"
    ) {
      return null;
    }

    const title = (d.name || "").trim();
    if (!title) return null;
    const spotifyId = extractTrackIdFromUri(d.uri) || (typeof d.id === "string" ? d.id.trim() : "");
    const artists = extractArtistsFromTrackObj(d);
    const album = (d.albumOfTrack?.name || d.album?.name || defaults.album || "").trim();
    const durationMs = Number(
      d.trackDuration?.totalMilliseconds ||
        d.duration?.totalMilliseconds ||
        d.duration_ms ||
        0
    );
    const coverUrl =
      pickBestCoverUrl(d.albumOfTrack?.coverArt?.sources) ||
      pickBestCoverUrl(d.album?.coverArt?.sources) ||
      defaults.coverUrl ||
      "";

    return {
      spotify_id: spotifyId,
      title,
      artists,
      album,
      duration_ms: Number.isFinite(durationMs) && durationMs > 0 ? durationMs : 0,
      isrc: "",
      cover_url: coverUrl,
    };
  }

  function parseItemV3(itemV3, defaults = {}) {
    const d = itemV3?.data;
    if (!d || typeof d !== "object") return null;
    if (d.identityTrait?.__typename === "RestrictedContentError") return null;
    if (d.entityTypeTrait?.__typename === "NotFound") return null;
    const et = d.entityTypeTrait?.type || "";
    if (et && et !== "ENTITY_TYPE_TRACK" && et !== "ENTITY_TYPE_LOCAL_TRACK") {
      return null;
    }
    const title = (d.identityTrait?.name || "").trim();
    if (!title) return null;

    const spotifyId = extractTrackIdFromUri(d.uri);
    const seen = new Set();
    const artists = [];
    for (const c of d.identityTrait?.contributors?.items || []) {
      const n = (c?.name || "").trim();
      if (n && !seen.has(n)) {
        seen.add(n);
        artists.push(n);
      }
    }
    const album = (
      d.identityTrait?.contentHierarchyParent?.identityTrait?.name ||
      defaults.album ||
      ""
    ).trim();

    let durationMs = 0;
    const dur = d.consumptionExperienceTrait?.duration;
    if (dur && typeof dur === "object") {
      const sec = Number(dur.seconds || 0);
      const ns = Number(dur.nanoSeconds || 0);
      const calc = sec * 1000 + Math.round(ns / 1e6);
      if (Number.isFinite(calc) && calc > 0) durationMs = calc;
    }

    const coverUrl =
      pickBestCoverUrl(d.visualIdentityTrait?.squareCoverImage?.image?.data?.sources) ||
      defaults.coverUrl ||
      "";

    return {
      spotify_id: spotifyId,
      title,
      artists,
      album,
      duration_ms: durationMs,
      isrc: "",
      cover_url: coverUrl,
    };
  }

  function parsePlaylistItem(item, defaults = {}) {
    if (!item || typeof item !== "object") {
      return { kind: "skip", reason: "empty" };
    }
    const v2 = item.itemV2?.data || item.item?.data || item.item || item.track?.data || item.track;
    if (v2 && typeof v2 === "object") {
      const tname = v2.__typename || "";
      if (
        tname === "RestrictedContent" ||
        tname === "NotFound" ||
        tname === "Episode" ||
        tname === "Chapter"
      ) {
        return { kind: "skip", reason: tname };
      }
      const parsed = parseTrackData(v2, defaults);
      if (parsed) {
        return { kind: "track", track: parsed };
      }
    }
    if (item.itemV3) {
      const parsedV3 = parseItemV3(item.itemV3, defaults);
      if (parsedV3) {
        return { kind: "track", track: parsedV3 };
      }
    }
    return { kind: "skip", reason: "non_track" };
  }

  function parsePathfinderResponse(respJson, reqPayload = {}, fallbackOffset = null) {
    const data = respJson?.data;
    if (!data || typeof data !== "object") return null;

    // 1. Playlist (fetchPlaylist / fetchPlaylistContents)
    if (data.playlistV2 && data.playlistV2.content && Array.isArray(data.playlistV2.content.items)) {
      const pl = data.playlistV2;
      const content = pl.content;
      const uri = pl.uri || reqPayload?.variables?.uri || "";
      if (!uri || !uri.startsWith("spotify:playlist:")) return null;

      const offset = Number.isFinite(content.pagingInfo?.offset)
        ? content.pagingInfo.offset
        : Number.isFinite(reqPayload?.variables?.offset)
          ? reqPayload.variables.offset
          : Number.isFinite(fallbackOffset)
            ? fallbackOffset
            : 0;

      const totalCount = Number.isFinite(content.totalCount) ? content.totalCount : null;
      const name = typeof pl.name === "string" && pl.name.trim() ? pl.name.trim() : "";
      const coverUrl = pickBestCoverUrl(pl.images?.items?.[0]?.sources);
      const revisionId = typeof pl.revisionId === "string" && pl.revisionId ? pl.revisionId : "";

      const entries = content.items.map((it) => parsePlaylistItem(it));
      return {
        entityKey: uri,
        kind: "playlist",
        name,
        coverUrl,
        revisionId,
        totalCount,
        offset,
        entries,
      };
    }

    // 2. Album (getAlbum / queryAlbumTracks)
    if (data.albumUnion) {
      const alb = data.albumUnion;
      const tracksObj = alb.tracksV2 || alb.tracks;
      if (tracksObj && Array.isArray(tracksObj.items)) {
        const uri = alb.uri || reqPayload?.variables?.uri || "";
        if (!uri || !uri.startsWith("spotify:album:")) return null;

        const name = typeof alb.name === "string" && alb.name.trim() ? alb.name.trim() : "";
        const coverUrl = pickBestCoverUrl(alb.coverArt?.sources);
        const offset = Number.isFinite(tracksObj.pagingInfo?.offset)
          ? tracksObj.pagingInfo.offset
          : Number.isFinite(reqPayload?.variables?.offset)
            ? reqPayload.variables.offset
            : Number.isFinite(fallbackOffset)
              ? fallbackOffset
              : 0;
        const totalCount = Number.isFinite(tracksObj.totalCount) ? tracksObj.totalCount : null;
        const defaults = { album: name, coverUrl };
        const entries = tracksObj.items.map((it) => {
          const trObj = it?.track || it;
          const parsed = parseTrackData(trObj, defaults);
          return parsed ? { kind: "track", track: parsed } : { kind: "skip", reason: "non_track" };
        });
        return {
          entityKey: uri,
          kind: "album",
          name,
          coverUrl,
          revisionId: "",
          totalCount,
          offset,
          entries,
        };
      }
    }

    // 3. Liked Songs (fetchLibraryTracks)
    const libTracks = data.me?.library?.tracks;
    if (libTracks && Array.isArray(libTracks.items)) {
      const offset = Number.isFinite(libTracks.pagingInfo?.offset)
        ? libTracks.pagingInfo.offset
        : Number.isFinite(reqPayload?.variables?.offset)
          ? reqPayload.variables.offset
          : Number.isFinite(fallbackOffset)
            ? fallbackOffset
            : 0;
      const totalCount = Number.isFinite(libTracks.totalCount) ? libTracks.totalCount : null;
      const entries = libTracks.items.map((it) => {
        const d = it?.track?.data || it?.track || it;
        const parsed = parseTrackData(d);
        return parsed ? { kind: "track", track: parsed } : { kind: "skip", reason: "non_track" };
      });
      return {
        entityKey: "liked",
        kind: "liked",
        name: "Liked Songs",
        coverUrl: "",
        revisionId: "",
        totalCount,
        offset,
        entries,
      };
    }

    // 4. Single Track (getTrack)
    if (data.trackUnion) {
      const tr = data.trackUnion;
      const uri = tr.uri || reqPayload?.variables?.uri || "";
      if (!uri || !uri.startsWith("spotify:track:")) return null;
      const parsed = parseTrackData(tr);
      if (!parsed) return null;
      return {
        entityKey: uri,
        kind: "track",
        name: parsed.title,
        coverUrl: parsed.cover_url,
        revisionId: "",
        totalCount: 1,
        offset: 0,
        entries: [{ kind: "track", track: parsed }],
      };
    }

    return null;
  }

  function sanitizeHeaders(rawHeaders) {
    const out = {};
    if (!rawHeaders) return out;
    if (typeof Headers !== "undefined" && rawHeaders instanceof Headers) {
      rawHeaders.forEach((v, k) => {
        const lk = String(k).toLowerCase();
        if (ALLOWED_HEADERS.has(lk) && v) out[lk] = String(v);
      });
      return out;
    }
    if (Array.isArray(rawHeaders)) {
      for (const pair of rawHeaders) {
        if (!Array.isArray(pair) || pair.length < 2) continue;
        const lk = String(pair[0]).toLowerCase();
        if (ALLOWED_HEADERS.has(lk) && pair[1]) out[lk] = String(pair[1]);
      }
      return out;
    }
    if (typeof rawHeaders === "object") {
      for (const [k, v] of Object.entries(rawHeaders)) {
        const lk = String(k).toLowerCase();
        if (ALLOWED_HEADERS.has(lk) && v) out[lk] = String(v);
      }
    }
    return out;
  }

  function parseGetPathfinderParams(urlStr) {
    try {
      const u = new URL(urlStr);
      const op = u.searchParams.get("operationName") || "";
      const varsRaw = u.searchParams.get("variables");
      const extRaw = u.searchParams.get("extensions");
      if (!op && !varsRaw) return null;
      return {
        operationName: op,
        variables: varsRaw ? JSON.parse(varsRaw) : {},
        extensions: extRaw ? JSON.parse(extRaw) : {},
      };
    } catch (_) {
      return null;
    }
  }

  function buildPaginatedRequest(template, entityKey, offset, limit) {
    const nextVars = Object.assign({}, template.variables || {}, { offset, limit });
    if (entityKey && entityKey !== "liked" && entityKey.startsWith("spotify:")) {
      nextVars.uri = entityKey;
    }
    const bodyObj = {
      variables: nextVars,
      operationName: template.operationName,
      extensions: template.extensions,
    };
    if (template.method === "GET") {
      const u = new URL(template.url);
      u.searchParams.set("operationName", template.operationName);
      u.searchParams.set("variables", JSON.stringify(nextVars));
      if (template.extensions) {
        u.searchParams.set("extensions", JSON.stringify(template.extensions));
      }
      return { url: u.toString(), method: "GET", body: undefined };
    }
    return {
      url: template.url,
      method: "POST",
      body: JSON.stringify(bodyObj),
    };
  }

  function createNetStore() {
    const entities = new Map();
    const opTemplates = new Map();
    const latestHeaders = {};

    function updateLatestHeaders(hdrs) {
      const clean = sanitizeHeaders(hdrs);
      for (const [k, v] of Object.entries(clean)) {
        latestHeaders[k] = v;
      }
      return clean;
    }

    function getOrCreateEntity(key, kind) {
      let ent = entities.get(key);
      if (!ent) {
        ent = {
          key,
          kind: kind || "playlist",
          name: "",
          coverUrl: "",
          revisionId: "",
          totalCount: null,
          itemsByOffset: new Map(),
          templates: {},
          updatedAt: Date.now(),
        };
        entities.set(key, ent);
      }
      return ent;
    }

    function countEntity(ent) {
      let tracks = 0;
      let skipped = 0;
      for (const entry of ent.itemsByOffset.values()) {
        if (entry.kind === "track") tracks += 1;
        else skipped += 1;
      }
      return { tracks, skipped, totalSlots: ent.itemsByOffset.size };
    }

    function findNextMissingOffset(ent) {
      if (Number.isFinite(ent.totalCount) && ent.totalCount >= 0) {
        for (let i = 0; i < ent.totalCount; i++) {
          if (!ent.itemsByOffset.has(i)) return i;
        }
        return -1;
      }
      let idx = 0;
      while (ent.itemsByOffset.has(idx)) idx += 1;
      return idx;
    }

    function isEntityComplete(ent) {
      if (!ent || !Number.isFinite(ent.totalCount) || ent.totalCount < 0) return false;
      if (ent.totalCount === 0) return true;
      return findNextMissingOffset(ent) === -1;
    }

    function assembleEntityTracks(ent) {
      const ordered = Array.from(ent.itemsByOffset.entries())
        .sort((a, b) => a[0] - b[0]);
      const tracks = [];
      let skippedCount = 0;
      for (const [, entry] of ordered) {
        if (entry.kind === "track") {
          tracks.push(entry.track);
        } else {
          skippedCount += 1;
        }
      }
      return { tracks, skippedCount };
    }

    function selectTemplate(ent, kind) {
      const k = kind || ent?.kind || "playlist";
      if (k === "playlist") {
        return (
          ent?.templates?.contents ||
          opTemplates.get("fetchPlaylistContents") ||
          ent?.templates?.primary ||
          opTemplates.get("fetchPlaylist") ||
          null
        );
      }
      if (k === "album") {
        return (
          ent?.templates?.contents ||
          ent?.templates?.primary ||
          opTemplates.get("queryAlbumTracks") ||
          opTemplates.get("getAlbum") ||
          null
        );
      }
      if (k === "liked") {
        return ent?.templates?.primary || opTemplates.get("fetchLibraryTracks") || null;
      }
      return ent?.templates?.primary || null;
    }

    function ingest(url, method, reqHeaders, credentials, reqPayload, respJson, fallbackOffset = null) {
      const cleanHdrs = updateLatestHeaders(reqHeaders);
      const parsed = parsePathfinderResponse(respJson, reqPayload, fallbackOffset);
      if (!parsed) return null;

      const ent = getOrCreateEntity(parsed.entityKey, parsed.kind);
      ent.kind = parsed.kind;
      if (parsed.name) ent.name = parsed.name;
      if (parsed.coverUrl) ent.coverUrl = parsed.coverUrl;

      // Invalidate stale cached offsets if playlist revisionId or totalCount changed
      const revChanged =
        Boolean(parsed.revisionId) &&
        Boolean(ent.revisionId) &&
        parsed.revisionId !== ent.revisionId;
      const countChanged =
        Number.isFinite(parsed.totalCount) &&
        Number.isFinite(ent.totalCount) &&
        parsed.totalCount !== ent.totalCount;
      if (revChanged || countChanged) {
        ent.itemsByOffset.clear();
      }
      if (parsed.revisionId) ent.revisionId = parsed.revisionId;
      if (Number.isFinite(parsed.totalCount)) ent.totalCount = parsed.totalCount;

      for (let i = 0; i < parsed.entries.length; i++) {
        ent.itemsByOffset.set(parsed.offset + i, parsed.entries[i]);
      }

      // Save reusable persisted-query template if variables include offset & limit
      const op = reqPayload?.operationName || "";
      const hash = reqPayload?.extensions?.persistedQuery?.sha256Hash || "";
      const vars = reqPayload?.variables;
      if (
        op &&
        hash &&
        vars &&
        typeof vars === "object" &&
        Number.isFinite(vars.offset) &&
        Number.isFinite(vars.limit)
      ) {
        const tpl = {
          url: method === "GET" ? url.split("?")[0] : url,
          method: method || "POST",
          credentials: credentials || "same-origin",
          headers: Object.assign({}, cleanHdrs),
          operationName: op,
          variables: Object.assign({}, vars),
          extensions: reqPayload.extensions,
          originalLimit: vars.limit,
        };
        if (op === "fetchPlaylistContents" || op === "queryAlbumTracks") {
          ent.templates.contents = tpl;
        } else {
          ent.templates.primary = tpl;
        }
        opTemplates.set(op, tpl);
      }

      ent.updatedAt = Date.now();
      return {
        entityKey: ent.key,
        addedItems: parsed.entries.length,
        totalCount: ent.totalCount,
      };
    }

    function getStatus(entityKey, kind) {
      const ent = entityKey ? entities.get(entityKey) : null;
      const tpl = selectTemplate(ent, kind);
      const hasHeaders = Boolean(latestHeaders.authorization || tpl?.headers?.authorization);
      const counts = ent ? countEntity(ent) : { tracks: 0, skipped: 0, totalSlots: 0 };
      return {
        ok: true,
        hasNetHook: true,
        hasEntity: Boolean(ent),
        hasTemplate: Boolean(tpl),
        hasHeaders,
        isComplete: isEntityComplete(ent),
        capturedTracks: counts.tracks,
        capturedSlots: counts.totalSlots,
        totalCount: ent && Number.isFinite(ent.totalCount) ? ent.totalCount : 0,
        playlistName: ent ? ent.name : "",
      };
    }

    async function fetchAll(entityKey, kind, fetchFn, opts = {}) {
      const isCancelled = typeof opts.isCancelled === "function" ? opts.isCancelled : () => false;
      const onProgress = typeof opts.onProgress === "function" ? opts.onProgress : () => {};
      const delayMs = Number.isFinite(opts.delayMs) ? opts.delayMs : 40;

      let ent = entities.get(entityKey) || null;
      if (ent && isEntityComplete(ent)) {
        const { tracks, skippedCount } = assembleEntityTracks(ent);
        return {
          ok: true,
          source: "network_cache",
          playlistName: ent.name || "",
          totalCount: ent.totalCount ?? ent.itemsByOffset.size,
          skippedCount,
          tracks,
        };
      }

      const tpl = selectTemplate(ent, kind);
      const mergedHeaders = Object.assign({}, tpl?.headers || {}, latestHeaders);
      if (!tpl || !mergedHeaders.authorization) {
        return {
          ok: false,
          reason: "no_template",
          partialCount: ent ? ent.itemsByOffset.size : 0,
        };
      }
      if (!mergedHeaders["content-type"] && tpl.method === "POST") {
        mergedHeaders["content-type"] = "application/json;charset=UTF-8";
      }
      if (!mergedHeaders.accept) {
        mergedHeaders.accept = "application/json";
      }

      if (!ent) {
        ent = getOrCreateEntity(entityKey, kind);
      }

      const fallbackLimit = Math.min(50, Math.max(1, tpl.originalLimit || 50));
      let pageSize = Math.max(50, Math.min(100, Math.max(tpl.originalLimit || 50, 100)));
      let pagesFetched = 0;
      const maxPages = 500;

      while (pagesFetched < maxPages) {
        if (isCancelled()) {
          return { ok: false, cancelled: true, reason: "cancelled" };
        }
        if (isEntityComplete(ent)) break;

        const nextOffset = findNextMissingOffset(ent);
        if (nextOffset < 0) break;

        if (pagesFetched >= 2 && delayMs > 0) {
          await sleep(delayMs);
          if (isCancelled()) {
            return { ok: false, cancelled: true, reason: "cancelled" };
          }
        }

        const reqSpec = buildPaginatedRequest(tpl, entityKey, nextOffset, pageSize);
        const reqInit = {
          method: reqSpec.method,
          headers: Object.assign({}, mergedHeaders, latestHeaders),
          credentials: tpl.credentials || "same-origin",
        };
        if (reqSpec.body !== undefined) {
          reqInit.body = reqSpec.body;
        }

        let resp;
        let retries429 = 0;
        while (true) {
          try {
            resp = await fetchFn(reqSpec.url, reqInit);
          } catch (err) {
            return {
              ok: false,
              reason: "network_error",
              error: err && err.message ? err.message : String(err),
            };
          }
          if (resp.status === 429 && retries429 < 2) {
            retries429 += 1;
            const retryHdr = resp.headers && typeof resp.headers.get === "function"
              ? parseInt(resp.headers.get("retry-after") || "", 10)
              : NaN;
            const waitMs = Number.isFinite(retryHdr)
              ? Math.min(3000, Math.max(250, retryHdr * 1000))
              : 800 * retries429;
            await sleep(waitMs);
            if (isCancelled()) {
              return { ok: false, cancelled: true, reason: "cancelled" };
            }
            continue;
          }
          break;
        }

        if (resp.status === 401 || resp.status === 403) {
          return { ok: false, reason: "auth_error", status: resp.status };
        }

        let respJson = null;
        if (resp.ok) {
          try {
            respJson = await resp.json();
          } catch (_) {
            respJson = null;
          }
        }

        const hasGqlError =
          respJson && Array.isArray(respJson.errors) && respJson.errors.length > 0 && !respJson.data;

        if (!resp.ok || hasGqlError || !respJson) {
          if ((resp.status === 400 || hasGqlError) && pageSize > fallbackLimit) {
            pageSize = fallbackLimit;
            continue;
          }
          return { ok: false, reason: "http_error", status: resp.status };
        }

        const parsedPayload = {
          operationName: tpl.operationName,
          variables: Object.assign({}, tpl.variables, {
            offset: nextOffset,
            limit: pageSize,
            ...(entityKey && entityKey.startsWith("spotify:") ? { uri: entityKey } : {}),
          }),
          extensions: tpl.extensions,
        };

        const prevSlots = ent.itemsByOffset.size;
        const ingestRes = ingest(
          reqSpec.url,
          reqSpec.method,
          reqInit.headers,
          reqInit.credentials,
          parsedPayload,
          respJson,
          nextOffset
        );
        pagesFetched += 1;

        const counts = countEntity(ent);
        onProgress({
          collected: counts.tracks,
          processed: counts.totalSlots,
          expected: Number.isFinite(ent.totalCount) ? ent.totalCount : 0,
          skipped: counts.skipped,
        });

        if (!ingestRes || ingestRes.addedItems === 0) {
          break;
        }
        if (ent.itemsByOffset.size === prevSlots && !ent.itemsByOffset.has(nextOffset)) {
          if (pageSize > fallbackLimit) {
            pageSize = fallbackLimit;
            continue;
          }
          break;
        }
      }

      const { tracks, skippedCount } = assembleEntityTracks(ent);
      if (tracks.length === 0) {
        return { ok: false, reason: "empty_result" };
      }
      return {
        ok: true,
        source: "network",
        playlistName: ent.name || "",
        totalCount: Number.isFinite(ent.totalCount) ? ent.totalCount : ent.itemsByOffset.size,
        skippedCount,
        tracks,
      };
    }

    return {
      entities,
      opTemplates,
      latestHeaders,
      updateLatestHeaders,
      ingest,
      getStatus,
      fetchAll,
      findNextMissingOffset,
      isEntityComplete,
      assembleEntityTracks,
    };
  }

  // Node.js export for unit testing without browser globals
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      parsePathfinderResponse,
      parsePlaylistItem,
      parseTrackData,
      pickBestCoverUrl,
      buildPaginatedRequest,
      createNetStore,
      extractEntityKeyFromPath,
    };
    return;
  }

  // Browser MAIN-world installation
  if (typeof window === "undefined") return;
  if (window.__mp3playNetHookLoaded) return;
  window.__mp3playNetHookLoaded = true;

  const store = createNetStore();
  const origFetch = window.fetch;
  const rawFetch = (...args) => origFetch.apply(window, args);
  const cancelledIds = new Set();

  function extractUrl(input) {
    if (typeof input === "string") return input;
    if (input instanceof URL) return input.href;
    if (input && typeof input.url === "string") return input.url;
    return "";
  }

  window.fetch = function mp3playPatchedFetch(...args) {
    let url = "";
    let isPathfinder = false;
    let method = "GET";
    let credentials;
    let reqHeaders = {};
    let bodyTextPromise = null;
    let bodyTextSync = null;

    try {
      const [input, init] = args;
      url = extractUrl(input);
      isPathfinder = Boolean(url && PATHFINDER_RE.test(url));
      if (isPathfinder) {
        const isReqObj = typeof Request !== "undefined" && input instanceof Request;
        method = String((init && init.method) || (isReqObj ? input.method : "GET")).toUpperCase();
        credentials = (init && init.credentials) || (isReqObj ? input.credentials : undefined);

        if (isReqObj && input.headers) {
          Object.assign(reqHeaders, sanitizeHeaders(input.headers));
        }
        if (init && init.headers) {
          Object.assign(reqHeaders, sanitizeHeaders(init.headers));
        }
        store.updateLatestHeaders(reqHeaders);

        if (init && typeof init.body === "string") {
          bodyTextSync = init.body;
        } else if (isReqObj && (!init || init.body === undefined)) {
          // Must clone Request synchronously BEFORE calling origFetch
          const clonedReq = input.clone();
          bodyTextPromise = clonedReq.text().catch(() => "");
        }
      }
    } catch (_) {
      isPathfinder = false;
    }

    const responsePromise = origFetch.apply(this, args);

    if (isPathfinder) {
      responsePromise
        .then((response) => {
          if (!response || !response.ok) return;
          const respClone = response.clone();
          const jsonPromise = respClone.json().catch(() => null);
          const reqBodyPromise =
            bodyTextSync !== null
              ? Promise.resolve(bodyTextSync)
              : bodyTextPromise || Promise.resolve("");

          Promise.all([reqBodyPromise, jsonPromise])
            .then(([reqBodyText, respJson]) => {
              if (!respJson) return;
              let reqPayload = null;
              if (method === "GET") {
                reqPayload = parseGetPathfinderParams(url);
              } else if (reqBodyText) {
                try {
                  reqPayload = JSON.parse(reqBodyText);
                } catch (_) {
                  reqPayload = null;
                }
              }
              store.ingest(url, method, reqHeaders, credentials, reqPayload || {}, respJson);
            })
            .catch(() => {});
        })
        .catch(() => {});
    }

    return responsePromise;
  };

  window.addEventListener("message", (event) => {
    if (event.source !== window) return;
    const msg = event.data;
    if (!msg || typeof msg !== "object" || msg.channel !== CHANNEL || msg.dir !== "to_net") {
      return;
    }

    const reply = (payload) => {
      try {
        window.postMessage(
          Object.assign({ channel: CHANNEL, dir: "from_net", requestId: msg.requestId }, payload),
          "*"
        );
      } catch (_) {
        // Ignore postMessage failures
      }
    };

    if (msg.type === "mp3play_net_status") {
      const entityKey = msg.entityKey || extractEntityKeyFromPath(window.location.pathname);
      reply(Object.assign({ type: "mp3play_net_status_result" }, store.getStatus(entityKey, msg.kind)));
      return;
    }

    if (msg.type === "mp3play_net_cancel") {
      if (msg.targetRequestId) {
        cancelledIds.add(msg.targetRequestId);
      }
      return;
    }

    if (msg.type === "mp3play_net_fetch_all") {
      const reqId = msg.requestId;
      const entityKey = msg.entityKey || extractEntityKeyFromPath(window.location.pathname);
      store
        .fetchAll(entityKey, msg.kind, rawFetch, {
          isCancelled: () => cancelledIds.has(reqId),
          onProgress: (prog) => {
            reply(Object.assign({ type: "mp3play_net_progress" }, prog));
          },
        })
        .then((res) => {
          cancelledIds.delete(reqId);
          reply(Object.assign({ type: "mp3play_net_result" }, res));
        })
        .catch((err) => {
          cancelledIds.delete(reqId);
          reply({
            type: "mp3play_net_result",
            ok: false,
            reason: "exception",
            error: err && err.message ? err.message : String(err),
          });
        });
    }
  });
})();
