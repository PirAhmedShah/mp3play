# Spotify Import & yt-dlp Downloads

`mp3play` can take a Spotify track, album, or playlist link directly on the CLI, via NORMAL-mode commands (`spotify`, `add`, or pasting a bare URL/URI), or from the interactive MENU-mode Spotify modal (`S`). Metadata is resolved from Spotify, existing songs are matched against `~/Music/` by a canonical song hash, and only missing songs are downloaded and tagged via `yt-dlp` + `ffmpeg`.

## Requirements

- `ffmpeg` (and `ffprobe`) on `PATH`
- `yt-dlp` installed (`pip install yt-dlp` or `pip install 'mp3play[download]'`)
- A JavaScript runtime (`node`, `deno`, `bun`, or `qjs`) for YouTube signature/challenge solving (`mp3play` auto-detects runtimes on `PATH` and in common user-local/shell-rc locations such as `.bashrc`/`.profile`/`.zshrc`, `nvm`, `fnm`, `volta`, `mise`, `asdf`, `pi-node`, `.deno`, and `.bun`, even when launched from Chrome/GUI without `.bashrc`, and enables `ejs:github` when `yt-dlp-ejs` is not installed locally)
- On Linux, if using Chrome/Chromium browser cookies (`--cookies-from-browser chrome`), install `secretstorage` (`sudo apt install python3-secretstorage` or `pip install secretstorage`) so `yt-dlp` can decrypt the OS keyring (Firefox and `cookies.txt` do not require `secretstorage`)

Optional Spotify Web API credentials give reliable pagination and full album/playlist access:

```bash
export SPOTIFY_CLIENT_ID=...
export SPOTIFY_CLIENT_SECRET=...
```

Without credentials mp3play uses Spotify's public embed metadata as a best-effort fallback (single tracks, albums, and typical public playlists; large playlists may be limited to the first 100 entries by Spotify).

## Supported link formats

- Standard web URLs: `https://open.spotify.com/track/<id>`, `https://open.spotify.com/album/<id>`, `https://open.spotify.com/playlist/<id>` (with optional `/intl-.../`, `/embed/`, or `?si=...` query params)
- Legacy user playlist URLs: `https://open.spotify.com/user/<user>/playlist/<id>`
- Spotify URIs: `spotify:track:<id>`, `spotify:album:<id>`, `spotify:playlist:<id>`, `spotify:user:<user>:playlist:<id>`
- Local `.mp3play.json` tracklists exported by the bundled Chrome extension (`chrome-extension/`)
- Full share messages containing a Spotify link (accepted by CLI, `spotify <text>`, and the MENU paste modal)

## CLI usage

```bash
# Download missing tracks into ~/Music in parallel (1 lightweight worker per missing song) and play in exact playlist order
mp3play "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"

# Import a .mp3play.json tracklist directly in the dashboard TUI (used by the Chrome extension)
mp3play --tui-import ~/Downloads/playlist.mp3play.json

# Choose or persist download format & quality (default: opus)
mp3play --format m4a "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"
mp3play --download-format opus --save-config
mp3play --format mp3 --quality 320 --save-config

# Authenticate YouTube / Spotify and persist to config.json (0o600)
mp3play --auth-status
mp3play --cookies-from-browser firefox --save-auth
mp3play --cookies ~/youtube-cookies.txt --save-auth
mp3play --spotify-client-id <id> --spotify-client-secret <secret> --save-auth
mp3play --auth-clear youtube

# Single track or full album
mp3play "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"
mp3play "https://open.spotify.com/album/4aawyAB9vmqN3uQ7FjRGTy"

# Check only what is already available, never download
mp3play --no-download --list "https://open.spotify.com/playlist/..."

# Custom local library directory (always scanned non-recursively)
mp3play --music-dir /mnt/music "spotify:track:4uLU6hMCjMI75M1A2tKUQC"
```

Spotify links can be mixed with ordinary files, directories, and `.m3u8`/`.pls` playlists; expansion preserves the order of CLI arguments. Multiple Spotify links in one command share a single library scan and parallel per-song download pool. CLI `--music-dir`, `--no-download`, `--format`/`--download-format`, and `--quality`/`--download-quality` settings carry over into in-player Spotify imports during the session (combine with `--save-config` or `--save-auth` to persist to `config.json`).

## MENU-mode paste import (like Live Search)

1. Press `m` to enter MENU mode (or open the playlist browser with `b`).
2. Press `S` to open the Spotify import modal.
3. Paste a Spotify track, album, or playlist URL/URI via terminal paste (`Ctrl+Shift+V` / middle-click) or `Ctrl+V` (uses `wl-paste`/`xclip`/`xsel` when available). The modal validates the link live as you edit, displays your active library directory and download mode, and supports full cursor/word editing (`Ctrl-U`, `Ctrl-W`, `Ctrl-K`, `Alt+←/→`).
4. Press `Enter` to start importing in the background (playback continues uninterrupted; press `Esc` at any time to cancel).
5. When ready, inspect the scrollable preview list (`↑`/`↓`, `j`/`k`, `PgUp`/`PgDn`, `g`/`G`) showing `[LOCAL]`, `[NEW]`, `[MISS]`, and `[FAIL]` status tags (selecting a `[FAIL]` row displays the full reason/hint), then choose:
   - `r` — replace the active playlist with the resolved tracks in Spotify order and start track 1.
   - `a` — append resolved tracks to the end of the current playlist (playback continues if already playing).
   - `f` — retry failed tracks and merge recovered songs back into playlist order.
   - `i` — inspect detailed failure reasons and hints.
   - `Esc` or `q` — cancel and leave the current playlist untouched.

If the active playlist was empty, `a` also starts playback. If all tracks fail, the modal shows the failure reasons and lets you press `Ctrl-R` to retry failed downloads immediately.

## NORMAL-mode commands

Aliases: `sp`, `spot` (all support `Tab` completion).

| Command | Action |
| --- | --- |
| `spotify` | Open the interactive Spotify paste modal (or print status in non-TTY) |
| `spotify <url>` | Resolve & import link, then prompt (`r` replace / `a` add) |
| `<spotify-url>` | Pasting a bare `https://open.spotify.com/...` or `spotify:...` link directly at the prompt starts importing |
| `spotify add <url>` | Import in background and automatically append to the current playlist (also applies a ready prompt when `<url>` is omitted) |
| `spotify replace <url>` | Import in background, replace the active playlist in Spotify order, and start track 1 (also applies a ready prompt when `<url>` is omitted) |
| `add <spotify-url>` | Append a Spotify link (can be mixed with local paths) |
| `spotify dir [path]` | Show or change the active local library directory for this session |
| `spotify download [on\|off\|toggle]` | Toggle downloading missing tracks vs local-only matching (`--no-download`) |
| `spotify format [opus\|m4a\|mp3\|flac] [quality]` | Show or persist download audio format (default `opus`; also top-level `format` / `fmt`) |
| `spotify quality [128\|192\|256\|320\|best\|0]` | Show or persist audio bitrate/quality for transcoded downloads (also top-level `quality` / `qual`) |
| `spotify status` | Show current import state, `music_dir`, download mode/format, metadata backend, and YouTube auth |
| `spotify cancel` | Cancel an in-progress or pending Spotify import |
| `spotify failed` | Inspect failed download reasons, hints, and retry options |
| `spotify retry [all\|retryable]` | Retry failed tracks from the last import and merge recovered songs in playlist order |
| `auth` / `auth status` | Show YouTube (yt-dlp) & Spotify Web API authentication status (also `spotify auth`) |
| `auth browser <name[:profile]>` | Persist yt-dlp browser cookie source (e.g. `firefox`, `chrome`, `chrome:Profile 2`, or Chrome profile display name) |
| `auth cookies <path>` | Persist yt-dlp Netscape `cookies.txt` path |
| `auth spotify <id> <secret>` | Persist Spotify Web API credentials to `config.json` (`0o600`; secret redacted from history) |
| `auth clear [target]` | Clear & persist auth settings (`all`, `youtube`, `browser`, `cookies`, or `spotify`) |

## How matching works

Matching uses a canonical, intentionally loose song hash:

```text
mp3play:v1:<sha256(canonical_title + "\x1f" + canonical_primary_artist)>
```

Normalization:

- Unicode NFKD decomposition, accents stripped, casefolded.
- Punctuation removed; whitespace collapsed.
- Noise suffixes removed: `Official Video`, `Official Audio`, `Lyrics`, `Remastered` / years, `Radio Edit`, `feat.`/`ft.` credits, etc.
- Version qualifiers preserved so they are **not** merged: `live`, `acoustic`, `unplugged`, `remix`, `instrumental`, `demo`, `sped up`, `slowed`, etc.
- Existing files without tags fall back to parsing `Artist - Title` from the filename.

The library index scans only direct audio files in `~/Music/` (subdirectories are ignored) and caches entries in `~/.cache/mp3play/library.sqlite3` keyed by path + mtime + size. Switching `--music-dir` or `spotify dir` preserves cached entries for other directories. Repeated playlist entries reuse the same local file without downloading again.

Downloaded files are written flat into `~/Music/` as `<Artist> - <Title>.<ext>` (collision-safe suffix if needed), with title/artist/album/cover tags and the canonical key in metadata.

## Parallel downloads, preview guards & configuration

Missing tracks are deduplicated by canonical song key before downloading and processed in parallel with **one lightweight worker per missing song** plus an async CPU-bounded post-process pool while preserving exact Spotify playlist order:

1. **Per-song search & download workers** query YouTube's InnerTube `/youtubei/v1/search` endpoint directly over a shared keep-alive session (prioritizing the highest view count among strong matching candidates, with automatic `yt-dlp` fallback), then perform fast stream extraction (`player_skip=webpage,initial_data`, `skip=hls,dash,translated_subs` when a JS runtime is available or `skip=translated_subs` on JS-less systems) using slim 6-extractor `YoutubeDL` instances sharing a single pooled `RequestDirector`, single `SSLContext`, single `cookiejar`, single-flight shared `ytcfg` + player JS (`_load_player`) + `sts` (`_extract_signature_timestamp`) + `sigfuncs` caches, a paced 24-slot metadata extraction gate (`extract_info`) that releases immediately before parallel audio transfers, and a single persistent Node.js JS-challenge worker with an in-memory compiled solver cache and automatic user-local/shell-rc runtime discovery (plus automatic fallback to full `yt-dlp` extraction and auto-scaled fragment concurrency).
2. **Post-process pool** runs bounded/niced `ffmpeg` remuxing/transcoding, cover-art embedding, atomic file placement, and batched SQLite library registration asynchronously so track workers release their resources the instant bytes finish transferring.
3. **Granular live progress** tracks each song across `searching → resolving (extractor, stream info, YouTube JS solver, connect) → downloading (live speed & bytes) → converting/tagging → done` with sub-cell 8x progress bars and live pipeline stage counts.

Repeated entries in a playlist (or across multiple URLs in one command) are downloaded only once. Cancelling an import (`Esc` or `spotify cancel`) stops all pipeline stages promptly, cleans up temporary directories, and keeps any already-completed files registered in the library cache.

Downloaded candidates are validated against four guards so SoundCloud 30s Go+ previews and wrong uploads are never accepted:

1. Search-candidate filtering rejects SoundCloud `<= 35s` clips, mismatched durations, and unrelated artists, and ranks genuine matches by highest view count.
2. `yt-dlp` format selectors exclude `preview` streams.
3. Extracted metadata rejects SoundCloud `SNIP` / `/preview` URLs and short durations.
4. Post-download `ffprobe` duration verification confirms the real audio file matches the expected Spotify track length before tagging and placement.

```json
{
  "music_dir": "~/Music",
  "download_format": "opus",
  "download_quality": "320",
  "spotify_client_id": "",
  "spotify_client_secret": "",
  "ytdlp_cookies_from_browser": "",
  "ytdlp_cookies_file": ""
}
```

`download_format` defaults to `opus` and supports `opus`, `m4a`, `mp3`, `flac` (YouTube Opus/M4A streams are remuxed with `-c:a copy` without lossy re-encoding; Spotify album cover art is embedded across all four formats). Quality accepts `128`, `192`, `256`, `320`, or `best` / `0` (best VBR for yt-dlp; `flac` always uses lossless quality `0`).

## Troubleshooting

- **`yt-dlp is not installed`**: `pip install yt-dlp` (or install the package extra).
- **`ffmpeg is required`**: install `ffmpeg` via your package manager.
- **YouTube bot check triggered**: wait and retry, or authenticate with `auth browser firefox` / `auth browser chrome:<profile>` / `auth cookies <cookies.txt>`.
- **Chrome profile not found / `secretstorage not available` on Linux**: Chrome profile display names (like `chrome:Addax3`) auto-resolve to their folder name (`chrome:Profile 2`) via Chrome's `Local State`. For GNOME Keyring decryption on Linux, install `python3-secretstorage` (`sudo apt install python3-secretstorage` or `pip install secretstorage`), or switch to `auth cookies <cookies.txt>` / `auth browser firefox`.
- **No downloadable audio format available (YouTube EJS)**: ensure `node` or `deno` is on `PATH` and update `yt-dlp` (`pip install -U yt-dlp yt-dlp-ejs`).
- **Spotify embed fails / playlist truncated at 100 songs**: configure `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` (or run `auth spotify <id> <secret>`), or use the bundled **Chrome extension** in `chrome-extension/` (reads all 100+ tracks directly from your open Spotify tab and launches `mp3play --tui-import` via daemon-free Chrome Native Messaging — see `chrome-extension/README.md`).
- **Song downloaded twice**: ensure the existing file's title/artist tags (or `Artist - Title` filename) match the Spotify title/artist after loose normalization; run without `--no-download` only after checking the file is directly inside `~/Music/` (nested folders are intentionally not indexed for dedupe).
