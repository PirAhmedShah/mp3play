# Spotify Import & yt-dlp Downloads

`mp3play` can take a Spotify track, album, or playlist link directly on the CLI, via NORMAL-mode commands (`spotify`, `add`, or pasting a bare URL/URI), or from the interactive MENU-mode Spotify modal (`S`). Metadata is resolved from Spotify, existing songs are matched against `~/Music/` by a canonical song hash, and only missing songs are downloaded and tagged via `yt-dlp` + `ffmpeg`.

## Requirements

- `ffmpeg` on `PATH`
- `yt-dlp` installed (`pip install yt-dlp` or `pip install 'mp3play[download]'`)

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
- Full share messages containing a Spotify link (accepted by CLI, `spotify <text>`, and the MENU paste modal)

## CLI usage

```bash
# Download missing tracks into ~/Music in parallel (default: 4 workers) and play in exact playlist order
mp3play "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"

# Tune parallel download concurrency (1-12 workers)
mp3play -j 6 "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"
mp3play --download-workers 8 "https://open.spotify.com/album/4aawyAB9vmqN3uQ7FjRGTy"

# Single track or full album
mp3play "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"
mp3play "https://open.spotify.com/album/4aawyAB9vmqN3uQ7FjRGTy"

# Check only what is already available, never download
mp3play --no-download --list "https://open.spotify.com/playlist/..."

# Custom local library directory (always scanned non-recursively)
mp3play --music-dir /mnt/music "spotify:track:4uLU6hMCjMI75M1A2tKUQC"
```

Spotify links can be mixed with ordinary files, directories, and `.m3u8`/`.pls` playlists; expansion preserves the order of CLI arguments. Multiple Spotify links in one command share a single library scan and parallel download worker pool. CLI `--music-dir`, `--no-download`, and `-j`/`--jobs`/`--download-workers` settings carry over into in-player Spotify imports during the session.

## MENU-mode paste import (like Live Search)

1. Press `m` to enter MENU mode (or open the playlist browser with `b`).
2. Press `S` to open the Spotify import modal.
3. Paste a Spotify track, album, or playlist URL/URI via terminal paste (`Ctrl+Shift+V` / middle-click) or `Ctrl+V` (uses `wl-paste`/`xclip`/`xsel` when available). The modal validates the link live as you edit, displays your active library directory and download mode, and supports full cursor/word editing (`Ctrl-U`, `Ctrl-W`, `Ctrl-K`, `Alt+←/→`).
4. Press `Enter` to start importing in the background (playback continues uninterrupted; press `Esc` at any time to cancel).
5. When ready, inspect the scrollable preview list (`↑`/`↓`, `j`/`k`, `PgUp`/`PgDn`, `g`/`G`) showing `[LOCAL]`, `[NEW]`, `[MISS]`, and `[FAIL]` status tags, then choose:
   - `r` — replace the active playlist with the resolved tracks in Spotify order and start track 1.
   - `a` — append resolved tracks to the end of the current playlist (playback continues if already playing).
   - `Esc` or `q` — cancel and leave the current playlist untouched.

If the active playlist was empty, `a` also starts playback. Failed or unavailable tracks are reported and skipped; an empty result displays the error details in the modal and leaves the current playlist untouched.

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
| `spotify workers [1-12]` | Show or update parallel download worker count (clamped `1-12`, persisted to config) |
| `spotify status` | Show current import state, `music_dir`, download mode/format, worker count, and metadata backend |
| `spotify cancel` | Cancel an in-progress or pending Spotify import |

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

## Parallel downloads & configuration

Missing tracks are deduplicated by canonical song key before downloading and fetched concurrently across a bounded worker pool (`1-12`, default `4`) while preserving exact Spotify playlist order. Repeated entries in a playlist (or across multiple URLs in one command) are downloaded only once. Cancelling an import (`Esc` or `spotify cancel`) stops queued and active downloads while keeping any already-completed files registered in the library cache.

Concurrency precedence (highest to lowest):

1. CLI flag: `-j N` / `--jobs N` / `--download-workers N` (or `spotify workers N` inside the player)
2. Environment variable: `MP3PLAY_DOWNLOAD_WORKERS=6`
3. Config file (`download_workers`)
4. Built-in default (`4`)

```json
{
  "music_dir": "~/Music",
  "download_format": "mp3",
  "download_quality": "320",
  "download_workers": 4,
  "spotify_client_id": "",
  "spotify_client_secret": ""
}
```

`download_format` supports `mp3`, `m4a`, `opus`, `flac`. Quality accepts `128`, `192`, `256`, `320`, or `0` (best VBR for yt-dlp; `flac` always uses lossless quality `0`). `download_workers` accepts integers `1-12` (values above `12` are clamped to `12` to reduce YouTube rate-limiting risk).

## Troubleshooting

- **`yt-dlp is not installed`**: `pip install yt-dlp` (or install the package extra).
- **`ffmpeg is required`**: install `ffmpeg` via your package manager.
- **Spotify embed fails / playlist truncated**: configure `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`.
- **Song downloaded twice**: ensure the existing file's title/artist tags (or `Artist - Title` filename) match the Spotify title/artist after loose normalization; run without `--no-download` only after checking the file is directly inside `~/Music/` (nested folders are intentionally not indexed for dedupe).
