# Spotify Import & yt-dlp Downloads

`mp3play` can take a Spotify track or playlist link directly on the CLI, or accept one inside the player from MENU mode. Metadata is resolved from Spotify, existing songs are matched against `~/Music/` by a canonical song hash, and only missing songs are downloaded and tagged via `yt-dlp` + `ffmpeg`.

## Requirements

- `ffmpeg` on `PATH`
- `yt-dlp` installed (`pip install yt-dlp` or `pip install 'mp3play[download]'`)

Optional Spotify Web API credentials give reliable pagination and full playlist access:

```bash
export SPOTIFY_CLIENT_ID=...
export SPOTIFY_CLIENT_SECRET=...
```

Without credentials mp3play uses Spotify's public embed metadata as a best-effort fallback (single tracks and typical public playlists; large playlists may be truncated by Spotify).

## CLI usage

```bash
# Download missing tracks into ~/Music and play in the exact playlist order
mp3play "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"

# Single track
mp3play "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"

# Check only what is already available, never download
mp3play --no-download --list "https://open.spotify.com/playlist/..."

# Custom local library directory (always scanned non-recursively)
mp3play --music-dir /mnt/music "spotify:track:4uLU6hMCjMI75M1A2tKUQC"
```

Spotify links can be mixed with ordinary files, directories, and `.m3u8`/`.pls` playlists; expansion preserves the order of CLI arguments.

## MENU-mode paste import

1. Press `m` to enter MENU mode.
2. Press `S` to open the Spotify import prompt.
3. Paste a Spotify track or playlist URL (or URI) and press `Enter`.
4. Watch background progress; when ready choose:
   - `r` — replace the active playlist with the resolved tracks in Spotify order and start track 1.
   - `a` — append resolved tracks to the end of the current playlist (playback continues if already playing).
   - `Esc` — cancel.

If the active playlist was empty, `a` also starts playback. Failed or unavailable tracks are reported and skipped; an empty result leaves the current playlist untouched.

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

The library index scans only direct audio files in `~/Music/` (subdirectories are ignored) and caches entries in `~/.cache/mp3play/library.sqlite3` keyed by path + mtime + size. Repeated playlist entries reuse the same local file without downloading again.

Downloaded files are written flat into `~/Music/` as `<Artist> - <Title>.<ext>` (collision-safe suffix if needed), with title/artist/album/cover tags and the canonical key in metadata.

## Configuration

```json
{
  "music_dir": "~/Music",
  "download_format": "mp3",
  "download_quality": "320",
  "spotify_client_id": "",
  "spotify_client_secret": ""
}
```

`download_format` supports `mp3`, `m4a`, `opus`, `flac`. Quality accepts `128`, `192`, `256`, `320`, or `0` (best VBR for yt-dlp).

## Troubleshooting

- **`yt-dlp is not installed`**: `pip install yt-dlp` (or install the package extra).
- **`ffmpeg is required`**: install `ffmpeg` via your package manager.
- **Spotify embed fails / playlist truncated**: configure `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`.
- **Song downloaded twice**: ensure the existing file's title/artist tags (or `Artist - Title` filename) match the Spotify title/artist after loose normalization; run without `--no-download` only after checking the file is directly inside `~/Music/` (nested folders are intentionally not indexed for dedupe).
