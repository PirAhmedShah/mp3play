# mp3play

A modal terminal audio player for Linux built on GStreamer. Point it at a folder, audio files, or a playlist and play directly from the shell without a background daemon.

![mp3play dashboard with spectrum visualizer](images/dashboard_visualizer.png)

## Features

- Multi-format playback via GStreamer (`.mp3`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.wav`, `.aac`, `.wma`, `.webm`, `.aiff`) with gapless track transitions.
- Live DSP chain: 10-band graphic equalizer with 12 presets, pitch-preserving playback speed (`0.25x` to `4.0x`), ReplayGain with limiter, stereo balance, and A-B looping.
- Real-time FFT spectrum visualizer processed with NumPy (`bars`, `mirror`, `peaks`, `wave`, `off`).
- Terminal album cover art rendered with Pillow half-block 24-bit color (falls back cleanly on 256-color, 16-color, or `NO_COLOR`).
- Two switchable views: full-screen interactive dashboard (`--dashboard`) and inline scrollback HUD (`--compact`).
- Vim-style modal input (`NORMAL`, `MENU`, `SEARCH`, `PLAYLIST`, `EQ`, `HELP`, `SPOTIFY`) with command history, tab completion, and fuzzy search.
- Playlist tools: Up-Next queue, smart shuffle, `off`/`all`/`one` repeat, live sort and filter, favorites, named bookmarks, sleep timer (by time or track count), and `.m3u`/`.m3u8`/`.pls` import/export.
- Fast metadata reader (binary ID3v2/FLAC/OGG parsers + async `GstPbutils.Discoverer`) backed by a local SQLite cache.
- **Spotify track/album/playlist import**: pass a link on the CLI, run `spotify` (or paste a bare link) in NORMAL mode, or press `S` in MENU mode to open the interactive Spotify modal — matching songs already in `~/Music/` are reused, only missing tracks are downloaded via `yt-dlp`, and tracks play in Spotify order.
- Session persistence (`--resume`) and MPRIS2 D-Bus integration (`playerctl` and desktop media keys).

## Screenshots

| 10-Band Equalizer | Live Fuzzy Search |
| --- | --- |
| ![10-band graphic equalizer](images/eq.png) | ![Live fuzzy search](images/live_search.png) |

| Dashboard (visualizer off) |
| --- |
| ![Dashboard view without visualizer](images/dashboard.png) |

**Compact inline HUD (`--compact`)**

![Compact inline HUD](images/compact_view.png)

## Requirements

- Linux with Python 3.10+
- GStreamer 1.0 with `PyGObject` (`gi`) and standard plugins (`gst-plugins-base`, `gst-plugins-good`, `gst-plugins-ugly` / `gst-plugins-bad` as needed for codecs)
- Python packages: `rich`, `numpy`, `pillow`
- Optional Python packages: `setproctitle`, `mutagen`, `rapidfuzz`
- For Spotify link imports: `ffmpeg` plus `yt-dlp` (`pip install 'mp3play[download]'` or `pip install yt-dlp`)
- Optional for reliable full Spotify playlist metadata: free Spotify Web API credentials in `SPOTIFY_CLIENT_ID` / `SPOTIFY_CLIENT_SECRET` (without them a public embed fallback is used)

On Debian/Ubuntu:

```bash
sudo apt install python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-ugly \
  ffmpeg
pip install rich numpy pillow
pip install yt-dlp   # required for Spotify/YouTube downloads
```

## Installation

### Local install (`~/.local`)

```bash
git clone https://github.com/PirAhmedShah/mp3play.git
cd mp3play
./install.sh
```

To install into a custom prefix or uninstall:

```bash
PREFIX=/usr/local ./install.sh
./install.sh --uninstall
```

### Pip install

```bash
pip install .
```

You can also run `./bin/mp3play` directly from the repository without installing.

## Usage

```bash
mp3play ~/Music
mp3play -r -s ~/Music                          # recursive, shuffled
mp3play -r -l --theme nord --eq rock ~/Music   # repeat, theme, EQ preset
mp3play --compact ~/Music                      # classic inline HUD
mp3play --resume                               # restore last session
mp3play --list -s ~/Music                      # print play order and exit
mp3play --info ~/Music/*.mp3                   # inspect tags and audio specs
mp3play --export mix.m3u8 -r ~/Music           # export playlist
mp3play --themes                               # list built-in themes
mp3play --presets                              # list EQ presets

# Spotify track/album/playlist import (reuses ~/Music matches, downloads missing in parallel as Opus by default)
mp3play "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"
mp3play "https://open.spotify.com/album/4aawyAB9vmqN3uQ7FjRGTy"
mp3play -j 4 "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"
mp3play --format m4a --quality 256 --save-config
mp3play --music-dir ~/Music --no-download "https://open.spotify.com/playlist/..."

# Authentication status & persistent YouTube / Spotify credentials
mp3play --auth-status
mp3play --cookies-from-browser firefox -j 4 --save-auth
mp3play --cookies ~/youtube-cookies.txt --save-auth
mp3play --auth-clear youtube
```

### Common CLI Flags

| Flag | Description |
| --- | --- |
| `-s`, `--shuffle` | Shuffle play order |
| `-r`, `--recursive` | Scan subdirectories |
| `-l`, `--repeat` | Repeat playlist |
| `--repeat-one`, `--repeat-mode {off,all,one}` | Set repeat behavior |
| `-v`, `--volume <num>` | Initial volume (`0.0` to `2.0`, values `> 2` read as `%`) |
| `--speed <num>` | Initial playback speed (`0.25` to `4.0`) |
| `--eq <preset\|off>` | Set 10-band EQ preset |
| `--no-rg` | Disable ReplayGain |
| `--theme <name>` | Set color theme (`catppuccin`, `dracula`, `nord`, `gruvbox`, `tokyo-night`, `monokai`, `minimal`) |
| `--dashboard` / `--compact` | Choose full TUI dashboard or inline HUD |
| `--viz {bars,mirror,peaks,wave,off}`, `--no-viz` | Set or disable spectrum visualizer |
| `--no-art` | Disable album cover art |
| `--no-mpris` | Disable MPRIS2 D-Bus service |
| `--sort <key>` `[--desc]` | Sort tracks (`name`, `title`, `artist`, `album`, `duration`, `track`, `year`, `path`, `modified`, `random`) |
| `--filter <query>` | Filter initial playlist |
| `--timer <spec>` | Sleep timer (e.g. `30m`, `3t`, `15m quit`) |
| `--resume` | Resume last saved session and position |
| `-n`, `--list` | Print playlist order and exit |
| `--info` | Print metadata table and exit |
| `--export <file>` | Export `.m3u8` or `.pls` and exit |
| `--music-dir <dir>` | Local library directory for Spotify imports (default `~/Music`) |
| `--no-download` | Resolve Spotify links against existing `--music-dir` files only |
| `-j`, `--jobs`, `--download-workers <n>` | Parallel track downloads for Spotify imports (`1-32`, default `4`; `2-6` recommended) |
| `--download-format`, `--format <fmt>` | Audio format for Spotify downloads: `opus` (default), `m4a`, `mp3`, or `flac` |
| `--download-quality`, `--quality <q>` | Audio quality/bitrate for transcoded downloads (`128`, `192`, `256`, `320`, or `best`/`0`) |
| `--cookies-from-browser <browser[:profile]>` | Browser cookies passed to `yt-dlp` for YouTube auth (e.g. `firefox`, `chrome:Profile 2`, or Chrome profile display name) |
| `--cookies <file>` | Netscape `cookies.txt` file passed to `yt-dlp` for YouTube auth |
| `--spotify-client-id <id>`, `--spotify-client-secret <secret>` | Spotify Web API credentials (combine with `--save-auth` to persist) |
| `--auth-status`, `--save-auth` / `--save-config`, `--auth-clear <target>` | Inspect, persist (`0o600`), or clear saved download/auth settings (`all`, `youtube`, `browser`, `cookies`, `spotify`) |

## Controls

### NORMAL Mode (command prompt)

Type a command and press `Enter`. Press `Tab` to autocomplete, `Up`/`Down` for history, and `Esc` to clear the line. On an empty prompt, press `m` for `MENU` mode or `?` for help.

- Seeking: `goto 12:30`, `12:30`, `1:02:03`, `90`, `45m`, `+30`, `-15`, `+1:00`, `50%`
- Playback: `next [n]`, `prev [n]`, `t <n|+n|-n>`, `pause`, `play`, `vol <num|mute|max>`, `mute`, `speed <rate>`, `balance <val>`, `rg [on|off]`
- Looping & Queue: `ab [a|b|clear]`, `queue <n>`, `qlist`, `qclear`, `shuffle [on|off]`, `repeat [off|all|one]`
- Library: `/<text>` (search), `list`, `status`, `meta`, `sort <key> [desc]`, `filter <query>`, `add [-r] <path|spotify-url>`, `rm [n]`, `dedupe`, `fav`, `bm [name|load|del|list]`, `export <file>`
- Spotify (`sp`, `spot`): `spotify` (open paste modal), `spotify <url>` (or paste a bare Spotify URL/URI), `spotify add <url>`, `spotify replace <url>`, `spotify dir [path]`, `spotify download [on|off|toggle]`, `spotify format [opus|m4a|mp3|flac] [quality]`, `spotify quality [128|192|256|320|best]`, `spotify workers [1-32]`, `spotify failed`, `spotify retry [all|retryable]`, `spotify status`, `spotify cancel` (also top-level `format`/`fmt`, `quality`/`qual`, `workers`/`jobs`)
- Authentication: `auth` / `auth status`, `auth browser <name[:profile]>`, `auth cookies <file>`, `auth spotify <id> <secret>`, `auth clear [target]` (also available as `spotify auth ...`)
- Interface & Timer: `theme <name|next|list>`, `view <compact|dashboard|toggle>`, `viz <style|next>`, `art [on|off]`, `eq [preset|set <band> <dB>|on|off|reset]`, `timer <30m|3t|off>`, `help`, `q`

### MENU Mode (`m` from empty prompt; `Esc` or `m` to return)

| Key | Action |
| --- | --- |
| `Space`, `k` | Pause / resume |
| `n`, `Right` / `p`, `Left` | Next / previous track |
| `,`, `.` / `<`, `>` | Seek -/+ 5s or -/+ 30s |
| `+`, `Up` / `-`, `Down` | Volume +/- 5% |
| `M` | Mute toggle |
| `[`, `]` / `\` | Speed -/+ 0.1x / reset `1.0x` |
| `s` / `l` | Shuffle / cycle repeat |
| `a` | Cycle A-B loop (set A, set B, clear) |
| `f` | Toggle favorite |
| `v` / `z` / `t` | Switch view / visualizer / theme |
| `e` / `b` / `/` | Open EQ / playlist browser / live search |
| `i` / `r` / `?` | Track metadata / ReplayGain / help |
| `S` | Open Spotify import modal (live link check, preview list, `r` replace / `a` add / `f` retry failed / `i` reasons) |
| `q` | Quit |

## Spotify Link Import & Downloads

Point `mp3play` at a Spotify **track**, **album**, or **playlist** URL (including legacy `/user/<user>/playlist/...` links) or `spotify:` URI:

1. Spotify metadata is resolved in order using the official Web API when credentials are configured, or the public embed endpoint as a zero-config fallback.
2. `~/Music/` is scanned **non-recursively** (direct files only) and indexed by a loose canonical song key.
3. Each requested track is matched against that index by hash; matching local files are reused, including repeated playlist entries.
4. Only unavailable tracks are downloaded in parallel via `yt-dlp` (default `opus` format with native stream-copy when possible to avoid lossy re-encoding; default 4 workers, configurable `1-32` via `-j`/`--jobs`, `MP3PLAY_DOWNLOAD_WORKERS`, `download_workers`, or `spotify workers`; YouTube search first with a single shared persistent Node.js challenge solver, single-flight browser/file cookie loading, and auto-scaled fragment concurrency so high worker counts up to 32 stay memory-safe; strict SoundCloud fallback that rejects 30s preview clips and duration/artist mismatches), tagged with Spotify metadata and embedded album cover art (`opus`, `m4a`, `mp3`, `flac`) via `ffmpeg`, and written flat into `~/Music/` as `<Artist> - <Title>.<ext>` with atomic temp-file moves.
5. Failed downloads are automatically classified with actionable reasons/hints, retried on transient failures, and can be inspected (`[i]` / `spotify failed`) or retried (`[f]` / `Ctrl-R` / `spotify retry`) without losing already-downloaded tracks.
6. The playlist is played in the exact order supplied by Spotify.

### Song matching / hashing

To avoid fetching the same recording twice across spelling/metadata differences, keys are computed from normalized `title + primary artist`:

- Unicode NFKD + casefold, accents/punctuation removed, whitespace collapsed.
- Safe noise removed from titles: `Official Video/Audio`, `Lyrics`, `Remastered`/year suffixes, `Radio Edit`, `feat.` / `ft.` credits.
- Meaningful version markers remain distinct: `live`, `acoustic`, `unplugged`, `remix`, `instrumental`, `demo`, `sped up`, `slowed`, etc.
- Key format: `mp3play:v1:<sha256(canonical_title + 0x1f + canonical_primary_artist)>`.
- If audio tags are missing, `Artist - Title` is parsed from the filename.
- The non-recursive index is cached in `~/.cache/mp3play/library.sqlite3` keyed by path + mtime + size.

### In-player Spotify import (MENU & NORMAL modes)

**MENU mode (like live search):** press `m` for MENU mode (or `b` for the playlist browser), then **`S`** to open the interactive Spotify modal:

- Paste any Spotify track, album, or playlist URL/URI via terminal paste (`Ctrl+Shift+V` / middle-click) or `Ctrl+V` (reads Linux clipboard via `wl-paste`/`xclip`/`xsel`) — the modal validates the link live as you paste/type and shows the target library directory and download format/mode.
- Press `Enter` to resolve, match local files, and download missing tracks in the background without interrupting playback (`Esc` cancels at any time).
- When ready, browse the resolved track list (`↑`/`↓`, `j`/`k`, `PgUp`/`PgDn`) with `[LOCAL]`, `[NEW]`, `[MISS]`, and `[FAIL]` status tags, then press **`r`** to replace the active playlist, **`a`** to append to the current playlist, **`f`** to retry failed downloads, **`i`** to inspect failure reasons, or **`Esc`** to cancel. If all tracks fail, press **`Ctrl-R`** to retry failed tracks.

**NORMAL mode commands** (aliases: `sp`, `spot`):

- `spotify` — open the interactive Spotify paste modal (or show importer status in non-TTY).
- `spotify <url>` or paste a bare Spotify URL/URI — start importing and prompt to replace or add.
- `spotify add <url>` / `add <spotify-url>` — import in the background and append automatically.
- `spotify replace <url>` — import in the background, replace the playlist in Spotify order, and start track 1.
- `spotify dir [path]` — show or change the local library directory at runtime.
- `spotify download [on|off|toggle]` — toggle downloading missing tracks vs local-only matching.
- `spotify format [opus|m4a|mp3|flac] [quality]` (or `format` / `fmt`) — show or switch download audio format (default `opus`, persisted to config; optionally set quality at the same time).
- `spotify quality [128|192|256|320|best|0]` (or `quality` / `qual`) — show or update bitrate/quality for transcoded downloads (persisted to config).
- `spotify workers [1-32]` (or `workers` / `jobs`) — show or update parallel download worker concurrency (persisted to config; `2-6` recommended).
- `spotify failed` — inspect failed download reasons, actionable hints, and retry commands.
- `spotify retry [all|retryable]` — retry failed tracks from the last import and merge recovered songs in playlist order.
- `spotify status` / `spotify cancel` — inspect importer status or cancel an active import.
- `auth [status|browser <name[:profile]>|cookies <file>|spotify <id> <secret>|clear]` — show, persist (`0o600`), or clear YouTube (`yt-dlp`) and Spotify Web API auth.

### Authentication (YouTube & Spotify, optional)

Persist authentication directly from the CLI or inside NORMAL mode (`config.json` is saved with `0o600` permissions and secrets are redacted from command history):

```bash
# Check current YouTube & Spotify auth status
mp3play --auth-status

# YouTube auth via browser cookies (Chrome profile display names auto-resolve to folder names)
mp3play --cookies-from-browser firefox -j 4 --save-auth
# or via exported Netscape cookies.txt:
mp3play --cookies ~/youtube-cookies.txt --save-auth

# Spotify Web API credentials (create a free app at https://developer.spotify.com/dashboard)
mp3play --spotify-client-id <id> --spotify-client-secret <secret> --save-auth
```

Or configure them via environment variables (`MP3PLAY_COOKIES_FROM_BROWSER`, `MP3PLAY_COOKIES`, `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`) or `~/.config/mp3play/config.json`:

```json
{
  "music_dir": "~/Music",
  "download_format": "opus",
  "download_quality": "320",
  "download_workers": 4,
  "spotify_client_id": "",
  "spotify_client_secret": "",
  "ytdlp_cookies_from_browser": "",
  "ytdlp_cookies_file": ""
}
```

See [docs/spotify-import.md](docs/spotify-import.md) for details and troubleshooting.

## Configuration & Data

Files follow XDG directories:

- Config: `~/.config/mp3play/config.json` (or `config.toml`)
- Session, favorites, bookmarks, history: `~/.local/state/mp3play/`
- Metadata and cover art cache: `~/.cache/mp3play/metadata.sqlite3`
- Non-recursive Spotify downloader library index: `~/.cache/mp3play/library.sqlite3`

## Tests

```bash
PYTHONPATH=lib:. python3 -m unittest discover -s tests -p 'test_*.py' -v
```

## License

MIT. See [LICENSE](LICENSE).
