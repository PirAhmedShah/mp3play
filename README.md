# mp3play

A fast, modal terminal audio player for Linux built on GStreamer — with live 10-band EQ, FFT spectrum visualizer, terminal album art, MPRIS2 integration, high-concurrency Spotify importing, and a daemon-free Chrome extension for 100+ song playlists.

![mp3play dashboard with spectrum visualizer](images/dashboard_visualizer.png)

## Features

- **Gapless multi-format playback** via GStreamer (`.mp3`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.wav`, `.aac`, `.wma`, `.webm`, `.aiff`).
- **Live DSP chain**: 10-band graphic equalizer with 12 presets, pitch-preserving speed (`0.25x`–`4.0x`), ReplayGain with limiter, stereo balance, and A-B looping.
- **Real-time FFT spectrum visualizer** powered by NumPy (`bars`, `mirror`, `peaks`, `wave`, `off`).
- **Terminal album cover art** rendered with Pillow half-block 24-bit color (graceful fallback on 256-color, 16-color, and `NO_COLOR`).
- **Two views**: full-screen interactive dashboard (`--dashboard`) and classic inline scrollback HUD (`--compact`).
- **Vim-style modal UI** (`NORMAL`, `MENU`, `SEARCH`, `PLAYLIST`, `EQ`, `HELP`, `SPOTIFY`) with command history, tab completion, and fuzzy search.
- **Playlist tools**: Up-Next queue, smart shuffle, `off`/`all`/`one` repeat, live sort & filter, favorites, named bookmarks, sleep timer (time or track count), and `.m3u`/`.m3u8`/`.pls` import/export.
- **Fast SQLite-backed metadata**: binary ID3v2/FLAC/OGG parsers + async `GstPbutils.Discoverer` cached in `~/.cache/mp3play/metadata.sqlite3`.
- **High-speed Spotify track/album/playlist import**:
  - Pass any Spotify URL/URI or `.mp3play.json` tracklist on the CLI (including `--tui-import`), use `spotify` in NORMAL mode, or press `S` in MENU mode.
  - Bundled **Manifest V3 Chrome extension** (`chrome-extension/`) reads **all 100+ tracks** from any open Spotify Web Player tab (public/private playlists, albums, Liked Songs) via Pathfinder v2 network interception and launches `mp3play --tui-import` through daemon-free Chrome Native Messaging.
  - Existing files in `~/Music/` are matched by canonical song hash and reused; only missing tracks are downloaded in parallel with **one lightweight worker per missing song**, view-count-prioritized YouTube matching, native Opus stream-copying, and granular 8x sub-cell progress bars.
- **Session persistence (`--resume`)** and **MPRIS2 D-Bus** media controls (`playerctl` and desktop media keys).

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
- GStreamer 1.0 with `PyGObject` (`gi`) and standard plugins (`gst-plugins-base`, `gst-plugins-good`, `gst-plugins-ugly` / `gst-plugins-bad`)
- Python packages: `rich`, `numpy`, `pillow`
- Optional Python packages: `setproctitle`, `mutagen`, `rapidfuzz`
- For Spotify imports / downloads:
  - `ffmpeg` (and `ffprobe`) plus `yt-dlp` (`pip install 'mp3play[download]'` or `pip install yt-dlp`)
  - A JavaScript runtime (`node`, `deno`, `bun`, or `qjs`) for YouTube JS challenge solving (`mp3play` auto-detects runtimes on `PATH` and in common user-local/shell-rc locations such as `nvm`, `fnm`, `volta`, `mise`, `asdf`, `pi-node`, `.deno`, and `.bun`, even when launched from Chrome without `.bashrc`)
  - Optional: Spotify Web API credentials (`SPOTIFY_CLIENT_ID` / `SPOTIFY_CLIENT_SECRET`) or the bundled Chrome extension for playlists with 100+ songs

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

To also register the daemon-free Chrome Native Messaging host for the bundled Spotify Chrome extension:

```bash
./chrome-extension/install-native-host.sh
```

Custom prefix or uninstall:

```bash
PREFIX=/usr/local ./install.sh
./install.sh --uninstall
```

### Pip install

```bash
pip install .
```

You can also run `./bin/mp3play` directly from a repository checkout without installing.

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

# Spotify track/album/playlist import (reuses ~/Music matches, downloads missing in parallel as Opus)
mp3play "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"
mp3play "https://open.spotify.com/album/4aawyAB9vmqN3uQ7FjRGTy"
mp3play "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"
mp3play --tui-import ~/Downloads/playlist.mp3play.json
mp3play --format m4a --quality 256 --save-config
mp3play --music-dir ~/Music --no-download "https://open.spotify.com/playlist/..."

# Authentication status & persistent YouTube / Spotify credentials
mp3play --auth-status
mp3play --cookies-from-browser firefox --save-auth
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
| `-v`, `--volume <num>` | Initial volume (`0.0` to `2.0`; values `> 2` read as `%`) |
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
| `--tui-import` | Launch directly into the dashboard TUI and run Spotify / `.mp3play.json` imports live |
| `--download-format`, `--format <fmt>` | Audio format for downloads: `opus` (default), `m4a`, `mp3`, or `flac` |
| `--download-quality`, `--quality <q>` | Bitrate/quality for transcoded downloads (`128`, `192`, `256`, `320`, or `best`/`0`) |
| `--cookies-from-browser <browser[:profile]>` | Browser cookies passed to `yt-dlp` for YouTube auth (e.g. `firefox`, `chrome:Profile 2`, or Chrome profile display name) |
| `--cookies <file>` | Netscape `cookies.txt` file passed to `yt-dlp` for YouTube auth |
| `--spotify-client-id <id>`, `--spotify-client-secret <secret>` | Spotify Web API credentials (combine with `--save-auth` to persist) |
| `--auth-status`, `--save-auth` / `--save-config`, `--auth-clear <target>` | Inspect, persist (`0o600`), or clear saved download/auth settings (`all`, `youtube`, `browser`, `cookies`, `spotify`) |

## Controls

### NORMAL Mode (command prompt)

Type a command and press `Enter`. Press `Tab` to autocomplete, `Up`/`Down` for history, and `Esc` to clear the line. On an empty prompt, press `m` for `MENU` mode or `?` for help.

- **Seeking**: `goto 12:30`, `12:30`, `1:02:03`, `90`, `45m`, `+30`, `-15`, `+1:00`, `50%`
- **Playback**: `next [n]`, `prev [n]`, `t <n|+n|-n>`, `pause`, `play`, `vol <num|mute|max>`, `mute`, `speed <rate>`, `balance <val>`, `rg [on|off]`
- **Looping & Queue**: `ab [a|b|clear]`, `queue <n>`, `qlist`, `qclear`, `shuffle [on|off]`, `repeat [off|all|one]`
- **Library**: `/<text>` (search), `list`, `status`, `meta`, `sort <key> [desc]`, `filter <query>`, `add [-r] <path|spotify-url>`, `rm [n]`, `dedupe`, `fav`, `bm [name|load|del|list]`, `export <file>`
- **Spotify (`sp`, `spot`)**: `spotify` (open paste modal), `spotify <url|.mp3play.json>` (or paste a bare Spotify URL/URI), `spotify add <url>`, `spotify replace <url>`, `spotify dir [path]`, `spotify download [on|off|toggle]`, `spotify format [opus|m4a|mp3|flac] [quality]`, `spotify quality [128|192|256|320|best]`, `spotify failed`, `spotify retry [all|retryable]`, `spotify status`, `spotify cancel` (also top-level `format`/`fmt`, `quality`/`qual`)
- **Authentication**: `auth` / `auth status`, `auth browser <name[:profile]>`, `auth cookies <file>`, `auth spotify <id> <secret>`, `auth clear [target]` (also `spotify auth ...`)
- **Interface & Timer**: `theme <name|next|list>`, `view <compact|dashboard|toggle>`, `viz <style|next>`, `art [on|off]`, `eq [preset|set <band> <dB>|on|off|reset]`, `timer <30m|3t|off>`, `help`, `q`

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

## Spotify Import, Chrome Extension & Downloader Architecture

`mp3play` accepts Spotify **tracks**, **albums**, **playlists** (URLs or `spotify:` URIs), and local **`.mp3play.json`** tracklists:

1. **Metadata resolution**: uses the Spotify Web API when credentials are configured, the public embed endpoint as a zero-config fallback, or the bundled **Chrome extension** (`chrome-extension/`) to read **all 100+ tracks** (including private playlists and Liked Songs) directly from Spotify Web Player's Pathfinder v2 network responses with no background daemon.
2. **Local library dedupe**: scans `~/Music/` **non-recursively** using a loose canonical song hash (`mp3play:v1:<sha256(canonical_title + 0x1f + canonical_primary_artist)>`) cached in `~/.cache/mp3play/library.sqlite3`. Matching songs are reused immediately, including repeated playlist entries.
3. **High-concurrency per-song download pipeline**:
   - Spawns **one lightweight worker per missing song** (with automatic `RLIMIT_NOFILE` headroom and scaled fragment concurrency).
   - Searches YouTube directly via InnerTube over a shared keep-alive session and prioritizes the **highest view count** among strong matching candidates (while preserving version, duration, artist, and preview guards, with strict SoundCloud fallback).
   - Runs slim 6-extractor `YoutubeDL` instances sharing a single pooled `RequestDirector`, single `SSLContext`, single `cookiejar`, single-flight shared YouTube client config (`ytcfg`), player JS (`base.js`), `sts`, and `sigfuncs` caches, a paced 24-slot stream-info metadata gate (`extract_info`) with full parallel audio transfers, and a single persistent Node.js JS-challenge worker (`~0.5 ms` warm solves) with automatic user-local/shell-rc runtime discovery.
   - Remuxes native YouTube Opus/M4A streams with `ffmpeg -c:a copy` (or CPU-bounded transcoding when needed), embeds Spotify metadata and album cover art across `opus`, `m4a`, `mp3`, and `flac`, and atomically writes flat files into `~/Music/` as `<Artist> - <Title>.<ext>`.
4. **Live granular progress & recovery**: tracks each song through `searching → resolving → downloading → converting/tagging → done` with 8x sub-cell Unicode progress bars, live stage counts, and aggregate download speed. Failed tracks are classified with actionable hints and can be inspected (`[i]` / `spotify failed`) or retried (`[f]` / `Ctrl-R` / `spotify retry`) without losing downloaded songs.

### Chrome Extension (100+ songs, no daemon)

1. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select [`chrome-extension/`](chrome-extension/).
2. Run `./install.sh && ./chrome-extension/install-native-host.sh`.
3. Open any Spotify playlist, album, or **Liked Songs** on `open.spotify.com`, click the **mp3play** extension icon, and click **Read All & Open mp3play TUI** (or **Save `.mp3play.json`** and run `mp3play --tui-import <file>`).

See [chrome-extension/README.md](chrome-extension/README.md) and [docs/spotify-import.md](docs/spotify-import.md) for full details, in-player modal controls, and troubleshooting.

### Authentication (YouTube & Spotify, optional)

Persist credentials from the CLI or NORMAL mode (`config.json` is saved with `0o600` permissions and secrets are redacted from command history):

```bash
mp3play --auth-status
mp3play --cookies-from-browser firefox --save-auth
mp3play --cookies ~/youtube-cookies.txt --save-auth
mp3play --spotify-client-id <id> --spotify-client-secret <secret> --save-auth
```

Or configure via environment variables (`MP3PLAY_COOKIES_FROM_BROWSER`, `MP3PLAY_COOKIES`, `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`) or `~/.config/mp3play/config.json`:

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

## Configuration & Data

Files follow XDG directories:

- Config: `~/.config/mp3play/config.json` (or `config.toml`)
- Session, favorites, bookmarks, history: `~/.local/state/mp3play/`
- Metadata & cover art cache: `~/.cache/mp3play/metadata.sqlite3`
- Non-recursive Spotify library index: `~/.cache/mp3play/library.sqlite3`
- Chrome extension `.mp3play.json` imports: `~/.cache/mp3play/imports/`

## Tests

```bash
PYTHONPATH=lib:. python3 -m unittest discover -s tests -p 'test_*.py' -v
```

## License

GNU General Public License v3.0. See [LICENSE.md](LICENSE.md).
