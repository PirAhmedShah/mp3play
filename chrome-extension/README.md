# mp3play Chrome Extension (Spotify Playlist Importer)

Read **all 100+ songs** from any open Spotify Web Player tab (public playlists, private playlists, albums, Liked Songs) and launch the **`mp3play` TUI** to download and play them — with **no background listening daemon** and **no Spotify API credentials**.

## How it works (no daemon)

1. A lightweight `MAIN`-world hook (`net_hook.js`) observes Spotify Web Player's live Pathfinder v2 network responses (`api-partner.spotify.com/pathfinder/v2/query`) as your open `open.spotify.com` tab loads. When you click **Read All & Open mp3play TUI**, it automatically paginates the remaining tracks over the network in exact order (no scrolling needed, exact millisecond durations, 640px covers, and unavailable/restricted items cleanly skipped). If a tab was already open before reload or no network template is available, it automatically falls back to DOM scanning.
2. Chrome uses **Native Messaging** (`com.mp3play.host`) to spawn `mp3play-native-host` on demand, pipe the tracklist JSON over `stdin`, save a `.mp3play.json` file into `~/.cache/mp3play/imports/`, open your terminal running `mp3play --tui-import <file>`, and immediately exit.

## One-time setup

### 1. Load the extension in Chrome

1. Open `chrome://extensions`
2. Enable **Developer mode** (top right)
3. Click **Load unpacked** and select this `chrome-extension/` folder

### 2. Install `mp3play` & register the Chrome Native Messaging host

From the repository root:

```bash
./install.sh
./chrome-extension/install-native-host.sh
```

> If you don't run `./install.sh`, `./chrome-extension/install-native-host.sh` still works directly against the repo checkout's `bin/mp3play-native-host`.
>
> To target a specific Chromium-based browser, pass `--browser chrome|chromium|brave|edge|vivaldi|all`. To remove the manifest later, run `bin/mp3play-native-host --uninstall`.

## Usage

1. Open any Spotify playlist (even 500+ songs), album, or **Liked Songs** on `https://open.spotify.com/`.
2. Click the **mp3play** extension icon.
3. Click **Read All & Open mp3play TUI**.
4. Your terminal opens straight into the `mp3play` dashboard TUI, downloads any missing tracks in parallel into `~/Music/`, and starts playing track 1 in exact playlist order. `mp3play` automatically discovers user-local JS runtimes (`node`/`deno`/`bun`/`qjs` from `.bashrc`/`.profile`/`.zshrc`, `nvm`, `fnm`, `volta`, `mise`, `asdf`, `pi-node`, etc.) even when launched from Chrome without an interactive shell `PATH`.

### Fallback without Native Messaging

Click **Save `.mp3play.json`** in the popup to download the tracklist file, then run:

```bash
mp3play --tui-import ~/Downloads/<playlist>.mp3play.json
```

Or import it inside an already-running `mp3play` session via `spotify ~/Downloads/<playlist>.mp3play.json` or the `S` modal.

See the main [README.md](../README.md) and [docs/spotify-import.md](../docs/spotify-import.md) for full player controls, formats, and troubleshooting.
