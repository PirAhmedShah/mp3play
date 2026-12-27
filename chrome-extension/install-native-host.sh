#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOST_BIN="$REPO_ROOT/bin/mp3play-native-host"

if [[ -x "$HOME/.local/bin/mp3play-native-host" ]]; then
    HOST_BIN="$HOME/.local/bin/mp3play-native-host"
fi

chmod 755 "$REPO_ROOT/bin/mp3play-native-host" 2>/dev/null || true

exec python3 "$REPO_ROOT/bin/mp3play-native-host" \
    --install \
    --manifest "$SCRIPT_DIR/manifest.json" \
    --host-path "$HOST_BIN" \
    "$@"
