#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"

if [[ "${1:-}" == "--uninstall" ]]; then
    rm -f "$PREFIX/bin/mp3play" "$PREFIX/bin/mp3play-native-host"
    rm -rf "$PREFIX/lib/mp3play"
    echo "Removed mp3play from $PREFIX"
    exit 0
fi

mkdir -p "$PREFIX/bin" "$PREFIX/lib"
rm -rf "$PREFIX/lib/mp3play"
cp -a "$SCRIPT_DIR/lib/mp3play" "$PREFIX/lib/mp3play"
rm -rf "$PREFIX/lib/mp3play/__pycache__"
cp -a "$SCRIPT_DIR/bin/mp3play" "$PREFIX/bin/mp3play"
chmod 755 "$PREFIX/bin/mp3play"
if [[ -f "$SCRIPT_DIR/bin/mp3play-native-host" ]]; then
    cp -a "$SCRIPT_DIR/bin/mp3play-native-host" "$PREFIX/bin/mp3play-native-host"
    chmod 755 "$PREFIX/bin/mp3play-native-host"
fi

echo "Installed mp3play to $PREFIX/bin/mp3play"
case ":$PATH:" in
    *":$PREFIX/bin:"*) ;;
    *) echo "Note: add $PREFIX/bin to your PATH to run 'mp3play' directly." ;;
esac
