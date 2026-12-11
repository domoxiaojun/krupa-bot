#!/usr/bin/env bash
# Sync clean zero-secret colab-g4-basalt-skill into ./skill/ so colab-g4-tgbot is 100% self-contained.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:-$(cd "$ROOT/.." && pwd)/colab-g4-basalt-skill}"
DST="$ROOT/skill"

if [[ ! -d "$SRC" ]]; then
  echo "ERROR: source skill directory not found: $SRC" >&2
  exit 1
fi

rm -rf "$DST"
mkdir -p "$DST"

if command -v rsync >/dev/null 2>&1; then
  rsync -a \
    --exclude '__pycache__/' \
    --exclude '*.py[cod]' \
    --exclude '.DS_Store' \
    --exclude '.env' \
    --exclude '.env.*' \
    --exclude '*.token' \
    --exclude '*.key' \
    --exclude '*.pem' \
    --exclude 'ssh-tunnel.key*' \
    --exclude 'ssh-tunnel.known_hosts*' \
    --exclude 'logs/' \
    "$SRC/" "$DST/"
else
  cp -R "$SRC/." "$DST/"
  find "$DST" \( -name '__pycache__' -o -name '.DS_Store' -o -name '.env' -o -name '.env.*' -o -name '*.token' -o -name '*.key' -o -name '*.pem' -o -name 'ssh-tunnel.key*' -o -name 'ssh-tunnel.known_hosts*' \) -exec rm -rf {} +
fi

chmod +x "$DST"/scripts/*.sh "$DST"/scripts/*.py
echo "[sync-skill] synced $SRC -> $DST"
