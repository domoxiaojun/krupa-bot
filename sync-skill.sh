#!/usr/bin/env bash
# Sync clean zero-secret colab-g4-basalt-skill into ./skill/ (default) or distribute
# ./skill + ./comfy-media-skill to all local mirrors + ../colab-g4-basalt-skill.zip (--distribute).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
DISTRIBUTE=0
if [[ "${1:-}" == "--distribute" ]]; then
  DISTRIBUTE=1
  shift
fi
SRC="${1:-$PARENT/colab-g4-basalt-skill}"
DST="$ROOT/skill"

copy_clean() {
  local src="$1" dst="$2"
  [[ -d "$src" ]] || { echo "ERROR: source skill directory not found: $src" >&2; exit 1; }
  rm -rf "$dst"
  mkdir -p "$dst"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a \
      --exclude '__pycache__/' \
      --exclude '*.py[cod]' \
      --exclude '.DS_Store' \
      --exclude '.env' \
      --exclude '.env.*' \
      --exclude '*.env' \
      --exclude '*.token' \
      --exclude '*.key' \
      --exclude '*.pem' \
      --exclude 'ssh-tunnel.key*' \
      --exclude 'ssh-tunnel.known_hosts*' \
      --exclude 'logs/' \
      "$src/" "$dst/"
  else
    cp -R "$src/." "$dst/"
    find "$dst" \( -name '__pycache__' -o -name '*.py[cod]' -o -name '.DS_Store' -o -name '.env' -o -name '.env.*' -o -name '*.env' -o -name '*.token' -o -name '*.key' -o -name '*.pem' -o -name 'ssh-tunnel.key*' -o -name 'ssh-tunnel.known_hosts*' -o -name 'logs' \) -exec rm -rf {} +
  fi
  chmod +x "$dst"/scripts/*.sh "$dst"/scripts/*.py 2>/dev/null || true
}

if (( DISTRIBUTE == 0 )); then
  [[ -d "$SRC" ]] || { echo "ERROR: source skill directory not found: $SRC" >&2; exit 1; }
  copy_clean "$SRC" "$DST"
  if [[ -f "$DST/scripts/comfy_media.py" && -d "$ROOT/comfy-media-skill/scripts" ]]; then
    cp "$DST/scripts/comfy_media.py" "$ROOT/comfy-media-skill/scripts/comfy_media.py"
    chmod +x "$ROOT/comfy-media-skill/scripts/comfy_media.py"
  fi
  echo "[sync-skill] synced $SRC -> $DST"
  exit 0
fi

[[ -d "$DST" ]] || { echo "ERROR: $DST missing; run sync-skill.sh first" >&2; exit 1; }
copy_clean "$DST" "$PARENT/colab-g4-basalt-skill"
copy_clean "$DST" "$PARENT/.agents/skills/colab-g4-basalt"
if [[ -f "$DST/resources/env.example" && -f "$PARENT/colab-g4-basalt/.env.example" ]]; then
  cp "$DST/resources/env.example" "$PARENT/colab-g4-basalt/.env.example"
fi
if [[ -f "$DST/scripts/comfy_media.py" && -d "$ROOT/comfy-media-skill/scripts" ]]; then
  cp "$DST/scripts/comfy_media.py" "$ROOT/comfy-media-skill/scripts/comfy_media.py"
  chmod +x "$ROOT/comfy-media-skill/scripts/comfy_media.py"
fi
if [[ -d "$HOME/.agents/skills/comfy-media" && -d "$ROOT/comfy-media-skill" ]]; then
  copy_clean "$ROOT/comfy-media-skill" "$HOME/.agents/skills/comfy-media"
elif [[ ! -d "$HOME/.agents/skills/comfy-media" && -d "$ROOT/comfy-media-skill" ]]; then
  mkdir -p "$HOME/.agents/skills"
  copy_clean "$ROOT/comfy-media-skill" "$HOME/.agents/skills/comfy-media"
fi
python3 -B - "$PARENT/colab-g4-basalt-skill" "$PARENT/colab-g4-basalt-skill.zip" <<'ZIPPY'
import sys, zipfile
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
exclude_parts = {"__pycache__", ".DS_Store", "logs"}
def keep(p: Path) -> bool:
    if any(part in exclude_parts for part in p.parts):
        return False
    name = p.name
    if name in (".env", ".env.local") or name.endswith((".env", ".pyc", ".pyo", ".token", ".key", ".pem")):
        return False
    if name.startswith("ssh-tunnel."):
        return False
    return p.is_file()
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(src.rglob("*")):
        if keep(f):
            zf.write(f, Path(src.name) / f.relative_to(src))
print(f"[sync-skill] rebuilt {dst}")
ZIPPY
echo "[sync-skill] distributed $DST to all mirrors and rebuilt colab-g4-basalt-skill.zip"
