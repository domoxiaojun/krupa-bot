#!/usr/bin/env bash
# Single-Source-of-Truth (SSOT) Skill sync & verification tool.
# SSOT lives inside Git-tracked `./skill/` (and `./comfy-media-skill/` for comfy_media.py).
#
# Modes:
#   ./sync-skill.sh --check [--ci]   Read-only parity check (exits non-zero on drift).
#   ./sync-skill.sh [--distribute]   Sync comfy_media.py -> ./skill, enforce parent symlinks,
#                                    sync ../colab-g4-basalt/.env.example & rebuild .zip.
#   ./sync-skill.sh --install-home   Explicitly install comfy-media-skill into ~/.agents/skills/comfy-media.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
SSOT="$ROOT/skill"
COMFY_SRC="$ROOT/comfy-media-skill/scripts/comfy_media.py"
COMFY_DST="$SSOT/scripts/comfy_media.py"

MODE="distribute"
CI_ONLY=0
INSTALL_HOME=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) MODE="check" ;;
    --ci) CI_ONLY=1 ;;
    --distribute) MODE="distribute" ;;
    --install-home) INSTALL_HOME=1 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1 (SSOT is always $SSOT; reverse overwrite was removed)" >&2
      exit 2
      ;;
  esac
  shift
done

run_py() {
  if command -v uv >/dev/null 2>&1; then
    uv run --no-project python -B "$@"
  else
    python3 -B "$@"
  fi
}

check_parity() {
  local fail=0
  if [[ ! -d "$SSOT" ]]; then
    echo "FAIL: SSOT missing: $SSOT" >&2
    return 1
  fi
  if ! cmp -s "$COMFY_SRC" "$COMFY_DST"; then
    echo "FAIL: comfy_media.py drift between comfy-media-skill/ and skill/" >&2
    fail=1
  fi
  if (( CI_ONLY == 1 )); then
    if (( fail == 0 )); then
      echo "[sync-skill] CI parity OK"
    fi
    return "$fail"
  fi

  local mirror
  for mirror in "$PARENT/colab-g4-basalt-skill" "$PARENT/.agents/skills/colab-g4-basalt"; do
    if [[ ! -e "$mirror" ]]; then
      echo "FAIL: mirror missing: $mirror" >&2
      fail=1
    elif [[ "$(cd "$mirror" && pwd -P)" != "$(cd "$SSOT" && pwd -P)" ]]; then
      if ! diff -rq --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' "$SSOT" "$mirror" >/dev/null; then
        echo "FAIL: mirror drift detected: $mirror != $SSOT" >&2
        fail=1
      fi
    fi
  done

  if [[ -f "$PARENT/colab-g4-basalt/.env.example" ]]; then
    if ! cmp -s "$SSOT/resources/env.example" "$PARENT/colab-g4-basalt/.env.example"; then
      echo "FAIL: colab-g4-basalt/.env.example drifted from skill/resources/env.example" >&2
      fail=1
    fi
  fi

  if [[ -f "$PARENT/colab-g4-basalt-skill.zip" ]]; then
    if ! run_py - "$SSOT" "$PARENT/colab-g4-basalt-skill.zip" <<'PY'
import sys, zipfile
from pathlib import Path
src, zp = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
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
disk = {str(p.relative_to(src)): p.read_bytes() for p in sorted(src.rglob("*")) if keep(p)}
with zipfile.ZipFile(zp, "r") as zf:
    zmap = {info.filename.split("/", 1)[1]: zf.read(info.filename) for info in zf.infolist() if not info.is_dir() and "/" in info.filename}
if set(disk) != set(zmap):
    print(f"FAIL: zip file list mismatch: missing={sorted(set(disk)-set(zmap))} extra={sorted(set(zmap)-set(disk))}", file=sys.stderr)
    raise SystemExit(1)
diffs = [k for k in sorted(disk) if disk[k] != zmap[k]]
if diffs:
    print(f"FAIL: zip content drift in: {diffs}", file=sys.stderr)
    raise SystemExit(1)
PY
    then
      fail=1
    fi
  fi

  if (( fail == 0 )); then
    echo "[sync-skill] full parity OK (SSOT=$SSOT)"
  fi
  return "$fail"
}

if [[ "$MODE" == "check" ]]; then
  check_parity
  exit $?
fi

[[ -d "$SSOT" ]] || { echo "ERROR: SSOT missing: $SSOT" >&2; exit 1; }
[[ -f "$COMFY_SRC" ]] || { echo "ERROR: comfy_media.py missing: $COMFY_SRC" >&2; exit 1; }

# 1. Keep skill/scripts/comfy_media.py identical to comfy-media-skill/scripts/comfy_media.py
cp "$COMFY_SRC" "$COMFY_DST"
chmod +x "$SSOT"/scripts/*.sh "$SSOT"/scripts/*.py 2>/dev/null || true

# 2. Link external workspace mirrors to SSOT using relative symlinks (zero duplicate copies)
ensure_symlink() {
  local link_path="$1" rel_target="$2"
  mkdir -p "$(dirname "$link_path")"
  if [[ -L "$link_path" && "$(readlink "$link_path")" == "$rel_target" ]]; then
    return 0
  fi
  if [[ -e "$link_path" || -L "$link_path" ]]; then
    rm -rf "$link_path"
  fi
  ln -s "$rel_target" "$link_path"
}

ensure_symlink "$PARENT/colab-g4-basalt-skill" "colab-g4-tgbot/skill"
ensure_symlink "$PARENT/.agents/skills/colab-g4-basalt" "../../colab-g4-tgbot/skill"

# 3. Keep local CLI workdir .env.example in sync
if [[ -d "$PARENT/colab-g4-basalt" && -f "$SSOT/resources/env.example" ]]; then
  cp "$SSOT/resources/env.example" "$PARENT/colab-g4-basalt/.env.example"
fi

# 4. Rebuild clean zero-secret distributable zip from SSOT (atomic write via temp file)
run_py - "$SSOT" "$PARENT/colab-g4-basalt-skill.zip" <<'ZIPPY'
import os, sys, tempfile, zipfile
from pathlib import Path
src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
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
fd, tmp_name = tempfile.mkstemp(prefix=".skill_zip_", suffix=".tmp", dir=str(dst.parent))
os.close(fd)
tmp_path = Path(tmp_name)
try:
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src.rglob("*")):
            if keep(f):
                zf.write(f, Path("colab-g4-basalt-skill") / f.relative_to(src))
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, dst)
finally:
    tmp_path.unlink(missing_ok=True)
print(f"[sync-skill] rebuilt {dst}")
ZIPPY

# 5. Optional explicit install to user $HOME (never touches $HOME unless requested)
if (( INSTALL_HOME == 1 )) && [[ -d "$ROOT/comfy-media-skill" ]]; then
  mkdir -p "$HOME/.agents/skills/comfy-media"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete --exclude '__pycache__/' --exclude '*.py[cod]' --exclude '.DS_Store' \
      "$ROOT/comfy-media-skill/" "$HOME/.agents/skills/comfy-media/"
  else
    rm -rf "$HOME/.agents/skills/comfy-media"
    cp -R "$ROOT/comfy-media-skill" "$HOME/.agents/skills/comfy-media"
  fi
  chmod +x "$HOME/.agents/skills/comfy-media/scripts/comfy_media.py" 2>/dev/null || true
  echo "[sync-skill] installed comfy-media into $HOME/.agents/skills/comfy-media"
fi

check_parity
