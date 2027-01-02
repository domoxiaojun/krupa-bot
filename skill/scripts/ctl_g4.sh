#!/usr/bin/env bash
# Unified operations entrypoint for Colab G4 Basalt (status / restart-basalt / rebuild-basalt / logs / smoke).
# Designed for both interactive operators and headless bots (e.g., grok bot / TG bot).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_BASE="$(basename "$SCRIPT_DIR")"
if [[ -n "${COLAB_WORKDIR:-}" ]]; then
  WORKDIR="$COLAB_WORKDIR"
elif [[ -f "$SCRIPT_DIR/.env" ]]; then
  WORKDIR="$SCRIPT_DIR"
elif [[ "$SCRIPT_BASE" == "scripts" ]]; then
  WORKDIR="$PWD"
else
  WORKDIR="$SCRIPT_DIR"
fi

# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

load_dotenv_defaults "$WORKDIR/.env"

SCRIPTS_ROOT="$SCRIPT_DIR"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/apply_model_preset.sh"
KA_RUN_DIR="$WORKDIR/logs"
LOG_DIR="$WORKDIR/logs"
mkdir -p "$LOG_DIR"

DEFAULT_ACCOUNT="${COLAB_ACCOUNT:-acc1}"
DEFAULT_SESSION="${COLAB_SESSION:-g4_unbound}"
PEERS="${COLAB_KEEPALIVE_PEERS:-$DEFAULT_ACCOUNT}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4}"
BASALT_KEY="${BASALT_KEY:-}"
BASALT_PORT="${BASALT_PORT:-18060}"
LLAMA_RAG_ENABLED="${LLAMA_RAG_ENABLED:-1}"
LLAMA_EMBED_ALIAS="${LLAMA_EMBED_ALIAS:-qwen3-embed}"
LLAMA_RERANK_ALIAS="${LLAMA_RERANK_ALIAS:-qwen3-rerank}"
COMFYUI_ENABLED="${COMFYUI_ENABLED:-0}"
COMFYUI_PACKS="${COMFYUI_PACKS:-all}"
TUNNEL_MODE="$(printf '%s' "${TUNNEL_MODE:-cf}" | tr '[:upper:]' '[:lower:]')"
if [[ "$TUNNEL_MODE" != "cf" && "$TUNNEL_MODE" != "ssh" && "$TUNNEL_MODE" != "both" ]]; then
  echo "ERROR: invalid TUNNEL_MODE='$TUNNEL_MODE' (expected cf, ssh or both)" >&2
  exit 2
fi
PUBLIC_HOST="${PUBLIC_HOST:-your-domain.example.com}"
PUBLIC_URL="${PUBLIC_URL:-https://${PUBLIC_HOST}}"
SSH_TUNNEL_BIND_ADDR="${SSH_TUNNEL_BIND_ADDR:-127.0.0.1}"
SSH_TUNNEL_REMOTE_PORT="${SSH_TUNNEL_REMOTE_PORT:-$BASALT_PORT}"
SSH_LISTEN_HOST="$SSH_TUNNEL_BIND_ADDR"
case "$SSH_LISTEN_HOST" in
  0.0.0.0|"::"|"[::]"|"*") SSH_LISTEN_HOST="127.0.0.1" ;;
esac
SSH_CONNECT_HOST="$SSH_LISTEN_HOST"
if [[ "$SSH_CONNECT_HOST" == *:* && "$SSH_CONNECT_HOST" != \[*\] ]]; then
  SSH_CONNECT_HOST="[$SSH_CONNECT_HOST]"
fi
if [[ "$TUNNEL_MODE" == "ssh" ]]; then
  if [[ -n "${SSH_TUNNEL_URL:-}" ]]; then
    ENDPOINT_URL="${SSH_TUNNEL_URL%/}"
  else
    ENDPOINT_URL="http://${SSH_CONNECT_HOST}:${SSH_TUNNEL_REMOTE_PORT}"
  fi
else
  ENDPOINT_URL="${PUBLIC_URL%/}"
fi

usage() {
  cat <<'EOF'
Usage: ctl_g4.sh <command> [args...]

Commands:
  status [account] [session]                  Show multi-account usage/sessions, remote GPU/tmux/.boot_ready, endpoint health (cf/ssh), and keepalive status
  hw [--json] [--skip-preflight] [acc] [sess] Inspect remote GPU, host RAM/disk/CPU load, and inference process telemetry
  restart-basalt [account] [session]          Upload updated .env + boot_g4.py and hot-restart basalt-server (keeps active tunnel up)
  rebuild-basalt [account] [session]          Rebuild Basalt main from source and hot-restart basalt-server
  export-prebuilt [account] [session] [opts]  Export compiled sm_120 basalt/llama tarballs from a live G4 (--out-dir DIR --publish --repo OWNER/REPO --tag TAG --only both|basalt|llama)
  prune-models [--dry-run] [account] [sess]   Remove unused *.basalt model weights on Colab while keeping active/running weights
  logs <basalt|rag|video|comfyui|audio|rag-gateway|llama-embed|llama-rerank|tunnel|cf-tunnel|ssh-tunnel|boot|keepalive|all> [N] [account] [session]
                                              Print last N lines (default 50, >= 1) from remote/local logs (all = key logs of video/gateway/comfyui/audio/boot)
  attach-ssh [account] [session]              Attach the container SSH route to an existing Cloudflare deployment
  verify-ssh                                  Check the reverse tunnel and model authentication
  verify-routing [instance]                   Check strict local routing (instance pins the fleet gateway; emits one 1-token chat)
  smoke                                       Run auth (401/200) + OpenAI + Anthropic + /health smoke checks against ENDPOINT_URL
EOF
}

build_remote_env() {
  local nonce="$1"
  local env_file="$WORKDIR/.env"
  if [[ "$TUNNEL_MODE" == "ssh" ]]; then
    ALLOWED_HOSTS="${ALLOWED_HOSTS:-127.0.0.1,localhost}"
  else
    ALLOWED_HOSTS="${ALLOWED_HOSTS:-${PUBLIC_HOST},127.0.0.1,localhost}"
  fi
  export BASALT_KEY PUBLIC_HOST PUBLIC_URL ALLOWED_HOSTS TUNNEL_MODE MODEL_ALIAS
  [[ -n "${MODEL_SOURCE:-}" ]] && export MODEL_SOURCE
  [[ -n "${MODEL_HF_REPO:-}" ]] && export MODEL_HF_REPO
  [[ -n "${MODEL_NAME:-}" ]] && export MODEL_NAME
  BOOT_NONCE="$nonce" WORKDIR_ENV="$env_file" REMOTE_ENV_OUT="$LOG_DIR/remote.env" python3 -B - <<'PY'
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path

KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

def parse_dotenv_val(rhs: str) -> str:
    rhs = rhs.lstrip(" \t")
    n = len(rhs)
    i = 0
    in_sq = False
    in_dq = False
    after_q = False
    ws_start = None
    out = []
    while i < n:
        ch = rhs[i]
        if in_sq:
            if ch == "'":
                in_sq = False
                after_q = True
            else:
                out.append(ch)
        elif in_dq:
            if ch == '"':
                in_dq = False
                after_q = True
            elif ch == "\\" and i + 1 < n and rhs[i + 1] in ('"', "\\", "$", "`"):
                out.append(rhs[i + 1])
                i += 1
            else:
                out.append(ch)
        else:
            if ch == "'":
                in_sq = True
                ws_start = None
                after_q = False
            elif ch == '"':
                in_dq = True
                ws_start = None
                after_q = False
            elif ch == "\\" and i + 1 < n:
                out.append(rhs[i + 1])
                ws_start = None
                after_q = False
                i += 1
            elif ch == "#" and ((not out and not after_q) or ws_start is not None or after_q):
                if ws_start is not None:
                    del out[ws_start:]
                    ws_start = None
                break
            elif ch in (" ", "\t"):
                if ws_start is None:
                    ws_start = len(out)
                out.append(ch)
                after_q = False
            else:
                ws_start = None
                after_q = False
                out.append(ch)
        i += 1
    if ws_start is not None:
        del out[ws_start:]
    return "".join(out)

env_path = Path(os.environ["WORKDIR_ENV"])
out_path = Path(os.environ["REMOTE_ENV_OUT"])
vals = {}
if env_path.is_file():
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        s = raw_line.lstrip(" \t").rstrip("\r")
        if not s or s.startswith("#"):
            continue
        if s.startswith("export ") or s.startswith("export\t"):
            s = s[6:].lstrip(" \t")
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        if not KEY_RE.match(k):
            continue
        vals[k] = parse_dotenv_val(v)

passthrough_exact = {
    "BASALT_KEY", "HF_TOKEN", "BOOT_NONCE", "TUNNEL_MODE", "AUTO_PRUNE_INACTIVE_MODELS",
    "COMFYUI_EXTRA_LORAS", "COMFYUI_IDLE_UNLOAD_SEC",
}
passthrough_prefixes = ("BASALT_", "LLAMA_", "COMFYUI_", "AUDIO_", "PUBLIC_", "ALLOWED_HOSTS", "MODEL_", "COLAB_REMOTE_", "SSH_TUNNEL_", "HF_DOWNLOAD_")
passthrough_exclude = {"SSH_TUNNEL_KEY_FILE", "SSH_TUNNEL_KNOWN_HOSTS_FILE"}
allow_empty_override = {"COMFYUI_EXTRA_LORAS", "COMFYUI_EXTRA_ARGS", "BASALT_EXTRA_ARGS"}
lines = []
seen = {}

def emit(k, v):
    if not KEY_RE.match(k):
        print(f"ERROR: invalid env key {k!r}", file=sys.stderr)
        sys.exit(1)
    if "\n" in v or "\r" in v:
        print(f"ERROR: newline not allowed in {k}", file=sys.stderr)
        sys.exit(1)
    lines.append(f"{k}={shlex.quote(v)}")
    seen[k] = v

for k, v in vals.items():
    if k in passthrough_exclude:
        continue
    if k in passthrough_exact or k.startswith(passthrough_prefixes):
        if k in os.environ and (os.environ[k] != "" or k in allow_empty_override):
            v = os.environ[k]
        emit(k, v)
for k, v in os.environ.items():
    if k in passthrough_exclude:
        continue
    if k not in seen and (k in passthrough_exact or k.startswith(passthrough_prefixes)) and (v != "" or k in allow_empty_override):
        emit(k, v)

if not seen.get("BASALT_KEY", "").strip():
    print(f"ERROR: BASALT_KEY missing in environment and {env_path}", file=sys.stderr)
    sys.exit(1)

out_path.parent.mkdir(parents=True, exist_ok=True)
fd, tmp_name = tempfile.mkstemp(prefix=".remote.env.", dir=str(out_path.parent))
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(tmp_name, 0o600)
    os.replace(tmp_name, out_path)
    os.chmod(out_path, 0o600)
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
}

verify_model_endpoint() {
  local label="$1" base="$2" code
  shift 2
  local url="${base%/}/v1/models"
  local -a opts=(--silent --show-error --connect-timeout 4 --max-time 10 "$@")
  code=$(curl "${opts[@]}" -o /dev/null -w '%{http_code}' "$url") || { echo "$label endpoint: connection failed" >&2; return 1; }
  [[ "$code" == 401 ]] || { echo "$label endpoint: expected unauthenticated HTTP 401, got $code" >&2; return 1; }
  if ! curl "${opts[@]}" --fail -H "Authorization: Bearer ${BASALT_KEY:?BASALT_KEY required}" "$url" |
    python3 -B -c 'import json,sys; sys.exit(0 if any(m.get("id") == sys.argv[1] for m in json.load(sys.stdin)["data"]) else 1)' "$MODEL_ALIAS"; then
    echo "$label endpoint: authenticated model $MODEL_ALIAS unavailable" >&2
    return 1
  fi
  echo "$label endpoint: authenticated model $MODEL_ALIAS available"
}

verify_ssh_endpoint() {
  local base="${SSH_TUNNEL_URL:-http://${SSH_CONNECT_HOST}:${SSH_TUNNEL_REMOTE_PORT}}"
  local host_hdr="127.0.0.1"
  if [[ -n "${SSH_TUNNEL_URL:-}" ]]; then
    host_hdr="$(python3 -B -c 'import sys, urllib.parse; u = urllib.parse.urlsplit(sys.argv[1]); print(u.hostname or "127.0.0.1")' "$SSH_TUNNEL_URL")"
  fi
  verify_model_endpoint SSH "$base" --noproxy '*' -H "Host: ${host_hdr}"
}

verify_both_endpoints() {
  local result=0
  verify_model_endpoint Cloudflare "$PUBLIC_URL" || result=1
  verify_ssh_endpoint || result=1
  return "$result"
}

_CTL_TEMP_BUNDLES=()
_ctl_cleanup_temp_bundles() {
  local f
  for f in "${_CTL_TEMP_BUNDLES[@]}"; do
    [[ -n "$f" ]] && rm -f "$f" 2>/dev/null || true
  done
}
trap _ctl_cleanup_temp_bundles EXIT

cmd_attach_ssh() {
  local acc="${1:-$DEFAULT_ACCOUNT}" sess="${2:-$DEFAULT_SESSION}"
  local key="${SSH_TUNNEL_KEY_FILE:-$WORKDIR/ssh-tunnel.key}"
  local hosts="${SSH_TUNNEL_KNOWN_HOSTS_FILE:-$WORKDIR/ssh-tunnel.known_hosts}"
  [[ "$TUNNEL_MODE" == both && -s "$key" && -s "$hosts" ]] || { echo 'attach-ssh requires both mode, tunnel key and pinned host key' >&2; return 1; }
  build_remote_env "attach-$(date +%s)-$$"
  local bundle="$LOG_DIR/.attach_bundle_$$.tar.gz"
  _CTL_TEMP_BUNDLES+=("$bundle")
  BUNDLE_OUT="$bundle" BUNDLE_BOOT_PY="$SCRIPTS_ROOT/boot_g4.py" \
    BUNDLE_REMOTE_ENV="$LOG_DIR/remote.env" BUNDLE_HOSTS="$hosts" BUNDLE_KEY="$key" \
    python3 -B - <<'PY'
import os, tarfile, tempfile
from pathlib import Path

out_path = Path(os.environ["BUNDLE_OUT"])
items = [
    (Path(os.environ["BUNDLE_BOOT_PY"]), "attach_boot.py", 0o755),
    (Path(os.environ["BUNDLE_BOOT_PY"]).with_name("model_catalog.py"), "model_catalog.py", 0o644),
    (Path(os.environ["BUNDLE_BOOT_PY"]).with_name("model_catalog.json"), "model_catalog.json", 0o644),
    (Path(os.environ["BUNDLE_REMOTE_ENV"]), "attach.env", 0o600),
    (Path(os.environ["BUNDLE_REMOTE_ENV"]), ".env", 0o600),
    (Path(os.environ["BUNDLE_HOSTS"]), "ssh-tunnel.known_hosts", 0o600),
    (Path(os.environ["BUNDLE_KEY"]), "ssh-tunnel.key", 0o600),
]
fd, tmp_name = tempfile.mkstemp(prefix=".attach.", suffix=".tar.gz", dir=str(out_path.parent))
os.close(fd)
try:
    os.chmod(tmp_name, 0o600)
    with tarfile.open(tmp_name, "w:gz") as tf:
        for src, arcname, perm in items:
            ti = tf.gettarinfo(str(src), arcname=arcname)
            ti.mode = perm; ti.uid = 0; ti.gid = 0; ti.uname = ""; ti.gname = ""
            with open(src, "rb") as fh:
                tf.addfile(ti, fh)
    os.replace(tmp_name, out_path)
    os.chmod(out_path, 0o600)
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
  local up_rc=0
  noproxy_colab_timeout 90 -a "$acc" upload -s "$sess" "$bundle" /content/work/.deploy_bundle.tar.gz || up_rc=$?
  rm -f "$bundle" 2>/dev/null || true
  if (( up_rc != 0 )); then
    return "$up_rc"
  fi
  noproxy_colab_timeout 120 -a "$acc" exec -s "$sess" --timeout 90 <<'PYATTACH'
import os, shutil, subprocess, tarfile, tempfile
from pathlib import Path

bundle = Path('/content/work/.deploy_bundle.tar.gz')
deploy_dir = Path('/content/colab-g4-basalt')
work_dir = Path('/content/work')
deploy_dir.mkdir(parents=True, exist_ok=True)
work_dir.mkdir(parents=True, exist_ok=True)
if bundle.is_file():
    stage = Path(tempfile.mkdtemp(prefix='.attach_stage_', dir=str(work_dir)))
    try:
        with tarfile.open(bundle, 'r:gz') as tf:
            for m in tf.getmembers():
                if not m.isfile() or '/' in m.name or '\\' in m.name or m.name in ('', '.', '..'):
                    raise RuntimeError(f'unsafe tar member: {m.name}')
            tf.extractall(path=stage)
        secrets = {'ssh-tunnel.key', 'ssh-tunnel.known_hosts'}
        for f in stage.iterdir():
            if not f.is_file():
                continue
            dst = deploy_dir / f.name
            tmp = deploy_dir / f'.{f.name}.tmp.{os.getpid()}'
            shutil.copy2(f, tmp)
            os.chmod(tmp, 0o600 if (f.name in secrets or f.name.endswith('.env')) else 0o755)
            os.replace(tmp, dst)
            if f.name in secrets:
                wdst = work_dir / f.name
                wtmp = work_dir / f'.{f.name}.tmp.{os.getpid()}'
                shutil.copy2(f, wtmp)
                os.chmod(wtmp, 0o600)
                os.replace(wtmp, wdst)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        bundle.unlink(missing_ok=True)

try:
    subprocess.run(['bash','-ec','cd /content/colab-g4-basalt; chmod 600 attach.env .env /content/work/ssh-tunnel.key; set -a; source attach.env; set +a; exec python3 attach_boot.py --attach-ssh'],check=True)
finally:
    for p in ('/content/colab-g4-basalt/attach.env',):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
PYATTACH
  verify_both_endpoints
}

cmd_status() {
  local acc="${1:-$DEFAULT_ACCOUNT}"
  local sess="${2:-$DEFAULT_SESSION}"

  echo "=== Colab Accounts ($PEERS) ==="
  for p in $PEERS; do
    echo "--- [$p] usage ---"
    run_with_timeout 20 colab -a "$p" usage 2>&1 || true
    echo "--- [$p] sessions ---"
    run_with_timeout 20 colab -a "$p" sessions 2>&1 || true
  done

  echo "=== Remote Runtime ($acc/$sess) ==="
  if noproxy_colab_timeout 20 -a "$acc" sessions </dev/null 2>&1 | awk -v name="[$sess]" '$1 == name {found=1} END {exit !found}'; then
    noproxy_colab_timeout 45 -a "$acc" exec -s "$sess" --timeout 30 <<'PY' || true
import subprocess
from pathlib import Path
print("--- nvidia-smi ---")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
print("--- tmux ls ---")
print(subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout.strip() or "(no tmux sessions)")
print("--- service procs ---")
print(subprocess.run(r"ps -eo pid,stat,args | grep -E 'basalt|cloudflared|run_ssh_tunnel|ssh-tunnel\.key|serve\.server|boot_g4|llama-server|rag_gateway|ComfyUI/main\.py|audio_server\.py' | grep -v grep", shell=True, capture_output=True, text=True).stdout.strip() or "(none)")
print("--- .boot_ready ---")
rp = Path("/content/work/.boot_ready")
print(rp.read_text(encoding="utf-8").strip() if rp.is_file() else "(missing)")
PY
  else
    echo "(session $acc/$sess is not currently active)"
  fi

  echo "=== Endpoint (${TUNNEL_MODE}: ${ENDPOINT_URL}) ==="
  if [[ "$TUNNEL_MODE" == "ssh" || "$TUNNEL_MODE" == "both" ]]; then
    SSH_CHECK_HOST="$SSH_LISTEN_HOST" SSH_CHECK_PORT="$SSH_TUNNEL_REMOTE_PORT" python3 -B - <<'PY'
import os, socket
h = os.environ["SSH_CHECK_HOST"]
p = int(os.environ["SSH_CHECK_PORT"])
try:
    with socket.create_connection((h, p), timeout=2):
        print(f"local_listen: {h}:{p} (open)")
except OSError as exc:
    print(f"local_listen: {h}:{p} (closed: {exc})")
PY
  fi
  local hc mc
  rm -f "$LOG_DIR/ctl_health.json" "$LOG_DIR/ctl_models.json"
  hc="$(curl_endpoint -s -o "$LOG_DIR/ctl_health.json" -w '%{http_code}' --connect-timeout 8 --max-time 15 "${ENDPOINT_URL}/health" || true)"
  echo "/health -> HTTP $hc $(tr -d '\n' < "$LOG_DIR/ctl_health.json" 2>/dev/null | head -c 200)"
  if [[ -n "$BASALT_KEY" ]]; then
    mc="$(curl_endpoint -s -o "$LOG_DIR/ctl_models.json" -w '%{http_code}' --connect-timeout 8 --max-time 15 -H "Authorization: Bearer $BASALT_KEY" "${ENDPOINT_URL}/v1/models" || true)"
    echo "/v1/models -> HTTP $mc $(tr -d '\n' < "$LOG_DIR/ctl_models.json" 2>/dev/null | head -c 200)"
  else
    echo "/v1/models -> skipped (BASALT_KEY not set in environment or $WORKDIR/.env)"
  fi

  echo "=== Local Keepalive ($KA_RUN_DIR) ==="
  for p in $PEERS; do
    local pidf="$KA_RUN_DIR/keepalive-${p}-${sess}.pid"
    local stf="$KA_RUN_DIR/keepalive-${p}-${sess}.status"
    local logf="$KA_RUN_DIR/keepalive-${p}-${sess}.log"
    if [[ -f "$pidf" || -f "$stf" ]]; then
      local kpid="" alive="dead" kcmd=""
      [[ -f "$pidf" ]] && kpid="$(tr -d '[:space:]' < "$pidf" 2>/dev/null || true)"
      if [[ -n "$kpid" ]] && kill -0 "$kpid" 2>/dev/null; then
        kcmd="$(ps -p "$kpid" -o command= 2>/dev/null || true)"
        if [[ "$kcmd" == *"box-keepalive-g4.sh"* ]]; then
          alive="alive"
        else
          alive="stale_pid"
        fi
      fi
      echo "[$p/$sess] pid=${kpid:-none}($alive) status=$(cat "$stf" 2>/dev/null || echo none)"
      if [[ -f "$logf" ]]; then
        tail -n 3 "$logf"
      fi
    fi
  done
}

cmd_restart_basalt() {
  local rebuild_flag="$1"
  local acc="${2:-$DEFAULT_ACCOUNT}"
  local sess="${3:-$DEFAULT_SESSION}"
  local nonce
  nonce="hot-${rebuild_flag}-$(date +%s)-$$"
  build_remote_env "$nonce"

  echo "[ctl_g4] bundling & uploading remote.env + boot_g4.py + rag_gateway.py + comfy_workflows.py + audio_server.py to $acc/$sess (nonce=$nonce)"
  local bundle="$LOG_DIR/.restart_bundle_$$.tar.gz"
  _CTL_TEMP_BUNDLES+=("$bundle")
  BUNDLE_OUT="$bundle" BUNDLE_SCRIPTS_ROOT="$SCRIPTS_ROOT" BUNDLE_REMOTE_ENV="$LOG_DIR/remote.env" \
    python3 -B - <<'PY'
import os, tarfile, tempfile
from pathlib import Path

out_path = Path(os.environ["BUNDLE_OUT"])
scripts_root = Path(os.environ["BUNDLE_SCRIPTS_ROOT"])
items = [
    (scripts_root / "boot_g4.py", "boot_g4.py", 0o755),
    (scripts_root / "rag_gateway.py", "rag_gateway.py", 0o755),
    (scripts_root / "comfy_workflows.py", "comfy_workflows.py", 0o755),
    (scripts_root / "model_catalog.py", "model_catalog.py", 0o644),
    (scripts_root / "model_catalog.json", "model_catalog.json", 0o644),
    (Path(os.environ["BUNDLE_REMOTE_ENV"]), ".env", 0o600),
]
audio_py = scripts_root / "audio_server.py"
if audio_py.is_file():
    items.append((audio_py, "audio_server.py", 0o755))

fd, tmp_name = tempfile.mkstemp(prefix=".restart.", suffix=".tar.gz", dir=str(out_path.parent))
os.close(fd)
try:
    os.chmod(tmp_name, 0o600)
    with tarfile.open(tmp_name, "w:gz") as tf:
        for src, arcname, perm in items:
            ti = tf.gettarinfo(str(src), arcname=arcname)
            ti.mode = perm; ti.uid = 0; ti.gid = 0; ti.uname = ""; ti.gname = ""
            with open(src, "rb") as fh:
                tf.addfile(ti, fh)
    os.replace(tmp_name, out_path)
    os.chmod(out_path, 0o600)
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
PY
  local up_rc=0
  noproxy_colab_timeout 90 -a "$acc" upload -s "$sess" "$bundle" /content/work/.deploy_bundle.tar.gz || up_rc=$?
  rm -f "$bundle" 2>/dev/null || true
  if (( up_rc != 0 )); then
    return "$up_rc"
  fi

  local -a extra_args=("--restart-basalt-only")
  [[ "$rebuild_flag" == "rebuild" ]] && extra_args=("--rebuild-basalt" "--restart-basalt-only")

  echo "[ctl_g4] running boot_g4.py ${extra_args[*]} on $acc/$sess"
  {
    python3 -B -c 'import json, sys; print(f"extra_args = {json.dumps(sys.argv[1:])}")' "${extra_args[@]}"
    cat <<'PY'
import fcntl, os, shlex, shutil, signal, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

bundle = Path("/content/work/.deploy_bundle.tar.gz")
deploy_dir = Path("/content/colab-g4-basalt")
work_dir = Path("/content/work")
deploy_dir.mkdir(parents=True, exist_ok=True)
work_dir.mkdir(parents=True, exist_ok=True)
if bundle.is_file():
    stage = Path(tempfile.mkdtemp(prefix=".restart_stage_", dir=str(work_dir)))
    try:
        with tarfile.open(bundle, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or "/" in m.name or "\\" in m.name or m.name in ("", ".", ".."):
                    raise RuntimeError(f"unsafe tar member: {m.name}")
            tf.extractall(path=stage)
        for f in stage.iterdir():
            if not f.is_file():
                continue
            dst = deploy_dir / f.name
            tmp = deploy_dir / f".{f.name}.tmp.{os.getpid()}"
            shutil.copy2(f, tmp)
            os.chmod(tmp, 0o600 if f.name == ".env" else 0o755)
            os.replace(tmp, dst)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        bundle.unlink(missing_ok=True)

def _collect_descendants(root_pid):
    seen, queue, order = set(), [root_pid], []
    while queue:
        pid = queue.pop(0)
        if pid in seen or pid <= 1:
            continue
        seen.add(pid)
        order.append(pid)
        tdir = Path(f"/proc/{pid}/task")
        if tdir.is_dir():
            for cf in tdir.glob("*/children"):
                try:
                    for tok in cf.read_text(errors="ignore").split():
                        if tok.isdigit() and int(tok) not in seen:
                            queue.append(int(tok))
                except OSError:
                    pass
    return order

lock_path = Path("/content/work/.boot_g4.lock")
if lock_path.exists():
    lf = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except BlockingIOError:
        pids = []
        for p in (lock_path, Path("/content/colab-g4-basalt/logs/boot_g4.pid")):
            try:
                raw = p.read_text(encoding="utf-8").strip()
                if raw.isdigit() and int(raw) not in pids:
                    pids.append(int(raw))
            except OSError:
                pass
        my_pid = os.getpid()
        my_pgid = os.getpgid(0)
        for pid in pids:
            if pid == my_pid:
                continue
            try:
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", errors="ignore")
            except OSError:
                continue
            if "boot_g4.py" not in cmdline:
                continue
            tree = [tpid for tpid in _collect_descendants(pid) if tpid != my_pid]
            pgids = set()
            for tpid in tree:
                try:
                    pg = os.getpgid(tpid)
                    if pg != my_pgid:
                        pgids.add(pg)
                except OSError:
                    pass
            print(f"[ctl_g4] superseding stale boot_g4.py pid={pid} (tree={len(tree)})", flush=True)
            for tpid in tree:
                try:
                    os.kill(tpid, signal.SIGTERM)
                except OSError:
                    pass
            for pg in pgids:
                try:
                    os.killpg(pg, signal.SIGTERM)
                except OSError:
                    pass
            deadline = time.time() + 3.0
            while time.time() < deadline:
                if not any(Path(f"/proc/{tpid}").exists() for tpid in tree):
                    break
                time.sleep(0.2)
            for tpid in _collect_descendants(pid):
                if tpid != my_pid and tpid not in tree:
                    tree.append(tpid)
                    try:
                        pg = os.getpgid(tpid)
                        if pg != my_pgid:
                            pgids.add(pg)
                    except OSError:
                        pass
            for tpid in tree:
                try:
                    os.kill(tpid, signal.SIGKILL)
                except OSError:
                    pass
            for pg in pgids:
                try:
                    os.killpg(pg, signal.SIGKILL)
                except OSError:
                    pass
        acquired = False
        for _ in range(25):
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                acquired = True
                break
            except BlockingIOError:
                time.sleep(0.2)
        if not acquired:
            print("[ctl_g4] ERROR: .boot_g4.lock remains held by another boot_g4.py; refusing concurrent restart", flush=True)
            raise SystemExit(75)
    finally:
        lf.close()

boot_args = " ".join(shlex.quote(a) for a in extra_args)
cmd = (
    "mkdir -p /content/colab-g4-basalt/logs && chmod 600 /content/colab-g4-basalt/.env && "
    "set -a && source /content/colab-g4-basalt/.env && set +a && "
    "set -o pipefail && "
    f"python3 -u /content/colab-g4-basalt/boot_g4.py {boot_args} 2>&1 | tee -a /content/colab-g4-basalt/logs/boot_g4.log"
)
rc = subprocess.call(["bash", "-lc", cmd])
if rc != 0:
    raise SystemExit(rc)
PY
  } | noproxy_colab_timeout 1830 -a "$acc" exec -s "$sess" --timeout 1800
  local _rv_ok=0 _rv_try=1 _health_json="$LOG_DIR/restart_health.json" _models_json="$LOG_DIR/restart_models.json"
  while (( _rv_try <= 12 )); do
    if [[ "$TUNNEL_MODE" == both ]]; then
      if verify_both_endpoints >/dev/null 2>&1 && \
        curl_endpoint -fsS --fail --connect-timeout 5 --max-time 10 -o "$_health_json" "${ENDPOINT_URL}/health" >/dev/null 2>&1 && \
        python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if bool(d.get("loaded", True)) and str(d.get("status","")).lower()=="ok" else 1)' "$_health_json" >/dev/null 2>&1; then
        _rv_ok=1; break
      fi
    else
      if curl_endpoint -fsS --fail --connect-timeout 5 --max-time 10 -H "Authorization: Bearer ${BASALT_KEY:?BASALT_KEY required}" -o "$_models_json" "${ENDPOINT_URL}/v1/models" >/dev/null 2>&1 && \
        python3 -B -c 'import json,sys; a=sys.argv[2]; sys.exit(0 if any(m.get("id") == a for m in json.load(open(sys.argv[1])).get("data", [])) else 1)' "$_models_json" "$MODEL_ALIAS" >/dev/null 2>&1 && \
        curl_endpoint -fsS --fail --connect-timeout 5 --max-time 10 -o "$_health_json" "${ENDPOINT_URL}/health" >/dev/null 2>&1 && \
        python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if bool(d.get("loaded", True)) and str(d.get("status","")).lower()=="ok" else 1)' "$_health_json" >/dev/null 2>&1; then
        _rv_ok=1; break
      fi
    fi
    sleep 5
    _rv_try=$((_rv_try + 1))
  done
  if (( _rv_ok != 1 )); then
    echo "[ctl_g4] post-restart endpoint verification failed after retries" >&2
    return 1
  fi
  echo "[ctl_g4] post-restart endpoint (${TUNNEL_MODE}) verified: /health loaded=true & model ${MODEL_ALIAS} ready"
}

cmd_logs() {
  local target="${1:-basalt}"
  local lines="${2:-50}"
  local acc="${3:-$DEFAULT_ACCOUNT}"
  local sess="${4:-$DEFAULT_SESSION}"
  if [[ ! "$lines" =~ ^[0-9]+$ ]] || (( 10#$lines < 1 )); then
    echo "Invalid line count: $lines (expected integer >= 1)" >&2
    exit 2
  fi
  lines=$((10#$lines))

  if [[ "$target" == "keepalive" ]]; then
    local f="$KA_RUN_DIR/keepalive-${acc}-${sess}.log"
    if [[ ! -f "$f" ]]; then
      echo "[keepalive] 尚未生成保活日志（部署就绪后自动启动三层保活）"
      return 0
    fi
    tail -n "$lines" "$f"
    return 0
  fi

  local -a rpaths=()
  case "$target" in
    basalt) rpaths=("/content/colab-g4-basalt/logs/basalt_server.log") ;;
    rag) rpaths=("/content/colab-g4-basalt/logs/rag_gateway.log" "/content/colab-g4-basalt/logs/llama_embed.log" "/content/colab-g4-basalt/logs/llama_rerank.log") ;;
    video) rpaths=("/content/colab-g4-basalt/logs/video_jobs.log") ;;
    all) rpaths=("/content/colab-g4-basalt/logs/boot_g4.log" "/content/colab-g4-basalt/logs/audio_server.log" "/content/colab-g4-basalt/logs/comfyui.log" "/content/colab-g4-basalt/logs/rag_gateway.log" "/content/colab-g4-basalt/logs/video_jobs.log") ;;
    comfyui) rpaths=("/content/colab-g4-basalt/logs/comfyui.log") ;;
    audio) rpaths=("/content/colab-g4-basalt/logs/audio_server.log") ;;
    rag-gateway) rpaths=("/content/colab-g4-basalt/logs/rag_gateway.log") ;;
    llama-embed) rpaths=("/content/colab-g4-basalt/logs/llama_embed.log") ;;
    llama-rerank) rpaths=("/content/colab-g4-basalt/logs/llama_rerank.log") ;;
    cf-tunnel) rpaths=("/content/colab-g4-basalt/logs/cloudflared.log") ;;
    ssh-tunnel) rpaths=("/content/colab-g4-basalt/logs/ssh_tunnel.log") ;;
    tunnel)
      if [[ "$TUNNEL_MODE" == "ssh" ]]; then
        rpaths=("/content/colab-g4-basalt/logs/ssh_tunnel.log")
      elif [[ "$TUNNEL_MODE" == "both" ]]; then
        rpaths=("/content/colab-g4-basalt/logs/cloudflared.log" "/content/colab-g4-basalt/logs/ssh_tunnel.log")
      else
        rpaths=("/content/colab-g4-basalt/logs/cloudflared.log")
      fi
      ;;
    boot) rpaths=("/content/colab-g4-basalt/logs/boot_g4.log") ;;
    *) echo "Unknown log target: $target (expected basalt|rag|video|comfyui|audio|rag-gateway|llama-embed|llama-rerank|tunnel|cf-tunnel|ssh-tunnel|boot|keepalive|all)" >&2; exit 2 ;;
  esac

  local logs_out="" logs_rc=0
  logs_out="$({
    python3 -B -c 'import json, sys; print(f"paths = {json.dumps(sys.argv[2:])}\nlines = {int(sys.argv[1])}")' "$lines" "${rpaths[@]}"
    cat <<'PY'
from pathlib import Path
for idx, raw_p in enumerate(paths):
    p = Path(raw_p)
    if len(paths) > 1:
        if idx > 0:
            print("")
        print(f"=== {p} ===")
    if not p.is_file():
        print("missing:", p)
    else:
        from collections import deque
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            tail = deque(fh, maxlen=lines)
        print("".join(tail).rstrip("\n"))
PY
  } | noproxy_colab_timeout 30 -a "$acc" exec -s "$sess" --timeout 25 2>&1)" || logs_rc=$?
  if (( logs_rc != 0 )) && grep -qE "Session '.*' not found|appears to be lost|No active sessions|NO_ACTIVE_SESSION" <<<"$logs_out"; then
    echo "[ctl_g4] NO_ACTIVE_SESSION: 当前没有活动的 Colab 会话（${acc}/${sess}），尚未抢占 G4 或会话已释放，无法读取远端 ${target} 日志；请先部署抢占 G4。"
    return 1
  fi
  printf '%s\n' "$logs_out"
  return "$logs_rc"
}

cmd_verify_routing() {
  : "${BASALT_KEY:?BASALT_KEY required}"
  # A fixed loopback destination, no redirects and no authorization in argv.
  # Never send a request to the old, permissive server unless it advertises auto.
  BASALT_KEY="$BASALT_KEY" ROUTE_PORT="$SSH_TUNNEL_REMOTE_PORT" ROUTE_INSTANCE="${1:-}" \
    uv run --offline --no-project python -B - <<'PY'
import http.client, json, os

instance = os.environ['ROUTE_INSTANCE']
port = 18092 if instance else int(os.environ['ROUTE_PORT'])
headers = {'Authorization': 'Bearer ' + os.environ['BASALT_KEY'], 'Content-Type': 'application/json'}
if instance:
    headers['X-G4-Instance'] = instance


def call(path, expected, model=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
    try:
        body = None if model is None else json.dumps({'model': model, 'messages': [{'role': 'user', 'content': 'OK'}], 'max_tokens': 1})
        conn.request('GET' if model is None else 'POST', path, body, headers)
        response = conn.getresponse()
        print(path, model or '', 'status:', response.status, 'served:', response.getheader('X-G4-Served-Model', '-'))
        if response.status != expected:
            raise SystemExit('routing status mismatch')
        if model == 'auto' and instance and response.getheader('X-G4-Instance') != instance:
            raise SystemExit('routing instance mismatch')
        return json.loads(response.read(2 << 20))
    finally:
        conn.close()


rows = call('/v1/models', 200)['data']
print('models:', ', '.join(m['id'] for m in rows))
chat = [m for m in rows if m.get('task') == 'chat' and m['id'] != 'auto']
if len(chat) != 1 or not any(m['id'] == 'auto' and m.get('dynamic') for m in rows):
    raise SystemExit('expected a single upgraded instance')
entry = chat[0]
for preset in entry.get('presets', []):
    assert call('/v1/models/' + preset, 200)['id'] == preset
path = '/v1/chat/completions'
call(path, 404, 'g4-unregistered-probe')
if entry['id'] in ('qwen4', 'muse-glimmer'):
    call(path, 503, 'qwen4' if entry['id'] == 'muse-glimmer' else 'muse-glimmer')
if call(path, 200, 'auto').get('model') != entry['id']:
    raise SystemExit('served model does not match catalog')
print('routing OK:', entry['id'], entry.get('presets', []))
PY
}

cmd_smoke() {
  : "${BASALT_KEY:?BASALT_KEY required in $WORKDIR/.env or environment}"
  local auth_hdr="Authorization: Bearer ${BASALT_KEY}"
  echo "smoke target: mode=${TUNNEL_MODE} endpoint=${ENDPOINT_URL}"

  local c_unauth c_bad c_models c_oai c_ant c_health oai_body ant_body
  c_unauth="$(curl_endpoint -s -o /dev/null -w '%{http_code}' --connect-timeout 10 --max-time 20 "${ENDPOINT_URL}/v1/models" || true)"
  c_bad="$(curl_endpoint -s -o /dev/null -w '%{http_code}' --connect-timeout 10 --max-time 20 -H 'Authorization: Bearer invalid-probe-key' "${ENDPOINT_URL}/v1/models" || true)"
  echo "auth_gate: unauth=$c_unauth wrong_key=$c_bad (expected 401/401)"
  [[ "$c_unauth" == "401" && "$c_bad" == "401" ]]

  c_models="$(curl_endpoint -s -o "$LOG_DIR/smoke_models.json" -w '%{http_code}' --connect-timeout 10 --max-time 20 -H "$auth_hdr" "${ENDPOINT_URL}/v1/models" || true)"
  echo "/v1/models: HTTP $c_models"
  [[ "$c_models" == "200" ]]
  MODELS_JSON="$LOG_DIR/smoke_models.json" EXPECTED_ALIAS="$MODEL_ALIAS" \
    EXPECTED_EMBED="${LLAMA_EMBED_ALIAS:-qwen3-embed}" \
    EXPECTED_RERANK="${LLAMA_RERANK_ALIAS:-qwen3-rerank}" \
    RAG_ENABLED="${LLAMA_RAG_ENABLED:-1}" python3 -B - <<'PY'
import json, os
from pathlib import Path
d = json.loads(Path(os.environ["MODELS_JSON"]).read_text())
ids = [m.get("id") for m in d.get("data", [])]
print("models:", ids)
assert os.environ["EXPECTED_ALIAS"] in ids
chat = next(m for m in d["data"] if m.get("id") == os.environ["EXPECTED_ALIAS"])
if chat.get("presets"):
    print("chat route:", chat["id"], "exact:", ", ".join(chat["presets"]))
if os.environ.get("RAG_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off"):
    for rag_alias in (os.environ["EXPECTED_EMBED"], os.environ["EXPECTED_RERANK"]):
        assert rag_alias in ids, f"expected RAG alias {rag_alias!r} in {ids!r}"
PY

  oai_body="$(python3 -B -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Reply with OK only."}], "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 256}))' "$MODEL_ALIAS")"
  c_oai="$(curl_endpoint -s -o "$LOG_DIR/smoke_openai.json" -w '%{http_code}' --connect-timeout 15 --max-time 60 \
    "${ENDPOINT_URL}/v1/chat/completions" \
    -H "$auth_hdr" -H "Content-Type: application/json" \
    -d "$oai_body" || true)"
  if [[ "$c_oai" != "200" ]]; then
    echo "OpenAI /v1/chat/completions: HTTP $c_oai"
    return 1
  fi
  python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" openai "$LOG_DIR/smoke_openai.json" || return 1
  echo "OpenAI /v1/chat/completions: HTTP $c_oai"

  ant_body="$(python3 -B -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "max_tokens": 256, "messages": [{"role": "user", "content": "Reply with OK only."}]}))' "$MODEL_ALIAS")"
  c_ant="$(curl_endpoint -s -o "$LOG_DIR/smoke_anthropic.json" -w '%{http_code}' --connect-timeout 15 --max-time 60 \
    "${ENDPOINT_URL}/v1/messages" \
    -H "x-api-key: ${BASALT_KEY}" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" \
    -d "$ant_body" || true)"
  if [[ "$c_ant" != "200" ]]; then
    echo "Anthropic /v1/messages: HTTP $c_ant"
    return 1
  fi
  python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" anthropic "$LOG_DIR/smoke_anthropic.json" || return 1
  echo "Anthropic /v1/messages: HTTP $c_ant"

  c_health="$(curl_endpoint -s -o "$LOG_DIR/smoke_health.json" -w '%{http_code}' --connect-timeout 10 --max-time 20 "${ENDPOINT_URL}/health" || true)"
  echo "/health: HTTP $c_health"
  [[ "$c_health" == "200" ]]

  local rag_smoke=0
  case "$(printf '%s' "${LLAMA_RAG_ENABLED:-1}" | tr '[:upper:]' '[:lower:]')" in
    0|false|no|off) ;;
    *) rag_smoke=1 ;;
  esac
  if [[ "$rag_smoke" == "0" && -s "$LOG_DIR/smoke_health.json" ]]; then
    if python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if isinstance(d.get("rag"), dict) and d["rag"].get("enabled") else 1)' "$LOG_DIR/smoke_health.json" 2>/dev/null; then
      rag_smoke=1
    fi
  fi
  if [[ "$rag_smoke" == "1" ]]; then
    local c_emb_unauth c_emb emb_req c_rr_unauth c_rr rr_req
    c_emb_unauth="$(curl_endpoint -s -o /dev/null -w '%{http_code}' --connect-timeout 10 --max-time 20 -X POST "${ENDPOINT_URL}/v1/embeddings" -H "Content-Type: application/json" -d '{}' || true)"
    echo "/v1/embeddings unauth: HTTP $c_emb_unauth (expected 401)"
    [[ "$c_emb_unauth" == "401" ]]

    emb_req="$(EMBED_ALIAS="${LLAMA_EMBED_ALIAS:-qwen3-embed}" python3 -B -c 'import json, os; print(json.dumps({"model": os.environ["EMBED_ALIAS"], "input": "employment termination notice period"}))')"
    c_emb="$(curl_endpoint -s -o "$LOG_DIR/smoke_embeddings.json" -w '%{http_code}' --connect-timeout 15 --max-time 60 \
      "${ENDPOINT_URL}/v1/embeddings" \
      -H "$auth_hdr" -H "Content-Type: application/json" \
      -d "$emb_req" || true)"
    if [[ "$c_emb" != "200" ]]; then
      echo "/v1/embeddings: HTTP $c_emb"
      return 1
    fi
    python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" embeddings "$LOG_DIR/smoke_embeddings.json" || return 1
    echo "/v1/embeddings: HTTP $c_emb"

    c_rr_unauth="$(curl_endpoint -s -o /dev/null -w '%{http_code}' --connect-timeout 10 --max-time 20 -X POST "${ENDPOINT_URL}/v1/rerank" -H "Content-Type: application/json" -d '{}' || true)"
    echo "/v1/rerank unauth: HTTP $c_rr_unauth (expected 401)"
    [[ "$c_rr_unauth" == "401" ]]

    rr_req="$(RERANK_ALIAS="${LLAMA_RERANK_ALIAS:-qwen3-rerank}" python3 -B -c 'import json, os; print(json.dumps({"model": os.environ["RERANK_ALIAS"], "query": "employment termination notice period", "documents": ["The Labour Code requires 30 calendar days written notice.", "Banana smoothie recipes for hot summer afternoons."]}))')"
    c_rr="$(curl_endpoint -s -o "$LOG_DIR/smoke_rerank.json" -w '%{http_code}' --connect-timeout 15 --max-time 60 \
      "${ENDPOINT_URL}/v1/rerank" \
      -H "$auth_hdr" -H "Content-Type: application/json" \
      -d "$rr_req" || true)"
    if [[ "$c_rr" != "200" ]]; then
      echo "/v1/rerank: HTTP $c_rr"
      return 1
    fi
    python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" rerank "$LOG_DIR/smoke_rerank.json" || return 1
    echo "/v1/rerank: HTTP $c_rr"
  fi

  local comfy_smoke=0
  case "$(printf '%s' "${COMFYUI_ENABLED:-0}" | tr '[:upper:]' '[:lower:]')" in
    1|true|yes|on) comfy_smoke=1 ;;
  esac
  if [[ "$comfy_smoke" == "0" && -s "$LOG_DIR/smoke_health.json" ]]; then
    if python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if isinstance(d.get("comfyui"), dict) and d["comfyui"].get("enabled") else 1)' "$LOG_DIR/smoke_health.json" 2>/dev/null; then
      comfy_smoke=1
    fi
  fi
  if [[ "$comfy_smoke" == "1" ]]; then
    local comfy_auth_key="${COMFYUI_KEY:-$BASALT_KEY}" c_comfy_unauth c_comfy
    c_comfy_unauth="$(curl_endpoint -s -o /dev/null -w '%{http_code}' --connect-timeout 10 --max-time 20 "${ENDPOINT_URL}/system_stats" || true)"
    echo "ComfyUI /system_stats unauth: HTTP $c_comfy_unauth (expected 401)"
    [[ "$c_comfy_unauth" == "401" ]]

    c_comfy="$(curl_endpoint -s -o "$LOG_DIR/smoke_comfyui.json" -w '%{http_code}' --connect-timeout 15 --max-time 30 \
      "${ENDPOINT_URL}/system_stats" \
      -H "Authorization: Bearer ${comfy_auth_key}" || true)"
    if [[ "$c_comfy" != "200" ]]; then
      echo "ComfyUI /system_stats: HTTP $c_comfy"
      return 1
    fi
    COMFY_JSON="$LOG_DIR/smoke_comfyui.json" python3 -B - <<'PY'
import json, os
from pathlib import Path
d = json.loads(Path(os.environ["COMFY_JSON"]).read_text(encoding="utf-8"))
assert isinstance(d, dict) and ("system" in d or "devices" in d)
PY
    echo "ComfyUI /system_stats: HTTP $c_comfy"
  fi
  if [[ "$TUNNEL_MODE" == both ]]; then verify_ssh_endpoint; fi
}

cmd_hw() {
  local json_mode=0 skip_preflight=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --json) json_mode=1; shift ;;
      --skip-preflight) skip_preflight=1; shift ;;
      --) shift; break ;;
      -*) echo "Unknown flag for hw: $1" >&2; return 2 ;;
      *) break ;;
    esac
  done
  local acc="${1:-$DEFAULT_ACCOUNT}"
  local sess="${2:-$DEFAULT_SESSION}"
  local py_bin="${COLAB_CLI_PYTHON:-python3}"

  # Fast path: query local loopback /v1/sys/hw when an SSH/loopback tunnel is configured,
  # avoiding a 3-8s Colab kernel websocket round-trip. Falls back cleanly to `colab exec`.
  local raw_out="" rc=1 fast_hit=0 local_sys_base=""
  if [[ -n "$BASALT_KEY" ]]; then
    if [[ "$TUNNEL_MODE" == "ssh" || "$TUNNEL_MODE" == "both" ]]; then
      local_sys_base="${SSH_TUNNEL_URL:-http://${SSH_CONNECT_HOST}:${SSH_TUNNEL_REMOTE_PORT}}"
    else
      case "${ENDPOINT_URL:-}" in
        http://127.0.0.1[:/]*|http://localhost[:/]*|http://\[::1\][:/]*)
          local_sys_base="${ENDPOINT_URL%/}" ;;
      esac
    fi
  fi
  if [[ -n "$local_sys_base" ]]; then
    local fast_body=""
    if fast_body="$(curl --noproxy '*' -fsS --connect-timeout 2 --max-time 4 \
        -H "Authorization: Bearer ${BASALT_KEY}" "${local_sys_base%/}/v1/sys/hw" 2>/dev/null)"; then
      if "$py_bin" -B -c '
import json, sys
d = json.loads(sys.stdin.read())
sys.exit(0 if isinstance(d, dict) and d.get("ok") is True and d.get("status") == "online" and isinstance(d.get("host"), dict) else 1)
' <<<"$fast_body" 2>/dev/null; then
        raw_out="$fast_body"
        rc=0
        fast_hit=1
      fi
    fi
  fi

  local has_ext=1 sess_out
  if (( fast_hit == 0 && skip_preflight == 0 )); then
    set +e
    sess_out="$(noproxy_colab_timeout 15 -a "$acc" sessions </dev/null 2>&1)"
    rc=$?
    if (( rc != 0 )) && [[ "$sess_out" == *"No such option: -a"* ]]; then
      has_ext=0
      sess_out="$(noproxy_colab_timeout 15 sessions </dev/null 2>&1)"
      rc=$?
    fi
    set -e

    if (( rc != 0 )) || ! printf '%s\n' "$sess_out" | awk -v name="[$sess]" '$1 == name {found=1} END {exit !found}'; then
      if (( json_mode == 1 )); then
        "$py_bin" -B -c 'import json,sys; print(json.dumps({"ok":False,"status":"offline","account":sys.argv[1],"session":sys.argv[2]}))' "$acc" "$sess"
      else
        echo "⚠️ 会话 ${acc}/${sess} 当前未运行，无法采集远端硬件占用。"
      fi
      return 0
    fi
  fi

  local remote_py=""
  if (( fast_hit == 0 )); then
  remote_py="$(cat <<'PY'
import json, os, re, socket, subprocess
from pathlib import Path

def to_int(v):
    try:
        return int(round(float(str(v).strip())))
    except Exception:
        return 0

def to_float(v):
    try:
        return float(str(v).strip())
    except Exception:
        return 0.0

gpu = {}
q = subprocess.run(
    [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.used,memory.total,memory.free,temperature.gpu,pstate,utilization.gpu,utilization.memory,power.draw,power.limit,clocks.current.sm,clocks.current.memory",
        "--format=csv,noheader,nounits",
    ],
    capture_output=True,
    text=True,
)
if q.returncode == 0 and q.stdout.strip():
    parts = [p.strip() for p in q.stdout.strip().splitlines()[0].split(",")]
    while len(parts) < 13:
        parts.append("")
    gpu = {
        "name": parts[0],
        "driver_version": parts[1],
        "mem_used_mib": to_int(parts[2]),
        "mem_total_mib": to_int(parts[3]),
        "mem_free_mib": to_int(parts[4]),
        "temp_c": to_int(parts[5]),
        "pstate": parts[6],
        "util_gpu_pct": to_int(parts[7]),
        "util_mem_pct": to_int(parts[8]),
        "power_w": round(to_float(parts[9]), 2),
        "power_limit_w": round(to_float(parts[10]), 2),
        "clock_sm_mhz": to_int(parts[11]),
        "clock_mem_mhz": to_int(parts[12]),
    }
    cuda_ver = ""
    ver_json = Path("/usr/local/cuda/version.json")
    ver_txt = Path("/usr/local/cuda/version.txt")
    if ver_json.is_file():
        try:
            cuda_ver = str((json.loads(ver_json.read_text(encoding="utf-8")).get("cuda") or {}).get("version") or "").strip()
        except Exception:
            cuda_ver = ""
    if not cuda_ver and ver_txt.is_file():
        try:
            m = re.search(r"CUDA Version\s+([0-9.]+)", ver_txt.read_text(encoding="utf-8"))
            if m:
                cuda_ver = m.group(1)
        except Exception:
            pass
    if not cuda_ver:
        ns = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        m = re.search(r"CUDA Version:\s*([0-9.]+)", ns.stdout or "")
        if m:
            cuda_ver = m.group(1)
    if cuda_ver:
        gpu["cuda_version"] = cuda_ver

meminfo = {}
try:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, rest = line.split(":", 1)
            toks = rest.strip().split()
            if toks:
                meminfo[k] = int(toks[0]) * 1024
except Exception:
    pass

mem_total = meminfo.get("MemTotal", 0)
mem_free = meminfo.get("MemFree", 0)
mem_cache = meminfo.get("Buffers", 0) + meminfo.get("Cached", 0) + meminfo.get("SReclaimable", 0)
mem_avail = meminfo.get("MemAvailable", mem_free + mem_cache)
mem_used = max(0, mem_total - mem_free - mem_cache)

disk_mount = "/content" if Path("/content").is_dir() else "/"
stv = os.statvfs(disk_mount)
disk_total = stv.f_blocks * stv.f_frsize
disk_free = stv.f_bavail * stv.f_frsize
disk_used = max(0, (stv.f_blocks - stv.f_bfree) * stv.f_frsize)
disk_pct = round(disk_used * 100.0 / disk_total, 1) if disk_total > 0 else 0.0

model_bytes = 0
rag_model_bytes = 0
comfy_model_bytes = 0
model_files = []
work_dir = Path("/content/work")
if work_dir.is_dir():
    for p in work_dir.glob("*.basalt"):
        if p.is_file():
            sz = p.stat().st_size
            model_bytes += sz
            model_files.append({"name": p.name, "bytes": sz})
    for p in work_dir.glob("*.gguf"):
        if p.is_file():
            rag_model_bytes += p.stat().st_size
    comfy_models = work_dir / "ComfyUI" / "models"
    if comfy_models.is_dir():
        for p in comfy_models.rglob("*.safetensors"):
            if p.is_file():
                comfy_model_bytes += p.stat().st_size
model_files.sort(key=lambda item: (-item["bytes"], item["name"]))

load1, load5, load15 = (0.0, 0.0, 0.0)
try:
    load1, load5, load15 = os.getloadavg()
except Exception:
    pass

uptime_sec = 0.0
try:
    uptime_sec = float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
except Exception:
    pass

host = {
    "cpu_cores": os.cpu_count() or 0,
    "load_1m": round(load1, 2),
    "load_5m": round(load5, 2),
    "load_15m": round(load15, 2),
    "uptime_sec": round(uptime_sec, 1),
    "mem_total_bytes": mem_total,
    "mem_used_bytes": mem_used,
    "mem_cache_bytes": mem_cache,
    "mem_avail_bytes": mem_avail,
    "disk_mount": disk_mount,
    "disk_total_bytes": disk_total,
    "disk_used_bytes": disk_used,
    "disk_free_bytes": disk_free,
    "disk_used_pct": disk_pct,
    "model_bytes": model_bytes,
    "rag_model_bytes": rag_model_bytes,
    "comfy_model_bytes": comfy_model_bytes,
    "model_files": model_files,
}

tmux_out = subprocess.run(["tmux", "ls", "-F", "#S"], capture_output=True, text=True)
tmux_sessions = [x.strip() for x in tmux_out.stdout.splitlines() if x.strip()] if tmux_out.returncode == 0 else []

boot_ready = None
br_path = work_dir / ".boot_ready"
basalt_port = 0
if br_path.is_file():
    try:
        br = json.loads(br_path.read_text(encoding="utf-8"))
        basalt_port = to_int(br.get("port", 0))
        boot_ready = {
            "alias": br.get("alias", ""),
            "model": br.get("model", ""),
            "model_arch": br.get("model_arch", ""),
            "hf_repo": br.get("hf_repo", ""),
            "kv_dtype": br.get("kv_dtype", ""),
            "kv_pool": br.get("kv_pool", ""),
            "single_slot_boost": bool(br.get("single_slot_boost", False)),
            "max_running": to_int(br.get("max_running", 0)),
            "spec": to_int(br.get("spec", 0)),
            "tunnel_mode": br.get("tunnel_mode", ""),
            "rag_enabled": bool(br.get("rag_enabled", False)),
            "rag_profile": br.get("rag_profile", ""),
            "embed_alias": br.get("embed_alias", ""),
            "rerank_alias": br.get("rerank_alias", ""),
            "comfyui_enabled": bool(br.get("comfyui_enabled", False)),
            "comfyui_packs": br.get("comfyui_packs", ""),
            "h3_precision": br.get("h3_precision", ""),
            "audio_enabled": bool(br.get("audio_enabled", False)),
            "audio_packs": br.get("audio_packs", ""),
            "audio_residency": br.get("audio_residency", ""),
            "ts": br.get("ts", ""),
            "nonce": br.get("nonce", ""),
        }
    except Exception:
        pass
if basalt_port <= 0:
    cfg_path = work_dir / "basalt_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            basalt_port = to_int((cfg.get("server") or {}).get("port", 0))
        except Exception:
            pass
if basalt_port <= 0:
    basalt_port = to_int(os.environ.get("BASALT_PORT", "18060")) or 18060

port_open = False
try:
    with socket.create_connection(("127.0.0.1", basalt_port), timeout=1.0):
        port_open = True
except OSError:
    pass

procs = []
ps_res = subprocess.run(["ps", "-eo", "pid,pcpu,rss,etime,args"], capture_output=True, text=True)
for line in (ps_res.stdout or "").splitlines()[1:]:
    toks = line.strip().split(None, 4)
    if len(toks) < 5:
        continue
    pid_s, cpu_s, rss_s, etime_s, cmd_s = toks
    low = cmd_s.lower()
    if "ps -eo pid" in low or "ctl_g4" in low or "grep" in low:
        continue
    name = ""
    if "bin/basalt" in cmd_s or "basalt-server" in low:
        name = "basalt"
    elif "serve.server" in low:
        name = "serve.server"
    elif "llama-server" in low and "--reranking" in low:
        name = "llama-rerank"
    elif "llama-server" in low:
        name = "llama-embed"
    elif "rag_gateway" in low:
        name = "rag-gateway"
    elif "comfyui/main.py" in low or ("main.py" in low and "--reserve-vram" in low):
        name = "comfyui"
    elif "audio_server.py" in low:
        name = "audio-server"
    elif "cloudflared" in low:
        name = "cloudflared"
    elif "run_ssh_tunnel" in low or "ssh-tunnel.key" in low:
        name = "ssh-tunnel"
    elif "boot_g4.py" in low:
        name = "boot_g4"
    if not name:
        continue
    procs.append({
        "pid": to_int(pid_s),
        "name": name,
        "cpu_pct": round(to_float(cpu_s), 1),
        "rss_mib": round(to_int(rss_s) / 1024.0, 1),
        "etime": etime_s,
    })

procs.sort(key=lambda x: x["rss_mib"], reverse=True)
services = {
    "tmux_sessions": tmux_sessions,
    "port_18060_open": port_open,
    "port": basalt_port,
    "port_open": port_open,
    "boot_ready": boot_ready,
    "processes": procs[:10],
}

print(json.dumps({"ok": True, "status": "online", "gpu": gpu, "host": host, "services": services}))
PY
)"

  set +e
  if (( has_ext == 1 )); then
    raw_out="$(printf '%s\n' "$remote_py" | noproxy_colab_timeout 20 -a "$acc" exec -s "$sess" --timeout 18 2>&1)"
    rc=$?
    if (( skip_preflight == 1 && rc != 0 )) && [[ "$raw_out" == *"No such option: -a"* ]]; then
      raw_out="$(printf '%s\n' "$remote_py" | noproxy_colab_timeout 20 exec -s "$sess" --timeout 18 2>&1)"
      rc=$?
    fi
  else
    raw_out="$(printf '%s\n' "$remote_py" | noproxy_colab_timeout 20 exec -s "$sess" --timeout 18 2>&1)"
    rc=$?
  fi
  set -e
  fi

  RAW_HW_OUT="$raw_out" HW_RC="$rc" HW_ACC="$acc" HW_SESS="$sess" HW_JSON="$json_mode" HW_SKIP_PREFLIGHT="$skip_preflight" "$py_bin" -B - <<'PY'
import json, os

raw = os.environ.get("RAW_HW_OUT", "")
rc = int(os.environ.get("HW_RC", "1"))
acc = os.environ.get("HW_ACC", "")
sess = os.environ.get("HW_SESS", "")
json_mode = os.environ.get("HW_JSON", "0") == "1"
skip_preflight = os.environ.get("HW_SKIP_PREFLIGHT", "0") == "1"

parsed = None
for line in reversed(raw.splitlines()):
    s = line.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            parsed = json.loads(s)
            break
        except Exception:
            pass

if not parsed:
    low = raw.lower()
    if skip_preflight and any(k in low for k in ("session not found", "no active session", "appears to be lost", "not found", "does not exist")):
        if json_mode:
            print(json.dumps({"ok": False, "status": "offline", "account": acc, "session": sess}))
        else:
            print(f"⚠️ 会话 {acc}/{sess} 当前未运行，无法采集远端硬件占用。")
        raise SystemExit(0)
    err_txt = raw.strip() or f"colab exec failed rc={rc}"
    if json_mode:
        print(json.dumps({"ok": False, "status": "error", "account": acc, "session": sess, "error": err_txt[-400:]}))
    else:
        print(f"⚠️ 硬件采集失败 ({acc}/{sess}): {err_txt[-300:]}")
    raise SystemExit(0 if json_mode else 1)

parsed["account"] = acc
parsed["session"] = sess

if json_mode:
    print(json.dumps(parsed, ensure_ascii=False))
    raise SystemExit(0)

def gi(b):
    return f"{b / (1024**3):.0f}Gi" if b >= 10 * (1024**3) else f"{b / (1024**3):.1f}Gi"

def dg(b):
    return f"{b / (1024**3):.0f}G" if b >= 10 * (1024**3) else f"{b / (1024**3):.1f}G"

g = parsed.get("gpu") or {}
h = parsed.get("host") or {}
sv = parsed.get("services") or {}
print(f"📊 {acc} ({sess}) · 硬件占用\n")
if g:
    print("🎮 GPU")
    print(f"• {g.get('name', 'GPU')}")
    print(f"• 显存：{g.get('mem_used_mib', 0)} / {g.get('mem_total_mib', 0)} MiB（余 {g.get('mem_free_mib', 0)} MiB）")
    print(f"• 温度 {g.get('temp_c', 0)}°C · P-State {g.get('pstate', '?')} · 负载 {g.get('util_gpu_pct', 0)}%")
    print(f"• 功耗 {g.get('power_w', 0):.2f} W / 上限 {g.get('power_limit_w', 0):.2f} W\n")
if h:
    print("🧠 主机资源")
    print(f"• 内存：{gi(h.get('mem_used_bytes', 0))} / {gi(h.get('mem_total_bytes', 0))}（缓存 {gi(h.get('mem_cache_bytes', 0))} · 可用 {gi(h.get('mem_avail_bytes', 0))}）")
    print(f"• 磁盘：{dg(h.get('disk_used_bytes', 0))} / {dg(h.get('disk_total_bytes', 0))}（余 {dg(h.get('disk_free_bytes', 0))} · {h.get('disk_used_pct', 0):.0f}%）")
    print(f"• CPU：{h.get('cpu_cores', 0)} 核 · Load {h.get('load_1m', 0):.2f}/{h.get('load_5m', 0):.2f}/{h.get('load_15m', 0):.2f}\n")
procs = sv.get("processes") or []
if procs or sv.get("tmux_sessions"):
    print("⚙️ 服务进程")
    if sv.get("tmux_sessions"):
        print("• tmux: " + ", ".join(sv["tmux_sessions"]))
    for pr in procs:
        print(f"• {pr.get('name')} (pid {pr.get('pid')}): RSS {pr.get('rss_mib', 0):.0f} MiB · CPU {pr.get('cpu_pct', 0):.1f}% · {pr.get('etime', '')}")
PY
}

cmd_prune_models() {
  local dry_run=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run) dry_run=1; shift ;;
      --) shift; break ;;
      -*) echo "Unknown flag for prune-models: $1" >&2; return 2 ;;
      *) break ;;
    esac
  done
  local acc="${1:-$DEFAULT_ACCOUNT}"
  local sess="${2:-$DEFAULT_SESSION}"

  echo "[prune] 检查远端权重占用 ($acc/$sess, dry_run=$dry_run)..."
  local remote_py
  remote_py="$(
    python3 -B -c 'import json, sys; print(f"configured_model = {json.dumps(sys.argv[1])}\ndry_run = {bool(int(sys.argv[2]))}")' "${MODEL_NAME:-}" "$dry_run"
    cat <<'PY'
import json
import os
from pathlib import Path

work_dir = Path("/content/work")
if not work_dir.is_dir():
    print("未找到 /content/work 目录，无需清理。")
    raise SystemExit(0)

keep = set()
def add_keep(candidate):
    if not candidate:
        return
    base = os.path.basename(str(candidate).strip())
    if base:
        keep.add(base)

add_keep(configured_model)

br_path = work_dir / ".boot_ready"
if br_path.is_file():
    try:
        br = json.loads(br_path.read_text(encoding="utf-8"))
        add_keep(br.get("model"))
    except Exception:
        pass

for proc in Path("/proc").glob("[0-9]*"):
    try:
        cmd_raw = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
    except OSError:
        continue
    if "basalt" not in cmd_raw.lower():
        continue
    for tok in cmd_raw.split():
        if ".basalt" in tok:
            add_keep(tok)
    fd_dir = proc / "fd"
    try:
        for fd in fd_dir.iterdir():
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if ".basalt" in target:
                add_keep(target)
    except OSError:
        continue

# Normalize keep names (strip .part/.tmp suffixes if an active process holds a temp file)
norm_keep = set()
for k in keep:
    for suf in (".part", ".tmp"):
        if k.endswith(suf):
            norm_keep.add(k[:-len(suf)])
    norm_keep.add(k)
keep = norm_keep

print("受保护保留权重:", sorted(keep) if keep else "(无)")

targets = []
for p in sorted(work_dir.iterdir(), key=lambda x: x.name):
    if not p.is_file():
        continue
    name = p.name
    stem = None
    if name.endswith(".basalt"):
        stem = name
    elif name.endswith(".basalt.part"):
        stem = name[:-5]
    elif name.endswith(".basalt.tmp"):
        stem = name[:-4]
    if stem is None:
        continue
    if stem in keep or name in keep:
        continue
    targets.append(p)

if not targets:
    print("没有可清理的闲置权重文件。")
else:
    freed = 0
    for p in targets:
        sz = 0
        try:
            sz = p.stat().st_size
        except OSError:
            pass
        gi = sz / (1024 ** 3)
        if dry_run:
            print(f"[dry-run] 计划删除: {p.name} ({gi:.2f} GiB)")
            freed += sz
        else:
            try:
                p.unlink()
                freed += sz
                print(f"已删除旧权重: {p.name} (释放 {gi:.2f} GiB)")
            except OSError as exc:
                print(f"删除失败 {p.name}: {exc}")
    if dry_run:
        print(f"[dry-run] 预计可释放: {freed / (1024 ** 3):.2f} GiB")
    else:
        print(f"累计释放空间: {freed / (1024 ** 3):.2f} GiB")

mount = "/content" if Path("/content").is_dir() else "/"
stv = os.statvfs(mount)
free_g = (stv.f_bavail * stv.f_frsize) / (1024 ** 3)
total_g = (stv.f_blocks * stv.f_frsize) / (1024 ** 3)
print(f"磁盘剩余 ({mount}): {free_g:.1f}G / {total_g:.1f}G")
PY
  )"
  local out rc
  set +e
  out="$(printf '%s\n' "$remote_py" | noproxy_colab_timeout 75 -a "$acc" exec -s "$sess" --timeout 60 2>&1)"
  rc=$?
  if (( rc != 0 )) && [[ "$out" == *"No such option: -a"* ]]; then
    out="$(printf '%s\n' "$remote_py" | noproxy_colab_timeout 75 exec -s "$sess" --timeout 60 2>&1)"
    rc=$?
  fi
  set -e
  [[ -n "$out" ]] && printf '%s\n' "$out"
  return "$rc"
}

cmd_export_prebuilt() {
  local acc="$DEFAULT_ACCOUNT"
  local sess="$DEFAULT_SESSION"
  local out_dir="$WORKDIR/prebuilt-dist"
  local do_publish=0
  local repo="${PREBUILT_GH_REPO:-}"
  local tag="${PREBUILT_RELEASE_TAG:-prebuilt-sm120}"
  local only="both"
  local pos=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --out-dir) out_dir="${2:?--out-dir requires a path}"; shift 2 ;;
      --publish) do_publish=1; shift ;;
      --repo) repo="${2:?--repo requires owner/repo}"; shift 2 ;;
      --tag) tag="${2:?--tag requires a tag}"; shift 2 ;;
      --only) only="${2:?--only requires both|basalt|llama}"; shift 2 ;;
      -h|--help)
        echo "Usage: ctl_g4.sh export-prebuilt [account] [session] [--out-dir DIR] [--publish] [--repo OWNER/REPO] [--tag prebuilt-sm120] [--only both|basalt|llama]"
        return 0
        ;;
      --) shift; pos+=("$@"); break ;;
      -*) echo "ERROR: unknown option for export-prebuilt: $1" >&2; return 2 ;;
      *) pos+=("$1"); shift ;;
    esac
  done
  [[ ${#pos[@]} -ge 1 ]] && acc="${pos[0]}"
  [[ ${#pos[@]} -ge 2 ]] && sess="${pos[1]}"
  case "$only" in
    both|basalt|llama) ;;
    *) echo "ERROR: invalid --only=$only (expected both|basalt|llama)" >&2; return 2 ;;
  esac

  local pack_py="$SCRIPT_DIR/package_prebuilt.py"
  [[ -f "$pack_py" ]] || { echo "ERROR: missing $pack_py" >&2; return 1; }
  if [[ -z "$repo" ]]; then
    repo="$(git -C "$SCRIPT_DIR/../.." remote get-url origin 2>/dev/null | sed -nE 's#.*github\.com[:/]([^/]+/[^/.]+)(\.git)?$#\1#p' || true)"
    repo="${repo:-domoxiaojun/krupa-bot}"
  fi
  if (( do_publish == 1 )); then
    command -v gh >/dev/null 2>&1 || { echo "ERROR: --publish requires GitHub CLI (gh)" >&2; return 1; }
  fi

  mkdir -p "$out_dir"
  echo "[ctl_g4] uploading package_prebuilt.py to $acc/$sess ..."
  noproxy_colab_timeout 60 -a "$acc" upload -s "$sess" "$pack_py" /content/work/.package_prebuilt.py

  echo "[ctl_g4] packing remote sm_120 prebuilt archives on $acc/$sess (only=$only) ..."
  local remote_json
  remote_json="$(
    noproxy_colab_timeout 300 -a "$acc" exec -s "$sess" --timeout 240 <<PYEXPORT
import json, re, shutil, subprocess, sys
from pathlib import Path

only = "${only}"
work = Path("/content/work")
out_dir = work / ".prebuilt_export"
shutil.rmtree(out_dir, ignore_errors=True)
out_dir.mkdir(parents=True, exist_ok=True)
pack_py = str(work / ".package_prebuilt.py")

def detect_cuda():
    try:
        txt = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
        m = re.search(r"release\s+(\d+\.\d+)", txt)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "13.0"

def detect_driver_min(cuda_ver):
    maj = int(cuda_ver.split(".")[0]) if cuda_ver and cuda_ver[0].isdigit() else 13
    return 580 if maj >= 13 else 570

cuda_ver = detect_cuda()
min_drv = detect_driver_min(cuda_ver)
res = {"cuda_version": cuda_ver, "min_driver": min_drv, "files": []}

if only in ("both", "basalt") and (work / "basalt_pkg" / "bin" / "basalt").is_file():
    out = subprocess.check_output(
        [sys.executable, "-B", pack_py, "pack-basalt",
         "--src-or-pkg", str(work / "basalt_pkg"),
         "--out", str(out_dir),
         "--cuda-version", cuda_ver,
         "--min-driver", str(min_drv),
         "--models", "auto",
         "--meta-out", str(out_dir / "basalt-meta.json")],
        text=True,
    ).strip()
    meta = json.loads(out.splitlines()[-1])
    res["basalt"] = meta
    res["files"].extend([meta["filename"], "basalt-meta.json"])

if only in ("both", "llama") and (work / "llama_pkg" / "bin" / "llama-server").is_file():
    out = subprocess.check_output(
        [sys.executable, "-B", pack_py, "pack-llama",
         "--bin-dir", str(work / "llama_pkg" / "bin"),
         "--out", str(out_dir),
         "--cuda-version", cuda_ver,
         "--min-driver", str(min_drv),
         "--meta-out", str(out_dir / "llama-meta.json")],
        text=True,
    ).strip()
    meta = json.loads(out.splitlines()[-1])
    res["llama"] = meta
    res["files"].extend([meta["filename"], "llama-meta.json"])

if not res["files"]:
    raise SystemExit("no compiled basalt_pkg or llama_pkg found under /content/work")
print("EXPORT_PREBUILT_JSON=" + json.dumps(res, ensure_ascii=False))
PYEXPORT
  )"
  local payload
  payload="$(printf '%s\n' "$remote_json" | sed -n 's/^EXPORT_PREBUILT_JSON=//p' | tail -n 1)"
  if [[ -z "$payload" ]]; then
    echo "ERROR: remote prebuilt export failed:" >&2
    printf '%s\n' "$remote_json" >&2
    return 1
  fi

  local fname
  while IFS= read -r fname; do
    [[ -n "$fname" ]] || continue
    echo "[ctl_g4] downloading $fname -> $out_dir/$fname ..."
    noproxy_colab_timeout 300 -a "$acc" download -s "$sess" "/content/work/.prebuilt_export/$fname" "$out_dir/$fname"
  done < <(python3 -B -c 'import json,sys; [print(f) for f in json.loads(sys.argv[1]).get("files",[])]' "$payload")

  # Clean remote temporary export directory.
  noproxy_colab_timeout 30 -a "$acc" exec -s "$sess" --timeout 20 \
    <<<'import shutil; from pathlib import Path; shutil.rmtree("/content/work/.prebuilt_export", ignore_errors=True); Path("/content/work/.package_prebuilt.py").unlink(missing_ok=True)' \
    >/dev/null 2>&1 || true

  local -a mf_args=(manifest --repo "$repo" --tag "$tag" --out "$out_dir")
  [[ -f "$out_dir/basalt-meta.json" ]] && mf_args+=(--basalt-meta "$out_dir/basalt-meta.json")
  [[ -f "$out_dir/llama-meta.json" ]] && mf_args+=(--llama-meta "$out_dir/llama-meta.json")

  if (( do_publish == 1 )); then
    local prev_mf="$out_dir/.existing-manifest.json"
    rm -f "$prev_mf"
    if gh release download "$tag" --repo "$repo" -p prebuilt-manifest.json -O "$prev_mf" >/dev/null 2>&1; then
      mf_args+=(--merge-existing "$prev_mf")
    fi
  fi

  python3 -B "$pack_py" "${mf_args[@]}" >/dev/null
  rm -f "$out_dir/.existing-manifest.json"

  echo "[ctl_g4] exported prebuilt artifacts to $out_dir:"
  cat "$out_dir/SHA256SUMS.txt"

  if (( do_publish == 1 )); then
    echo "[ctl_g4] publishing prebuilt release $repo@$tag ..."
    if ! gh release view "$tag" --repo "$repo" >/dev/null 2>&1; then
      gh release create "$tag" --repo "$repo" --title "Colab G4 Prebuilt Binaries ($tag)" --notes-file "$out_dir/release-notes.md"
    fi
    local -a upload_files=("$out_dir/prebuilt-manifest.json" "$out_dir/SHA256SUMS.txt")
    while IFS= read -r fname; do
      [[ "$fname" == *.tar.gz ]] && upload_files+=("$out_dir/$fname")
    done < <(python3 -B -c 'import json,sys; [print(f) for f in json.loads(sys.argv[1]).get("files",[])]' "$payload")
    gh release upload "$tag" "${upload_files[@]}" --repo "$repo" --clobber
    gh release edit "$tag" --repo "$repo" --notes-file "$out_dir/release-notes.md"
    echo "[ctl_g4] published: https://github.com/$repo/releases/tag/$tag"
  fi
  echo "---"
  cat "$out_dir/release-notes.md"
}

sub="${1:-}"
case "$sub" in
  -h|--help|"")
    usage
    exit 0
    ;;
  status)
    shift
    cmd_status "$@"
    ;;
  hw)
    shift
    cmd_hw "$@"
    ;;
  prune-models)
    shift
    cmd_prune_models "$@"
    ;;
  export-prebuilt)
    shift
    cmd_export_prebuilt "$@"
    ;;
  attach-ssh) shift; cmd_attach_ssh "$@" ;;
  verify-ssh) verify_ssh_endpoint ;;
  verify-routing) shift; cmd_verify_routing "$@" ;;
  restart-basalt)
    shift
    cmd_restart_basalt "restart" "$@"
    ;;
  rebuild-basalt)
    shift
    cmd_restart_basalt "rebuild" "$@"
    ;;
  logs)
    shift
    cmd_logs "$@"
    ;;
  smoke)
    shift
    cmd_smoke "$@"
    ;;
  *)
    echo "Unknown command: $sub" >&2
    usage >&2
    exit 2
    ;;
esac
