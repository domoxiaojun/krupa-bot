#!/usr/bin/env bash
# Gracefully stop a G4 Basalt session:
# 1) Mark manual_stop (prevents auto-regrab) and stop local keepalive daemon
# 2) Gracefully stop remote cf-tunnel/ssh-tunnel & basalt-server (avoids duplicate tunnel connectors)
# 3) Stop Colab billing session and print remaining usage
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

colab_try() {
  run_with_timeout 25 colab "$@" 2>/dev/null || noproxy_colab_timeout 25 "$@"
}

sessions_try() {
  local tries="${1:-3}" delay="${2:-2}" out="" i
  for ((i = 1; i <= tries; i++)); do
    if out="$(colab_try -a "$ACCOUNT" sessions)"; then
      printf '%s\n' "$out"
      return 0
    fi
    if (( i < tries )); then
      sleep "$delay"
    fi
  done
  return 1
}

load_dotenv_defaults "$WORKDIR/.env"

ACCOUNT="${1:-${COLAB_ACCOUNT:-acc1}}"
SESSION="${2:-${COLAB_SESSION:-g4_unbound}}"

KA_RUN_DIR="$WORKDIR/logs"
mkdir -p "$WORKDIR/logs" "$KA_RUN_DIR"

if [[ "${STOP_NO_MANUAL_MARK:-0}" != "1" ]]; then
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$WORKDIR/logs/manual_stop"
  rm -f "$WORKDIR/logs/online_state.json" 2>/dev/null || true
fi
rm -f "$WORKDIR/logs/keep_g4_deadline" 2>/dev/null || true

# Serialize session inspection/stop against concurrent start_g4.sh allocations on the same account.
STOP_LOCK_ACTIVE=0
# shellcheck disable=SC2329
release_stop_lock() {
  if (( STOP_LOCK_ACTIVE == 1 )); then
    flock -u 8 2>/dev/null || true
    STOP_LOCK_ACTIVE=0
  fi
}
if command -v flock >/dev/null 2>&1; then
  _stop_lock_dir="${XDG_CONFIG_HOME:-$HOME/.config}/colab-cli"
  if ! mkdir -p "$_stop_lock_dir" 2>/dev/null; then
    _stop_lock_dir="$WORKDIR/logs"
  fi
  exec 8>"$_stop_lock_dir/alloc_${ACCOUNT}.lock"
  if flock -w 30 8; then
    STOP_LOCK_ACTIVE=1
  else
    echo "[stop_g4] ERROR: timed out waiting 30s for alloc_${ACCOUNT}.lock (concurrent allocation in progress)" >&2
    exit 75
  fi
fi
trap release_stop_lock EXIT

PID_FILE="$KA_RUN_DIR/keepalive-${ACCOUNT}-${SESSION}.pid"
if [[ "${STOP_SKIP_LOCAL_KEEPALIVE:-0}" != "1" && -f "$PID_FILE" ]]; then
  ka_pid="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
  if [[ "$ka_pid" == "$$" || "$ka_pid" == "$PPID" ]]; then
    echo "[stop_g4] skipping self/parent keepalive pid=$ka_pid"
  elif [[ -n "$ka_pid" && "$ka_pid" =~ ^[0-9]+$ ]] && kill -0 "$ka_pid" 2>/dev/null; then
    ka_cmd="$(ps -p "$ka_pid" -o command= 2>/dev/null || true)"
    if [[ "$ka_cmd" == *"box-keepalive-g4.sh"* ]]; then
      echo "[stop_g4] stopping local keepalive pid=$ka_pid"
      kill -TERM "$ka_pid" 2>/dev/null || true
      sleep 1
    else
      echo "[stop_g4] ignoring stale keepalive pid=$ka_pid (cmdline mismatch)"
    fi
  fi
  if [[ "$ka_pid" != "$$" && "$ka_pid" != "$PPID" ]]; then
    rm -f "$PID_FILE"
  fi
fi

# Resolve only our recorded request. A stop must never create a new runtime.
if [[ -e "$KA_RUN_DIR/allocation_request.json" ]]; then
  rc=0
  g4_allocator 210 "${COLAB_ALLOC_BACKEND:-auto}" settle || rc=$?
  if [[ -e "$KA_RUN_DIR/allocation_request.json" ]] || (( rc != 0 && rc != 20 )); then
    echo '[stop_g4] ERROR: GPU 释放未确认，原请求仍在核对或归属不明；未释放未知实例' >&2
    exit 1
  fi
fi

# Remember the endpoint as well as the name. An orphaned assignment can lose
# its local name while the remote session is still billable.
listing="$(sessions_try 3 2 || true)"
endpoint="$(awk -v name="[$SESSION]" '$1 == name {print $2; exit}' <<<"$listing")"
confirmed_absent() {
  awk -v name="[$SESSION]" -v ep="$endpoint" -v skip_orph="${COLAB_STOP_SKIP_ORPHANS:-0}" '
    /^(\[colab\] )?No active sessions/ { known=1 }
    $1 ~ /^\[.*\]$/ && $3 == "|" {
      known=1
      if ($1 == name || (ep != "" && $2 == ep) || (ep == "" && skip_orph != "1" && $1 == "[?]")) present=1
    }
    END { exit !(known && !present) }' <<<"$1"
}
if confirmed_absent "$listing"; then
  echo "[stop_g4] $ACCOUNT/$SESSION already absent"
  exit 0
fi

if [[ -z "$endpoint" ]]; then
  echo "[stop_g4] cannot identify $ACCOUNT/$SESSION; release unconfirmed, leaving unknown assignments untouched" >&2
  exit 1
else
  echo "[stop_g4] stopping remote tunnels, rag-gateway, comfyui, audio-server, llama sidecars & basalt-server on $ACCOUNT/$SESSION"
  noproxy_colab_timeout 30 -a "$ACCOUNT" exec -s "$SESSION" --timeout 25 <<'PY' >/dev/null 2>&1 || true
import subprocess
for sess in ('cf-tunnel', 'ssh-tunnel', 'rag-gateway', 'comfyui', 'audio-server', 'basalt-server', 'llama-embed', 'llama-rerank'):
    subprocess.run(['tmux', 'kill-session', '-t', sess], check=False)
for pat in ('cloudflared tunnel', 'run_ssh_tunnel\\.sh', 'ssh-tunnel\\.key', 'rag_gateway\\.py', 'ComfyUI/main\\.py', 'audio_server\\.py', 'serve\\.server', 'llama-server'):
    subprocess.run(['pkill', '-TERM', '-f', pat], check=False)
PY

  echo "[stop_g4] stopping Colab session $ACCOUNT/$SESSION"
  if ! colab_try -a "$ACCOUNT" stop -s "$SESSION"; then
    echo "[stop_g4] stop request failed; retrying by endpoint $endpoint" >&2
    colab_try -a "$ACCOUNT" stop -s "$endpoint" || true
  fi
fi

for attempt in 1 2 3 4 5; do
  if listing="$(colab_try -a "$ACCOUNT" sessions)" && confirmed_absent "$listing"; then
    echo "[stop_g4] verified release of $ACCOUNT/$SESSION"
    colab_try -a "$ACCOUNT" usage || true
    exit 0
  fi
  if (( attempt >= 2 && attempt < 5 )); then
    # The name may have been rebound during a retry; only the original endpoint is safe.
    if awk -v ep="$endpoint" '$2 == ep && $3 == "|" {found=1} END {exit !found}' <<<"${listing:-}"; then
      colab_try -a "$ACCOUNT" stop -s "$endpoint" >/dev/null 2>&1 || true
    fi
  fi
  if (( attempt < 5 )); then sleep 2; fi
done
echo "[stop_g4] release of $ACCOUNT/$SESSION unconfirmed" >&2
exit 1
