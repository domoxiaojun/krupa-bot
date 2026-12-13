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

load_dotenv_defaults() {
  local f="$1"
  [[ -f "$f" ]] || return 0
  local line key val first last
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" == export[[:space:]]* ]]; then
      line="${line#export}"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"
    key="${key%"${key##*[![:space:]]}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    val="${line#*=}"
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    if (( ${#val} >= 2 )); then
      first="${val:0:1}"
      last="${val:${#val}-1:1}"
      if [[ ( "$first" == '"' && "$last" == '"' ) || ( "$first" == "'" && "$last" == "'" ) ]]; then
        val="${val:1:${#val}-2}"
      fi
    fi
    if [[ -z "${!key+x}" ]]; then
      printf -v "$key" '%s' "$val"
      # shellcheck disable=SC2163
      export "$key"
    fi
  done < "$f"
}

run_with_timeout() {
  local secs="$1"
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout --foreground --kill-after=2s "$secs" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout --foreground --kill-after=2s "$secs" "$@"
  else
    python3 -B -c '
import subprocess, sys
try:
    raise SystemExit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)
except subprocess.TimeoutExpired:
    raise SystemExit(124)
' "$secs" "$@"
  fi
}

noproxy_colab() {
  env -u ALL_PROXY -u all_proxy -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy colab "$@"
}

noproxy_colab_timeout() {
  local secs="$1"
  shift
  run_with_timeout "$secs" env -u ALL_PROXY -u all_proxy -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy colab "$@"
}

colab_try() {
  run_with_timeout 25 colab "$@" 2>/dev/null || noproxy_colab_timeout 25 "$@"
}

load_dotenv_defaults "$WORKDIR/.env"

ACCOUNT="${1:-${COLAB_ACCOUNT:-acc1}}"
SESSION="${2:-${COLAB_SESSION:-g4_unbound}}"

if [[ -d "$SCRIPT_DIR/keepalive" ]]; then
  KA_RUN_DIR="$SCRIPT_DIR/keepalive"
else
  KA_RUN_DIR="$WORKDIR/logs"
fi
mkdir -p "$WORKDIR/logs" "$KA_RUN_DIR"

if [[ "${STOP_NO_MANUAL_MARK:-0}" != "1" ]]; then
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$WORKDIR/logs/manual_stop"
fi

PID_FILE="$KA_RUN_DIR/keepalive-${ACCOUNT}-${SESSION}.pid"
if [[ -f "$PID_FILE" ]]; then
  ka_pid="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$ka_pid" ]] && kill -0 "$ka_pid" 2>/dev/null; then
    ka_cmd="$(ps -p "$ka_pid" -o command= 2>/dev/null || true)"
    if [[ "$ka_cmd" == *"box-keepalive-g4.sh"* ]]; then
      echo "[stop_g4] stopping local keepalive pid=$ka_pid"
      kill -TERM "$ka_pid" 2>/dev/null || true
      sleep 1
    else
      echo "[stop_g4] ignoring stale keepalive pid=$ka_pid (cmdline mismatch)"
    fi
  fi
  rm -f "$PID_FILE"
fi

# Remember the endpoint as well as the name. An orphaned assignment can lose
# its local name while the remote session is still billable.
listing="$(colab_try -a "$ACCOUNT" sessions)"
endpoint="$(awk -v name="[$SESSION]" '$1 == name {print $2; exit}' <<<"$listing")"
confirmed_absent() {
  awk -v name="[$SESSION]" -v ep="$endpoint" '
    /^(\[colab\] )?No active sessions/ { known=1 }
    $1 ~ /^\[.*\]$/ && $3 == "|" {
      known=1
      if ($1 == name || (ep != "" && $2 == ep) || (ep == "" && $1 == "[?]")) present=1
    }
    END { exit !(known && !present) }' <<<"$1"
}
if confirmed_absent "$listing"; then
  echo "[stop_g4] $ACCOUNT/$SESSION already absent"
  exit 0
fi
if [[ -z "$endpoint" ]]; then
  echo "[stop_g4] cannot identify $ACCOUNT/$SESSION; release unconfirmed" >&2
  exit 1
fi

echo "[stop_g4] stopping remote tunnels, rag-gateway, comfyui, llama sidecars & basalt-server on $ACCOUNT/$SESSION"
noproxy_colab_timeout 30 -a "$ACCOUNT" exec -s "$SESSION" --timeout 25 <<'PY' >/dev/null 2>&1 || true
import subprocess
for sess in ('cf-tunnel', 'ssh-tunnel', 'rag-gateway', 'comfyui', 'basalt-server', 'llama-embed', 'llama-rerank'):
    subprocess.run(['tmux', 'kill-session', '-t', sess], check=False)
for pat in ('cloudflared tunnel', 'run_ssh_tunnel\\.sh', 'ssh-tunnel\\.key', 'rag_gateway\\.py', 'ComfyUI/main\\.py', 'serve\\.server', 'llama-server'):
    subprocess.run(['pkill', '-TERM', '-f', pat], check=False)
PY

echo "[stop_g4] stopping Colab session $ACCOUNT/$SESSION"
if ! colab_try -a "$ACCOUNT" stop -s "$SESSION"; then
  echo "[stop_g4] stop request failed; checking session status" >&2
fi
for attempt in 1 2 3 4 5; do
  if listing="$(colab_try -a "$ACCOUNT" sessions)" && confirmed_absent "$listing"; then
    echo "[stop_g4] verified release of $ACCOUNT/$SESSION"
    colab_try -a "$ACCOUNT" usage || true
    exit 0
  fi
  if (( attempt < 5 )); then sleep 2; fi
done
echo "[stop_g4] release of $ACCOUNT/$SESSION unconfirmed" >&2
exit 1
