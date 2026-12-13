#!/usr/bin/env bash
# Read-only watcher: wait until public /health=200 and /v1/models lists MODEL_ALIAS, or session exits.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT_BASE="$(basename "$SCRIPT_DIR")"
if [[ -n "${COLAB_WORKDIR:-}" ]]; then
  WORKDIR="$COLAB_WORKDIR"
elif [[ "$SCRIPT_BASE" == "keepalive" ]]; then
  if [[ -f "$SCRIPT_DIR/.env" ]]; then
    WORKDIR="$SCRIPT_DIR"
  elif [[ -f "$PARENT_DIR/.env" || -f "$PARENT_DIR/start_g4.sh" ]]; then
    WORKDIR="$PARENT_DIR"
  else
    WORKDIR="$PWD"
  fi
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

load_dotenv_defaults "$WORKDIR/.env"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/apply_model_preset.sh"

curl_endpoint() {
  case "${ENDPOINT_URL:-}" in
    http://127.0.0.1[:/]*|https://127.0.0.1[:/]*|http://localhost[:/]*|https://localhost[:/]*|http://\[::1\][:/]*|https://\[::1\][:/]*)
      curl --noproxy '*' "$@"
      ;;
    *)
      curl "$@"
      ;;
  esac
}

ACCOUNT="${1:-${COLAB_ACCOUNT:-acc1}}"
SESSION="${2:-${COLAB_SESSION:-g4_unbound}}"
BASALT_PORT="${BASALT_PORT:-18060}"
TUNNEL_MODE="$(printf '%s' "${TUNNEL_MODE:-cf}" | tr '[:upper:]' '[:lower:]')"
if [[ "$TUNNEL_MODE" != "cf" && "$TUNNEL_MODE" != "ssh" && "$TUNNEL_MODE" != "both" ]]; then
  echo "ERROR: invalid TUNNEL_MODE='$TUNNEL_MODE' (expected 'cf', 'ssh' or 'both')" >&2
  exit 2
fi
PUBLIC_HOST="${PUBLIC_HOST:-your-domain.example.com}"
PUBLIC_URL="${PUBLIC_URL:-https://${PUBLIC_HOST}}"
if [[ "$TUNNEL_MODE" == "ssh" ]]; then
  SSH_TUNNEL_BIND_ADDR="${SSH_TUNNEL_BIND_ADDR:-127.0.0.1}"
  SSH_TUNNEL_REMOTE_PORT="${SSH_TUNNEL_REMOTE_PORT:-$BASALT_PORT}"
  if [[ -n "${SSH_TUNNEL_URL:-}" ]]; then
    ENDPOINT_URL="${SSH_TUNNEL_URL%/}"
  else
    _ssh_connect_host="$SSH_TUNNEL_BIND_ADDR"
    case "$_ssh_connect_host" in
      0.0.0.0|"::"|"[::]"|"*") _ssh_connect_host="127.0.0.1" ;;
    esac
    if [[ "$_ssh_connect_host" == *:* && "$_ssh_connect_host" != \[*\] ]]; then
      _ssh_connect_host="[$_ssh_connect_host]"
    fi
    ENDPOINT_URL="http://${_ssh_connect_host}:${SSH_TUNNEL_REMOTE_PORT}"
  fi
else
  ENDPOINT_URL="${PUBLIC_URL%/}"
fi
MODEL_ALIAS="${MODEL_ALIAS:-qwen4}"
LOG_DIR="$WORKDIR/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/wait_live_${ACCOUNT}.log"
KEY="${BASALT_KEY:-}"
WAIT_MAX_SEC="${WAIT_MAX_SEC:-3600}"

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

log() { echo "[wait_live $(date -u '+%H:%M:%SZ')] $*" >> "$LOG"; }
log "watcher start account=$ACCOUNT session=$SESSION mode=$TUNNEL_MODE url=$ENDPOINT_URL alias=$MODEL_ALIAS max_wait=${WAIT_MAX_SEC}s"

start_ts="$(date +%s)"
while true; do
  if (( WAIT_MAX_SEC > 0 && $(date +%s) - start_ts >= WAIT_MAX_SEC )); then
    log "TIMEOUT waiting for $ACCOUNT/$SESSION after ${WAIT_MAX_SEC}s"
    exit 124
  fi

  sess="$(run_with_timeout 90 colab -a "$ACCOUNT" sessions 2>&1 || true)"
  if ! printf '%s\n' "$sess" | awk -v name="[$SESSION]" '$1 == name {found=1} END {exit !found}'; then
    if printf '%s\n' "$sess" | grep -qi 'No active sessions'; then
      log "SESSION_GONE($ACCOUNT/$SESSION): $(printf '%s' "$sess" | tr '\n' ' ')"
      exit 3
    fi
  fi
  h="$(curl_endpoint -s -o /dev/null -m 20 -w '%{http_code}' "${ENDPOINT_URL}/health" || true)"
  m="$(curl_endpoint -s -m 30 -H "Authorization: Bearer $KEY" "${ENDPOINT_URL}/v1/models" | python3 -B -c 'import sys,json
try:
  d=json.load(sys.stdin); print(",".join(x.get("id","") for x in d.get("data",[])))
except Exception:
  print("")')"
  hw="$(printf '%s' "$sess" | grep -o 'Hardware: [A-Z0-9]*' | head -n 1 || true)"
  log "health=$h models=[$m] session=${hw}"
  if [[ "$h" == "200" ]] && [[ ",$m," == *",${MODEL_ALIAS},"* ]]; then
    log "LIVE $ACCOUNT/$SESSION health=200 model=$MODEL_ALIAS"
    exit 0
  fi
  sleep 30
done
