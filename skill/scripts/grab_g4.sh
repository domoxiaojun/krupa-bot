#!/usr/bin/env bash
# Single-account G4 capacity grabber. Loops until start_g4.sh succeeds, then exits 0.
set -uo pipefail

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

parse_dotenv_val() {
  local rhs="$1"
  rhs="${rhs#"${rhs%%[![:space:]]*}"}"
  local n=${#rhs} i=0 ch next in_sq=0 in_dq=0 after_q=0 ws_start=-1 out=""
  while (( i < n )); do
    ch="${rhs:i:1}"
    if (( in_sq )); then
      if [[ "$ch" == "'" ]]; then
        in_sq=0; after_q=1
      else
        out+="$ch"
      fi
    elif (( in_dq )); then
      if [[ "$ch" == '"' ]]; then
        in_dq=0; after_q=1
      elif [[ "$ch" == '\' ]] && (( i + 1 < n )); then
        next="${rhs:i+1:1}"
        case "$next" in
          '"'|'\'|'$'|'`') out+="$next"; i=$((i + 1)) ;;
          *) out+="$ch" ;;
        esac
      else
        out+="$ch"
      fi
    else
      if [[ "$ch" == "'" ]]; then
        in_sq=1; ws_start=-1; after_q=0
      elif [[ "$ch" == '"' ]]; then
        in_dq=1; ws_start=-1; after_q=0
      elif [[ "$ch" == '\' ]] && (( i + 1 < n )); then
        out+="${rhs:i+1:1}"
        ws_start=-1; after_q=0
        i=$((i + 1))
      elif [[ "$ch" == '#' ]] && { (( ${#out} == 0 && !after_q )) || (( ws_start >= 0 )) || (( after_q )); }; then
        if (( ws_start >= 0 )); then
          out="${out:0:ws_start}"
          ws_start=-1
        fi
        break
      elif [[ "$ch" == ' ' || "$ch" == $'\t' ]]; then
        (( ws_start < 0 )) && ws_start=${#out}
        out+="$ch"
        after_q=0
      else
        ws_start=-1; after_q=0
        out+="$ch"
      fi
    fi
    i=$((i + 1))
  done
  if (( ws_start >= 0 )); then
    out="${out:0:ws_start}"
  fi
  REPLY="$out"
}

load_dotenv_defaults() {
  local f="$1"
  [[ -f "$f" ]] || return 0
  local line key val REPLY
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
    parse_dotenv_val "${line#*=}"
    val="$REPLY"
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

SCRIPTS_ROOT="$SCRIPT_DIR"
ACCOUNT="${COLAB_ACCOUNT:-acc1}"
SESSION="${COLAB_SESSION:-g4_unbound}"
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
LOG_DIR="$WORKDIR/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
LOG="$LOG_DIR/grab_$STAMP.log"
STATE="$LOG_DIR/grab_state.txt"
LOCK_DIR="$LOG_DIR/grab_${ACCOUNT}_${SESSION}.lockdir"
LOCK_OWNED=0
MAX_ROUNDS="${GRAB_MAX_ROUNDS:-240}"
SLEEP_SEC="${GRAB_SLEEP_SEC:-45}"
ROUND=0

now_utc() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }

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

log() {
  local line
  line="[grab_g4 $(date -u '+%H:%M:%SZ')] $*"
  printf '%s\n' "$line" | tee -a "$LOG"
}

acquire_grab_lock() {
  if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    local old_pid="" old_cmd=""
    [[ -f "$LOCK_DIR/pid" ]] && old_pid="$(cat "$LOCK_DIR/pid" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
      old_cmd="$(ps -p "$old_pid" -o command= 2>/dev/null || true)"
      if [[ "$old_cmd" == *"grab_g4.sh"* ]]; then
        echo "ERROR: another grab_g4.sh instance (pid=$old_pid) holds $LOCK_DIR" >&2
        exit 75
      fi
    fi
    rm -rf "$LOCK_DIR"
    mkdir "$LOCK_DIR" 2>/dev/null || {
      echo "ERROR: failed to acquire $LOCK_DIR" >&2
      exit 75
    }
  fi
  echo $$ > "$LOCK_DIR/pid"
  LOCK_OWNED=1
}

# shellcheck disable=SC2329
release_grab_lock() {
  if (( LOCK_OWNED == 1 )) && [[ -d "$LOCK_DIR" ]]; then
    rm -rf "$LOCK_DIR" 2>/dev/null || true
    LOCK_OWNED=0
  fi
}

acquire_grab_lock
trap release_grab_lock EXIT

printf 'running %s\n' "$(now_utc)" >"$STATE"
log "start: account=$ACCOUNT session=$SESSION workdir=$WORKDIR max_rounds=$MAX_ROUNDS sleep=${SLEEP_SEC}s"

while (( ROUND < MAX_ROUNDS )); do
  ROUND=$((ROUND + 1))
  printf 'round=%s at=%s\n' "$ROUND" "$(now_utc)" >"$STATE"
  log "=== round $ROUND/$MAX_ROUNDS ==="

  REUSE_FLAG=0
  SESS="$(run_with_timeout 25 colab -a "$ACCOUNT" sessions 2>&1)"
  SESS_RC=$?
  if (( SESS_RC == 0 )); then
    if awk -v name="[$SESSION]" '$1 == name && /Hardware: G4([ |]|$)/ {ok=1} END {exit !ok}' <<<"$SESS"; then
      REUSE_FLAG=1
      log "existing G4 session $ACCOUNT/$SESSION detected — reusing with COLAB_REUSE_SESSION=1"
    elif awk -v name="[$SESSION]" '$1 == name {ok=1} END {exit !ok}' <<<"$SESS"; then
      log "non-G4 session $ACCOUNT/$SESSION present — stopping before retry"
      run_with_timeout 25 colab -a "$ACCOUNT" stop -s "$SESSION" >/dev/null 2>&1 || true
      sleep 3
    fi
  else
    log "WARN: pre-round colab sessions check failed (rc=$SESS_RC); delegating to start_g4.sh"
  fi

  set +e
  COLAB_WORKDIR="$WORKDIR" COLAB_ACCOUNT="$ACCOUNT" COLAB_SESSION="$SESSION" \
    COLAB_MANAGED_INSTANCE=1 COLAB_REUSE_SESSION="$REUSE_FLAG" \
    "$SCRIPTS_ROOT/start_g4.sh" >>"$LOG" 2>&1
  RC=$?
  set +e

  if [[ $RC -eq 0 ]]; then
    log "SUCCESS: start_g4 exited 0 on round $ROUND"
    printf 'success round=%s at=%s\n' "$ROUND" "$(now_utc)" >"$STATE"
    if [[ -n "${BASALT_KEY:-}" ]]; then
      set +e
      curl_endpoint -sS -m 20 -H "Authorization: Bearer ${BASALT_KEY}" \
        "${ENDPOINT_URL}/v1/models" >>"$LOG" 2>&1
      CURL_RC=$?
      set +e
      log "curl ${ENDPOINT_URL}/v1/models rc=$CURL_RC"
    else
      log "WARN: BASALT_KEY unset; skipping /v1/models smoke curl"
    fi
    exit 0
  fi

  case "$RC" in
    2|3|8)
      log "FATAL: start_g4 exited with non-retryable rc=$RC (auth/config/drive/quota); stopping grab loop"
      printf 'fatal rc=%s round=%s at=%s\n' "$RC" "$ROUND" "$(now_utc)" >"$STATE"
      exit "$RC"
      ;;
  esac

  log "start_g4 failed rc=$RC; sleeping ${SLEEP_SEC}s before retry"
  sleep "$SLEEP_SEC"
done

log "GAVE UP after $MAX_ROUNDS rounds"
printf 'gave_up rounds=%s at=%s\n' "$MAX_ROUNDS" "$(now_utc)" >"$STATE"
exit 7
