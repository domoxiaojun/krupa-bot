#!/usr/bin/env bash
# Box-side three-layer Colab keepalive daemon for a G4 Basalt session.
# Calls keepalive_3layer.py using google-colab-cli's Python environment (every 240s by default)
# with proxy variables stripped so TFE keep-alive, token refresh, and silent kernel heartbeat
# all execute cleanly without opening SSH tunnels or blocking on OS keyrings.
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

if [[ "$SCRIPT_BASE" == "keepalive" && -f "$PARENT_DIR/start_g4.sh" ]]; then
  SCRIPTS_ROOT="$PARENT_DIR"
  KA_DIR="$SCRIPT_DIR"
else
  SCRIPTS_ROOT="$SCRIPT_DIR"
  if [[ -d "$SCRIPT_DIR/keepalive" ]]; then
    KA_DIR="$SCRIPT_DIR/keepalive"
  else
    KA_DIR="$SCRIPT_DIR"
  fi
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
      elif [[ "$ch" == '\\' ]] && (( i + 1 < n )); then
        next="${rhs:i+1:1}"
        case "$next" in
          '"'|'\\'|'$'|'`') out+="$next"; i=$((i + 1)) ;;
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
      elif [[ "$ch" == '\\' ]] && (( i + 1 < n )); then
        out+="${rhs:i+1:1}"
        ws_start=-1; after_q=0
        i=$((i + 1))
      elif [[ "$ch" == '#' ]] && { (( ${#out} == 0 && !after_q )) || (( ws_start >= 0 )) || (( after_q )); }; then
        if (( ws_start >= 0 )); then
          out="${out:0:ws_start}"
          ws_start=-1
        fi
        break
      elif [[ "$ch" == ' ' || "$ch" == $'\\t' ]]; then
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
    if [[ "$line" == export[[:space:]]* || "$line" == export$'\t'* ]]; then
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

ACCOUNT="${COLAB_KEEPALIVE_ACCOUNT:-${COLAB_ACCOUNT:-acc1}}"
SESSION="${COLAB_KEEPALIVE_SESSION:-${COLAB_SESSION:-g4_unbound}}"
INTERVAL_SEC="${COLAB_KEEPALIVE_INTERVAL:-240}"
MISSING_LIMIT="${COLAB_KEEPALIVE_MISSING_LIMIT:-2}"
if [[ ! "$INTERVAL_SEC" =~ ^[0-9]+$ ]] || (( 10#$INTERVAL_SEC < 10 )); then
  echo "ERROR: invalid COLAB_KEEPALIVE_INTERVAL='$INTERVAL_SEC' (expected integer >= 10)" >&2
  exit 2
fi
if [[ ! "$MISSING_LIMIT" =~ ^[0-9]+$ ]] || (( 10#$MISSING_LIMIT < 1 )); then
  echo "ERROR: invalid COLAB_KEEPALIVE_MISSING_LIMIT='$MISSING_LIMIT' (expected integer >= 1)" >&2
  exit 2
fi
INTERVAL_SEC=$((10#$INTERVAL_SEC))
MISSING_LIMIT=$((10#$MISSING_LIMIT))
AUTO_REGRAB="${COLAB_KEEPALIVE_AUTO_REGRAB:-0}"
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
HEALTH_URL="${COLAB_KEEPALIVE_HEALTH_URL:-${ENDPOINT_URL}/health}"
AUTH_MODE="${COLAB_AUTH_MODE:-oauth2}"

KA_PY="$KA_DIR/keepalive_3layer.py"
if [[ ! -f "$KA_PY" ]]; then
  KA_PY="$SCRIPT_DIR/keepalive_3layer.py"
fi

RUN_DIR="$WORKDIR/logs"
mkdir -p "$RUN_DIR" "$WORKDIR/logs"

TAG="keepalive-${ACCOUNT}-${SESSION}"
LOG_FILE="$RUN_DIR/${TAG}.log"
STATUS_FILE="$RUN_DIR/${TAG}.status"
PID_FILE="$RUN_DIR/${TAG}.pid"
LOCK_FILE="$RUN_DIR/${TAG}.lock"
LOCK_DIR="$RUN_DIR/${TAG}.lockdir"
MANUAL_STOP_FILE="$WORKDIR/logs/manual_stop"
REGRAB_LOCK="$WORKDIR/logs/regrab.lock"
LOCK_OWNED=0
SLEEP_PID=""

now_utc() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(now_utc)] $*" >> "$LOG_FILE"; }
write_status() { printf '%s\n' "$1" > "$STATUS_FILE"; }

find_colab_python() {
  if [[ -n "${COLAB_CLI_PYTHON:-}" && -x "${COLAB_CLI_PYTHON}" ]]; then
    printf '%s\n' "$COLAB_CLI_PYTHON"
    return 0
  fi
  local colab_bin shebang py
  colab_bin="$(command -v colab 2>/dev/null || true)"
  if [[ -n "$colab_bin" && -r "$colab_bin" ]]; then
    shebang="$(head -n 1 "$colab_bin" 2>/dev/null | sed -n 's/^#![[:space:]]*//p')"
    py="${shebang%% *}"
    if [[ "$py" == */env && "$shebang" == *" "* ]]; then
      py="$(command -v "${shebang#* }" 2>/dev/null || true)"
    fi
    if [[ -n "$py" && -x "$py" ]]; then
      printf '%s\n' "$py"
      return 0
    fi
  fi
  for cand in \
    "$HOME/.local/share/uv/tools/google-colab-cli/bin/python" \
    "$HOME/.local/share/uv/tools/google-colab-cli/bin/python3"; do
    if [[ -x "$cand" ]]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  command -v python3
}

COLAB_PY="$(find_colab_python)"

acquire_lock() {
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$LOCK_FILE"
    if ! flock -n 9; then
      echo "[$TAG] another instance holds the lock; exiting" >> "$LOG_FILE"
      exit 0
    fi
    LOCK_OWNED=1
    return 0
  fi
  if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    local old_pid="" old_cmd=""
    [[ -f "$LOCK_DIR/pid" ]] && old_pid="$(cat "$LOCK_DIR/pid" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
      old_cmd="$(ps -p "$old_pid" -o command= 2>/dev/null || true)"
      if [[ "$old_cmd" == *"box-keepalive-g4.sh"* ]]; then
        echo "[$TAG] another instance (pid=$old_pid) holds the lock; exiting" >> "$LOG_FILE"
        exit 0
      fi
    fi
    rm -rf "$LOCK_DIR"
    mkdir "$LOCK_DIR" 2>/dev/null || {
      echo "[$TAG] failed to acquire lockdir; exiting" >> "$LOG_FILE"
      exit 0
    }
  fi
  echo $$ > "$LOCK_DIR/pid"
  LOCK_OWNED=1
}

# shellcheck disable=SC2329
cleanup_lock() {
  if (( LOCK_OWNED == 1 )); then
    rm -f "$PID_FILE"
    if [[ -d "$LOCK_DIR" ]]; then
      rm -rf "$LOCK_DIR"
    fi
    LOCK_OWNED=0
  fi
}

# shellcheck disable=SC2329
on_signal() {
  if [[ -n "${SLEEP_PID:-}" ]]; then
    kill -TERM "$SLEEP_PID" 2>/dev/null || true
    SLEEP_PID=""
  fi
  log "keepalive received signal; exiting"
  write_status "stopped_signal $(now_utc)"
  exit 0
}

run_with_timeout() {
  local secs="$1"
  shift
  if command -v timeout >/dev/null 2>&1; then
    timeout --foreground --kill-after=2s "$secs" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout --foreground --kill-after=2s "$secs" "$@"
  else
    "${COLAB_PY:-python3}" -B -c '
import subprocess, sys
try:
    raise SystemExit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)
except subprocess.TimeoutExpired:
    raise SystemExit(124)
' "$secs" "$@"
  fi
}

trigger_auto_regrab() {
  local grab_script="$SCRIPTS_ROOT/start_g4.sh"
  if [[ ! -x "$grab_script" ]]; then
    log "auto-regrab requested, but $grab_script is missing/not executable"
    return 0
  fi
  if [[ -f "$MANUAL_STOP_FILE" ]]; then
    log "manual_stop flag present ($MANUAL_STOP_FILE) — skipping auto-regrab"
    return 0
  fi
  local wall_sec="${COLAB_ALLOC_MAX_WALL_SEC:-7200}"
  if command -v flock >/dev/null 2>&1; then
    log "launching background auto-regrab: $grab_script (wall_limit=${wall_sec}s)"
    COLAB_MANAGED_INSTANCE=1 COLAB_ACCOUNT="$ACCOUNT" COLAB_SESSION="$SESSION" COLAB_WORKDIR="$WORKDIR" \
      COLAB_ALLOC_MAX_WALL_SEC="$wall_sec" \
      nohup flock -n "$REGRAB_LOCK" "$grab_script" >> "$WORKDIR/logs/auto_regrab.nohup.out" 2>&1 < /dev/null 9>&- &
  else
    log "launching background auto-regrab: $grab_script (wall_limit=${wall_sec}s)"
    COLAB_MANAGED_INSTANCE=1 COLAB_ACCOUNT="$ACCOUNT" COLAB_SESSION="$SESSION" COLAB_WORKDIR="$WORKDIR" \
      COLAB_ALLOC_MAX_WALL_SEC="$wall_sec" \
      nohup "$grab_script" >> "$WORKDIR/logs/auto_regrab.nohup.out" 2>&1 < /dev/null 9>&- &
  fi
}

interruptible_sleep() {
  local secs="$1"
  sleep "$secs" 9>&- &
  SLEEP_PID=$!
  wait "$SLEEP_PID" || true
  SLEEP_PID=""
}

acquire_lock
echo $$ > "$PID_FILE"
trap cleanup_lock EXIT
trap on_signal INT TERM

if [[ ! -f "$KA_PY" ]]; then
  log "FATAL: keepalive_3layer.py not found at $KA_PY"
  write_status "missing_script $(now_utc)"
  exit 1
fi

log "keepalive start account=${ACCOUNT} session=${SESSION} interval=${INTERVAL_SEC}s tunnel=${TUNNEL_MODE} health=${HEALTH_URL} pid=$$ py=${COLAB_PY}"
write_status "starting $(now_utc)"

now_ms() {
  "$COLAB_PY" -c 'import time; print(int(time.time() * 1000))' 2>/dev/null || echo "$(($(date +%s) * 1000))"
}

missing=0
fail_streak=0
prev_ts=0
while true; do
  t_now="$(date +%s)"
  t_ms_start="$(now_ms)"
  wall_gap_sec=0
  if (( prev_ts > 0 )); then
    wall_gap_sec=$((t_now - prev_ts))
    if (( wall_gap_sec > INTERVAL_SEC + 120 )); then
      log "WARN sandbox_freeze_suspected wall_gap_sec=${wall_gap_sec}s expected=${INTERVAL_SEC}s"
    fi
  fi
  prev_ts=$t_now

  out="$(run_with_timeout 90 env -u ALL_PROXY -u all_proxy -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
    COLAB_US_PROXY=0 "$COLAB_PY" "$KA_PY" \
    --account "$ACCOUNT" --session "$SESSION" \
    --health-url "$HEALTH_URL" --auth "$AUTH_MODE" </dev/null 2>&1)"
  rc=$?
  t_ms_end="$(now_ms)"
  run_ms=$((t_ms_end - t_ms_start))
  safe="$(printf '%s' "$out" | tr '\n' ' ' | sed -E 's/[A-Za-z0-9_=-]{36,}/<redacted>/g' | cut -c1-500)"

  if [[ $rc -eq 0 ]]; then
    missing=0
    fail_streak=0
    if printf '%s' "$out" | "${COLAB_PY:-python3}" -B -c '
import json, sys
raw = sys.stdin.read()
for line in reversed(raw.splitlines()):
    s = line.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            d = json.loads(s)
            raise SystemExit(0 if d.get("partial") else 1)
        except Exception:
            pass
raise SystemExit(1)
' 2>/dev/null; then
      log "WARN keepalive_partial run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} ${safe}"
      write_status "partial run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} $(now_utc)"
    else
      write_status "ok run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} $(now_utc)"
      log "keepalive ok run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} ${safe}"
    fi
  elif [[ $rc -eq 3 ]]; then
    # idle_no_session: do not count toward missing/regrab
    missing=0
    fail_streak=0
    write_status "idle_no_session $(now_utc)"
    log "keepalive idle (rc=3, no active session on ${ACCOUNT}/${SESSION}) wall_gap_sec=${wall_gap_sec}: ${safe}"
  elif [[ $rc -eq 2 ]]; then
    missing=$((missing + 1))
    log "session $SESSION missing (rc=2) on $ACCOUNT (${missing}/${MISSING_LIMIT}) wall_gap_sec=${wall_gap_sec}: ${safe}"
    if (( missing >= MISSING_LIMIT )); then
      log "session gone — keepalive exiting"
      write_status "session_gone_exit $(now_utc)"
      if [[ "$AUTO_REGRAB" == "1" ]]; then
        trigger_auto_regrab
      fi
      exit 0
    fi
    interruptible_sleep 30
    continue
  elif [[ $rc -eq 4 ]]; then
    write_status "unauthenticated run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} $(now_utc)"
    log "keepalive UNAUTHENTICATED rc=4 account=${ACCOUNT} wall_gap_sec=${wall_gap_sec} ${safe}"
  else
    fail_streak=$((fail_streak + 1))
    write_status "fail streak=${fail_streak} run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} $(now_utc)"
    log "keepalive FAIL rc=${rc} streak=${fail_streak} run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} ${safe}"
  fi

  interruptible_sleep "$INTERVAL_SEC"
done
