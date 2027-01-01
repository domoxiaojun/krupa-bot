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

if [[ -f "$SCRIPT_DIR/_common.sh" ]]; then
  # shellcheck source=_common.sh
  source "$SCRIPT_DIR/_common.sh"
elif [[ -f "$SCRIPTS_ROOT/_common.sh" ]]; then
  # shellcheck source=_common.sh
  source "$SCRIPTS_ROOT/_common.sh"
fi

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
IDLE_AUTO_STOP_MIN="${COLAB_IDLE_AUTO_STOP_MIN:-0}"
MIN_CCU_STOP="${COLAB_MIN_CCU_STOP:-0}"
LOG_MAX_BYTES="${COLAB_KEEPALIVE_LOG_MAX_BYTES:-10485760}"
if [[ ! "$IDLE_AUTO_STOP_MIN" =~ ^[0-9]+$ ]]; then
  echo "ERROR: invalid COLAB_IDLE_AUTO_STOP_MIN='$IDLE_AUTO_STOP_MIN' (expected non-negative integer)" >&2
  exit 2
fi
IDLE_AUTO_STOP_MIN=$((10#$IDLE_AUTO_STOP_MIN))
if [[ ! "$MIN_CCU_STOP" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "ERROR: invalid COLAB_MIN_CCU_STOP='$MIN_CCU_STOP' (expected non-negative number)" >&2
  exit 2
fi
if [[ ! "$LOG_MAX_BYTES" =~ ^[0-9]+$ ]] || (( 10#$LOG_MAX_BYTES < 65536 )); then
  LOG_MAX_BYTES=10485760
else
  LOG_MAX_BYTES=$((10#$LOG_MAX_BYTES))
fi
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
KEEP_G4_DEADLINE_FILE="$WORKDIR/logs/keep_g4_deadline"
ONLINE_STATE_FILE="$WORKDIR/logs/online_state.json"
REGRAB_LOCK="$WORKDIR/logs/regrab.lock"
LOCK_OWNED=0
SLEEP_PID=""

now_utc() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
rotate_log_if_needed() {
  [[ -f "$LOG_FILE" ]] || return 0
  local sz=0
  sz="$(stat -c%s "$LOG_FILE" 2>/dev/null || stat -f%z "$LOG_FILE" 2>/dev/null || echo 0)"
  if [[ "$sz" =~ ^[0-9]+$ ]] && (( sz >= LOG_MAX_BYTES )); then
    mv -f "$LOG_FILE" "${LOG_FILE}.1" 2>/dev/null || : > "$LOG_FILE"
  fi
}
log() {
  rotate_log_if_needed
  echo "[$(now_utc)] $*" >> "$LOG_FILE"
}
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
  if [[ -f "$WORKDIR/logs/allocation_paused" && "$(<"$WORKDIR/logs/allocation_paused")" == "$ACCOUNT" ]]; then
    log "G4 allocation paused for this account; skipping auto-regrab"
    return 0
  fi
  local wall_sec="${COLAB_ALLOC_MAX_WALL_SEC:-${DUAL_MAX_WALL_SEC:-0}}"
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

log "keepalive start account=${ACCOUNT} session=${SESSION} interval=${INTERVAL_SEC}s tunnel=${TUNNEL_MODE} health=${HEALTH_URL} idle_stop=${IDLE_AUTO_STOP_MIN}m min_ccu=${MIN_CCU_STOP} pid=$$ py=${COLAB_PY}"
write_status "starting $(now_utc)"

check_keep_g4_deadline() {
  [[ -f "$KEEP_G4_DEADLINE_FILE" ]] || return 0
  local dl_ts="" dl_acc="" dl_sess="" now_s
  read -r dl_ts dl_acc dl_sess _ < "$KEEP_G4_DEADLINE_FILE" 2>/dev/null || return 0
  [[ "$dl_ts" =~ ^[0-9]+$ ]] || return 0
  if [[ -n "$dl_acc" && "$dl_acc" != "$ACCOUNT" ]]; then return 0; fi
  if [[ -n "$dl_sess" && "$dl_sess" != "$SESSION" ]]; then return 0; fi
  if [[ -f "$ONLINE_STATE_FILE" && "$ONLINE_STATE_FILE" -nt "$KEEP_G4_DEADLINE_FILE" ]]; then
    rm -f "$KEEP_G4_DEADLINE_FILE" 2>/dev/null || true
    return 0
  fi
  now_s="$(date +%s)"
  if (( now_s >= dl_ts )); then
    log "keep_g4_deadline expired (now=${now_s} >= deadline=${dl_ts}) — releasing failed-boot G4 ${ACCOUNT}/${SESSION}"
    write_status "keep_deadline_stop $(now_utc)"
    rm -f "$KEEP_G4_DEADLINE_FILE" 2>/dev/null || true
    if [[ -x "$SCRIPTS_ROOT/stop_g4.sh" ]]; then
      STOP_NO_MANUAL_MARK=1 STOP_SKIP_LOCAL_KEEPALIVE=1 COLAB_WORKDIR="$WORKDIR" \
        "$SCRIPTS_ROOT/stop_g4.sh" "$ACCOUNT" "$SESSION" 9>&- >> "$LOG_FILE" 2>&1 || true
    fi
    exit 0
  fi
}

trigger_guard_stop() {
  local reason="$1"
  log "auto-stop triggered (${reason}) — stopping ${ACCOUNT}/${SESSION}"
  write_status "auto_stop_${reason} $(now_utc)"
  if [[ -x "$SCRIPTS_ROOT/stop_g4.sh" ]]; then
    STOP_SKIP_LOCAL_KEEPALIVE=1 COLAB_WORKDIR="$WORKDIR" \
      "$SCRIPTS_ROOT/stop_g4.sh" "$ACCOUNT" "$SESSION" 9>&- >> "$LOG_FILE" 2>&1 || true
  fi
  exit 0
}

missing=0
fail_streak=0
prev_ts=0
last_usage_check_ts=0
while true; do
  check_keep_g4_deadline
  t_now="$(date +%s)"
  t_sec_start=$SECONDS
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
  run_ms=$(((SECONDS - t_sec_start) * 1000))
  safe="$(printf '%s' "$out" | tr '\n' ' ' | sed -E 's/[A-Za-z0-9_=-]{36,}/<redacted>/g' | cut -c1-500)"

  if [[ $rc -eq 0 ]]; then
    missing=0
    fail_streak=0
    health_raw=""
    if (( IDLE_AUTO_STOP_MIN > 0 )); then
      health_raw="$(curl_endpoint -fsS --connect-timeout 4 --max-time 8 "$HEALTH_URL" 2>/dev/null || true)"
    fi
    usage_raw=""
    if [[ "$MIN_CCU_STOP" != "0" && "$MIN_CCU_STOP" != "0.0" ]] && (( t_now - last_usage_check_ts >= 900 )); then
      last_usage_check_ts=$t_now
      usage_raw="$(noproxy_colab_timeout 20 -a "$ACCOUNT" usage 2>/dev/null || true)"
    fi
    eval_res="$(KA_OUT="$out" KA_HEALTH="$health_raw" KA_USAGE="$usage_raw" \
      KA_IDLE_MIN="$IDLE_AUTO_STOP_MIN" KA_MIN_CCU="$MIN_CCU_STOP" \
      "${COLAB_PY:-python3}" -B - <<'PY' 2>/dev/null || echo "0 0 0"
import json, os, re, time

partial = 0
for line in reversed(os.environ.get("KA_OUT", "").splitlines()):
    s = line.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            d = json.loads(s)
            if d.get("partial"):
                partial = 1
            break
        except Exception:
            pass

idle_stop = 0
idle_min = int(os.environ.get("KA_IDLE_MIN") or "0")
if idle_min > 0:
    hraw = os.environ.get("KA_HEALTH", "").strip()
    if hraw:
        try:
            hd = json.loads(hraw)
            if isinstance(hd, dict) and str(hd.get("status", "")).lower() == "ok":
                idle_sec = hd.get("idle_sec")
                if not isinstance(idle_sec, (int, float)):
                    ts = hd.get("last_business_activity_ts")
                    if isinstance(ts, (int, float)):
                        idle_sec = max(0.0, time.time() - float(ts))
                if isinstance(idle_sec, (int, float)) and float(idle_sec) >= idle_min * 60:
                    idle_stop = 1
        except Exception:
            pass

ccu_stop = 0
min_ccu = float(os.environ.get("KA_MIN_CCU") or "0")
if min_ccu > 0:
    uraw = os.environ.get("KA_USAGE", "")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*compute\s*units", uraw, re.IGNORECASE)
    if m and float(m.group(1)) < min_ccu:
        ccu_stop = 1

print(f"{partial} {idle_stop} {ccu_stop}")
PY
)"
    read -r is_partial do_idle_stop do_ccu_stop <<<"$eval_res"
    if [[ "${is_partial:-0}" == "1" ]]; then
      log "WARN keepalive_partial run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} ${safe}"
      write_status "partial run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} $(now_utc)"
    else
      write_status "ok run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} $(now_utc)"
      log "keepalive ok run_ms=${run_ms} wall_gap_sec=${wall_gap_sec} ${safe}"
    fi
    if [[ "${do_idle_stop:-0}" == "1" ]]; then
      trigger_guard_stop "idle_${IDLE_AUTO_STOP_MIN}m"
    fi
    if [[ "${do_ccu_stop:-0}" == "1" ]]; then
      trigger_guard_stop "low_ccu_lt_${MIN_CCU_STOP}"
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
