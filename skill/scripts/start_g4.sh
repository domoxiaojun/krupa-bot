#!/usr/bin/env bash
# Local orchestrator: allocate/reuse G4, optionally mount Drive, boot decoupled Basalt main + tunnel (cf | ssh | both),
# run full auth + OpenAI/Anthropic smoke checks, and start 3-layer box keepalive.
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

SCRIPTS_ROOT="$SCRIPT_DIR"
if [[ -d "$SCRIPT_DIR/keepalive" ]]; then
  KA_DIR="$SCRIPT_DIR/keepalive"
else
  KA_DIR="$SCRIPT_DIR"
fi

# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

ENV_FILE="$WORKDIR/.env"
BOOT_PY="$SCRIPTS_ROOT/boot_g4.py"
TOKEN_FILE="${CF_TUNNEL_TOKEN_FILE:-$WORKDIR/cf-tunnel.token}"
SIBLING_KEY="${SIBLING_KEY:-}"
CLEANED=0
OWNS_NEW_SESSION=0
ALLOC_IN_FLIGHT=0
ALLOC_UNCERTAIN=0
HANDOFF_OK=0
G4_ALLOCATED=0
HARDWARE_FUSE_FAILED=0
USER_CANCELED=0
START_LOCK_OWNED=0
ALLOC_LOCK_FD_OPEN=0
ALLOC_LOCK_ACTIVE=0
LOG_DIR="$WORKDIR/logs"
mkdir -p "$LOG_DIR"
DEPLOY_ID="${COLAB_DEPLOY_ID:-deploy-$(date +%s)-$$}"
CANCEL_RELEASE_MARKER="$LOG_DIR/cancel_release_${DEPLOY_ID}"
DEPLOY_BUNDLE_LOCAL=""
START_LOCK_FILE="$LOG_DIR/start_g4.lock"
START_LOCK_DIR="$LOG_DIR/start_g4.lockdir"

log() { printf '[start_g4] %s\n' "$*"; }

# Classify colab new failures so unrecoverable auth/billing errors fail fast
# and 429 rate-limits back off cleanly, while ambiguous/capacity errors reconcile & retry.
classify_alloc_error() {
  local low=""
  low="$(printf '%s' "$1" | tr '\r' '\n' | tr '[:upper:]' '[:lower:]')"
  if grep -qE '(reason=denylisted|blocked from accessing colab|account has been suspended)' <<<"$low"; then
    printf 'fatal_restriction'
  elif grep -qE '(to authorize colab-cli|enter the authorization code|not authenticated|eof when reading a line|refresherror|invalid_grant|expired or revoked|account not found|not found \(configured:|colab account add|no credentials|login required|401 client error|http 401|status_code=401|no such option: -a)' <<<"$low"; then
    printf 'fatal_auth'
  elif grep -qE '(reason=quota_exceeded_usage_time|insufficient compute units|balance is 0([^0-9.]|$)|(^|[[:space:]])0(\.0+)? compute units|out of compute units|not eligible|requires colab pro|subscription required)' <<<"$low"; then
    printf 'fatal_billing'
  elif grep -qE '(http 429|429 client error|too many requests|rate.?limit|resource.?exhausted)' <<<"$low"; then
    printf 'rate_limit'
  else
    printf 'retryable'
  fi
}

# Pause automatic re-grabs for this account only. Keep existing sessions alive.
pause_allocation() {
  log "ERROR: G4_ALLOC_PAUSED $1"
  if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 ]]; then
    printf '%s\n' "$ACCOUNT" > "$LOG_DIR/allocation_paused" || log 'WARNING: 无法写入暂停标记'
  fi
  # An unavailable reconciliation probe is not proof of ownership.
  if (( G4_ALLOCATED == 0 )); then OWNS_NEW_SESSION=0; fi
  exit 2
}

stop_on_fatal_alloc_error() {
  case "$1" in
    fatal_auth) pause_allocation 'Colab 账号认证/配置异常，已暂停申请，请检查登录状态' ;;
    fatal_billing) pause_allocation 'Colab 账号配额/资格不足，已暂停申请' ;;
    fatal_restriction) pause_allocation 'Colab 明确限制账号访问，已停止申请，请在 Colab 核实账号状态' ;;
  esac
}

check_probe_failure() {
  stop_on_fatal_alloc_error "$(classify_alloc_error "$1")"
}

extract_retry_after_sec() {
  local f="$1" sec=""
  [[ -s "$f" ]] || return 0
  sec="$(grep -iEo 'retry-after[[:space:]:=]+[0-9]+' "$f" | grep -Eo '[0-9]+' | sort -nr | head -n 1 || true)"
  if [[ "$sec" =~ ^[0-9]{1,9}$ ]] && (( 10#$sec > 0 )); then
    printf '%s' "$((10#$sec))"
  fi
}

extract_alloc_post_elapsed_ms() {
  local f="$1" ms=""
  [[ -s "$f" ]] || return 0
  ms="$(grep -Eo '\[alloc-http\] POST HTTP [0-9]+ elapsed_ms=[0-9]+' "$f" | tail -n 1 | grep -Eo '[0-9]+$' || true)"
  if [[ "$ms" =~ ^[0-9]{1,9}$ ]]; then
    printf '%s' "$((10#$ms))"
  fi
}

cleanup_stale_cancel_markers() {
  local f
  for f in "$LOG_DIR"/cancel_release_*; do
    [[ -e "$f" ]] || continue
    [[ "$f" == "$CANCEL_RELEASE_MARKER" ]] && continue
    rm -f "$f" 2>/dev/null || true
  done
}

clean_log_reason() {
  local s="$1"
  s="$(printf '%s' "$s" | tr -d '\r' | sed -E $'s/\x1b\\[[0-9;]*[A-Za-z]//g')"
  s="${s//$'\t'/ }"
  s="$(printf '%s' "$s" | tr -s '[:blank:]' ' ')"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  if (( ${#s} > 240 )); then
    s="${s:0:237}..."
  fi
  printf '%s' "$s"
}

last_output_line() {
  local text="$1" line=""
  line="$(printf '%s\n' "$text" | tr '\r' '\n' | awk 'NF{last=$0} END{print last}')"
  clean_log_reason "${line:-no output}"
}

last_file_reason() {
  local f="$1" line=""
  [[ -s "$f" ]] || return 0
  line="$(tr '\r' '\n' <"$f" | awk 'NF{last=$0} END{print last}')"
  clean_log_reason "$line"
}

init_account_alloc_lock() {
  command -v flock >/dev/null 2>&1 || return 0
  local lock_dir="${XDG_CONFIG_HOME:-$HOME/.config}/colab-cli"
  if ! mkdir -p "$lock_dir" 2>/dev/null; then
    lock_dir="$LOG_DIR"
  fi
  local lock_file="$lock_dir/alloc_${ACCOUNT}.lock"
  exec 8>"$lock_file"
  ALLOC_LOCK_FD_OPEN=1
}

lock_account_alloc() {
  if (( ALLOC_LOCK_FD_OPEN == 1 && ALLOC_LOCK_ACTIVE == 0 )); then
    flock 8
    ALLOC_LOCK_ACTIVE=1
  fi
}

unlock_account_alloc() {
  if (( ALLOC_LOCK_FD_OPEN == 1 && ALLOC_LOCK_ACTIVE == 1 )); then
    flock -u 8 2>/dev/null || true
    ALLOC_LOCK_ACTIVE=0
  fi
}

acquire_start_lock() {
  if command -v flock >/dev/null 2>&1; then
    exec 7>"$START_LOCK_FILE"
    if ! flock -n 7; then
      log "ERROR: another start_g4.sh instance holds $START_LOCK_FILE"
      exit 75
    fi
    START_LOCK_OWNED=1
    return 0
  fi
  if ! mkdir "$START_LOCK_DIR" 2>/dev/null; then
    local old_pid="" old_cmd=""
    [[ -f "$START_LOCK_DIR/pid" ]] && old_pid="$(cat "$START_LOCK_DIR/pid" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
      old_cmd="$(ps -p "$old_pid" -o command= 2>/dev/null || true)"
      if [[ "$old_cmd" == *"start_g4.sh"* ]]; then
        log "ERROR: another start_g4.sh instance (pid=$old_pid) holds $START_LOCK_DIR"
        exit 75
      fi
    fi
    rm -rf "$START_LOCK_DIR"
    mkdir "$START_LOCK_DIR" 2>/dev/null || {
      log "ERROR: failed to acquire $START_LOCK_DIR"
      exit 75
    }
  fi
  echo $$ > "$START_LOCK_DIR/pid"
  START_LOCK_OWNED=1
}

# Query sessions with bounded retries. Transient Colab backend/network failures
# must not abort a managed deployment before the allocation loop can reconcile.
sessions_query() {
  local tries="${1:-3}" delay="${2:-10}" out="" rc=0 i
  for ((i = 1; i <= tries; i++)); do
    set +e
    out="$(run_with_timeout 30 colab -a "$ACCOUNT" sessions 2>&1)"
    rc=$?
    set -e
    if [[ $rc -eq 0 ]]; then
      printf '%s\n' "$out"
      return 0
    fi
    if [[ "$(classify_alloc_error "$out")" == fatal_* ]]; then break; fi
    if (( i < tries )); then
      log "sessions 查询失败 (rc=$rc, 第 $i/$tries 次)：$(last_output_line "$out")，${delay}s 后重试..."
      sleep "$delay"
    fi
  done
  printf '%s\n' "$out"
  return 1
}

# Path to the Colab CLI interpreter (used for small helpers that need colab_cli's packages).
colab_python_bin() {
  if [[ -n "${COLAB_CLI_PYTHON:-}" && -x "${COLAB_CLI_PYTHON}" ]]; then
    printf '%s' "$COLAB_CLI_PYTHON"
    return 0
  fi
  local colab_bin shebang py arg2 resolved
  colab_bin="$(command -v colab 2>/dev/null || true)"
  [[ -n "$colab_bin" ]] || return 1
  shebang="$(head -n 1 "$colab_bin" 2>/dev/null || true)"
  case "$shebang" in
    '#!'*)
      shebang="${shebang#\#!}"
      py="$(printf '%s' "$shebang" | awk '{print $1}')"
      arg2="$(printf '%s' "$shebang" | awk '{print $2}')"
      if [[ "$py" == */env && -n "$arg2" ]]; then
        resolved="$(command -v "$arg2" 2>/dev/null || true)"
        if [[ -n "$resolved" && -x "$resolved" ]]; then
          printf '%s' "$resolved"
          return 0
        fi
      elif [[ -n "$py" && -x "$py" ]]; then
        printf '%s' "$py"
        return 0
      fi
      ;;
  esac
  return 1
}

# Try to adopt a browser-created G4 assignment into local CLI session state.
# Such assignments appear as orphan `[?] <endpoint>` lines in `colab sessions`
# (they have no local sessions.json record). Adopting instead of stopping them
# reuses a manually grabbed G4 for the named instance.
adopt_orphan_g4() {
  local endpoint="$1" py helper out rc
  [[ "${COLAB_ADOPT_ORPHAN_G4:-1}" == "1" ]] || return 1
  helper="$SCRIPT_DIR/colab_adopt.py"
  [[ -f "$helper" ]] || return 1
  py="$(colab_python_bin 2>/dev/null || true)"
  [[ -n "$py" ]] || return 1
  set +e
  out="$("$py" "$helper" --account "$ACCOUNT" --session "$SESSION" --endpoint "$endpoint" 2>&1)"
  rc=$?
  set -e
  if (( rc == 0 )); then
    log "已接管孤儿 G4 分配为 $ACCOUNT/$SESSION: $endpoint"
    return 0
  fi
  if (( rc == 2 )); then
    log "WARNING: 接管孤儿 G4 分配失败（rc=2）：$(printf '%s' "$out" | tail -n 1 | cut -c1-240)"
  fi
  return 1
}

# Release orphan server-side assignments printed as "[?] <endpoint> | ...".
# Managed mode first tries to adopt a G4 orphan (e.g. manually allocated in the
# Colab web UI); non-G4 or adopter failure falls back to releasing it so billing
# is not stacked and new allocations are not blocked by 412 precondition errors.
release_orphan_assignments() {
  local listing="$1" line endpoint released=0 adopted=0
  while IFS= read -r line; do
    case "$line" in
      "[?] "*)
        endpoint="$(printf '%s' "$line" | awk '{print $2}')"
        [[ -n "$endpoint" ]] || continue
        if grep -qE 'Hardware: G4([ |]|$)' <<<"$line" && adopt_orphan_g4 "$endpoint"; then
          adopted=$((adopted + 1))
          continue
        fi
        log "释放孤儿分配 (无本地会话记录): $endpoint"
        if ! run_with_timeout 25 colab -a "$ACCOUNT" stop -s "$endpoint" >/dev/null 2>&1; then
          log "WARNING: 释放孤儿分配失败（将在下次对账重试）: $endpoint"
        fi
        released=$((released + 1))
        ;;
    esac
  done <<<"$listing"
  if (( released > 0 || adopted > 0 )); then
    sleep 2
  fi
  return 0
}

# Classify a sessions listing against the requested session:
# ours = requested G4 session is live, none = no active sessions, other = other session(s) present.
classify_sessions_listing() {
  local listing="$1"
  if awk -v name="[$SESSION]" '$1==name && /Hardware: G4([ |]|$)/ {ok=1} END{exit !ok}' <<<"$listing"; then
    printf 'ours'
  elif grep -qE '^(\[colab\] )?No active sessions' <<<"$listing" || [[ -z "${listing//[[:space:]]/}" ]]; then
    printf 'none'
  else
    printf 'other'
  fi
}

# Reconcile allocation state without treating transient query failures as fatal.
# Returns: 0 = our G4 session is live, 1 = no active sessions, 2 = other sessions, 3 = unknown.
reconcile_session() {
  local out="" was_locked="$ALLOC_LOCK_ACTIVE" rc=3
  (( was_locked == 0 )) && lock_account_alloc
  if ! out="$(sessions_query 3 10)"; then
    check_probe_failure "$out"
    log "WARNING: sessions 查询仍失败：$(last_output_line "$out")"
    (( was_locked == 0 )) && unlock_account_alloc
    return 3
  fi
  if grep -q '^\[?\] ' <<<"$out"; then
    release_orphan_assignments "$out"
    if ! out="$(sessions_query 3 10)"; then
      check_probe_failure "$out"
      log "WARNING: sessions 查询仍失败（释放孤儿分配后）：$(last_output_line "$out")"
      (( was_locked == 0 )) && unlock_account_alloc
      return 3
    fi
  fi
  case "$(classify_sessions_listing "$out")" in
    ours)
      rc=0
      ;;
    none)
      rc=1
      ;;
    other)
      log "sessions 列表: $(printf '%s' "$out" | tr '\n' ' ' | cut -c1-240)"
      rc=2
      ;;
  esac
  (( was_locked == 0 )) && unlock_account_alloc
  return "$rc"
}

# Reconcile a delayed 503/timeout outcome before a new allocation request.
# Colab may finish the POST after the 30s edge proxy returns 503. Poll the
# assignment list long enough for the delayed runtime to appear, then adopt it
# through release_orphan_assignments instead of issuing a second allocation.
reconcile_delayed_allocation() {
  local wait_sec="${COLAB_ALLOC_POST_FAILURE_RECONCILE_SEC:-45}"
  local poll_sec="${COLAB_ALLOC_POST_FAILURE_RECONCILE_INTERVAL_SEC:-5}"
  local deadline rc=3
  if ! [[ "$wait_sec" =~ ^[0-9]+$ && "$poll_sec" =~ ^[1-9][0-9]*$ ]]; then
    log "WARNING: invalid delayed allocation reconcile settings, skipping delayed poll"
    return 1
  fi
  (( wait_sec == 0 )) && return 1
  deadline=$((SECONDS + wait_sec))
  while (( SECONDS <= deadline )); do
    if reconcile_session; then
      rc=0
    else
      rc=$?
    fi
    case "$rc" in
      0)
        log "G4 session $SESSION detected during delayed 503 reconciliation"
        return 0
        ;;
      2)
        log "ERROR: 账号出现其他会话 during delayed allocation reconciliation"
        return 2
        ;;
      *)
        ;;
    esac
    (( SECONDS >= deadline )) && break
    local remaining=$((deadline - SECONDS))
    sleep "$(( remaining < poll_sec ? remaining : poll_sec ))"
  done
  log "WARNING: delayed allocation reconciliation expired after ${wait_sec}s with no live G4 session"
  return 1
}

# The orchestrator's account and session identify the winning allocation even
# when a legacy workdir .env contains defaults for another account.
REQUESTED_ACCOUNT="${COLAB_ACCOUNT:-}"
REQUESTED_SESSION="${COLAB_SESSION:-}"
HANDOVER_FROM="${COLAB_HANDOVER_FROM:-}"
RESTORE_TUNNEL=0

# boot_g4.py and its generated tunnel runner are already on the serving GPU.
# Both tmux and detached runners use the same session and PID conventions.
previous_tunnel() {
  {
    python3 -B -c 'import json, sys; print(f"action = {json.dumps(sys.argv[1])}\nmode = {json.dumps(sys.argv[2])}")' "$1" "$TUNNEL_MODE"
    cat <<'PYREMOTE'
import json, shutil, subprocess, sys, time
sys.path.insert(0, '/content/colab-g4-basalt')
import boot_g4 as boot

ready_path = boot.WORK / ".boot_ready"
if ready_path.is_file():
    try:
        mode = json.loads(ready_path.read_text(encoding="utf-8")).get("tunnel_mode") or mode
    except Exception:
        pass

for m in (('cf', 'ssh') if mode == 'both' else (mode,)):
    runner = boot.WORK / ('run_cloudflared.sh' if m == 'cf' else 'run_ssh_tunnel.sh')
    if not runner.is_file():
        raise RuntimeError(f'previous tunnel runner missing ({runner})')
    if action == 'pause':
        boot._kill_tunnel_session(m)
        for _ in range(20):
            if not boot._tunnel_alive(m):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(f'previous tunnel still active ({m})')
    else:
        session = boot._tunnel_session_name(m)
        if not boot._tunnel_alive(m):
            if shutil.which('tmux'):
                if not boot._tmux_has(session):
                    subprocess.run(['tmux', 'new-session', '-d', '-s', session, str(runner)], check=True)
            else:
                with open('/dev/null', 'rb+') as null:
                    child = subprocess.Popen(['bash', str(runner)], stdin=null, stdout=null, stderr=null, start_new_session=True)
                pidfile = 'cloudflared.pid' if m == 'cf' else 'ssh_tunnel.pid'
                (boot.LOG_DIR / pidfile).write_text(str(child.pid))
        boot.wait_for_tunnel_ready(m)
PYREMOTE
  } | noproxy_colab_timeout 90 -a "$HANDOVER_FROM" exec -s "$SESSION" --timeout 60
}

ensure_env() {
  if [[ -f "$ENV_FILE" ]]; then
    load_dotenv_defaults "$ENV_FILE"
  elif [[ -n "${BASALT_KEY:-}" ]]; then
    log "using deployment config from environment (no $ENV_FILE required)"
  else
    local key=""
    if [[ -n "$SIBLING_KEY" && -f "$SIBLING_KEY" ]]; then
      key="$(tr -d '\r\n' < "$SIBLING_KEY")"
      log "seeding BASALT_KEY from SIBLING_KEY"
    else
      key="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
      log "generated new BASALT_KEY in $ENV_FILE"
    fi
    local init_mode
    init_mode="$(printf '%s' "${TUNNEL_MODE:-cf}" | tr '[:upper:]' '[:lower:]')"
    ENV_OUT="$ENV_FILE" GEN_KEY="$key" GEN_MODE="$init_mode" python3 -B - <<'PY'
import os, shlex
from pathlib import Path

mode = os.environ["GEN_MODE"]
rows = [
    ("BASALT_KEY", os.environ["GEN_KEY"]),
    ("MODEL_SOURCE", os.environ.get("MODEL_SOURCE", "hf") or "hf"),
    ("MODEL_HF_REPO", os.environ.get("MODEL_HF_REPO", "ukisai/Swift-Qwen4-35B-A3B-Basalt") or "ukisai/Swift-Qwen4-35B-A3B-Basalt"),
    ("MODEL_NAME", os.environ.get("MODEL_NAME", "Swift-Qwen4-35B-A3B-MXFP8.basalt") or "Swift-Qwen4-35B-A3B-MXFP8.basalt"),
    ("MODEL_ALIAS", os.environ.get("MODEL_ALIAS", "qwen4") or "qwen4"),
    ("TUNNEL_MODE", mode),
]
if mode in ("ssh", "both"):
    rows += [
        ("SSH_TUNNEL_HOST", os.environ.get("SSH_TUNNEL_HOST", "")),
        ("SSH_TUNNEL_USER", os.environ.get("SSH_TUNNEL_USER", "")),
        ("SSH_TUNNEL_PORT", os.environ.get("SSH_TUNNEL_PORT", "22") or "22"),
        ("SSH_TUNNEL_BIND_ADDR", os.environ.get("SSH_TUNNEL_BIND_ADDR", "127.0.0.1") or "127.0.0.1"),
        ("SSH_TUNNEL_REMOTE_PORT", os.environ.get("SSH_TUNNEL_REMOTE_PORT", "18060") or "18060"),
    ]
if mode == "ssh":
    rows.append(("ALLOWED_HOSTS", os.environ.get("ALLOWED_HOSTS") or "127.0.0.1,localhost"))
else:
    host = os.environ.get("PUBLIC_HOST", "your-domain.example.com") or "your-domain.example.com"
    url = os.environ.get("PUBLIC_URL", f"https://{host}") or f"https://{host}"
    rows += [
        ("PUBLIC_HOST", host),
        ("PUBLIC_URL", url),
        ("ALLOWED_HOSTS", os.environ.get("ALLOWED_HOSTS", f"{host},127.0.0.1,localhost") or f"{host},127.0.0.1,localhost"),
    ]
out = Path(os.environ["ENV_OUT"])
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    for k, v in rows:
        fh.write(f"{k}={shlex.quote(v)}\n")
PY
    load_dotenv_defaults "$ENV_FILE"
  fi
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/apply_model_preset.sh"
  : "${BASALT_KEY:?BASALT_KEY missing in environment or $ENV_FILE}"
  ACCOUNT="${REQUESTED_ACCOUNT:-${COLAB_ACCOUNT:-acc1}}"
  SESSION="${REQUESTED_SESSION:-${COLAB_SESSION:-g4_unbound}}"
  MODEL_SOURCE="${MODEL_SOURCE:-hf}"
  MODEL_HF_REPO="${MODEL_HF_REPO:-ukisai/Swift-Qwen4-35B-A3B-Basalt}"
  COLAB_MOUNT_DRIVE="${COLAB_MOUNT_DRIVE:-0}"
  MODEL_NAME="${MODEL_NAME:-Swift-Qwen4-35B-A3B-MXFP8.basalt}"
  MODEL_ALIAS="${MODEL_ALIAS:-qwen4}"
  BASALT_PORT="${BASALT_PORT:-18060}"
  LLAMA_RAG_ENABLED="${LLAMA_RAG_ENABLED:-1}"
  LLAMA_EMBED_ALIAS="${LLAMA_EMBED_ALIAS:-qwen3-embed}"
  LLAMA_RERANK_ALIAS="${LLAMA_RERANK_ALIAS:-qwen3-rerank}"
  COMFYUI_ENABLED="${COMFYUI_ENABLED:-0}"
  COMFYUI_PACKS="${COMFYUI_PACKS:-all}"
  TUNNEL_MODE="$(printf '%s' "${TUNNEL_MODE:-cf}" | tr '[:upper:]' '[:lower:]')"
  if [[ "$TUNNEL_MODE" != "cf" && "$TUNNEL_MODE" != "ssh" && "$TUNNEL_MODE" != "both" ]]; then
    log "ERROR: invalid TUNNEL_MODE='$TUNNEL_MODE' (expected cf, ssh or both)"
    exit 2
  fi
  PUBLIC_HOST="${PUBLIC_HOST:-your-domain.example.com}"
  PUBLIC_URL="${PUBLIC_URL:-https://${PUBLIC_HOST}}"
  SSH_TUNNEL_KEY_FILE="${SSH_TUNNEL_KEY_FILE:-$WORKDIR/ssh-tunnel.key}"
  SSH_TUNNEL_KNOWN_HOSTS_FILE="${SSH_TUNNEL_KNOWN_HOSTS_FILE:-$WORKDIR/ssh-tunnel.known_hosts}"
  if [[ "$TUNNEL_MODE" != "cf" ]]; then
    SSH_TUNNEL_BIND_ADDR="${SSH_TUNNEL_BIND_ADDR:-127.0.0.1}"
    SSH_TUNNEL_REMOTE_PORT="${SSH_TUNNEL_REMOTE_PORT:-$BASALT_PORT}"
  fi
  if [[ "$TUNNEL_MODE" == "ssh" ]]; then
    ALLOWED_HOSTS="${ALLOWED_HOSTS:-127.0.0.1,localhost}"
    if [[ -n "${SSH_TUNNEL_URL:-}" ]]; then
      ENDPOINT_URL="${SSH_TUNNEL_URL%/}"
    else
      local ssh_connect_host="$SSH_TUNNEL_BIND_ADDR"
      case "$ssh_connect_host" in
        0.0.0.0|"::"|"[::]"|"*") ssh_connect_host="127.0.0.1" ;;
      esac
      if [[ "$ssh_connect_host" == *:* && "$ssh_connect_host" != \[*\] ]]; then
        ssh_connect_host="[$ssh_connect_host]"
      fi
      ENDPOINT_URL="http://${ssh_connect_host}:${SSH_TUNNEL_REMOTE_PORT}"
    fi
  else
    ALLOWED_HOSTS="${ALLOWED_HOSTS:-${PUBLIC_HOST},127.0.0.1,localhost}"
    ENDPOINT_URL="${PUBLIC_URL%/}"
  fi
}

write_keep_g4_deadline() {
  local ttl_min="${COLAB_KEEP_G4_TTL_MIN:-30}"
  if [[ "$ttl_min" =~ ^[0-9]+$ ]] && (( 10#$ttl_min > 0 )); then
    local now_ts deadline_ts
    now_ts="$(date +%s)"
    deadline_ts=$((now_ts + 10#$ttl_min * 60))
    printf '%s %s %s\n' "$deadline_ts" "${ACCOUNT:-}" "${SESSION:-}" > "$LOG_DIR/keep_g4_deadline" 2>/dev/null || true
    log "keep_g4_deadline armed for ${ttl_min}m (epoch=${deadline_ts}) in $LOG_DIR/keep_g4_deadline"
  fi
}

# Called via the EXIT trap.
# shellcheck disable=SC2329
cleanup() {
  local ec=$?
  trap '' INT TERM
  if [[ "$CLEANED" -eq 1 ]]; then
    return 0
  fi
  CLEANED=1
  unlock_account_alloc
  rm -f "$CANCEL_RELEASE_MARKER" 2>/dev/null || true
  if [[ -n "${DEPLOY_BUNDLE_LOCAL:-}" && -f "$DEPLOY_BUNDLE_LOCAL" ]]; then
    rm -f "$DEPLOY_BUNDLE_LOCAL" 2>/dev/null || true
  fi
  if (( START_LOCK_OWNED == 1 )) && [[ -d "${START_LOCK_DIR:-}" ]]; then
    rm -rf "$START_LOCK_DIR" 2>/dev/null || true
  fi
  if [[ "$HANDOFF_OK" -eq 1 ]]; then
    log "handoff OK — leaving session ${SESSION:-} running"
    return 0
  fi
  if (( RESTORE_TUNNEL )); then
    # Release the candidate tunnel before restoring an exclusive SSH bind.
    STOP_NO_MANUAL_MARK=1 "$SCRIPTS_ROOT/stop_g4.sh" "$ACCOUNT" "$SESSION" || log "candidate release unconfirmed"
    local restore_ok=0
    if previous_tunnel resume; then
      for _ in 1 2 3 4 5; do
        if curl_endpoint -fsS --max-time 10 \
            -H "Authorization: Bearer $BASALT_KEY" "$ENDPOINT_URL/v1/models" -o /dev/null; then
          restore_ok=1
          break
        fi
        sleep 2
      done
    fi
    if [[ "$restore_ok" -ne 1 ]]; then
      log "ERROR: previous tunnel restoration unconfirmed for $HANDOVER_FROM/$SESSION"
      exit 13
    fi
    log "restored previous tunnel on $HANDOVER_FROM/$SESSION"
    return
  fi
  if (( OWNS_NEW_SESSION == 0 )); then
    if [[ "$ec" -ne 0 && "${REUSE_SESSION:-0}" == "1" && -n "${ACCOUNT:-}" && -n "${SESSION:-}" && "$HARDWARE_FUSE_FAILED" -eq 0 && "$USER_CANCELED" -eq 0 ]]; then
      log "KEEPING G4 session $ACCOUNT/$SESSION alive after deploy failure (exit=$ec) — retry reuses this G4 & staged files; stop manually if unneeded"
      write_keep_g4_deadline
    fi
    return 0
  fi
  if [[ -n "${ACCOUNT:-}" && -n "${SESSION:-}" && -f "$LOG_DIR/protect_session_${ACCOUNT}_${SESSION}" ]]; then
    log "cleanup: $ACCOUNT/$SESSION is protected (logs/protect_session_${ACCOUNT}_${SESSION}) — NOT stopping it (exit=$ec)"
    return 0
  fi
  if [[ "${COLAB_KEEP_G4_ON_BOOT_FAIL:-1}" == "1" && "$G4_ALLOCATED" -eq 1 && "$HARDWARE_FUSE_FAILED" -eq 0 && "$USER_CANCELED" -eq 0 ]]; then
    log "KEEPING G4 session $ACCOUNT/$SESSION alive after deploy failure (exit=$ec) — retry reuses this G4 & staged files; stop manually if unneeded"
    write_keep_g4_deadline
    return 0
  fi
  if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 ]]; then
    local cleanup_listing=""
    lock_account_alloc
    cleanup_listing="$(sessions_query 2 5 || true)"
    if grep -q '^\[?\] ' <<<"$cleanup_listing"; then
      release_orphan_assignments "$cleanup_listing"
    fi
    unlock_account_alloc
    log "checking release of $ACCOUNT/$SESSION"
    STOP_NO_MANUAL_MARK=1 "$SCRIPTS_ROOT/stop_g4.sh" "$ACCOUNT" "$SESSION" || { log "ERROR: GPU 释放未确认"; exit 24; }
    if (( ALLOC_IN_FLIGHT == 1 )); then
      # Guard against delayed server-side assignment landing right after client disconnect.
      local recheck_i
      for recheck_i in 1 2; do
        sleep 4
        lock_account_alloc
        cleanup_listing="$(sessions_query 2 5 || true)"
        if grep -q '^\[?\] ' <<<"$cleanup_listing"; then
          log "cleanup: delayed orphan assignment detected after cancel-in-flight (pass $recheck_i/2); releasing"
          release_orphan_assignments "$cleanup_listing"
        fi
        unlock_account_alloc
        if awk -v name="[$SESSION]" '$1 == name {found=1} END {exit !found}' <<<"$cleanup_listing"; then
          log "cleanup: delayed session $ACCOUNT/$SESSION detected after cancel-in-flight (pass $recheck_i/2); stopping"
          STOP_NO_MANUAL_MARK=1 "$SCRIPTS_ROOT/stop_g4.sh" "$ACCOUNT" "$SESSION" || { log "ERROR: GPU 释放未确认"; exit 24; }
        fi
      done
    fi
    return
  fi
  if [[ -n "${ACCOUNT:-}" && -n "${SESSION:-}" ]]; then
    log "cleanup: stopping $ACCOUNT/$SESSION (exit=$ec)"
    run_with_timeout 25 colab -a "$ACCOUNT" stop -s "$SESSION" >/dev/null 2>&1 || true
    log "post-stop sessions:"
    run_with_timeout 25 colab -a "$ACCOUNT" sessions || true
    log "post-stop usage:"
    run_with_timeout 25 colab -a "$ACCOUNT" usage || true
  fi
}

# Called via the INT trap (interactive Ctrl+C always releases newly allocated G4).
# shellcheck disable=SC2329
on_sigint() {
  HANDOFF_OK=0
  USER_CANCELED=1
  exit 130
}

# Called via the TERM trap: distinguish user cancel-with-release (explicit marker for this DEPLOY_ID)
# from graceful container shutdown / user cancel-keep (preserves already-allocated G4).
# shellcheck disable=SC2329
on_sigterm() {
  HANDOFF_OK=0
  if [[ -f "$CANCEL_RELEASE_MARKER" ]]; then
    USER_CANCELED=1
    log "received SIGTERM with cancel-release marker ($DEPLOY_ID); releasing newly owned G4"
  else
    USER_CANCELED=0
    log "received SIGTERM without release marker ($DEPLOY_ID); preserving allocated G4 if keep-on-fail enabled"
  fi
  exit 143
}

trap cleanup EXIT
trap on_sigint INT
trap on_sigterm TERM

ensure_env
acquire_start_lock
cleanup_stale_cancel_markers
init_account_alloc_lock

if [[ ! -f "$BOOT_PY" ]]; then
  log "ERROR: missing $BOOT_PY"
  exit 1
fi
if [[ "$TUNNEL_MODE" != "ssh" ]]; then
  if [[ ! -s "$TOKEN_FILE" ]]; then
    log "ERROR: missing or empty $TOKEN_FILE (TUNNEL_MODE=$TUNNEL_MODE)"
    exit 1
  fi
fi
if [[ "$TUNNEL_MODE" != "cf" ]]; then
  if [[ ! -s "$SSH_TUNNEL_KEY_FILE" ]]; then
    log "ERROR: missing or empty SSH tunnel key: $SSH_TUNNEL_KEY_FILE (TUNNEL_MODE=$TUNNEL_MODE)"
    log "HINT: generate a dedicated key with: ssh-keygen -t ed25519 -N \"\" -f \"$SSH_TUNNEL_KEY_FILE\""
    exit 1
  fi
  if [[ "${SSH_TUNNEL_STRICT_HOST_KEY:-auto}" == yes && ! -s "$SSH_TUNNEL_KNOWN_HOSTS_FILE" ]]; then
    log "ERROR: missing pinned SSH host key: $SSH_TUNNEL_KNOWN_HOSTS_FILE (TUNNEL_MODE=$TUNNEL_MODE)"
    exit 1
  fi
  _ssh_host="${SSH_TUNNEL_HOST:-}"
  _ssh_user="${SSH_TUNNEL_USER:-}"
  _ssh_target="${SSH_TUNNEL_TARGET:-}"
  if [[ "$_ssh_target" == *@* ]]; then
    [[ -z "$_ssh_user" ]] && _ssh_user="${_ssh_target%%@*}"
    [[ -z "$_ssh_host" ]] && _ssh_host="${_ssh_target#*@}"
  fi
  if [[ -z "$_ssh_host" || -z "$_ssh_user" ]]; then
    log "ERROR: TUNNEL_MODE=$TUNNEL_MODE requires SSH_TUNNEL_HOST + SSH_TUNNEL_USER (or SSH_TUNNEL_TARGET=user@host)"
    exit 1
  fi
fi

log "preflight usage ($ACCOUNT):"
usage_summary="$(run_with_timeout 30 colab -a "$ACCOUNT" usage 2>&1)" || check_probe_failure "$usage_summary"
printf '%s\n' "$usage_summary"

REQUESTED_REUSE_SESSION="${COLAB_REUSE_SESSION:-0}"
REUSE_SESSION="$REQUESTED_REUSE_SESSION"
PREFLIGHT_RECON_PENDING=0

log "preflight sessions ($ACCOUNT):"
SESS_OK=1
lock_account_alloc
if ! SESS_OUT="$(sessions_query 3 10)"; then
  check_probe_failure "$SESS_OUT"
  SESS_OK=0
  log "WARNING: 会话查询失败，最近输出: $(printf '%s' "$SESS_OUT" | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
else
  printf '%s\n' "$SESS_OUT"
  if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 ]] && grep -q '^\[?\] ' <<<"$SESS_OUT"; then
    release_orphan_assignments "$SESS_OUT"
    if SESS_OUT="$(sessions_query 2 5)"; then
      printf '%s\n' "$SESS_OUT"
    else
      check_probe_failure "$SESS_OUT"
      SESS_OK=0
      log "WARNING: 释放孤儿分配后会话查询失败"
    fi
  fi
fi
if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 ]]; then
  if (( SESS_OK == 1 )); then
    if awk -v name="[$SESSION]" '$1==name && /Hardware: G4([ |]|$)/ {ok=1} END{exit !ok}' <<<"$SESS_OUT"; then
      REUSE_SESSION=1
    elif [[ "$REQUESTED_REUSE_SESSION" != "1" ]] && ! grep -qE '^(\[colab\] )?No active sessions' <<<"$SESS_OUT"; then
      unlock_account_alloc
      log "ERROR: 无法确认账号空闲或已存在其他会话，请检查账号状态"; exit 2
    fi
  else
    PREFLIGHT_RECON_PENDING=1
    REUSE_SESSION=0
    log "WARNING: 账号会话状态暂不可确认，直接进入受管分配重试循环"
  fi
elif (( SESS_OK == 0 )); then
  unlock_account_alloc
  log "ERROR: 会话查询失败"; exit 2
fi
if [[ "$REUSE_SESSION" == "1" ]]; then
  if ! printf '%s\n' "$SESS_OUT" | awk -v name="[$SESSION]" '$1 == name {found=1} END {exit !found}'; then
    unlock_account_alloc
    log "ERROR: COLAB_REUSE_SESSION=1 but session $SESSION not found on $ACCOUNT"
    exit 2
  fi
  if ! printf '%s\n' "$SESS_OUT" | awk -v name="[$SESSION]" '$1 == name' | grep -q 'Hardware: G4'; then
    unlock_account_alloc
    log "ERROR: session $SESSION on $ACCOUNT is not G4 - refusing (no other-GPU fallback)"
    exit 2
  fi
  G4_ALLOCATED=1
  OWNS_NEW_SESSION=0
  log "reusing already-allocated G4 session $ACCOUNT/$SESSION (no new allocate)"
elif (( SESS_OK == 1 )) && ! printf '%s\n' "$SESS_OUT" | grep -qi 'No active sessions'; then
  log "stopping residual sessions on $ACCOUNT"
  run_with_timeout 25 colab -a "$ACCOUNT" stop -s "$SESSION" >/dev/null 2>&1 || true
  sleep 2
  SESS_OUT2="$(sessions_query 2 5 || true)"
  printf '%s\n' "$SESS_OUT2"
  if ! printf '%s\n' "$SESS_OUT2" | grep -qi 'No active sessions'; then
    unlock_account_alloc
    log "ERROR: residual billing sessions remain — refuse to stack"
    run_with_timeout 25 colab -a "$ACCOUNT" usage || true
    exit 2
  fi
fi
unlock_account_alloc

if [[ "$REUSE_SESSION" != "1" ]]; then
  log "creating G4 session: $SESSION"
  NEW_RC=1
  attempt=0
  retry_start=$SECONDS
  wall_limit=0
  RECON_PENDING="$PREFLIGHT_RECON_PENDING"
  ALLOC_UNCERTAIN=0
  ALLOC_OUT_FILE="$LOG_DIR/alloc_last.out"
  LAST_ALLOC_REASON=""
  ATTEMPT_TIMEOUT_USED=120
  retry_delay=0
  cli_assign_retries="${COLAB_CLI_ASSIGN_RETRIES:-3}"
  cli_retry_backoff="${COLAB_CLI_RETRY_BACKOFF:-10}"
  RATE_LIMIT_STREAK=0
  CONSEC_503_COUNT=0
  FAST_503_STREAK=0
  long_503_wait_sec="${COLAB_ALLOC_503_LONG_WAIT_SEC:-20}"
  fast_503_limit=5
  reconcile_503_every="${COLAB_ALLOC_503_RECONCILE_EVERY:-4}"
  if ! [[ "$long_503_wait_sec" =~ ^[1-9][0-9]{0,8}$ && "$reconcile_503_every" =~ ^[1-9][0-9]{0,8}$ ]]; then
    log "ERROR: invalid COLAB_ALLOC_503_* pacing parameters"; exit 2
  fi
  if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 ]]; then
    wall_limit="${COLAB_ALLOC_MAX_WALL_SEC:-${DUAL_MAX_WALL_SEC:-10800}}"
    retry_delay="${COLAB_ALLOC_RETRY_SLEEP:-${DUAL_ALLOC_RETRY_SLEEP:-0}}"
    attempt_timeout="${COLAB_ALLOC_ATTEMPT_TIMEOUT:-600}"
    if ! [[ "$wall_limit" =~ ^(0|[1-9][0-9]*)$ && "$retry_delay" =~ ^(0|[1-9][0-9]*)$ && "$attempt_timeout" =~ ^[1-9][0-9]*$ && "$cli_assign_retries" =~ ^[0-9]+$ && "$cli_retry_backoff" =~ ^[0-9]+$ ]]; then
      log "ERROR: allocation time limits and CLI retry settings must be valid integer seconds"; exit 2
    fi
    if (( wall_limit == 0 )); then
      log "WARNING: G4 allocation wall limit is unlimited (0); retries back off until success, cancellation or a protective pause (set COLAB_ALLOC_MAX_WALL_SEC to bound it)"
    else
      log "G4 allocation limits: wall=${wall_limit}s attempt_timeout=${attempt_timeout}s retry_sleep=${retry_delay}s cli_retries=${cli_assign_retries} cli_backoff=${cli_retry_backoff}s delayed_reconcile=${COLAB_ALLOC_POST_FAILURE_RECONCILE_SEC:-45}s"
    fi
  fi
  while true; do
    if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 ]]; then
      remaining=$((wall_limit - (SECONDS - retry_start)))
      if (( wall_limit > 0 && remaining <= 0 )); then
        if [[ "$RECON_PENDING" == "1" ]]; then
          log "分配时限已到，最后对账一次会话状态..."
          RECON_RC=0
          reconcile_session || RECON_RC=$?
          if (( RECON_RC == 0 )); then
            RECON_PENDING=0
            ALLOC_UNCERTAIN=0
            NEW_RC=0
            if (( attempt == 0 )); then
              REUSE_SESSION=1
              OWNS_NEW_SESSION=0
              G4_ALLOCATED=1
              log "reusing already-allocated G4 session $ACCOUNT/$SESSION detected after final reconcile (no new allocate)"
              break
            fi
            OWNS_NEW_SESSION=1
          elif (( RECON_RC == 1 )); then
            RECON_PENDING=0
            ALLOC_UNCERTAIN=0
            OWNS_NEW_SESSION=0
            if (( attempt == 0 )) && [[ "$REQUESTED_REUSE_SESSION" == "1" ]]; then
              log "ERROR: COLAB_REUSE_SESSION=1 but session $SESSION not found on $ACCOUNT"
              exit 2
            fi
            break
          elif (( RECON_RC == 2 )); then
            ALLOC_UNCERTAIN=0
            OWNS_NEW_SESSION=0
            log "ERROR: 账号出现其他会话，停止申请"; exit 2
          else
            if (( ALLOC_UNCERTAIN == 0 && G4_ALLOCATED == 0 )); then
              OWNS_NEW_SESSION=0
            fi
            break
          fi
        else
          break
        fi
      fi
    elif (( attempt >= 5 )); then break; fi
    if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 && "$RECON_PENDING" == "1" ]]; then
      RECON_RC=0
      reconcile_session || RECON_RC=$?
      case "$RECON_RC" in
        0)
          RECON_PENDING=0
          ALLOC_UNCERTAIN=0
          NEW_RC=0
          if (( attempt == 0 )); then
            REUSE_SESSION=1
            OWNS_NEW_SESSION=0
            G4_ALLOCATED=1
            log "reusing already-allocated G4 session $ACCOUNT/$SESSION detected after reconcile (no new allocate)"
            break
          fi
          OWNS_NEW_SESSION=1
          G4_ALLOCATED=1
          log "G4 session $SESSION detected live after reconcile; proceeding"
          break
          ;;
        1)
          RECON_PENDING=0
          ALLOC_UNCERTAIN=0
          OWNS_NEW_SESSION=0
          if (( attempt == 0 )) && [[ "$REQUESTED_REUSE_SESSION" == "1" ]]; then
            log "ERROR: COLAB_REUSE_SESSION=1 but session $SESSION not found on $ACCOUNT"
            exit 2
          fi
          if (( wall_limit > 0 )); then
            remaining=$((wall_limit - (SECONDS - retry_start)))
            if (( remaining <= 0 )); then break; fi
          fi
          ;;
        2)
          ALLOC_UNCERTAIN=0
          OWNS_NEW_SESSION=0
          log "ERROR: 账号出现其他会话，停止申请"; exit 2
          ;;
        *)
          if (( ALLOC_UNCERTAIN == 0 && G4_ALLOCATED == 0 )); then
            OWNS_NEW_SESSION=0
          fi
          delay=$retry_delay
          if (( delay < 5 )); then
            delay=5
          fi
          if (( wall_limit > 0 )); then
            remaining=$((wall_limit - (SECONDS - retry_start)))
            if (( remaining <= 0 )); then break; fi
            if (( delay > remaining )); then delay=$remaining; fi
          fi
          log "WARNING: GPU 分配状态暂不可确认（sessions 查询失败）；${delay}s 后继续对账"
          sleep "$delay"
          continue
          ;;
      esac
    fi
    if [[ $NEW_RC -ne 0 ]]; then
      # Do not block reuse of an existing session, including late reconciliation.
      if (( attempt == 0 )) && grep -qiE '^Current balance: 0(\.0+)? compute units' <<<"$usage_summary"; then
        pause_allocation 'Colab 账号配额/资格不足（余额为零），已停止申请 G4'
      fi
      attempt=$((attempt + 1))
      lock_account_alloc
      set +e
      OWNS_NEW_SESSION=1
      ALLOC_IN_FLIGHT=1
      export COLAB_ALLOC_TRACE=1
      call_start=$SECONDS
      recon_sec=0
      if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 ]]; then
        call_timeout="$attempt_timeout"
        if (( wall_limit > 0 && remaining < call_timeout )); then
          call_timeout="$remaining"
        fi
        log "G4 allocate attempt $attempt (timeout=${call_timeout}s)"
        ATTEMPT_TIMEOUT_USED="$call_timeout"
        : >"$ALLOC_OUT_FILE"
        COLAB_CLI_ASSIGN_RETRIES="$cli_assign_retries" \
        COLAB_CLI_RETRY_BACKOFF="$cli_retry_backoff" \
        run_with_timeout "$call_timeout" colab -a "$ACCOUNT" new -s "$SESSION" --gpu G4 >"$ALLOC_OUT_FILE" 2>&1
      else
        log "G4 allocate attempt $attempt (timeout=120s)"
        ATTEMPT_TIMEOUT_USED=120
        : >"$ALLOC_OUT_FILE"
        COLAB_CLI_ASSIGN_RETRIES="$cli_assign_retries" \
        COLAB_CLI_RETRY_BACKOFF="$cli_retry_backoff" \
        run_with_timeout 120 colab -a "$ACCOUNT" new -s "$SESSION" --gpu G4 >"$ALLOC_OUT_FILE" 2>&1
      fi
      NEW_RC=$?
      call_sec=$((SECONDS - call_start))
      unset COLAB_ALLOC_TRACE
      ALLOC_IN_FLIGHT=0
      set -e
      if [[ -s "$ALLOC_OUT_FILE" ]]; then
        if (( NEW_RC != 0 )) && (( CONSEC_503_COUNT >= 1 )) && grep -qiE 'Backend returned HTTP 503 while allocating G4' "$ALLOC_OUT_FILE" 2>/dev/null; then
          grep '^\[alloc-http\]' "$ALLOC_OUT_FILE" || true
          # First 503 prints full CLI message; subsequent consecutive 503s emit concise single-line summary.
          printf '[colab] HTTP 503 allocating G4 (%s)\n' "$(date +%H:%M:%S)"
        else
          cat "$ALLOC_OUT_FILE" || true
        fi
      fi
      ALLOC_REASON="$(last_file_reason "$ALLOC_OUT_FILE")"
      if [[ -z "$ALLOC_REASON" && $NEW_RC -eq 124 ]]; then
        ALLOC_REASON="timed out after ${ATTEMPT_TIMEOUT_USED}s"
      fi
      [[ -n "$ALLOC_REASON" ]] || ALLOC_REASON="rc=${NEW_RC}, no output"
      if (( CONSEC_503_COUNT >= 1 )) && grep -qiE 'Backend returned HTTP 503 while allocating G4' "$ALLOC_OUT_FILE" 2>/dev/null; then
        ALLOC_REASON="[colab] Backend returned HTTP 503 while allocating G4."
      fi
      ALLOC_ERR_CLASS="retryable"
      IS_ALLOC_503=0
      ALLOC_POST_ELAPSED_MS="$(extract_alloc_post_elapsed_ms "$ALLOC_OUT_FILE")"
      FAST_BEFORE=$FAST_503_STREAK
      FAST_503_STREAK=0
      if (( NEW_RC != 0 )); then
        LAST_ALLOC_REASON="$ALLOC_REASON"
        ALLOC_ERR_CLASS="$(classify_alloc_error "$(<"$ALLOC_OUT_FILE")")"
        if [[ "$ALLOC_ERR_CLASS" == "retryable" ]] && grep -qiE 'HTTP 503|503 Service Unavailable|Service Unavailable' "$ALLOC_OUT_FILE" 2>/dev/null; then
          IS_ALLOC_503=1
          CONSEC_503_COUNT=$((CONSEC_503_COUNT + 1))
          eff_wait_ms="${ALLOC_POST_ELAPSED_MS:-$((call_sec * 1000))}"
          if (( eff_wait_ms < long_503_wait_sec * 1000 )); then
            FAST_503_STREAK=$((FAST_BEFORE + 1))
          fi
        else
          CONSEC_503_COUNT=0
        fi
      fi
      if (( NEW_RC == 0 )); then
        ALLOC_UNCERTAIN=0
        RATE_LIMIT_STREAK=0
        CONSEC_503_COUNT=0
        FAST_503_STREAK=0
      elif [[ "$ALLOC_ERR_CLASS" == fatal_* ]]; then
        OWNS_NEW_SESSION=0
        ALLOC_UNCERTAIN=0
        unlock_account_alloc
        stop_on_fatal_alloc_error "$ALLOC_ERR_CLASS"
      elif (( NEW_RC == 124 || NEW_RC >= 128 )); then
        ALLOC_UNCERTAIN=1
      fi
      if [[ $NEW_RC -eq 124 && ${COLAB_MANAGED_INSTANCE:-0} != 1 ]]; then
        log "G4 allocate timed out after 120s"
        run_with_timeout 25 colab -a "$ACCOUNT" stop -s "$SESSION" >/dev/null 2>&1 || true
        OWNS_NEW_SESSION=0
        ALLOC_UNCERTAIN=0
      fi
      if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 && $NEW_RC != 0 ]]; then
        if [[ $NEW_RC -eq 124 ]]; then
          log "G4 allocate attempt $attempt timed out after ${call_timeout}s; reconciling sessions..."
        fi
        need_reconcile=1
        if (( IS_ALLOC_503 == 1 && FAST_503_STREAK < fast_503_limit && NEW_RC != 124 && NEW_RC < 128 && CONSEC_503_COUNT > 1 )) && (( (CONSEC_503_COUNT - 1) % reconcile_503_every != 0 )); then
          need_reconcile=0
        fi
        if (( need_reconcile == 0 )); then
          OWNS_NEW_SESSION=0
          ALLOC_UNCERTAIN=0
          RECON_PENDING=0
          recon_sec=0
        else
          RECON_RC=0
          recon_start=$SECONDS
          reconcile_session || RECON_RC=$?
          recon_sec=$((SECONDS - recon_start))
          case "$RECON_RC" in
            0)
              NEW_RC=0
              OWNS_NEW_SESSION=1
              ALLOC_UNCERTAIN=0
              RECON_PENDING=0
              log "G4 session $SESSION detected live after timeout/non-zero rc; proceeding"
              ;;
            1)
              if (( (IS_ALLOC_503 == 1 && FAST_503_STREAK == 0 && (CONSEC_503_COUNT == 1 || ((CONSEC_503_COUNT - 1) % reconcile_503_every) == 0)) || NEW_RC == 124 )); then
                if reconcile_delayed_allocation; then
                  NEW_RC=0
                  G4_ALLOCATED=1
                  REUSE_SESSION=1
                  OWNS_NEW_SESSION=0
                  ALLOC_UNCERTAIN=0
                  RECON_PENDING=0
                  log "reusing G4 session $ACCOUNT/$SESSION after delayed allocation reconciliation"
                  break
                else
                  delayed_rc=$?
                  if (( delayed_rc == 2 )); then
                    OWNS_NEW_SESSION=0
                    ALLOC_UNCERTAIN=0
                    unlock_account_alloc
                    log "ERROR: 账号出现其他会话，停止申请"; exit 2
                  fi
                fi
              fi
              OWNS_NEW_SESSION=0
              ALLOC_UNCERTAIN=0
              RECON_PENDING=0
              ;;
            2)
              OWNS_NEW_SESSION=0
              ALLOC_UNCERTAIN=0
              unlock_account_alloc
              log "ERROR: 账号出现其他会话，停止申请"; exit 2
              ;;
            *)
              RECON_PENDING=1
              if (( ALLOC_UNCERTAIN == 0 && G4_ALLOCATED == 0 )); then
                OWNS_NEW_SESSION=0
              fi
              log "WARNING: GPU 分配状态暂不可确认（sessions 查询失败），进入待对账重试"
              ;;
          esac
        fi
      elif [[ $NEW_RC -ne 0 && ${COLAB_MANAGED_INSTANCE:-0} != 1 ]]; then
        recon_start=$SECONDS
        listing="$(run_with_timeout 25 colab -a "$ACCOUNT" sessions 2>&1 || true)"
        recon_sec=$((SECONDS - recon_start))
        if grep -qE '^(\[colab\] )?No active sessions' <<<"$listing" || (( ALLOC_UNCERTAIN == 0 && G4_ALLOCATED == 0 )); then
          OWNS_NEW_SESSION=0
        fi
      fi
      unlock_account_alloc
      log "G4 timing attempt=$attempt new=${call_sec}s reconcile=${recon_sec}s elapsed=$((SECONDS - retry_start))s"
    fi
    if [[ $NEW_RC -eq 0 ]]; then
      G4_ALLOCATED=1
      log "G4 allocated on attempt $attempt"
      break
    fi
    if (( FAST_503_STREAK >= fast_503_limit )); then
      pause_allocation "连续 $FAST_503_STREAK 次快速返回 HTTP 503，已暂停申请，请核查 Colab 账号及资源状态"
    fi
    if [[ ${COLAB_MANAGED_INSTANCE:-0} == 1 || $attempt -lt 5 ]]; then
      if [[ "$ALLOC_ERR_CLASS" == "rate_limit" ]]; then
        if (( RATE_LIMIT_STREAK < 6 )); then RATE_LIMIT_STREAK=$((RATE_LIMIT_STREAK + 1)); fi
        low=$((30 << (RATE_LIMIT_STREAK - 1)))
        if (( low > 600 )); then low=600; fi
        high=$low
        http=429
      else
        RATE_LIMIT_STREAK=0
        read -r low high <<<"$(allocation_delay_range "$((SECONDS - retry_start))" "$FAST_503_STREAK")"
        http=0
        if (( IS_ALLOC_503 )); then http=503; fi
      fi
      delay=$((low + RANDOM % (high - low + 1)))
      if (( retry_delay > delay )); then delay=$retry_delay; fi
      retry_after="$(extract_retry_after_sec "$ALLOC_OUT_FILE")"
      if (( ${retry_after:-0} > delay )); then delay=$retry_after; fi
      next=$(( $(date +%s) + delay ))
      if (( wall_limit > 0 )); then
        remaining=$((wall_limit - (SECONDS - retry_start)))
        if (( remaining <= 0 )); then break; fi
        if (( delay >= remaining )); then delay=$remaining; next=0; fi
      fi
      if [[ "$ALLOC_ERR_CLASS" == "rate_limit" ]]; then
        log "G4 allocate rate-limited (rc=$NEW_RC, reason=${ALLOC_REASON}); backing off ${delay}s then retry"
      else
        log "G4 allocate failed (rc=$NEW_RC, reason=${ALLOC_REASON}); sleeping ${delay}s then retry"
      fi
      log "G4 retry attempt=$attempt http=$http ms=${ALLOC_POST_ELAPSED_MS:-0} range=$low-$high delay=$delay next=$next"
      sleep "$delay"
    fi
  done
  if [[ $NEW_RC -ne 0 ]]; then
    if (( G4_ALLOCATED == 0 && ALLOC_UNCERTAIN == 0 )); then
      OWNS_NEW_SESSION=0
    fi
    if (( attempt == 0 )) && [[ "$REQUESTED_REUSE_SESSION" == "1" ]]; then
      log "ERROR: COLAB_REUSE_SESSION=1 could not verify session $SESSION on $ACCOUNT"
      exit 2
    fi
    log "ERROR: could not allocate G4 after retries (${LAST_ALLOC_REASON:-capacity/entitlement}). No other-GPU fallback."
    exit 6
  fi
fi

if [[ "$MODEL_SOURCE" == "drive" || "$COLAB_MOUNT_DRIVE" == "1" ]]; then
  log "mounting Drive (cli-token first, then DriveFS, no browser)"
  MOUNT_OK=0
  if noproxy_colab_timeout 60 -a "$ACCOUNT" drivemount -s "$SESSION" --cli-token --no-fallback; then
    MOUNT_OK=1
    log "Drive mounted via --cli-token"
  else
    log "cli-token mount failed; trying stored dfs (no browser fallback)"
    if noproxy_colab_timeout 60 -a "$ACCOUNT" drivemount -s "$SESSION" --no-fallback; then
      MOUNT_OK=1
      log "Drive mounted via DriveFS credentials"
    fi
  fi
  if [[ "$MOUNT_OK" -ne 1 ]]; then
    log "ERROR: Drive mount failed. Need Drive consent / dfs_credentials for $ACCOUNT."
    exit 3
  fi
else
  log "MODEL_SOURCE=$MODEL_SOURCE — skipping Google Drive mount"
fi

if [[ "${COLAB_MOUNT_ONLY:-0}" == "1" ]]; then
  if [[ "$MODEL_SOURCE" != "drive" && "$COLAB_MOUNT_DRIVE" != "1" ]]; then
    log "MODEL_SOURCE=$MODEL_SOURCE: no Drive probe required"
    HANDOFF_OK=1
    exit 0
  fi
  log "COLAB_MOUNT_ONLY=1: Drive mounted; probing Drive model & optional caches"
  PROBE="$LOG_DIR/drive_probe_${ACCOUNT}.txt"
  MODEL_NAME="$MODEL_NAME" python3 - <<'PY' | noproxy_colab_timeout 150 -a "$ACCOUNT" exec -s "$SESSION" --timeout 120 >"$PROBE" 2>&1 || true
import os
model_repr = repr(os.environ["MODEL_NAME"])
print(f"""from pathlib import Path
root = Path('/content/drive/MyDrive')
model = {model_repr}
print('MyDrive exists', root.is_dir())
for sub in ('basalt_g4', 'basalt'):
    d = root / sub
    print(sub, 'dir', d.is_dir())
    if d.is_dir():
        try:
            print(sub, 'listing', sorted(x.name for x in d.iterdir())[:40])
        except Exception as e:
            print('list err', e)
model_hits = [str(x) for x in root.rglob(model)] if root.is_dir() else []
print('NEED_MODEL', model, 'FOUND' if model_hits else 'MISSING', model_hits[:3])
for pat in ('basalt-main-*-sm120.tar.gz', 'cloudflared-linux-amd64'):
    hits = [str(x) for x in root.rglob(pat)] if root.is_dir() else []
    print('OPT_CACHE', pat, 'FOUND' if hits else 'WILL_BUILD_OR_FETCH', hits[:3])
""")
PY
  cat "$PROBE"
  if grep -q 'NEED_MODEL .* FOUND' "$PROBE"; then
    log "drive probe OK on $ACCOUNT: required model present"
    HANDOFF_OK=1
    exit 0
  fi
  log "ERROR: drive probe failed on $ACCOUNT ($MODEL_NAME missing or unreadable)"
  exit 8
fi

log "preparing remote dirs (model_source=$MODEL_SOURCE)"
noproxy_colab_timeout 120 -a "$ACCOUNT" exec -s "$SESSION" --timeout 90 <<'PY'
from pathlib import Path
for d in ('/content/work', '/content/colab-g4-basalt', '/content/colab-g4-basalt/logs'):
    Path(d).mkdir(parents=True, exist_ok=True)
p = Path('/content/drive/MyDrive')
print('MyDrive mounted:', p.is_dir())
print('dirs ok')
PY

BOOT_NONCE="${BOOT_NONCE:-boot-$(date +%s)-$$}"
if [[ -n "$HANDOVER_FROM" ]]; then
  BOOT_NONCE="handover-$(date +%s)-$$"
  export BASALT_HANDOVER_NONCE="$BOOT_NONCE"
fi
export BOOT_NONCE BASALT_KEY PUBLIC_HOST PUBLIC_URL ALLOWED_HOSTS MODEL_SOURCE MODEL_HF_REPO MODEL_NAME MODEL_ALIAS TUNNEL_MODE
if [[ "$TUNNEL_MODE" != "cf" ]]; then
  [[ -n "${SSH_TUNNEL_HOST:-}" ]] && export SSH_TUNNEL_HOST
  [[ -n "${SSH_TUNNEL_USER:-}" ]] && export SSH_TUNNEL_USER
  [[ -n "${SSH_TUNNEL_PORT:-}" ]] && export SSH_TUNNEL_PORT
  export SSH_TUNNEL_BIND_ADDR SSH_TUNNEL_REMOTE_PORT
fi
log "building remote.env (nonce=$BOOT_NONCE tunnel_mode=$TUNNEL_MODE) and uploading boot_g4.py + tunnel credentials + .env"
WORKDIR_ENV="$ENV_FILE" REMOTE_ENV_OUT="$LOG_DIR/remote.env" python3 -B - <<'PY'
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path

re_key = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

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
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.lstrip(" \t").rstrip("\r")
        if not s or s.startswith("#"):
            continue
        if s.startswith(("export ", "export\t")):
            s = s[6:].lstrip(" \t")
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        if not re_key.match(k):
            continue
        vals[k] = parse_dotenv_val(v)

passthrough_exact = {
    "BASALT_KEY", "HF_TOKEN", "BOOT_NONCE", "TUNNEL_MODE", "AUTO_PRUNE_INACTIVE_MODELS",
    "COMFYUI_EXTRA_LORAS", "COMFYUI_IDLE_UNLOAD_SEC",
}
passthrough_prefixes = (
    "BASALT_", "LLAMA_", "COMFYUI_", "AUDIO_", "PUBLIC_", "ALLOWED_HOSTS",
    "MODEL_", "COLAB_REMOTE_", "SSH_TUNNEL_", "HF_DOWNLOAD_",
)
passthrough_exclude = {"SSH_TUNNEL_KEY_FILE", "SSH_TUNNEL_KNOWN_HOSTS_FILE"}
allow_empty_override = {"COMFYUI_EXTRA_LORAS", "COMFYUI_EXTRA_ARGS", "BASALT_EXTRA_ARGS"}
lines = []
seen = {}
for k, v in vals.items():
    if k in passthrough_exclude or not re_key.match(k):
        continue
    if k in passthrough_exact or k.startswith(passthrough_prefixes):
        if k in os.environ and (os.environ[k] != "" or k in allow_empty_override):
            v = os.environ[k]
        if "\n" in v or "\r" in v:
            print(f"ERROR: newline not allowed in env {k}", file=sys.stderr)
            sys.exit(1)
        lines.append(f"{k}={shlex.quote(v)}")
        seen[k] = v
for k, v in os.environ.items():
    if k in passthrough_exclude or not re_key.match(k):
        continue
    if k not in seen and (k in passthrough_exact or k.startswith(passthrough_prefixes)) and (v != "" or k in allow_empty_override):
        if "\n" in v or "\r" in v:
            print(f"ERROR: newline not allowed in env {k}", file=sys.stderr)
            sys.exit(1)
        lines.append(f"{k}={shlex.quote(v)}")
        seen[k] = v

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
print("remote.env ready (keys:", len(lines), ")")
PY

DEPLOY_BUNDLE_LOCAL="$LOG_DIR/.deploy_bundle_${DEPLOY_ID}.tar.gz"
BUNDLE_OUT="$DEPLOY_BUNDLE_LOCAL" \
  BUNDLE_BOOT_PY="$BOOT_PY" \
  BUNDLE_SCRIPTS_ROOT="$SCRIPTS_ROOT" \
  BUNDLE_REMOTE_ENV="$LOG_DIR/remote.env" \
  BUNDLE_TUNNEL_MODE="$TUNNEL_MODE" \
  BUNDLE_TOKEN_FILE="$TOKEN_FILE" \
  BUNDLE_SSH_KEY_FILE="$SSH_TUNNEL_KEY_FILE" \
  BUNDLE_SSH_KNOWN_HOSTS="$SSH_TUNNEL_KNOWN_HOSTS_FILE" \
  python3 -B - <<'PY'
import os
import tarfile
import tempfile
from pathlib import Path

out_path = Path(os.environ["BUNDLE_OUT"])
scripts_root = Path(os.environ["BUNDLE_SCRIPTS_ROOT"])
mode = os.environ["BUNDLE_TUNNEL_MODE"]

items: list[tuple[Path, str, int]] = [
    (Path(os.environ["BUNDLE_BOOT_PY"]), "boot_g4.py", 0o755),
    (scripts_root / "rag_gateway.py", "rag_gateway.py", 0o755),
    (scripts_root / "comfy_workflows.py", "comfy_workflows.py", 0o755),
    (scripts_root / "model_catalog.py", "model_catalog.py", 0o644),
    (scripts_root / "model_catalog.json", "model_catalog.json", 0o644),
    (Path(os.environ["BUNDLE_REMOTE_ENV"]), ".env", 0o600),
]
audio_py = scripts_root / "audio_server.py"
if audio_py.is_file():
    items.append((audio_py, "audio_server.py", 0o755))
if mode != "ssh":
    items.append((Path(os.environ["BUNDLE_TOKEN_FILE"]), "cf-tunnel.token", 0o600))
if mode != "cf":
    items.append((Path(os.environ["BUNDLE_SSH_KEY_FILE"]), "ssh-tunnel.key", 0o600))
    kh = Path(os.environ["BUNDLE_SSH_KNOWN_HOSTS"])
    if kh.is_file() and kh.stat().st_size > 0:
        items.append((kh, "ssh-tunnel.known_hosts", 0o600))

fd, tmp_name = tempfile.mkstemp(prefix=".bundle.", suffix=".tar.gz", dir=str(out_path.parent))
os.close(fd)
try:
    os.chmod(tmp_name, 0o600)
    with tarfile.open(tmp_name, "w:gz") as tf:
        for src, arcname, perm in items:
            ti = tf.gettarinfo(str(src), arcname=arcname)
            ti.mode = perm
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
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
print(f"deploy bundle ready ({len(items)} files, {out_path.stat().st_size} bytes)")
PY

upload_ok=0
for u_try in 1 2; do
  if noproxy_colab_timeout 90 -a "$ACCOUNT" upload -s "$SESSION" "$DEPLOY_BUNDLE_LOCAL" /content/work/.deploy_bundle.tar.gz; then
    upload_ok=1
    break
  fi
  if (( u_try < 2 )); then
    log "WARNING: deploy bundle upload failed (try $u_try/2); retrying in 2s..."
    sleep 2
  fi
done
rm -f "$DEPLOY_BUNDLE_LOCAL" 2>/dev/null || true
DEPLOY_BUNDLE_LOCAL=""
if (( upload_ok != 1 )); then
  log "ERROR: failed to upload deploy bundle to $ACCOUNT/$SESSION"
  exit 1
fi

log "extracting deploy bundle, configuring remote permissions, launcher, and starting boot_g4.py"
BOOT_SUPERSEDE_VAL="${BOOT_SUPERSEDE:-${COLAB_MANAGED_INSTANCE:-0}}"
{
  printf 'SUPERSEDE = %s\n' "$([[ "$BOOT_SUPERSEDE_VAL" == "1" ]] && echo True || echo False)"
  cat <<'PY'
import fcntl
import os
import shutil
import signal
import subprocess
import tarfile
import tempfile
import textwrap
import time
from pathlib import Path

bundle_path = Path('/content/work/.deploy_bundle.tar.gz')
deploy_dir = Path('/content/colab-g4-basalt')
work_dir = Path('/content/work')
deploy_dir.mkdir(parents=True, exist_ok=True)
work_dir.mkdir(parents=True, exist_ok=True)
if not bundle_path.is_file():
    raise RuntimeError(f'deploy bundle missing on remote: {bundle_path}')

stage_dir = Path(tempfile.mkdtemp(prefix='.deploy_stage_', dir=str(work_dir)))
try:
    with tarfile.open(bundle_path, 'r:gz') as tf:
        members = tf.getmembers()
        for m in members:
            if not m.isfile():
                raise RuntimeError(f'unexpected non-file tar member: {m.name}')
            if '/' in m.name or '\\' in m.name or m.name in ('', '.', '..'):
                raise RuntimeError(f'unsafe tar member path: {m.name}')
        tf.extractall(path=stage_dir)
    secret_files = {'cf-tunnel.token', 'ssh-tunnel.key', 'ssh-tunnel.known_hosts'}
    for f in stage_dir.iterdir():
        if not f.is_file():
            continue
        dst = deploy_dir / f.name
        tmp_dst = deploy_dir / f'.{f.name}.tmp.{os.getpid()}'
        shutil.copy2(f, tmp_dst)
        os.chmod(tmp_dst, 0o600 if (f.name == '.env' or f.name in secret_files) else 0o755)
        os.replace(tmp_dst, dst)
        if f.name in secret_files:
            wdst = work_dir / f.name
            wtmp = work_dir / f'.{f.name}.tmp.{os.getpid()}'
            shutil.copy2(f, wtmp)
            os.chmod(wtmp, 0o600)
            os.replace(wtmp, wdst)
finally:
    shutil.rmtree(stage_dir, ignore_errors=True)
    bundle_path.unlink(missing_ok=True)

for p in (
    Path('/content/work/cf-tunnel.token'),
    Path('/content/colab-g4-basalt/cf-tunnel.token'),
    Path('/content/work/ssh-tunnel.key'),
    Path('/content/colab-g4-basalt/ssh-tunnel.key'),
    Path('/content/work/ssh-tunnel.known_hosts'),
    Path('/content/colab-g4-basalt/ssh-tunnel.known_hosts'),
    Path('/content/colab-g4-basalt/.env'),
):
    if p.exists():
        p.chmod(0o600)

launcher = Path('/content/colab-g4-basalt/run_boot.sh')
launcher.write_text(textwrap.dedent('''\
#!/bin/bash
set -euo pipefail
set -a
# shellcheck disable=SC1091
source /content/colab-g4-basalt/.env
set +a
mkdir -p /content/work /content/colab-g4-basalt/logs
chmod 600 /content/colab-g4-basalt/.env /content/work/cf-tunnel.token /content/work/ssh-tunnel.key /content/work/ssh-tunnel.known_hosts 2>/dev/null || true
chmod 755 /content/colab-g4-basalt/rag_gateway.py /content/colab-g4-basalt/comfy_workflows.py /content/colab-g4-basalt/audio_server.py 2>/dev/null || true
exec python3 -u /content/colab-g4-basalt/boot_g4.py \
  >>/content/colab-g4-basalt/logs/boot_g4.log 2>&1
'''), encoding='utf-8')
launcher.chmod(0o755)

def _collect_descendants(root_pid):
    seen, queue, order = set(), [root_pid], []
    while queue:
        pid = queue.pop(0)
        if pid in seen or pid <= 1:
            continue
        seen.add(pid)
        order.append(pid)
        tdir = Path(f'/proc/{pid}/task')
        if tdir.is_dir():
            for cf in tdir.glob('*/children'):
                try:
                    for tok in cf.read_text(errors='ignore').split():
                        if tok.isdigit() and int(tok) not in seen:
                            queue.append(int(tok))
                except OSError:
                    pass
    return order

def _try_supersede_boot_lock(lock_path, log_path):
    pids = []
    for p in (lock_path, Path('/content/colab-g4-basalt/logs/boot_g4.pid')):
        try:
            raw = p.read_text(encoding='utf-8').strip()
            if raw.isdigit() and int(raw) not in pids:
                pids.append(int(raw))
        except OSError:
            pass
    log_age = (time.time() - log_path.stat().st_mtime) if log_path.is_file() else 999999
    if not SUPERSEDE and log_age < 600:
        return False
    killed_any = False
    my_pid = os.getpid()
    my_pgid = os.getpgid(0)
    for pid in pids:
        if pid == my_pid:
            continue
        try:
            cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().decode('utf-8', errors='ignore')
        except OSError:
            continue
        if 'boot_g4.py' not in cmdline:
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
        print(f'superseding stale boot_g4.py pid={pid} (tree={len(tree)}, log_idle={int(log_age)}s)')
        # Signal parent before descendants so retry loops cannot spawn fresh sessions mid-teardown.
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
        killed_any = True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if not any(Path(f'/proc/{tpid}').exists() for tpid in tree):
                break
            time.sleep(0.2)
        tree2 = _collect_descendants(pid)
        for tpid in tree2:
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
    return killed_any

lock_path = Path('/content/work/.boot_g4.lock')
log_path = Path('/content/colab-g4-basalt/logs/boot_g4.log')
lock_path.parent.mkdir(parents=True, exist_ok=True)
lf = open(lock_path, 'a+', encoding='utf-8')
try:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    lf.close()
except BlockingIOError:
    if _try_supersede_boot_lock(lock_path, log_path):
        acquired = False
        for _ in range(25):
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                acquired = True
                break
            except BlockingIOError:
                time.sleep(0.2)
        lf.close()
        if not acquired:
            print('BOOT_ALREADY_RUNNING (lock still held after supersede)')
            raise SystemExit(75)
    else:
        lf.close()
        print('BOOT_ALREADY_RUNNING (lock held)')
        raise SystemExit(75)

log = log_path
log.parent.mkdir(parents=True, exist_ok=True)
log.write_text('', encoding='utf-8')
with open(log, 'ab', buffering=0) as log_fh:
    proc = subprocess.Popen(
        ['bash', str(launcher)],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
Path('/content/colab-g4-basalt/logs/boot_g4.pid').write_text(str(proc.pid), encoding='utf-8')
time.sleep(1)
print('boot pid', proc.pid, 'alive', proc.poll() is None)
PY
} | noproxy_colab_timeout 90 -a "$ACCOUNT" exec -s "$SESSION" --timeout 60

log "phase 1: waiting for remote .boot_ready (nonce=${BOOT_NONCE})..."
BOOT_OK=0
DEADLINE=$((SECONDS + 2700))
BOOT_SEEN_FILE="$LOG_DIR/boot_seen.txt"
BOOT_SNAPSHOT_FILE="$LOG_DIR/boot_tail_snapshot.txt"
SESSION_GONE_STREAK=0
rm -f "$BOOT_SEEN_FILE" "$BOOT_SNAPSHOT_FILE"
while (( SECONDS < DEADLINE )); do
  set +e
  noproxy_colab_timeout 60 -a "$ACCOUNT" exec -s "$SESSION" --timeout 45 <<'PY' >"$LOG_DIR/boot_tail.txt" 2>&1
import json, os
from pathlib import Path

p = Path('/content/colab-g4-basalt/logs/boot_g4.log')
if p.exists():
    lines = p.read_text(errors='replace').splitlines()
    print('--- boot_g4.log tail ---')
    print('\n'.join(lines[-40:]))
else:
    print('log missing')

fuse = Path('/content/work/.hardware_fuse_failed')
if fuse.is_file():
    print('HARDWARE_FUSE_MARKER', fuse.read_text(errors='replace').strip()[:200])

pidp = Path('/content/colab-g4-basalt/logs/boot_g4.pid')
if pidp.exists():
    pid = int(pidp.read_text().strip() or '0')
    try:
        os.kill(pid, 0)
        print('boot_pid_alive', pid)
    except OSError:
        print('boot_pid_dead', pid)

stage = Path('/content/work/.handover_ready')
if stage.is_file():
    print('STAGED_NONCE', stage.read_text().strip())
rp = Path('/content/work/.boot_ready')
if rp.is_file():
    try:
        d = json.loads(rp.read_text(encoding='utf-8'))
        print('BOOT_READY_NONCE', d.get('nonce', ''))
    except Exception as exc:
        print('BOOT_READY_PARSE_ERR', exc)
PY
  tail_rc=$?
  set -e
  if (( tail_rc != 0 )); then
    log "boot_tail probe returned rc=${tail_rc}; checking session liveness"
    if grep -qiE '(appears to be lost|not found|404|401)' "$LOG_DIR/boot_tail.txt"; then
      probe_sess=""
      if probe_sess="$(sessions_query 2 3)"; then
        case "$(classify_sessions_listing "$probe_sess")" in
          none|other)
            SESSION_GONE_STREAK=$((SESSION_GONE_STREAK + 1))
            log "WARNING: remote session $ACCOUNT/$SESSION absent in sessions listing (streak=${SESSION_GONE_STREAK}/2)"
            if (( SESSION_GONE_STREAK >= 2 )); then
              G4_ALLOCATED=0
              OWNS_NEW_SESSION=0
              log "ERROR: Colab session $ACCOUNT/$SESSION disappeared during boot — aborting instead of waiting 45m"
              exit 4
            fi
            ;;
          ours)
            SESSION_GONE_STREAK=0
            ;;
        esac
      fi
    fi
  else
    SESSION_GONE_STREAK=0
  fi
  tail -n 45 "$LOG_DIR/boot_tail.txt" >"$BOOT_SNAPSHOT_FILE" || true
  if [[ -f "$BOOT_SEEN_FILE" ]]; then
    awk 'NR==FNR { seen[$0]=1; next } !($0 in seen)' "$BOOT_SEEN_FILE" "$BOOT_SNAPSHOT_FILE" || true
  else
    cat "$BOOT_SNAPSHOT_FILE" || true
  fi
  cp "$BOOT_SNAPSHOT_FILE" "$BOOT_SEEN_FILE" 2>/dev/null || true

  if grep -Eq '(^\[boot_g4\] HARDWARE FUSE|^HARDWARE_FUSE_MARKER )' "$LOG_DIR/boot_tail.txt"; then
    HARDWARE_FUSE_FAILED=1
  fi
  if grep -Eq '(^\[boot_g4\] (HARDWARE FUSE|MISSING |FATAL:|(basalt-server|rag-gateway|llama-embed|llama-rerank|comfyui|audio-server) tmux exited early)|^HARDWARE_FUSE_MARKER )' "$LOG_DIR/boot_tail.txt"; then
    tail -n 45 "$LOG_DIR/boot_tail.txt" || true
    log "ERROR: boot reported fatal — aborting"
    exit 4
  fi

  if [[ -n "$HANDOVER_FROM" && "$RESTORE_TUNNEL" == 0 ]] && grep -Fxq "STAGED_NONCE ${BOOT_NONCE}" "$LOG_DIR/boot_tail.txt"; then
    previous_tunnel pause
    RESTORE_TUNNEL=1
    printf '%s' "$BOOT_NONCE" >"$LOG_DIR/handover_activate"
    noproxy_colab_timeout 60 -a "$ACCOUNT" upload -s "$SESSION" "$LOG_DIR/handover_activate" /content/work/.handover_activate
  fi
  if grep -Fxq "BOOT_READY_NONCE ${BOOT_NONCE}" "$LOG_DIR/boot_tail.txt"; then
    log "remote .boot_ready verified for nonce=${BOOT_NONCE}"
    BOOT_OK=1
    break
  fi
  if grep -Eq '^boot_pid_dead ' "$LOG_DIR/boot_tail.txt"; then
    log "ERROR: remote boot_g4.py exited before writing .boot_ready"
    exit 4
  fi
  sleep 15
done

if [[ "$BOOT_OK" -ne 1 ]]; then
  log "ERROR: timed out waiting for remote .boot_ready (nonce=${BOOT_NONCE})"
  exit 5
fi

log "phase 2: verifying endpoint (mode=${TUNNEL_MODE} endpoint=${ENDPOINT_URL}/v1/models)..."
READY=0
AUTH_HEADER="Authorization: Bearer ${BASALT_KEY}"
EDGE_DEADLINE=$((SECONDS + 120))
while (( SECONDS < EDGE_DEADLINE )); do
  if curl_endpoint -fsS -H "$AUTH_HEADER" --connect-timeout 10 --max-time 30 \
      "${ENDPOINT_URL}/v1/models" -o "$LOG_DIR/models.json"; then
    log "ENDPOINT ${ENDPOINT_URL}/v1/models OK (mode=${TUNNEL_MODE})"
    MODELS_JSON="$LOG_DIR/models.json" EXPECTED_ALIAS="$MODEL_ALIAS" \
      EXPECTED_EMBED="${LLAMA_EMBED_ALIAS:-qwen3-embed}" \
      EXPECTED_RERANK="${LLAMA_RERANK_ALIAS:-qwen3-rerank}" \
      RAG_ENABLED="${LLAMA_RAG_ENABLED:-1}" python3 - <<'PY'
import json, os
from pathlib import Path
d = json.loads(Path(os.environ["MODELS_JSON"]).read_text())
ids = [m.get("id") for m in d.get("data", [])]
print("models:", ids)
exp = os.environ["EXPECTED_ALIAS"]
assert exp in ids, f"expected alias {exp!r} in {ids!r}"
if os.environ.get("RAG_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off"):
    for rag_alias in (os.environ["EXPECTED_EMBED"], os.environ["EXPECTED_RERANK"]):
        assert rag_alias in ids, f"expected RAG alias {rag_alias!r} in {ids!r}"
PY
    READY=1
    break
  fi
  log "waiting for tunnel readiness (${TUNNEL_MODE}: ${ENDPOINT_URL}); sleeping 5s"
  sleep 5
done

if [[ "$READY" -ne 1 ]]; then
  log "ERROR: timed out waiting for endpoint ${ENDPOINT_URL}/v1/models after .boot_ready (mode=${TUNNEL_MODE})"
  exit 5
fi

if [[ "$TUNNEL_MODE" == both ]]; then
  verify_ssh_ok=0
  for _ in $(seq 1 12); do
    if COLAB_WORKDIR="$WORKDIR" "$SCRIPTS_ROOT/ctl_g4.sh" verify-ssh; then
      verify_ssh_ok=1
      break
    fi
    log "waiting for SSH side-tunnel readiness (both mode); sleeping 5s"
    sleep 5
  done
  if [[ "$verify_ssh_ok" -ne 1 ]]; then
    log "ERROR: verify-ssh failed in TUNNEL_MODE=both"
    exit 9
  fi
fi

if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  smoke_http_code() {
    local expected="$1" out_file="$2"
    shift 2
    local code="" try
    for try in 1 2; do
      code="$(curl_endpoint -s -o "$out_file" -w '%{http_code}' "$@" || true)"
      if [[ "$code" == "$expected" ]]; then
        printf '%s' "$code"
        return 0
      fi
      if (( try < 2 )); then
        sleep 3
      fi
    done
    printf '%s' "$code"
    return 0
  }

  log "running end-to-end auth & protocol smoke checks (mode=${TUNNEL_MODE} endpoint=${ENDPOINT_URL})"
  c_unauth="$(smoke_http_code 401 /dev/null --connect-timeout 10 --max-time 20 "${ENDPOINT_URL}/v1/models")"
  c_bad="$(smoke_http_code 401 /dev/null --connect-timeout 10 --max-time 20 -H 'Authorization: Bearer invalid-probe-key' "${ENDPOINT_URL}/v1/models")"
  log "auth gate check: unauth=$c_unauth wrong_key=$c_bad (expected 401/401)"
  if [[ "$c_unauth" != "401" || "$c_bad" != "401" ]]; then
    log "ERROR: auth gate check failed (unauth=$c_unauth wrong_key=$c_bad)"
    exit 9
  fi

  oai_req="$(MODEL_ALIAS="$MODEL_ALIAS" python3 -c 'import json,os; print(json.dumps({"model":os.environ["MODEL_ALIAS"],"messages":[{"role":"user","content":"Reply with OK only."}],"temperature":1.0,"top_p":0.95,"top_k":20,"max_tokens":256}))')"
  oai_tmp="$LOG_DIR/smoke_openai.json"
  c_oai="$(smoke_http_code 200 "$oai_tmp" --connect-timeout 15 --max-time 60 \
    "${ENDPOINT_URL}/v1/chat/completions" \
    -H "$AUTH_HEADER" -H "Content-Type: application/json" \
    -d "$oai_req")"
  log "OpenAI /v1/chat/completions status=$c_oai"
  if [[ "$c_oai" != "200" ]]; then
    log "ERROR: OpenAI smoke failed: $(head -c 300 "$oai_tmp" 2>/dev/null || true)"
    exit 9
  fi
  python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" openai "$LOG_DIR/smoke_openai.json" || exit 9

  ant_req="$(MODEL_ALIAS="$MODEL_ALIAS" python3 -c 'import json,os; print(json.dumps({"model":os.environ["MODEL_ALIAS"],"max_tokens":256,"messages":[{"role":"user","content":"Reply with OK only."}]}))')"
  ant_tmp="$LOG_DIR/smoke_anthropic.json"
  c_ant="$(smoke_http_code 200 "$ant_tmp" --connect-timeout 15 --max-time 60 \
    "${ENDPOINT_URL}/v1/messages" \
    -H "x-api-key: ${BASALT_KEY}" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" \
    -d "$ant_req")"
  log "Anthropic /v1/messages status=$c_ant"
  if [[ "$c_ant" != "200" ]]; then
    log "ERROR: Anthropic smoke failed: $(head -c 300 "$ant_tmp" 2>/dev/null || true)"
    exit 9
  fi
  python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" anthropic "$LOG_DIR/smoke_anthropic.json" || exit 9

  c_health="$(smoke_http_code 200 "$LOG_DIR/smoke_health.json" --connect-timeout 10 --max-time 20 "${ENDPOINT_URL}/health")"
  log "Health /health status=$c_health"
  [[ "$c_health" == 200 ]] || { log "ERROR: health check returned HTTP $c_health"; exit 9; }

  rag_smoke=0
  case "$(printf '%s' "${LLAMA_RAG_ENABLED:-1}" | tr '[:upper:]' '[:lower:]')" in
    0|false|no|off) ;;
    *) rag_smoke=1 ;;
  esac
  if [[ "$rag_smoke" == "1" ]]; then
    c_emb_unauth="$(smoke_http_code 401 /dev/null --connect-timeout 10 --max-time 20 -X POST "${ENDPOINT_URL}/v1/embeddings" -H "Content-Type: application/json" -d '{}')"
    log "RAG auth gate /v1/embeddings unauth=$c_emb_unauth (expected 401)"
    [[ "$c_emb_unauth" == "401" ]] || { log "ERROR: /v1/embeddings expected HTTP 401 without key, got $c_emb_unauth"; exit 9; }

    emb_req="$(EMBED_ALIAS="${LLAMA_EMBED_ALIAS:-qwen3-embed}" python3 -c 'import json,os; print(json.dumps({"model":os.environ["EMBED_ALIAS"],"input":"employment termination notice period"}))')"
    emb_tmp="$LOG_DIR/smoke_embeddings.json"
    c_emb="$(smoke_http_code 200 "$emb_tmp" --connect-timeout 15 --max-time 60 \
      "${ENDPOINT_URL}/v1/embeddings" \
      -H "$AUTH_HEADER" -H "Content-Type: application/json" \
      -d "$emb_req")"
    log "RAG /v1/embeddings status=$c_emb"
    if [[ "$c_emb" != "200" ]]; then
      log "ERROR: /v1/embeddings smoke failed: $(head -c 300 "$emb_tmp" 2>/dev/null || true)"
      exit 9
    fi
    python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" embeddings "$emb_tmp" || exit 9

    c_rr_unauth="$(smoke_http_code 401 /dev/null --connect-timeout 10 --max-time 20 -X POST "${ENDPOINT_URL}/v1/rerank" -H "Content-Type: application/json" -d '{}')"
    log "RAG auth gate /v1/rerank unauth=$c_rr_unauth (expected 401)"
    [[ "$c_rr_unauth" == "401" ]] || { log "ERROR: /v1/rerank expected HTTP 401 without key, got $c_rr_unauth"; exit 9; }

    rr_req="$(RERANK_ALIAS="${LLAMA_RERANK_ALIAS:-qwen3-rerank}" python3 -c 'import json,os; print(json.dumps({"model":os.environ["RERANK_ALIAS"],"query":"employment termination notice period","documents":["The Labour Code requires 30 calendar days written notice.","Banana smoothie recipes for hot summer afternoons."]}))')"
    rr_tmp="$LOG_DIR/smoke_rerank.json"
    c_rr="$(smoke_http_code 200 "$rr_tmp" --connect-timeout 15 --max-time 60 \
      "${ENDPOINT_URL}/v1/rerank" \
      -H "$AUTH_HEADER" -H "Content-Type: application/json" \
      -d "$rr_req")"
    log "RAG /v1/rerank status=$c_rr"
    if [[ "$c_rr" != "200" ]]; then
      log "ERROR: /v1/rerank smoke failed: $(head -c 300 "$rr_tmp" 2>/dev/null || true)"
      exit 9
    fi
    python3 -B "$SCRIPTS_ROOT/check_smoke_reply.py" rerank "$rr_tmp" || exit 9
  fi

  comfy_smoke=0
  case "$(printf '%s' "${COMFYUI_ENABLED:-0}" | tr '[:upper:]' '[:lower:]')" in
    1|true|yes|on) comfy_smoke=1 ;;
  esac
  if [[ "$comfy_smoke" == "1" ]]; then
    comfy_auth_key="${COMFYUI_KEY:-$BASALT_KEY}"
    c_comfy_unauth="$(smoke_http_code 401 /dev/null --connect-timeout 10 --max-time 20 "${ENDPOINT_URL}/system_stats")"
    log "ComfyUI auth gate /system_stats unauth=$c_comfy_unauth (expected 401)"
    [[ "$c_comfy_unauth" == "401" ]] || { log "ERROR: /system_stats expected HTTP 401 without key, got $c_comfy_unauth"; exit 9; }

    comfy_tmp="$LOG_DIR/smoke_comfyui.json"
    c_comfy="$(smoke_http_code 200 "$comfy_tmp" --connect-timeout 15 --max-time 30 \
      "${ENDPOINT_URL}/system_stats" \
      -H "Authorization: Bearer ${comfy_auth_key}")"
    log "ComfyUI /system_stats status=$c_comfy"
    if [[ "$c_comfy" != "200" ]]; then
      log "ERROR: ComfyUI /system_stats smoke failed: $(head -c 300 "$comfy_tmp" 2>/dev/null || true)"
      exit 9
    fi
    COMFY_TMP="$comfy_tmp" python3 -B - <<'PY'
import json, os
from pathlib import Path
d = json.loads(Path(os.environ["COMFY_TMP"]).read_text(encoding="utf-8"))
assert isinstance(d, dict) and ("system" in d or "devices" in d), f"unexpected ComfyUI stats: {list(d.keys())}"
print("comfyui system_stats OK:", d.get("system", {}).get("comfyui_version", "ok"))
PY
  fi
fi

rm -f "$LOG_DIR/manual_stop" "$LOG_DIR/keep_g4_deadline" "$LOG_DIR/allocation_paused"
ONLINE_STATE_OUT="$LOG_DIR/online_state.json" \
  ONLINE_ACCOUNT="$ACCOUNT" \
  ONLINE_SESSION="$SESSION" \
  ONLINE_DEPLOY_ID="$DEPLOY_ID" \
  ONLINE_BOOT_NONCE="$BOOT_NONCE" \
  python3 -B - <<'PY' || true
import json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path

out = Path(os.environ["ONLINE_STATE_OUT"])
payload = {
    "version": 1,
    "account": os.environ["ONLINE_ACCOUNT"],
    "session": os.environ["ONLINE_SESSION"],
    "deploy_id": os.environ["ONLINE_DEPLOY_ID"],
    "boot_nonce": os.environ["ONLINE_BOOT_NONCE"],
    "handoff_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
fd, tmp = tempfile.mkstemp(prefix=".online_state.", dir=str(out.parent))
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.write("\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, out)
except Exception:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
PY
log "deploy success — decoupled tmux services active on $ACCOUNT/$SESSION"
HANDOFF_OK=1
trap '' INT TERM

KA="$KA_DIR/start-keepalive-g4.sh"
if [[ "${COLAB_SKIP_DAEMON_KEEPALIVE:-0}" == "1" ]]; then
  log "skipping box-side keepalive daemon (managed by caller)"
elif [[ -x "$KA" ]]; then
  log "ensuring 3-layer box-side keepalive for $ACCOUNT/$SESSION"
  set +e
  if (( ALLOC_LOCK_FD_OPEN == 1 )); then
    KA_OUT="$(COLAB_WORKDIR="$WORKDIR" "$KA" "$ACCOUNT" "$SESSION" 7>&- 8>&- 2>&1)"
  else
    KA_OUT="$(COLAB_WORKDIR="$WORKDIR" "$KA" "$ACCOUNT" "$SESSION" 7>&- 2>&1)"
  fi
  KA_RC=$?
  set -e
  while IFS= read -r l; do log "keepalive: $l"; done <<<"$KA_OUT"
  if [[ "$KA_RC" -ne 0 ]]; then
    log "WARNING: keepalive launcher exited with rc=$KA_RC (check $LOG_DIR/keepalive-${ACCOUNT}-${SESSION}.log)"
  fi
else
  log "WARNING: keepalive launcher missing: $KA"
fi

run_with_timeout 25 colab -a "$ACCOUNT" sessions || true
run_with_timeout 25 colab -a "$ACCOUNT" usage || true
exit 0
