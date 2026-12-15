#!/usr/bin/env bash
# Optional helper: keep a local SOCKS5 proxy alive via SSH -D for proxy-gated allocation.
# Required environment / .env: US_SOCKS_SSH_TARGET, US_SOCKS_SSH_KEY
# Optional: US_SOCKS_PORT (default 18082), COLAB_WORKDIR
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

PORT="${US_SOCKS_PORT:-18082}"
if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "ERROR: invalid US_SOCKS_PORT='$PORT' (expected 1..65535)" >&2
  exit 2
fi
: "${US_SOCKS_SSH_TARGET:?US_SOCKS_SSH_TARGET must be set in environment or $WORKDIR/.env (e.g. user@proxy-host)}"
: "${US_SOCKS_SSH_KEY:?US_SOCKS_SSH_KEY must be set in environment or $WORKDIR/.env (path to SSH private key)}"
SSH_TARGET="$US_SOCKS_SSH_TARGET"
SSH_KEY="$US_SOCKS_SSH_KEY"

LOG_DIR="$WORKDIR/logs"
PIDFILE="$LOG_DIR/us-socks.pid"
LOG="$LOG_DIR/us-socks.log"
LOCK_DIR="$LOG_DIR/us-socks-${PORT}.lockdir"
LOCK_OWNED=0
mkdir -p "$HOME/.ssh/sockets" "$LOG_DIR"

acquire_socks_lock() {
  if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    local old_pid="" old_cmd=""
    [[ -f "$LOCK_DIR/pid" ]] && old_pid="$(cat "$LOCK_DIR/pid" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
      old_cmd="$(ps -p "$old_pid" -o command= 2>/dev/null || true)"
      if [[ "$old_cmd" == *"ensure_us_socks.sh"* ]]; then
        echo "Another ensure_us_socks.sh (pid=$old_pid) holds $LOCK_DIR" >&2
        exit 75
      fi
    fi
    rm -rf "$LOCK_DIR"
    mkdir "$LOCK_DIR" 2>/dev/null || {
      echo "Failed to acquire $LOCK_DIR" >&2
      exit 75
    }
  fi
  echo $$ > "$LOCK_DIR/pid"
  LOCK_OWNED=1
}

# shellcheck disable=SC2329
release_socks_lock() {
  if (( LOCK_OWNED == 1 )) && [[ -d "$LOCK_DIR" ]]; then
    rm -rf "$LOCK_DIR" 2>/dev/null || true
    LOCK_OWNED=0
  fi
}

alive() {
  if command -v ss >/dev/null 2>&1; then
    ss -lnt 2>/dev/null | grep -qE "127\.0\.0\.1:${PORT}([[:space:]]|$)" && return 0
  fi
  if command -v lsof >/dev/null 2>&1; then
    lsof -iTCP:"${PORT}" -sTCP:LISTEN -nP >/dev/null 2>&1 && return 0
  fi
  python3 -B -c 'import socket, sys
try:
    s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), 1.0)
    s.close()
    sys.exit(0)
except OSError:
    sys.exit(1)' "$PORT" >/dev/null 2>&1
}

acquire_socks_lock
trap release_socks_lock EXIT

if alive; then
  exit 0
fi

if [[ -f "$PIDFILE" ]]; then
  old_pid="$(tr -d '[:space:]' < "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
    for _ in 1 2 3 4 5; do
      sleep 1
      alive && exit 0
    done
    old_cmd="$(ps -p "$old_pid" -o command= 2>/dev/null || true)"
    if [[ "$old_cmd" == *"$SSH_TARGET"* || ( "$old_cmd" == *"ssh"* && "$old_cmd" == *"${PORT}"* ) ]]; then
      echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') stopping unhealthy ssh socks pid=$old_pid" >> "$LOG"
      kill -TERM "$old_pid" 2>/dev/null || true
      sleep 1
      kill -KILL "$old_pid" 2>/dev/null || true
    fi
  fi
fi

if [[ ! -f "$SSH_KEY" ]]; then
  echo "SSH key missing for SOCKS helper: $SSH_KEY" >&2
  exit 1
fi

# shellcheck disable=SC2016
nohup bash -c '
  ssh_key="$1"
  port="$2"
  ssh_target="$3"
  while true; do
    ssh -i "$ssh_key" -o IdentitiesOnly=yes -o BatchMode=yes \
      -o StrictHostKeyChecking="${US_SOCKS_STRICT_HOST_KEY:-accept-new}" \
      -o ControlMaster=no -o ControlPath=none -o ControlPersist=no \
      -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
      -o ConnectTimeout=10 -N -D "127.0.0.1:${port}" -- "$ssh_target"
    printf "%s ssh socks exited rc=%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$?"
    sleep 3
  done
' _ "$SSH_KEY" "$PORT" "$SSH_TARGET" >>"$LOG" 2>&1 < /dev/null &
echo $! >"$PIDFILE"

for _ in $(seq 1 15); do
  if alive; then
    exit 0
  fi
  sleep 1
done
echo "SOCKS5 on 127.0.0.1:${PORT} did not come up" >&2
exit 1
