#!/usr/bin/env bash
# Idempotently (re)start the box-side 3-layer G4 keepalive for one winning account.
# Usage: start-keepalive-g4.sh <account> [session]
# Compatible with both Linux and macOS (uses `ps -p` instead of `/proc`).
set -u

ACCOUNT="${1:?usage: start-keepalive-g4.sh <account> [session]}"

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

SESSION="${2:-${COLAB_SESSION:-g4_unbound}}"
PEERS="${COLAB_KEEPALIVE_PEERS:-$ACCOUNT}"

RUN_DIR="$WORKDIR/logs"
DAEMON="$SCRIPT_DIR/box-keepalive-g4.sh"
mkdir -p "$RUN_DIR"

TAG="keepalive-${ACCOUNT}-${SESSION}"
DAEMON_BOOT_LOG="$RUN_DIR/${TAG}.boot.log"

running_pid() {
  local acc="$1"
  local f="$RUN_DIR/keepalive-${acc}-${SESSION}.pid"
  local p cmdline
  [[ -f "$f" ]] || return 1
  p="$(tr -d '[:space:]' < "$f" 2>/dev/null || true)"
  [[ -n "$p" ]] || return 1
  kill -0 "$p" 2>/dev/null || return 1
  cmdline="$(ps -p "$p" -o command= 2>/dev/null || true)"
  [[ "$cmdline" == *"box-keepalive-g4.sh"* ]] || return 1
  printf '%s\n' "$p"
}

if [[ "${COLAB_KILL_PEER_KEEPALIVES:-0}" == "1" ]]; then
  for other in $PEERS; do
    [[ "$other" == "$ACCOUNT" ]] && continue
    if p="$(running_pid "$other")"; then
      echo "stopping keepalive for $other (pid $p)"
      kill -TERM "$p" 2>/dev/null || true
    fi
  done
fi

if p="$(running_pid "$ACCOUNT")"; then
  echo "keepalive already running for $ACCOUNT/$SESSION pid=$p"
  exit 0
fi

if command -v setsid >/dev/null 2>&1; then
  COLAB_WORKDIR="$WORKDIR" COLAB_KEEPALIVE_ACCOUNT="$ACCOUNT" COLAB_KEEPALIVE_SESSION="$SESSION" \
    setsid nohup "$DAEMON" >"$DAEMON_BOOT_LOG" 2>&1 < /dev/null &
else
  COLAB_WORKDIR="$WORKDIR" COLAB_KEEPALIVE_ACCOUNT="$ACCOUNT" COLAB_KEEPALIVE_SESSION="$SESSION" \
    nohup "$DAEMON" >"$DAEMON_BOOT_LOG" 2>&1 < /dev/null &
fi

sleep 2
if p="$(running_pid "$ACCOUNT")"; then
  echo "keepalive started for $ACCOUNT/$SESSION pid=$p"
else
  echo "WARNING: keepalive for $ACCOUNT/$SESSION did not start (check $DAEMON_BOOT_LOG and $RUN_DIR/${TAG}.log)" >&2
  exit 1
fi
