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

if [[ -f "$SCRIPT_DIR/_common.sh" ]]; then
  # shellcheck source=_common.sh
  source "$SCRIPT_DIR/_common.sh"
elif [[ -f "$PARENT_DIR/_common.sh" ]]; then
  # shellcheck source=_common.sh
  source "$PARENT_DIR/_common.sh"
fi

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
