#!/usr/bin/env bash
# Shared shell helpers for Colab G4 orchestrator, control, stop, and keepalive scripts.
# Sourced by start_g4.sh, ctl_g4.sh, stop_g4.sh, box-keepalive-g4.sh, start-keepalive-g4.sh.

# Delay bounds in seconds after a failed allocation, based on total wait and
# consecutive fast 503s. Callers also honor configured and server-side minima.
allocation_delay_range() {
  local elapsed="$1" fast="$2" low high
  if   (( elapsed < 300 ));   then low=5;   high=10
  elif (( elapsed < 900 ));   then low=15;  high=30
  elif (( elapsed < 1800 ));  then low=30;  high=60
  elif (( elapsed < 3600 ));  then low=60;  high=120
  elif (( elapsed < 10800 )); then low=120; high=300
  else                             low=300; high=600
  fi
  if (( fast > 0 )); then
    local fast_min=$((30 << (fast - 1)))
    if (( fast_min > low )); then low=$fast_min; high=$((2 * low)); fi
  fi
  printf '%d %d\n' "$low" "$high"
}

# Parse the right-hand side of a KEY=VALUE line from a .env file into $REPLY.
# Supports single quotes, double quotes with \" \\ \$ \` escapes, unquoted \x escapes,
# and inline '#' comments after whitespace or closed quotes.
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

# The helper imports the already-installed CLI and uses its normal -a context.
# No package install, token copying, or network dependency on uv at boot.
g4_allocator() {
  local py
  py="$(colab_python_bin)" || return 21
  run_with_timeout "$1" uv run --no-project --offline --python "$py" python -B \
    "$SCRIPT_DIR/colab_allocator.py" "$ACCOUNT" "$SESSION" "$WORKDIR/logs" "$2" "$3"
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

# Kernel websocket cannot speak SOCKS: drive mount, exec, and upload go direct.
noproxy_colab() {
  env -u ALL_PROXY -u all_proxy -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy colab "$@"
}

noproxy_colab_timeout() {
  local secs="$1"
  shift
  run_with_timeout "$secs" env -u ALL_PROXY -u all_proxy -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy colab "$@"
}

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
