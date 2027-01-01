#!/usr/bin/env bash
# Exercise independent deployment, restart and release using isolated CLI and edge fixtures.
set -euo pipefail
scripts="$(cd "$(dirname "$0")/../skill/scripts" && pwd)"
fixture="$(mktemp -d)"
trap 'rm -r "$fixture"' EXIT
mkdir "$fixture/bin"
export COLAB_ALLOC_BACKEND=cli COLAB_US_PROXY=0 MODEL_SOURCE=hf COLAB_MOUNT_DRIVE=0 SKIP_SMOKE=0
# Resolve the real Python interpreter BEFORE prepending $fixture/bin to PATH.
# Wrapping $fixture/bin/python3 with `exec uv run --no-project python` triggers
# infinite recursion on clean Linux runners where uv scans PATH for python3.
REAL_PYTHON="$(uv python find 2>/dev/null || command -v python3)"
[[ -n "$REAL_PYTHON" && -x "$REAL_PYTHON" ]] || { echo "ERROR: python3 interpreter not found" >&2; exit 1; }
cat >"$fixture/bin/python3" <<SH
#!/bin/sh
exec "$REAL_PYTHON" "\$@"
SH
export PATH="$fixture/bin:$PATH"
cat >"$fixture/bin/sleep" <<'SH'
#!/bin/sh
exec /bin/sleep 0.05
SH
cat >"$fixture/bin/colab" <<'SH'
#!/usr/bin/env bash
set -eu
[[ "$1" == -a ]]
a=$2; op=$3; shift 3
cd "$COLAB_WORKDIR"
gpu="$FIXTURE_CLOUD/$a.gpu"
case "$op" in
 sessions) if [[ -n "${FIXTURE_EXEC_LOG:-}" ]]; then echo "sessions" >>"$FIXTURE_EXEC_LOG"; fi; if [[ -f "$gpu" ]]; then echo "[$(cat "$gpu")] ep-$a | Hardware: G4"; else echo '[colab] No active sessions found on server.'; fi ;;
 new) [[ "$2" == "$COLAB_SESSION" ]] || exit 2
    if [[ -n "${FIXTURE_ALLOC_SLEEP:-}" ]]; then /bin/sleep "$FIXTURE_ALLOC_SLEEP"; fi
    if [[ ! -f attempted ]]; then touch attempted; echo '[colab] Backend returned HTTP 503' >&2; exit 1; fi
    echo "$2" >"$gpu" ;;
 stop) [[ "$2" == "$(cat "$gpu")" ]] || exit 2; rm "$gpu" ;;
 upload)
   echo "$4" >>uploads
   if [[ "${4##*/}" == .env ]]; then
     sed -n 's/^BOOT_NONCE=//p' "$3" > nonce
   elif [[ "${4##*/}" == .deploy_bundle.tar.gz ]]; then
     tar -xzOf "$3" .env | sed -n 's/^BOOT_NONCE=//p' > nonce
     for member in $(tar -tzf "$3"); do
       echo "/content/colab-g4-basalt/$member" >>uploads
       case "$member" in
         cf-tunnel.token|ssh-tunnel.key|ssh-tunnel.known_hosts)
           echo "/content/work/$member" >>uploads ;;
       esac
     done
   fi ;;
 exec) code=$(cat); if [[ -n "${FIXTURE_EXEC_LOG:-}" ]]; then echo "exec" >>"$FIXTURE_EXEC_LOG"; fi; if [[ "$code" == *"print('STAGED_NONCE'"* ]]; then echo "BOOT_READY_NONCE $(cat nonce)"; elif [[ "$code" == *'"status": "online"'* ]]; then echo '{"ok":true,"status":"online","host":{"model_files":[{"name":"a.basalt","bytes":100},{"name":"b.basalt","bytes":50}]}}'; elif [[ "$code" == *"受保护保留权重"* ]]; then echo '受保护保留权重: ["a.basalt"]'; fi ;;
 usage) : ;;
 *) exit 3 ;;
esac
SH
cat >"$fixture/bin/curl" <<'SH'
#!/usr/bin/env bash
set -eu
cd "$COLAB_WORKDIR"
args=" $* "
while [[ $# -gt 0 ]]; do
  if [[ "$1" == -o ]]; then
    if [[ "$2" != /dev/null ]]; then
      case "$args" in
        *'/v1/chat/completions'*)
          if [[ -n "${FIXTURE_OPENAI_REPLY:-}" ]]; then printf '%s\n' "$FIXTURE_OPENAI_REPLY"
          else echo '{"choices":[{"message":{"content":"OK"}}]}'; fi >"$2" ;;
        *'/v1/messages'*) echo '{"content":[{"type":"text","text":"OK"}]}' >"$2" ;;
        *'/v1/embeddings'*) echo '{"data":[{"object":"embedding","index":0,"embedding":[0.12,-0.34,0.56]}]}' >"$2" ;;
        *'/v1/rerank'*)
          if [[ -n "${FIXTURE_RERANK_REPLY:-}" ]]; then printf '%s\n' "$FIXTURE_RERANK_REPLY"
          else echo '{"results":[{"index":0,"relevance_score":0.92},{"index":1,"relevance_score":0.03}]}'; fi >"$2" ;;
        *'/health'*) echo '{"status":"ok","loaded":true,"rag":{"enabled":true,"embed":{"ok":true,"alias":"qwen3-embed"},"rerank":{"ok":true,"alias":"qwen3-rerank"}}}' >"$2" ;;
        *) echo '{"data":[{"id":"qwen4"},{"id":"qwen3-embed"},{"id":"qwen3-rerank"}]}' >"$2" ;;
      esac
    fi
    shift
  fi
  shift
done
if [[ "$args" == *' --fail '* && "$args" == *'/v1/models'* ]]; then
  if [[ "$args" == *'http://127.0.0.1:18090/'* ]]; then printf '{"data":[{"id":"%s"},{"id":"qwen3-embed"},{"id":"qwen3-rerank"}]}\n' "${FIXTURE_SSH_ALIAS:-qwen4}"
  else echo '{"data":[{"id":"qwen4"},{"id":"qwen3-embed"},{"id":"qwen3-rerank"}]}'; fi
fi
if [[ "$args" == *' -w '* ]]; then
 if [[ ( "$args" == *'/v1/models'* || "$args" == *'/v1/embeddings'* || "$args" == *'/v1/rerank'* ) && "$args" != *'Authorization: Bearer fixture '* ]]; then echo 401
 else echo 200; fi
fi
SH
chmod +x "$fixture/bin/"*
export FIXTURE_CLOUD="$fixture/cloud" COLAB_MANAGED_INSTANCE=1 COLAB_SKIP_DAEMON_KEEPALIVE=1
export BASALT_KEY=fixture SSH_TUNNEL_HOST=example.invalid SSH_TUNNEL_USER=test MODEL_ALIAS=qwen4
export BASALT_EXTRA_ARGS='--max-running 4'
export COLAB_BOT_PRESET_HF_REPO=jesdga/Qwen4-35B-A3B-Basalt COLAB_BOT_PRESET_ALIAS=qwen4
mkdir "$FIXTURE_CLOUD"
check_remote_args() (
  unset BASALT_EXTRA_ARGS
  # shellcheck source=/dev/null
  source "$COLAB_WORKDIR/logs/remote.env"
  [[ "$BASALT_EXTRA_ARGS" == '--max-running 4' ]]
)
deploy() {
  export COLAB_ACCOUNT="$1" COLAB_SESSION="g4_$1" COLAB_WORKDIR="$fixture/$1" TUNNEL_MODE="$2"
  export PUBLIC_URL="https://$1.example.invalid" COLAB_BOT_PRESET_FILE="Qwen4-35B-A3B-$3.basalt"
  mkdir "$COLAB_WORKDIR"; echo fixture >"$COLAB_WORKDIR/cf-tunnel.token"; echo fixture >"$COLAB_WORKDIR/ssh-tunnel.key"
  echo MODEL_SOURCE=drive >"$COLAB_WORKDIR/.env"
  "$scripts/start_g4.sh" >"$COLAB_WORKDIR/log" 2>&1 || { cat "$COLAB_WORKDIR/log"; return 1; }
  grep -Fxq "MODEL_NAME=$COLAB_BOT_PRESET_FILE" "$COLAB_WORKDIR/logs/remote.env"
  check_remote_args
  "$scripts/ctl_g4.sh" restart-basalt "$1" "$COLAB_SESSION" >>"$COLAB_WORKDIR/log" 2>&1
  grep -Fxq "MODEL_NAME=$COLAB_BOT_PRESET_FILE" "$COLAB_WORKDIR/logs/remote.env"
  check_remote_args
}
deploy acc1 cf NVFP4 & a=$!
deploy acc2 ssh MXFP8 & b=$!
wait "$a"; wait "$b"
[[ -s "$FIXTURE_CLOUD/acc1.gpu" && -s "$FIXTURE_CLOUD/acc2.gpu" ]]
COLAB_WORKDIR="$fixture/acc2" "$scripts/stop_g4.sh" acc2 g4_acc2 >/dev/null
[[ -s "$FIXTURE_CLOUD/acc1.gpu" && ! -e "$FIXTURE_CLOUD/acc2.gpu" ]]
# The same instance receives both connector credentials and keeps its session during live attach.
export SSH_TUNNEL_REMOTE_PORT=18090 SSH_TUNNEL_URL=http://127.0.0.1:18090
mkdir "$fixture/missing-hostkey"
echo fixture >"$fixture/missing-hostkey/cf-tunnel.token"
echo fixture >"$fixture/missing-hostkey/ssh-tunnel.key"
if COLAB_BOT_PRESET_FILE=fixture.basalt SSH_TUNNEL_STRICT_HOST_KEY=yes COLAB_WORKDIR="$fixture/missing-hostkey" COLAB_ACCOUNT=acc3 COLAB_SESSION=g4_acc3 TUNNEL_MODE=both "$scripts/start_g4.sh" >"$fixture/preflight.log" 2>&1; then exit 1; fi
grep -q 'missing pinned SSH host key' "$fixture/preflight.log"
[[ ! -f "$fixture/cloud/acc3.gpu" && ! -f "$fixture/missing-hostkey/attempted" ]]
deploy acc3 both NVFP4
for credential in cf-tunnel.token ssh-tunnel.key; do grep -Fxq "/content/work/$credential" "$fixture/acc3/uploads"; done
echo fixture >"$fixture/acc3/ssh-tunnel.known_hosts"
COLAB_WORKDIR="$fixture/acc3" TUNNEL_MODE=both "$scripts/ctl_g4.sh" attach-ssh acc3 g4_acc3
if FIXTURE_SSH_ALIAS=wrong COLAB_WORKDIR="$fixture/acc3" TUNNEL_MODE=both "$scripts/ctl_g4.sh" attach-ssh acc3 g4_acc3 >"$fixture/attach-failed.log" 2>&1; then exit 1; fi
grep -q 'Cloudflare endpoint: authenticated model qwen4 available' "$fixture/attach-failed.log"
grep -q 'SSH endpoint: authenticated model qwen4 unavailable' "$fixture/attach-failed.log"
grep -Fxq /content/colab-g4-basalt/attach_boot.py "$fixture/acc3/uploads"
grep -Fxq /content/colab-g4-basalt/rag_gateway.py "$fixture/acc3/uploads"
grep -Fxq /content/colab-g4-basalt/comfy_workflows.py "$fixture/acc3/uploads"
grep -Fxq /content/colab-g4-basalt/model_catalog.py "$fixture/acc3/uploads"
grep -Fxq /content/colab-g4-basalt/model_catalog.json "$fixture/acc3/uploads"
[[ $(cat "$FIXTURE_CLOUD/acc3.gpu") == g4_acc3 ]]
# A foreign session must survive a managed deployment attempt on its account.
echo foreign >"$FIXTURE_CLOUD/acc2.gpu"
if COLAB_ACCOUNT=acc2 COLAB_SESSION=g4_acc2 COLAB_WORKDIR="$fixture/acc2" TUNNEL_MODE=cf "$scripts/start_g4.sh" >/dev/null 2>&1; then exit 1; fi
[[ "$(cat "$FIXTURE_CLOUD/acc2.gpu")" == foreign ]]
export COLAB_WORKDIR="$fixture/acc1" COLAB_ACCOUNT=acc1 COLAB_SESSION=g4_acc1 TUNNEL_MODE=cf
"$scripts/ctl_g4.sh" smoke >"$fixture/smoke.log"
if FIXTURE_OPENAI_REPLY='{"data":[]}' "$scripts/ctl_g4.sh" smoke >"$fixture/smoke.log" 2>&1; then exit 1; fi
grep -q '没有有效回答正文' "$fixture/smoke.log"
if FIXTURE_RERANK_REPLY='{"results":[{"index":0,"relevance_score":4.5e-23},{"index":1,"relevance_score":4.5e-23}]}' "$scripts/ctl_g4.sh" smoke >"$fixture/smoke_rag.log" 2>&1; then exit 1; fi
grep -q '相关性分数异常' "$fixture/smoke_rag.log"
export COLAB_WORKDIR="$fixture/late" COLAB_ACCOUNT=late COLAB_SESSION=g4_late
mkdir "$COLAB_WORKDIR"; echo fixture >"$COLAB_WORKDIR/cf-tunnel.token"; touch "$COLAB_WORKDIR/attempted"
if FIXTURE_ALLOC_SLEEP=4 COLAB_ALLOC_MAX_WALL_SEC=1 "$scripts/start_g4.sh" >"$fixture/late.log" 2>&1; then exit 1; fi
[[ ! -e "$FIXTURE_CLOUD/late.gpu" ]]
grep -q 'could not allocate G4' "$fixture/late.log"
export COLAB_WORKDIR="$fixture/acc1" COLAB_ACCOUNT=acc1 COLAB_SESSION=g4_acc1 FIXTURE_EXEC_LOG="$fixture/hw_calls.log"
hw_json="$("$scripts/ctl_g4.sh" hw --json --skip-preflight acc1 g4_acc1)"
grep -q '"status": "online"' <<<"$hw_json"
! grep -qx 'sessions' "$fixture/hw_calls.log"
prune_out="$("$scripts/ctl_g4.sh" prune-models --dry-run acc1 g4_acc1)"
grep -q '受保护保留权重' <<<"$prune_out"
unset FIXTURE_EXEC_LOG
# Verify TG Bot KV override (COLAB_BOT_KV_DTYPE) beats .env BASALT_KV_DTYPE across deploy and hot restart.
(
  export COLAB_WORKDIR="$fixture/kv_override" COLAB_ACCOUNT=acc4 COLAB_SESSION=g4_acc4 TUNNEL_MODE=cf
  export PUBLIC_URL="https://kv.example.invalid" COLAB_BOT_PRESET_FILE="Qwen4-35B-A3B-MXFP8.basalt"
  export COLAB_BOT_KV_DTYPE=fp16
  export COLAB_BOT_RAG_ENABLED=0
  export COLAB_BOT_AUDIO_ENABLED=1
  export COLAB_BOT_AUDIO_PACKS=full
  export COLAB_BOT_AUDIO_RESIDENCY=resident
  export COLAB_BOT_SINGLE_SLOT_BOOST=1
  mkdir -p "$COLAB_WORKDIR"
  echo fixture >"$COLAB_WORKDIR/cf-tunnel.token"
  printf 'MODEL_SOURCE=drive\nBASALT_KV_DTYPE=int8\nLLAMA_RAG_ENABLED=1\nAUDIO_ENABLED=0\nAUDIO_PACKS=asr\nAUDIO_RESIDENCY=ondemand\nBASALT_SINGLE_SLOT_BOOST=0\n' >"$COLAB_WORKDIR/.env"
  "$scripts/start_g4.sh" >"$COLAB_WORKDIR/log" 2>&1 || { cat "$COLAB_WORKDIR/log"; exit 1; }
  grep -Fxq "BASALT_KV_DTYPE=fp16" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "LLAMA_RAG_ENABLED=0" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "AUDIO_ENABLED=1" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "AUDIO_PACKS=full" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "AUDIO_RESIDENCY=resident" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "BASALT_SINGLE_SLOT_BOOST=1" "$COLAB_WORKDIR/logs/remote.env"
  "$scripts/ctl_g4.sh" restart-basalt "$COLAB_ACCOUNT" "$COLAB_SESSION" >>"$COLAB_WORKDIR/log" 2>&1
  grep -Fxq "BASALT_KV_DTYPE=fp16" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "LLAMA_RAG_ENABLED=0" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "AUDIO_ENABLED=1" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "AUDIO_PACKS=full" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "AUDIO_RESIDENCY=resident" "$COLAB_WORKDIR/logs/remote.env"
  grep -Fxq "BASALT_SINGLE_SLOT_BOOST=1" "$COLAB_WORKDIR/logs/remote.env"
  "$scripts/stop_g4.sh" "$COLAB_ACCOUNT" "$COLAB_SESSION" >/dev/null
)
echo 'CF/NVFP4 and SSH/MXFP8 deployed concurrently; restart, targeted stop and foreign-session protection passed.'
