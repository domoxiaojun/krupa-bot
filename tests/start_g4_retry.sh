#!/usr/bin/env bash
# Offline regression for start_g4.sh allocation retry/reconcile hardening and
# ctl_g4.sh offline log handling. No Colab/network calls are made.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/skill/scripts"

tmp1=""
tmp2=""
tmp3=""
trap 'rm -rf "${tmp1:-}" "${tmp2:-}" "${tmp3:-}"' EXIT

setup_case() {
  local tmp="$1"
  mkdir -p "$tmp/skill/scripts" "$tmp/work/logs" "$tmp/bin" "$tmp/xdg/colab-cli"
  cp "$SRC/start_g4.sh" "$SRC/ctl_g4.sh" "$SRC/stop_g4.sh" "$SRC/apply_model_preset.sh" "$tmp/skill/scripts/"
  printf '#!/bin/sh\nexit 0\n' > "$tmp/skill/scripts/boot_g4.py"
  printf '#!/bin/sh\nexit 0\n' > "$tmp/skill/scripts/rag_gateway.py"
  printf '#!/bin/sh\nexit 0\n' > "$tmp/skill/scripts/comfy_workflows.py"
  printf '#!/bin/sh\nexit 0\n' > "$tmp/bin/sleep"
  chmod +x "$tmp/skill/scripts/boot_g4.py" "$tmp/skill/scripts/rag_gateway.py" \
    "$tmp/skill/scripts/comfy_workflows.py" "$tmp/skill/scripts/stop_g4.sh" "$tmp/bin/sleep"
  echo dummy > "$tmp/work/cf-tunnel.token"
}

base_env() {
  local tmp="$1"
  shift
  env PATH="$tmp/bin:$PATH" XDG_CONFIG_HOME="$tmp/xdg" \
    STUB_CALLS="$tmp/calls.log" STUB_SESS_COUNT="$tmp/sess.count" \
    COLAB_WORKDIR="$tmp/work" COLAB_MANAGED_INSTANCE=1 \
    COLAB_ALLOC_MAX_WALL_SEC=1 COLAB_ALLOC_RETRY_SLEEP=1 COLAB_ALLOC_ATTEMPT_TIMEOUT=5 \
    BASALT_KEY=unit-test-key TUNNEL_MODE=cf PUBLIC_URL=https://example.invalid PUBLIC_HOST=example.invalid \
    ALLOWED_HOSTS=example.invalid "$@"
}

# Scenario 1: transient sessions failure + orphan [?] assignment + repeated allocation 503.
tmp1="$(mktemp -d)"
setup_case "$tmp1"
cat > "$tmp1/bin/colab" <<'COLAB'
#!/bin/sh
printf '%s\n' "$*" >> "$STUB_CALLS"
case "$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*)
    n=$(cat "$STUB_SESS_COUNT" 2>/dev/null || echo 0)
    n=$((n+1)); echo "$n" > "$STUB_SESS_COUNT"
    if [ "$n" -eq 1 ]; then echo "HTTP 503 Service Unavailable"; exit 1; fi
    if [ "$n" -eq 2 ]; then
      echo "[?] https://ep-orphan.test | Hardware: G4 | Shape: Standard | Variant: GPU"
      exit 0
    fi
    echo "[colab] No active sessions found on server."
    exit 0;;
  *" stop"*) echo "[colab] Session terminated."; exit 0;;
  *" new"*) echo "[colab] Backend returned HTTP 503 while allocating G4."; exit 1;;
  *) echo "unexpected colab call: $*" >&2; exit 2;;
esac
COLAB
chmod +x "$tmp1/bin/colab"
set +e
base_env "$tmp1" bash "$tmp1/skill/scripts/start_g4.sh" > "$tmp1/out.log" 2>&1
rc1=$?
set -e
if [[ $rc1 -ne 6 ]]; then echo "FAIL scenario1 rc=$rc1"; cat "$tmp1/out.log"; exit 1; fi
for want in "sessions 查询失败" "释放孤儿分配" "G4 allocate attempt 2" "could not allocate G4"; do
  grep -q "$want" "$tmp1/out.log" || { echo "FAIL scenario1 missing: $want"; cat "$tmp1/out.log"; exit 1; }
done
grep -q "sessions 查询失败 (rc=1, 第 1/3 次)：HTTP 503 Service Unavailable" "$tmp1/out.log" || { echo "FAIL scenario1 sessions retry reason missing"; cat "$tmp1/out.log"; exit 1; }
grep -q "reason=\[colab\] Backend returned HTTP 503 while allocating G4\." "$tmp1/out.log" || { echo "FAIL scenario1 allocate reason missing"; cat "$tmp1/out.log"; exit 1; }
grep -q "could not allocate G4 after retries (\[colab\] Backend returned HTTP 503 while allocating G4\." "$tmp1/out.log" || { echo "FAIL scenario1 final reason missing"; cat "$tmp1/out.log"; exit 1; }
grep -q -- "-a acc1 stop -s https://ep-orphan.test" "$tmp1/calls.log" || { echo "FAIL orphan not released"; cat "$tmp1/calls.log"; exit 1; }

# Scenario 2: sessions query stays unavailable after allocation attempt: must not stack new calls.
tmp2="$(mktemp -d)"
setup_case "$tmp2"
cat > "$tmp2/bin/colab" <<'COLAB'
#!/bin/sh
printf '%s\n' "$*" >> "$STUB_CALLS"
n=$(cat "$STUB_SESS_COUNT" 2>/dev/null || echo 0)
case "$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*)
    n=$((n+1)); echo "$n" > "$STUB_SESS_COUNT"
    if [ "$n" -eq 1 ]; then echo "[colab] No active sessions found on server."; exit 0; fi
    echo "HTTP 503 Service Unavailable"; exit 1;;
  *" new"*) echo "[colab] Backend returned HTTP 503 while allocating G4."; exit 1;;
  *) echo "unexpected colab call: $*" >&2; exit 2;;
esac
COLAB
chmod +x "$tmp2/bin/colab"
set +e
base_env "$tmp2" bash "$tmp2/skill/scripts/start_g4.sh" > "$tmp2/out.log" 2>&1
rc2=$?
set -e
if [[ $rc2 -ne 6 ]]; then echo "FAIL scenario2 rc=$rc2"; cat "$tmp2/out.log"; exit 1; fi
new_count=$(grep -c " new " "$tmp2/calls.log" || true)
sess_count=$(grep -c " sessions" "$tmp2/calls.log" || true)
if [[ "$new_count" -ne 1 || "$sess_count" -lt 2 ]]; then
  echo "FAIL scenario2 stacked allocations: new=$new_count sessions=$sess_count"; cat "$tmp2/calls.log"; exit 1
fi
grep -q "分配状态暂不可确认" "$tmp2/out.log" || { echo "FAIL scenario2 missing reconcile warning"; cat "$tmp2/out.log"; exit 1; }
grep -q "sessions 查询仍失败：HTTP 503 Service Unavailable" "$tmp2/out.log" || { echo "FAIL scenario2 reconcile reason missing"; cat "$tmp2/out.log"; exit 1; }

# Scenario 3: ctl_g4 logs offline friendly marker (both "not found" and "appears to be lost").
cat > "$tmp2/bin/colab" <<'COLAB'
#!/bin/sh
if [ "$1" = "-a" ] && [ "$3" = "exec" ]; then
  echo "[colab] Session 'g4_unbound' appears to be lost (404/401). Cleaning up."
  exit 1
fi
exit 0
COLAB
chmod +x "$tmp2/bin/colab"
set +e
base_env "$tmp2" bash "$tmp2/skill/scripts/ctl_g4.sh" logs boot 50 acc1 g4_unbound > "$tmp2/logs.out" 2>&1
rc3=$?
set -e
if [[ $rc3 -eq 0 ]] || ! grep -q "NO_ACTIVE_SESSION" "$tmp2/logs.out" || ! grep -q "当前没有活动的 Colab 会话" "$tmp2/logs.out"; then
  echo "FAIL scenario3 rc=$rc3"; cat "$tmp2/logs.out"; exit 1
fi

# Scenario 4:
# (a) transient preflight sessions 503 followed by existing [$SESSION] G4 sets reuse
#     (OWNS_NEW_SESSION=0, never calls colab new, never stops pre-existing session even on deploy failure with COLAB_KEEP_G4_ON_BOOT_FAIL=0);
# (b) stop_g4.sh cleanly stops "[?] m-s-orphan | Hardware: G4".
tmp3="$(mktemp -d)"
setup_case "$tmp3"
cat > "$tmp3/bin/colab" <<'COLAB'
#!/bin/sh
printf '%s\n' "$*" >> "$STUB_CALLS"
case "$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*)
    n=$(cat "$STUB_SESS_COUNT" 2>/dev/null || echo 0)
    n=$((n+1)); echo "$n" > "$STUB_SESS_COUNT"
    if [ "$n" -le 3 ]; then echo "HTTP 503 Service Unavailable"; exit 1; fi
    echo "[g4_unbound] m-s-existing | Hardware: G4 | Shape: Standard | Variant: GPU"
    exit 0;;
  *" exec"*) echo "dirs ok"; exit 0;;
  *" upload"*) echo "simulated upload error" >&2; exit 1;;
  *" new"*) echo "UNEXPECTED colab new" >&2; exit 99;;
  *" stop"*) echo "UNEXPECTED colab stop" >&2; exit 98;;
  *) echo "unexpected colab call: $*" >&2; exit 2;;
esac
COLAB
chmod +x "$tmp3/bin/colab"
set +e
base_env "$tmp3" COLAB_REUSE_SESSION=1 COLAB_KEEP_G4_ON_BOOT_FAIL=0 \
  bash "$tmp3/skill/scripts/start_g4.sh" > "$tmp3/reuse.out" 2>&1
rc4a=$?
set -e
if [[ $rc4a -eq 0 || $rc4a -eq 2 || $rc4a -eq 24 || $rc4a -eq 99 || $rc4a -eq 98 ]]; then
  echo "FAIL scenario4a unexpected rc=$rc4a"; cat "$tmp3/reuse.out"; cat "$tmp3/calls.log"; exit 1
fi
grep -q "reusing already-allocated G4 session acc1/g4_unbound detected after reconcile" "$tmp3/reuse.out" || {
  echo "FAIL scenario4a missing reconcile reuse log"; cat "$tmp3/reuse.out"; exit 1
}
if grep -qE " (new|stop) " "$tmp3/calls.log"; then
  echo "FAIL scenario4a called new or stop on pre-existing session"; cat "$tmp3/calls.log"; exit 1
fi

rm -f "$tmp3/calls.log" "$tmp3/sess.count" "$tmp3/orphan.stopped"
cat > "$tmp3/bin/colab" <<COLAB
#!/bin/sh
printf '%s\n' "\$*" >> "\$STUB_CALLS"
case "\$*" in
  *" sessions"*)
    if [ -f "$tmp3/orphan.stopped" ]; then
      echo "[colab] No active sessions found on server."
    else
      echo "[?] m-s-orphan | Hardware: G4 | Shape: Standard | Variant: GPU"
    fi
    exit 0;;
  *" stop -s m-s-orphan"*)
    touch "$tmp3/orphan.stopped"
    echo "[colab] Session terminated."
    exit 0;;
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *) echo "unexpected colab call: \$*" >&2; exit 2;;
esac
COLAB
chmod +x "$tmp3/bin/colab"
base_env "$tmp3" bash "$tmp3/skill/scripts/stop_g4.sh" acc1 g4_unbound > "$tmp3/stop.out" 2>&1 || {
  echo "FAIL scenario4b stop_g4 failed"; cat "$tmp3/stop.out"; cat "$tmp3/calls.log"; exit 1
}
grep -q -- "-a acc1 stop -s m-s-orphan" "$tmp3/calls.log" || {
  echo "FAIL scenario4b orphan not stopped"; cat "$tmp3/calls.log"; exit 1
}
grep -q "verified release of acc1/g4_unbound" "$tmp3/stop.out" || {
  echo "FAIL scenario4b missing verified release"; cat "$tmp3/stop.out"; exit 1
}

echo "[start_g4_retry] OK"
