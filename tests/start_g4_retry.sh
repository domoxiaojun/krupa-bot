#!/usr/bin/env bash
# Offline regression for start_g4.sh allocation retry/reconcile hardening and
# ctl_g4.sh offline log handling. No Colab/network calls are made.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/skill/scripts"

setup_case() {
  local tmp="$1"
  mkdir -p "$tmp/skill/scripts" "$tmp/work/logs" "$tmp/bin"
  cp "$SRC/start_g4.sh" "$SRC/ctl_g4.sh" "$SRC/apply_model_preset.sh" "$tmp/skill/scripts/"
  printf '#!/bin/sh\nexit 0\n' > "$tmp/skill/scripts/boot_g4.py"
  printf '#!/bin/sh\nexit 0\n' > "$tmp/skill/scripts/stop_g4.sh"
  printf '#!/bin/sh\nexit 0\n' > "$tmp/bin/sleep"
  chmod +x "$tmp/skill/scripts/boot_g4.py" "$tmp/skill/scripts/stop_g4.sh" "$tmp/bin/sleep"
  echo dummy > "$tmp/work/cf-tunnel.token"
}

base_env() {
  local tmp="$1"
  shift
  env PATH="$tmp/bin:$PATH" STUB_CALLS="$tmp/calls.log" STUB_SESS_COUNT="$tmp/sess.count" \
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

# Scenario 3: ctl_g4 logs offline friendly marker.
cat > "$tmp2/bin/colab" <<'COLAB'
#!/bin/sh
if [ "$1" = "-a" ] && [ "$3" = "exec" ]; then
  echo "[colab] Session 'g4_unbound' not found."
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

rm -rf "$tmp1" "$tmp2"
echo "[start_g4_retry] OK"
