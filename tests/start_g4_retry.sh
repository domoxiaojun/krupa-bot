#!/usr/bin/env bash
# Offline regression for start_g4.sh allocation retry/reconcile hardening and
# ctl_g4.sh offline log handling. No Colab/network calls are made.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/skill/scripts"

tmp1=""
tmp2=""
tmp3=""
tmp4=""
tmp5=""
tmp6=""
tmp7=""
tmp8=""
trap 'rm -rf "${tmp1:-}" "${tmp2:-}" "${tmp3:-}" "${tmp4:-}" "${tmp5:-}" "${tmp6:-}" "${tmp7:-}" "${tmp8:-}"' EXIT

setup_case() {
  local tmp="$1"
  mkdir -p "$tmp/skill/scripts" "$tmp/work/logs" "$tmp/bin" "$tmp/xdg/colab-cli"
  cp "$SRC/_common.sh" "$SRC/start_g4.sh" "$SRC/ctl_g4.sh" "$SRC/stop_g4.sh" "$SRC/apply_model_preset.sh" "$SRC/model_catalog.py" "$SRC/model_catalog.json" "$tmp/skill/scripts/"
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
    COLAB_WORKDIR="$tmp/work" COLAB_MANAGED_INSTANCE=1 COLAB_ALLOC_BACKEND=cli \
    COLAB_ALLOC_MAX_WALL_SEC=1 COLAB_ALLOC_RETRY_SLEEP=1 COLAB_ALLOC_ATTEMPT_TIMEOUT=5 \
    COLAB_ALLOC_POST_FAILURE_RECONCILE_SEC=0 \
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
    if [ "$n" -eq 2 ] && [ "${FOREIGN:-0}" = 1 ]; then
      echo "[?] https://ep-orphan.test | Hardware: G4 | Shape: Standard | Variant: GPU"
      exit 0
    fi
    echo "[colab] No active sessions found on server."
    exit 0;;
  *" stop"*) echo "[colab] Session terminated."; exit 0;;
  *" new"*) echo "[alloc-http] POST HTTP 503 elapsed_ms=30250"; echo "[colab] Backend returned HTTP 503 while allocating G4."; exit 1;;
  *) echo "unexpected colab call: $*" >&2; exit 2;;
esac
COLAB
chmod +x "$tmp1/bin/colab"
set +e
base_env "$tmp1" FOREIGN=1 bash "$tmp1/skill/scripts/start_g4.sh" > "$tmp1/foreign.log" 2>&1
rc=$?
[[ $rc == 2 ]] && grep -q '归属不明' "$tmp1/foreign.log" || exit 1
if grep -Eq ' (stop|new) ' "$tmp1/calls.log"; then exit 1; fi
rm -f "$tmp1/sess.count" "$tmp1/work/logs/allocation_paused"
base_env "$tmp1" COLAB_ALLOC_MAX_WALL_SEC=3 bash "$tmp1/skill/scripts/start_g4.sh" > "$tmp1/out.log" 2>&1
rc1=$?
set -e
if [[ $rc1 -ne 6 ]]; then echo "FAIL scenario1 rc=$rc1"; cat "$tmp1/out.log"; exit 1; fi
for want in "sessions 查询失败" "G4 allocate attempt 2" "could not allocate G4"; do
  grep -q "$want" "$tmp1/out.log" || { echo "FAIL scenario1 missing: $want"; cat "$tmp1/out.log"; exit 1; }
done
grep -q "sessions 查询失败 (rc=1, 第 1/3 次)：HTTP 503 Service Unavailable" "$tmp1/out.log" || { echo "FAIL scenario1 sessions retry reason missing"; cat "$tmp1/out.log"; exit 1; }
grep -q "reason=\[colab\] Backend returned HTTP 503 while allocating G4\." "$tmp1/out.log" || { echo "FAIL scenario1 allocate reason missing"; cat "$tmp1/out.log"; exit 1; }
grep -q "could not allocate G4 after retries (\[colab\] Backend returned HTTP 503 while allocating G4\." "$tmp1/out.log" || { echo "FAIL scenario1 final reason missing"; cat "$tmp1/out.log"; exit 1; }
grep -q 'G4_ALLOC_PAUSED 已达到申请时限' "$tmp1/out.log"
[[ $(<"$tmp1/work/logs/allocation_paused") == acc1 ]]
if grep -q ' stop ' "$tmp1/calls.log"; then exit 1; fi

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
# (b) stop_g4.sh must not stop an unowned "[?] m-s-orphan | Hardware: G4".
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
if base_env "$tmp3" bash "$tmp3/skill/scripts/stop_g4.sh" acc1 g4_unbound > "$tmp3/stop.out" 2>&1; then
  echo 'FAIL scenario4b unknown ownership must not confirm release'; exit 1
fi
[[ ! -e "$tmp3/orphan.stopped" ]] && ! grep -q ' stop ' "$tmp3/calls.log" || exit 1

# Scenario 5: fatal auth error during `colab new` fails fast (rc=2) with zero retries.
tmp4="$(mktemp -d)"
setup_case "$tmp4"
cat > "$tmp4/bin/colab" <<'COLAB'
#!/bin/sh
printf '%s\n' "$*" >> "$STUB_CALLS"
case "$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*) echo "[colab] No active sessions found on server."; exit 0;;
  *" new"*) echo "EOF when reading a line (not authenticated)"; exit 1;;
  *) echo "unexpected colab call: $*" >&2; exit 2;;
esac
COLAB
chmod +x "$tmp4/bin/colab"
set +e
base_env "$tmp4" COLAB_ALLOC_MAX_WALL_SEC=60 COLAB_ALLOC_RETRY_SLEEP=0 \
  bash "$tmp4/skill/scripts/start_g4.sh" > "$tmp4/out.log" 2>&1
rc5=$?
set -e
if [[ $rc5 -ne 2 ]]; then echo "FAIL scenario5 expected rc=2 got rc=$rc5"; cat "$tmp4/out.log"; exit 1; fi
new5=$(grep -c " new " "$tmp4/calls.log" || true)
if [[ "$new5" -ne 1 ]]; then echo "FAIL scenario5 expected 1 new call got $new5"; cat "$tmp4/calls.log"; exit 1; fi
grep -q "认证/配置异常" "$tmp4/out.log" || { echo "FAIL scenario5 missing fatal auth log"; cat "$tmp4/out.log"; exit 1; }

# Scenario 6: HTTP 429 rate-limit triggers backoff logging even when COLAB_ALLOC_RETRY_SLEEP=0.
tmp5="$(mktemp -d)"
setup_case "$tmp5"
cat > "$tmp5/bin/colab" <<'COLAB'
#!/bin/sh
printf '%s\n' "$*" >> "$STUB_CALLS"
case "$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*) echo "[colab] No active sessions found on server."; exit 0;;
  *" new"*) echo "HTTP 429 Too Many Requests (Retry-After: 45)"; exit 1;;
  *) echo "unexpected colab call: $*" >&2; exit 2;;
esac
COLAB
chmod +x "$tmp5/bin/colab"
set +e
base_env "$tmp5" COLAB_ALLOC_MAX_WALL_SEC=2 COLAB_ALLOC_RETRY_SLEEP=0 \
  bash "$tmp5/skill/scripts/start_g4.sh" > "$tmp5/out.log" 2>&1
rc6=$?
set -e
if [[ $rc6 -ne 6 ]]; then echo "FAIL scenario6 expected rc=6 got rc=$rc6"; cat "$tmp5/out.log"; exit 1; fi
grep -q "G4 allocate rate-limited" "$tmp5/out.log" || { echo "FAIL scenario6 missing rate-limit backoff log"; cat "$tmp5/out.log"; exit 1; }

# Scenario 7: SIGTERM without cancel_release marker keeps newly allocated G4 (container restart/keep);
# SIGTERM with matching cancel_release_${DEPLOY_ID} marker releases newly allocated G4.
tmp6="$(mktemp -d)"
setup_case "$tmp6"
rm -f "$tmp6/bin/sleep"
cat > "$tmp6/bin/colab" <<COLAB
#!/bin/sh
printf '%s\n' "\$*" >> "\$STUB_CALLS"
case "\$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*)
    if [ -f "$tmp6/allocated" ] && [ ! -f "$tmp6/stopped" ]; then
      echo "[g4_unbound] m-s-new | Hardware: G4 | Shape: Standard | Variant: GPU"
    else
      echo "[colab] No active sessions found on server."
    fi
    exit 0;;
  *" new"*)
    touch "$tmp6/allocated"
    echo "[colab] Created session g4_unbound"
    exit 0;;
  *" stop"*)
    touch "$tmp6/stopped"
    echo "[colab] Session terminated."
    exit 0;;
  *" upload"*) exit 0;;
  *" exec"*)
    if [ ! -f "$tmp6/exec_started" ]; then
      touch "$tmp6/exec_started"
      echo "dirs ok"
      exit 0
    fi
    touch "$tmp6/in_boot"
    sleep 2
    exit 0;;
  *) exit 0;;
esac
COLAB
chmod +x "$tmp6/bin/colab"
base_env "$tmp6" COLAB_DEPLOY_ID=test-keep-1 COLAB_KEEP_G4_ON_BOOT_FAIL=1 \
  bash "$tmp6/skill/scripts/start_g4.sh" > "$tmp6/keep.log" 2>&1 &
pid_keep=$!
for _ in $(seq 1 50); do [[ -f "$tmp6/in_boot" ]] && break; sleep 0.1; done
kill -TERM "$pid_keep" 2>/dev/null || true
wait "$pid_keep" || true
grep -q "KEEPING G4 session acc1/g4_unbound" "$tmp6/keep.log" || { echo "FAIL scenario7a expected G4 kept on unmarked SIGTERM"; cat "$tmp6/keep.log"; exit 1; }
if [[ -f "$tmp6/stopped" ]]; then echo "FAIL scenario7a unexpectedly stopped G4"; cat "$tmp6/calls.log"; exit 1; fi

rm -f "$tmp6/allocated" "$tmp6/stopped" "$tmp6/exec_started" "$tmp6/in_boot" "$tmp6/calls.log"
base_env "$tmp6" COLAB_DEPLOY_ID=test-rel-1 COLAB_KEEP_G4_ON_BOOT_FAIL=1 \
  bash "$tmp6/skill/scripts/start_g4.sh" > "$tmp6/rel.log" 2>&1 &
pid_rel=$!
for _ in $(seq 1 50); do [[ -f "$tmp6/in_boot" ]] && break; sleep 0.1; done
echo "release" > "$tmp6/work/logs/cancel_release_test-rel-1"
kill -TERM "$pid_rel" 2>/dev/null || true
wait "$pid_rel" || true
if [[ ! -f "$tmp6/stopped" ]]; then echo "FAIL scenario7b expected G4 released on marked SIGTERM"; cat "$tmp6/rel.log"; cat "$tmp6/calls.log"; exit 1; fi

# Scenario 8: Phase 1 session-lost fast fail when exec returns 404/lost and sessions confirms absent.
tmp7="$(mktemp -d)"
setup_case "$tmp7"
cat > "$tmp7/bin/colab" <<COLAB
#!/bin/sh
printf '%s\n' "\$*" >> "\$STUB_CALLS"
case "\$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*)
    if [ -f "$tmp7/lost" ]; then
      echo "[colab] No active sessions found on server."
    else
      echo "[g4_unbound] m-s-live | Hardware: G4 | Shape: Standard | Variant: GPU"
    fi
    exit 0;;
  *" upload"*) exit 0;;
  *" exec"*)
    n=\$(cat "$tmp7/exec.n" 2>/dev/null || echo 0)
    n=\$((n+1)); echo "\$n" > "$tmp7/exec.n"
    if [ "\$n" -le 2 ]; then
      echo "dirs ok"
      exit 0
    fi
    touch "$tmp7/lost"
    echo "[colab] Session 'g4_unbound' appears to be lost (404/401). Cleaning up."
    exit 1;;
  *) exit 0;;
esac
COLAB
chmod +x "$tmp7/bin/colab"
set +e
base_env "$tmp7" COLAB_REUSE_SESSION=1 bash "$tmp7/skill/scripts/start_g4.sh" > "$tmp7/out.log" 2>&1
rc8=$?
set -e
if [[ $rc8 -ne 4 ]]; then echo "FAIL scenario8 expected rc=4 got rc=$rc8"; cat "$tmp7/out.log"; exit 1; fi
grep -q "disappeared during boot" "$tmp7/out.log" || { echo "FAIL scenario8 missing fast-fail log"; cat "$tmp7/out.log"; exit 1; }

# Scenario 9: `colab new` returns HTTP 503 (rc=1) even though server-side assignment succeeded;
# reconcile_session MUST detect the live G4 session, proceed without issuing a second `new`,
# and keep the session on boot fail (COLAB_KEEP_G4_ON_BOOT_FAIL=1).
tmp8="$(mktemp -d)"
setup_case "$tmp8"
cat > "$tmp8/bin/colab" <<COLAB
#!/bin/sh
printf '%s\n' "\$*" >> "\$STUB_CALLS"
case "\$*" in
  *" usage"*) echo "Current balance: 1300 compute units"; exit 0;;
  *" sessions"*)
    if [ -f "$tmp8/allocated_after_503" ]; then
      n=\$(cat "$tmp8/reconcile.count" 2>/dev/null || echo 0)
      n=\$((n+1)); echo "\$n" > "$tmp8/reconcile.count"
      if [ "\$n" -le 1 ]; then
        echo "[colab] No active sessions found on server."
      else
        echo "[g4_unbound] m-s-503-live | Hardware: G4 | Shape: Standard | Variant: GPU"
      fi
    else
      echo "[colab] No active sessions found on server."
    fi
    exit 0;;
  *" new"*)
    printf '%s %s\n' "\$COLAB_CLI_ASSIGN_RETRIES" "\$COLAB_CLI_RETRY_BACKOFF" > "$tmp8/cli-retry.env"
    touch "$tmp8/allocated_after_503"
    echo "[alloc-http] POST HTTP 503 elapsed_ms=30250"
    echo "[colab] Backend returned HTTP 503 while allocating G4."
    exit 1;;
  *" exec"*) echo "dirs ok"; exit 0;;
  *" upload"*) echo "simulated upload failure" >&2; exit 1;;
  *" stop"*) echo "UNEXPECTED stop" >&2; exit 98;;
  *) exit 0;;
esac
COLAB
chmod +x "$tmp8/bin/colab"
set +e
base_env "$tmp8" COLAB_KEEP_G4_ON_BOOT_FAIL=1 COLAB_ALLOC_POST_FAILURE_RECONCILE_SEC=2 COLAB_ALLOC_MAX_WALL_SEC=10 bash "$tmp8/skill/scripts/start_g4.sh" > "$tmp8/out.log" 2>&1
rc9=$?
set -e
if [[ $rc9 -eq 0 || $rc9 -eq 6 || $rc9 -eq 98 ]]; then
  echo "FAIL scenario9 unexpected rc=$rc9"; cat "$tmp8/out.log"; cat "$tmp8/calls.log"; exit 1
fi
new9=$(grep -c " new " "$tmp8/calls.log" || true)
if [[ "$new9" -ne 1 ]]; then
  echo "FAIL scenario9 expected exactly 1 new call, got $new9"; cat "$tmp8/out.log"; cat "$tmp8/calls.log"; exit 1
fi
grep -q "G4 session g4_unbound detected live after timeout/non-zero rc" "$tmp8/out.log" || {
  echo "FAIL scenario9 missing delayed reconcile-live recovery log"; cat "$tmp8/out.log"; exit 1
}
grep -q "KEEPING G4 session acc1/g4_unbound" "$tmp8/out.log" || {
  echo "FAIL scenario9 expected G4 kept after upload failure"; cat "$tmp8/out.log"; exit 1
}
grep -q '^0 10$' "$tmp8/cli-retry.env" || {
  echo "FAIL scenario9 single-POST allocation setting missing"; cat "$tmp8/cli-retry.env"; exit 1
}

# Scenario 10: deterministic boundaries, fast refusal breaker and 429 pacing.
source "$SRC/_common.sh"
for spec in '0 5 10' '299 5 10' '300 15 30' '899 15 30' '900 30 60' '1799 30 60' '1800 60 120' '3599 60 120' '3600 120 300' '10799 120 300' '10800 300 600' '86400 300 600'; do
  read -r elapsed lo hi <<<"$spec"
  [[ $(allocation_delay_range "$elapsed" 0) == "$lo $hi" ]] || { echo "bad band $spec"; exit 1; }
done
[[ $(allocation_delay_range 12000 1) == '300 600' ]]
cat > "$tmp5/bin/colab" <<'COLAB'
#!/bin/sh
case "$*" in
  *" usage"*)
    if [ "$MODE" = zero ]; then echo 'Current balance: 0.00 compute units'; else echo 'Current balance: 1300 compute units'; fi;;
  *" sessions"*)
    echo sessions >> "$STUB_SESS_COUNT"
    if [ "$MODE" = expired ]; then echo invalid_grant; exit 1; fi
    echo "[colab] No active sessions found on server.";;
  *" new"*)
    echo new >> "$STUB_CALLS"
    n=$(wc -l < "$STUB_CALLS" | tr -d ' ')
    if [ "$n" -gt 8 ]; then echo invalid_grant; exit 1; fi
    case "$MODE" in
      fast) echo '[alloc-http] POST HTTP 503 elapsed_ms=20 outcome=5';;
      denied) echo '[alloc-http] POST HTTP 503 elapsed_ms=30250 reason=DENYLISTED';;
      quota) echo '[alloc-http] POST HTTP 503 elapsed_ms=30250 reason=QUOTA_EXCEEDED_USAGE_TIME';;
      rate) if [ "$n" = 8 ]; then echo 'HTTP 429 Retry-After: 960'; else echo 'HTTP 429 Retry-After: 1'; fi;;
    esac
    exit 1;;
  *) exit 2;;
esac
COLAB
for mode in fast denied quota rate zero expired; do
  : > "$tmp5/calls.log"
  : > "$tmp5/sess.count"
  rm -f "$tmp5/work/logs/allocation_paused"
  rc=0
  base_env "$tmp5" MODE="$mode" COLAB_ALLOC_MAX_WALL_SEC=0 COLAB_ALLOC_RETRY_SLEEP=0 COLAB_ALLOC_503_RECONCILE_EVERY=10 \
    bash "$tmp5/skill/scripts/start_g4.sh" > "$tmp5/backoff.log" 2>&1 || rc=$?
  [[ $rc == 2 ]] || { cat "$tmp5/backoff.log"; exit 1; }
  count=$(wc -l < "$tmp5/calls.log" | tr -d ' ')
  case "$mode" in
    fast)
      [[ $count == 5 && $(wc -l < "$tmp5/sess.count") -eq 3 ]]
      grep -q 'G4_ALLOC_PAUSED 连续 5' "$tmp5/backoff.log"
      [[ "$(<"$tmp5/work/logs/allocation_paused")" == acc1 && ! -e "$tmp5/work/logs/manual_stop" ]]
      for band in 30-60 60-120 120-240 240-480; do grep -q "range=$band " "$tmp5/backoff.log"; done;;
    denied) [[ $count == 1 ]]; grep -q 'G4_ALLOC_PAUSED Colab 明确限制' "$tmp5/backoff.log";;
    quota) [[ $count == 1 ]]; grep -q '配额/资格不足' "$tmp5/backoff.log";;
    zero) [[ $count == 0 ]]; grep -q '余额为零' "$tmp5/backoff.log";;
    expired) [[ $count == 0 ]]; grep -q '认证/配置异常' "$tmp5/backoff.log";;
    rate) [[ $(grep 'G4 retry ' "$tmp5/backoff.log" | awk -F 'delay=' '{print $2}' | cut -d' ' -f1 | paste -sd, -) == '30,60,120,240,480,600,600,960' ]];;
  esac
done

# Scenario 11: long 503, server delay, then a fast failure. Check every ambiguous response and check again before the next new call.
cat > "$tmp5/bin/colab" <<'COLAB'
#!/bin/sh
case "$*" in
  *" usage"*) echo "Current balance: 1300 compute units";;
  *" sessions"*)
    echo sessions >> "$STUB_SESS_COUNT"
    echo "[colab] No active sessions found on server.";;
  *" new"*)
    echo new >> "$STUB_CALLS"
    case $(wc -l < "$STUB_CALLS" | tr -d ' ') in
      1|2|3|4|5)
        echo '[alloc-http] GET HTTP 200 elapsed_ms=150'
        echo '[alloc-http] POST HTTP 503 elapsed_ms=30250'
        echo '[colab] Backend returned HTTP 503 while allocating G4.';;
      6)
        echo '[alloc-http] POST HTTP 503 elapsed_ms=30250 Retry-After: 45'
        echo 'HTTP 503';;
      7)
        echo '[alloc-http] POST HTTP 503 elapsed_ms=200'
        echo 'HTTP 503';;
      8)
        echo 'invalid_grant';;
    esac
    exit 1;;
  *) exit 2;;
esac
COLAB
: > "$tmp5/calls.log"
: > "$tmp5/sess.count"
rc11=0
base_env "$tmp5" COLAB_ALLOC_MAX_WALL_SEC=0 COLAB_ALLOC_RETRY_SLEEP=0 \
  bash "$tmp5/skill/scripts/start_g4.sh" > "$tmp5/smart503.log" 2>&1 || rc11=$?
[[ $rc11 == 2 ]] || { echo "FAIL scenario11 rc=$rc11"; cat "$tmp5/smart503.log"; exit 1; }
python3 - "$tmp5/smart503.log" "$tmp5/sess.count" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
sess_calls = len([ln for ln in open(sys.argv[2]).read().splitlines() if ln.strip()])
delays = [int(n or 0) for n in re.findall(r'(?:sleeping |backing off )(\d+)s then retry|retrying immediately', s)]
assert len(delays) == 7, (len(delays), delays)
assert all(5 <= d <= 10 for d in delays[:5]), delays
assert delays[5] == 45, delays
assert 30 <= delays[6] <= 60, delays
# Preflight + six slow responses with a pre-retry check each + first fast refusal.
assert sess_calls == 14, f"expected 14 sessions calls, got {sess_calls}"
PY

# Scenario 12: exercise managed SDK dispatch through the same uv entry point.
# No API traffic. The fake process logs the CLI contract and a late GET 200.
cat > "$tmp5/bin/uv" <<'STUB'
#!/bin/sh
case "$*" in
  *"colab_allocator.py acc1 g4_unbound "*" auto acquire")
    echo '[g4-allocator] public=SERVICE_DISABLED fallback=tunnel'
    echo '[g4-allocator] submit=tunnel'
    echo '[alloc-http] POST HTTP 503 elapsed_ms=30271'
    echo '[g4-allocator] phase=SAME_NBH'
    echo '[alloc-http] GET HTTP 200 elapsed_ms=127'
    echo '[g4-allocator] result=NO_ASSIGNMENT_OBSERVED'
    exit 20;;
  *"colab_allocator.py acc1 g4_unbound "*" tunnel acquire")
    echo '[g4-allocator] result=DENYLISTED HTTP 403'
    exit 21;;
  *) exit 99;;
esac
STUB
chmod +x "$tmp5/bin/uv"
: > "$tmp5/calls.log"
rc=0
base_env "$tmp5" COLAB_ALLOC_BACKEND=auto COLAB_ALLOC_MAX_WALL_SEC=15 \
  bash "$tmp5/skill/scripts/start_g4.sh" > "$tmp5/managed.log" 2>&1 || rc=$?
[[ $rc == 2 ]] && grep -q 'G4 retry attempt=1 http=503 ms=30271' "$tmp5/managed.log" &&
  grep -q 'G4_ALLOC_PAUSED .*DENYLISTED' "$tmp5/managed.log" && [[ ! -s "$tmp5/calls.log" ]] || {
    echo 'FAIL managed allocation'; cat "$tmp5/managed.log"; exit 1
  }

echo "[start_g4_retry] OK"
