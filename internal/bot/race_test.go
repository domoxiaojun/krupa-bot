package bot

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

type raceTestHarness struct {
	dir    string
	skill  string
	root   *Bot
	ctx    context.Context
	cancel context.CancelFunc

	mu      sync.Mutex
	sent    []tgapi.SendMessageReq
	edited  []tgapi.SendMessageReq
	answers []string
}

func newRaceTestHarness(t *testing.T, startScript string) *raceTestHarness {
	t.Helper()
	dir := t.TempDir()
	skill := filepath.Join(dir, "skill")
	scripts := filepath.Join(skill, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(scripts, "start_g4.sh"), []byte(startScript), 0o755); err != nil {
		t.Fatal(err)
	}
	// Stub colab_probe.py so account pool probes return fast, deterministic healthy balances.
	probeStub := `#!/usr/bin/env python3
import json
print(json.dumps({
  "has_ext": True,
  "accounts": [
    {"account": "acc1", "auth_state": "ok", "has_balance": True, "balance": 200.0, "sessions": []},
    {"account": "acc2", "auth_state": "ok", "has_balance": True, "balance": 500.0, "sessions": []}
  ]
}))
`
	if err := os.WriteFile(filepath.Join(scripts, "colab_probe.py"), []byte(probeStub), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(scripts, "keepalive_3layer.py"), []byte("#!/usr/bin/env python3\nprint('{\"ok\":true,\"tfe\":\"200\",\"kernel\":\"ok\",\"token\":\"ok\"}')\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli-cfg"))
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "")
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("PUBLIC_URL", "https://race.example.invalid")

	h := &raceTestHarness{dir: dir, skill: skill}
	var msgSeq int64
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "sendMessage"):
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			h.mu.Lock()
			msgSeq++
			id := msgSeq
			h.sent = append(h.sent, req)
			h.mu.Unlock()
			_, _ = fmt.Fprintf(w, `{"ok":true,"result":{"message_id":%d}}`, id)
		case strings.HasSuffix(r.URL.Path, "editMessageText"):
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			h.mu.Lock()
			h.edited = append(h.edited, req)
			h.mu.Unlock()
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		case strings.HasSuffix(r.URL.Path, "answerCallbackQuery"):
			var payload map[string]any
			_ = json.NewDecoder(r.Body).Decode(&payload)
			if txt, ok := payload["text"].(string); ok {
				h.mu.Lock()
				h.answers = append(h.answers, txt)
				h.mu.Unlock()
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		}
	}))
	t.Cleanup(api.Close)

	cfg := &config.Config{
		WorkDir:      dir,
		SkillDir:     skill,
		ColabPython:  "python3",
		AllowedUsers: map[int64]bool{10: true},
		Location:     time.UTC,
	}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	h.ctx = ctx
	h.cancel = cancel
	t.Cleanup(func() {
		cancel()
		drainCtx, drainCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer drainCancel()
		if h.root != nil {
			_ = h.root.DrainInstances(drainCtx)
		}
	})

	root := New(cfg, st, tgapi.NewClient(api.URL, "test"), colab.NewManager(cfg, st))
	root.streamMinGap = 20 * time.Millisecond
	if err := root.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	if err := root.fleet.add([]string{"alpha", "acc1", "official-mxfp8", "ssh:18095"}); err != nil {
		t.Fatal(err)
	}
	if err := root.fleet.add([]string{"beta", "acc2", "official-mxfp8", "ssh:18096"}); err != nil {
		t.Fatal(err)
	}
	h.root = root
	return h
}

func (h *raceTestHarness) waitRaceFinished(t *testing.T, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		h.root.fleet.raceMu.Lock()
		active := h.root.fleet.activeRace
		h.root.fleet.raceMu.Unlock()
		if active == nil {
			alpha := h.root.fleet.get("alpha")
			beta := h.root.fleet.get("beta")
			if !alpha.mgr.HasActiveTask() && !beta.mgr.HasActiveTask() {
				return
			}
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for fleet race to finish")
}

func (h *raceTestHarness) lastSentText() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.sent) == 0 {
		return ""
	}
	return h.sent[len(h.sent)-1].Text
}

func TestFleetRaceWinnerCancelsLosersWithReleaseMarker(t *testing.T) {
	script := `#!/bin/sh
set -u
LOG_DIR="$COLAB_WORKDIR/logs"
mkdir -p "$LOG_DIR"
OUT_MARKER="$LOG_DIR/race_outcome.txt"
on_term() {
  if ls "$LOG_DIR"/cancel_release_* >/dev/null 2>&1; then
    echo "CANCELLED_WITH_RELEASE" > "$OUT_MARKER"
  else
    echo "CANCELLED_KEEP" > "$OUT_MARKER"
  fi
  exit 143
}
trap on_term TERM INT
echo "[start_g4] G4 allocate attempt 1 (timeout=600s)"
if [ "$COLAB_ACCOUNT" = "acc2" ]; then
  sleep 0.15
  echo "[start_g4] G4 allocated on attempt 1"
  echo "[boot_g4] GPU: name='NVIDIA RTX PRO 6000 Blackwell Server Edition' compute_cap='12.0'"
  sleep 0.2
  echo "DEPLOYED_OK" > "$OUT_MARKER"
  echo "[start_g4] deploy success — decoupled tmux services active on $COLAB_ACCOUNT/$COLAB_SESSION"
  exit 0
fi
# acc1 keeps queuing until cancelled by race coordinator
i=0
while [ "$i" -lt 100 ]; do
  sleep 0.1
  i=$((i + 1))
done
echo "TIMEOUT" > "$OUT_MARKER"
exit 1
`
	h := newRaceTestHarness(t, script)
	started, notice := h.root.fleet.startRace(h.ctx, 10, 0, true, nil)
	if !started || notice != "" {
		t.Fatalf("startRace failed: started=%v notice=%q", started, notice)
	}
	h.waitRaceFinished(t, 10*time.Second)

	alphaOutcome, err := os.ReadFile(filepath.Join(h.root.fleet.get("alpha").cfg.WorkDir, "logs", "race_outcome.txt"))
	if err != nil {
		t.Fatalf("missing alpha outcome: %v", err)
	}
	betaOutcome, err := os.ReadFile(filepath.Join(h.root.fleet.get("beta").cfg.WorkDir, "logs", "race_outcome.txt"))
	if err != nil {
		t.Fatalf("missing beta outcome: %v", err)
	}
	if strings.TrimSpace(string(betaOutcome)) != "DEPLOYED_OK" {
		t.Fatalf("expected beta DEPLOYED_OK, got %q", strings.TrimSpace(string(betaOutcome)))
	}
	if strings.TrimSpace(string(alphaOutcome)) != "CANCELLED_WITH_RELEASE" {
		t.Fatalf("expected alpha CANCELLED_WITH_RELEASE (preventing orphan G4), got %q", strings.TrimSpace(string(alphaOutcome)))
	}
	finalTxt := h.lastSentText()
	if !strings.Contains(finalTxt, "多账号竞速部署已完成") || !strings.Contains(finalTxt, "beta") {
		t.Fatalf("unexpected final race card: %s", finalTxt)
	}
	if err := validateTelegramHTML(finalTxt); err != nil {
		t.Fatalf("invalid final HTML: %v\n%s", err, finalTxt)
	}
}

func TestFleetRaceMillisecondCollisionReleasesSecondWinner(t *testing.T) {
	gate := filepath.Join(t.TempDir(), "go_gate")
	script := fmt.Sprintf(`#!/bin/sh
set -u
LOG_DIR="$COLAB_WORKDIR/logs"
mkdir -p "$LOG_DIR"
OUT_MARKER="$LOG_DIR/race_outcome.txt"
on_term() {
  if ls "$LOG_DIR"/cancel_release_* >/dev/null 2>&1; then
    echo "COLLISION_RELEASED" > "$OUT_MARKER"
  else
    echo "COLLISION_KEPT" > "$OUT_MARKER"
  fi
  exit 143
}
trap on_term TERM INT
echo "[start_g4] G4 allocate attempt 1 (timeout=600s)"
touch "$LOG_DIR/ready"
# Wait until both scripts are running so both allocate simultaneously
while [ ! -f %q ]; do
  sleep 0.02
done
echo "[start_g4] G4 allocated on attempt 1"
sleep 0.35
echo "DEPLOYED_OK" > "$OUT_MARKER"
exit 0
`, gate)

	h := newRaceTestHarness(t, script)
	started, notice := h.root.fleet.startRace(h.ctx, 10, 0, true, nil)
	if !started || notice != "" {
		t.Fatalf("startRace failed: started=%v notice=%q", started, notice)
	}

	// Wait for both racing processes to reach the synchronization barrier.
	deadline := time.Now().Add(5 * time.Second)
	aReady := filepath.Join(h.root.fleet.get("alpha").cfg.WorkDir, "logs", "ready")
	bReady := filepath.Join(h.root.fleet.get("beta").cfg.WorkDir, "logs", "ready")
	for time.Now().Before(deadline) {
		_, ea := os.Stat(aReady)
		_, eb := os.Stat(bReady)
		if ea == nil && eb == nil {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if err := os.WriteFile(gate, []byte("go\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	h.waitRaceFinished(t, 10*time.Second)

	aOut := strings.TrimSpace(mustReadFile(t, filepath.Join(h.root.fleet.get("alpha").cfg.WorkDir, "logs", "race_outcome.txt")))
	bOut := strings.TrimSpace(mustReadFile(t, filepath.Join(h.root.fleet.get("beta").cfg.WorkDir, "logs", "race_outcome.txt")))
	deployed := 0
	released := 0
	for _, o := range []string{aOut, bOut} {
		switch o {
		case "DEPLOYED_OK":
			deployed++
		case "COLLISION_RELEASED":
			released++
		default:
			t.Fatalf("unexpected collision outcome %q (alpha=%q beta=%q)", o, aOut, bOut)
		}
	}
	if deployed != 1 || released != 1 {
		t.Fatalf("expected exactly 1 winner deployed and 1 collision loser released, got alpha=%q beta=%q", aOut, bOut)
	}
}

func TestFleetRaceOneFailsOtherContinuesAndWins(t *testing.T) {
	script := `#!/bin/sh
set -u
LOG_DIR="$COLAB_WORKDIR/logs"
mkdir -p "$LOG_DIR"
if [ "$COLAB_ACCOUNT" = "acc1" ]; then
  echo "[start_g4] ERROR: Colab 账号认证/配置异常（不可重试），立即停止抢占：expired"
  exit 2
fi
echo "[start_g4] G4 allocate attempt 1 (timeout=600s)"
sleep 0.25
echo "[start_g4] G4 allocated on attempt 1"
sleep 0.1
echo "DEPLOYED_OK" > "$LOG_DIR/race_outcome.txt"
exit 0
`
	h := newRaceTestHarness(t, script)
	started, notice := h.root.fleet.startRace(h.ctx, 10, 0, true, nil)
	if !started || notice != "" {
		t.Fatalf("startRace failed: started=%v notice=%q", started, notice)
	}
	h.waitRaceFinished(t, 10*time.Second)

	bOut := strings.TrimSpace(mustReadFile(t, filepath.Join(h.root.fleet.get("beta").cfg.WorkDir, "logs", "race_outcome.txt")))
	if bOut != "DEPLOYED_OK" {
		t.Fatalf("expected beta to survive alpha auth failure and win, got %q", bOut)
	}
	finalTxt := h.lastSentText()
	if !strings.Contains(finalTxt, "多账号竞速部署已完成") || !strings.Contains(finalTxt, "beta") || !strings.Contains(finalTxt, "❌") {
		t.Fatalf("expected final card showing beta success and alpha failure, got:\n%s", finalTxt)
	}
}

func TestFleetRaceUserCancelBeforeWinnerReleasesAll(t *testing.T) {
	script := `#!/bin/sh
set -u
LOG_DIR="$COLAB_WORKDIR/logs"
mkdir -p "$LOG_DIR"
OUT_MARKER="$LOG_DIR/race_outcome.txt"
on_term() {
  if ls "$LOG_DIR"/cancel_release_* >/dev/null 2>&1; then
    echo "RELEASED" > "$OUT_MARKER"
  else
    echo "KEPT" > "$OUT_MARKER"
  fi
  exit 143
}
trap on_term TERM INT
echo "[start_g4] G4 allocate attempt 1 (timeout=600s)"
touch "$LOG_DIR/queuing"
i=0
while [ "$i" -lt 100 ]; do
  sleep 0.1
  i=$((i + 1))
done
exit 1
`
	h := newRaceTestHarness(t, script)
	started, notice := h.root.fleet.startRace(h.ctx, 10, 0, true, nil)
	if !started || notice != "" {
		t.Fatalf("startRace failed: started=%v notice=%q", started, notice)
	}

	// Wait until both are queuing before cancelling.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		_, ea := os.Stat(filepath.Join(h.root.fleet.get("alpha").cfg.WorkDir, "logs", "queuing"))
		_, eb := os.Stat(filepath.Join(h.root.fleet.get("beta").cfg.WorkDir, "logs", "queuing"))
		if ea == nil && eb == nil {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}

	stopped, kept, _ := h.root.fleet.cancelActiveRace(0, "auto")
	if !stopped || kept {
		t.Fatalf("expected stopped=true kept=false before any winner, got stopped=%v kept=%v", stopped, kept)
	}
	h.waitRaceFinished(t, 10*time.Second)

	aOut := strings.TrimSpace(mustReadFile(t, filepath.Join(h.root.fleet.get("alpha").cfg.WorkDir, "logs", "race_outcome.txt")))
	bOut := strings.TrimSpace(mustReadFile(t, filepath.Join(h.root.fleet.get("beta").cfg.WorkDir, "logs", "race_outcome.txt")))
	if aOut != "RELEASED" || bOut != "RELEASED" {
		t.Fatalf("expected both racers released on user cancel, got alpha=%q beta=%q", aOut, bOut)
	}
	finalTxt := h.lastSentText()
	if !strings.Contains(finalTxt, "多账号竞速已取消") {
		t.Fatalf("expected cancelled final card, got:\n%s", finalTxt)
	}
}

func TestFleetRaceRejectsInsufficientIdleInstances(t *testing.T) {
	script := "#!/bin/sh\nexit 0\n"
	h := newRaceTestHarness(t, script)
	// Requesting a single instance must be rejected cleanly.
	started, notice := h.root.fleet.startRace(h.ctx, 10, 0, true, []string{"alpha"})
	if started || !strings.Contains(notice, "至少需要 2 个") {
		t.Fatalf("expected rejection for single instance, got started=%v notice=%q", started, notice)
	}
	// Unknown instance name must be rejected cleanly.
	started, notice = h.root.fleet.startRace(h.ctx, 10, 0, true, []string{"alpha", "nonexistent"})
	if started || !strings.Contains(notice, "未找到实例") {
		t.Fatalf("expected rejection for unknown instance, got started=%v notice=%q", started, notice)
	}
}

func TestFleetRaceCardsValidTelegramHTML(t *testing.T) {
	now := time.Date(2026, 12, 26, 17, 0, 0, 0, time.UTC)
	items := []FleetInstanceSummary{
		{
			Name:  "main",
			State: config.BotStateData{ActiveAccount: "acc1", SessionName: "g4_unbound"},
			Snap:  colab.Snapshot{PublicURL: "https://a.example.invalid", Accounts: []colab.AccountUsage{{Account: "acc1", AuthState: "ok", HasBalance: true, Balance: 200}}},
		},
		{
			Name:  "domomidoo",
			State: config.BotStateData{ActiveAccount: "acc2", SessionName: "g4_domomidoo"},
			Snap:  colab.Snapshot{PublicURL: "http://127.0.0.1:18095", Accounts: []colab.AccountUsage{{Account: "acc2", AuthState: "ok", HasBalance: true, Balance: 2200}}},
		},
	}

	// 1. Fleet console with 2 idle instances shows race button.
	body, kb := RenderFleetCardWithRace(items, nil, 0, "webhook", now, nil)
	if err := validateTelegramHTML(body); err != nil {
		t.Fatalf("RenderFleetCardWithRace idle invalid HTML: %v", err)
	}
	foundRaceBtn := false
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "fleet:race" {
				foundRaceBtn = true
			}
		}
	}
	if !foundRaceBtn {
		t.Fatalf("expected fleet:race button when >=2 idle instances exist: %+v", kb.InlineKeyboard)
	}

	// 2. Fleet console with active race shows banner and cancel button.
	activeSummary := &FleetRaceSummary{
		ID:            12345,
		StartedAt:     now.Add(-2 * time.Minute),
		Participants:  []string{"main", "domomidoo"},
		TotalAttempts: 12,
	}
	bodyActive, kbActive := RenderFleetCardWithRace(items, nil, 0, "webhook", now, activeSummary)
	if err := validateTelegramHTML(bodyActive); err != nil {
		t.Fatalf("RenderFleetCardWithRace active invalid HTML: %v", err)
	}
	if !strings.Contains(bodyActive, "多账号竞速排队中") {
		t.Fatalf("expected active race banner in fleet card: %s", bodyActive)
	}
	foundCancelBtn := false
	for _, row := range kbActive.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "fleet:race:cancel:12345" {
				foundCancelBtn = true
			}
		}
	}
	if !foundCancelBtn {
		t.Fatalf("expected fleet:race:cancel:12345 button during active race: %+v", kbActive.InlineKeyboard)
	}

	// 3. Progress & final cards across states (including HTML special chars).
	r := &fleetRace{
		id:        999,
		startedAt: now.Add(-3 * time.Minute),
		members: []*raceMember{
			{name: "main", account: "acc1", status: raceStatusQueuing, attempts: 7, lastStage: "503 <retry> & wait"},
			{name: "domomidoo", account: "acc2", status: raceStatusFailed, attempts: 3, lastErr: "auth <err> & 401"},
		},
	}
	pTxt, _ := renderRaceProgressCard(r, []string{"skip<1>"}, []string{"combo <auto>"})
	if err := validateTelegramHTML(pTxt); err != nil {
		t.Fatalf("renderRaceProgressCard queuing invalid HTML: %v\n%s", err, pTxt)
	}
	r.winner = "main"
	r.members[0].status = raceStatusWinner
	r.members[0].g4Allocated = true
	r.members[0].g4GPUName = "NVIDIA RTX PRO 6000 Blackwell"
	pWinTxt, _ := renderRaceProgressCard(r, nil, nil)
	if err := validateTelegramHTML(pWinTxt); err != nil {
		t.Fatalf("renderRaceProgressCard winner invalid HTML: %v\n%s", err, pWinTxt)
	}
	r.members[0].keptG4 = true
	r.members[0].status = raceStatusFailed
	r.members[0].lastErr = "boot <fail> & timeout"
	fKeptTxt, _ := renderRaceFinalCard(r, nil, nil)
	if err := validateTelegramHTML(fKeptTxt); err != nil {
		t.Fatalf("renderRaceFinalCard keptG4 invalid HTML: %v\n%s", err, fKeptTxt)
	}
}

func mustReadFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return string(b)
}
