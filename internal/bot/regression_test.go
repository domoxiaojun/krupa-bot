package bot

import (
	"context"
	"encoding/json"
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

func TestHasActiveLoginPurgesExpired(t *testing.T) {
	cfg := &config.Config{WorkDir: t.TempDir(), Location: time.UTC}
	st := config.DefaultState(filepath.Join(cfg.WorkDir, "bot_state.json"))
	b := New(cfg, st, tgapi.NewClient("http://127.0.0.1:1", "tok"), colab.NewManager(cfg, st))
	uid := int64(42)
	b.pendingLogin[uid] = pendingLogin{account: "acc1", expiresAt: time.Now().Add(-time.Minute)}
	if b.hasActiveLogin(uid) {
		t.Fatal("expired pendingLogin reported active")
	}
	if _, ok := b.pendingLogin[uid]; ok {
		t.Fatal("expired pendingLogin was not purged")
	}
	b.pendingLogin[uid] = pendingLogin{account: "acc1", expiresAt: time.Now().Add(time.Minute)}
	if !b.hasActiveLogin(uid) {
		t.Fatal("live pendingLogin reported inactive")
	}
}

func TestEnsureValidComfyModelComboOnBot(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, ".env"), []byte("COMFYUI_ENABLED=1\nCOMFYUI_PACKS=adult\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: dir, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Update(func(d *config.BotStateData) {
		d.ModelPreset = "official-mxfp8"
		d.ModelPresetSelected = true
	}); err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient("http://127.0.0.1:1", "tok"), colab.NewManager(cfg, st))
	msg, err := b.ensureValidComfyModelCombo()
	if err != nil {
		t.Fatal(err)
	}
	if msg == "" {
		t.Fatal("expected auto-correction message")
	}
	if got := st.Snapshot().ModelPreset; got != "unbound-nvfp4-q8ple" {
		t.Fatalf("preset=%q want unbound-nvfp4-q8ple", got)
	}
}

func TestRenderLogsViewExpandedToggle(t *testing.T) {
	body, kb := renderLogsView("task", 50, "line one\nline two", false, nil, time.Now())
	_ = body
	found := false
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if btn.Text == "查看明细" && btn.CallbackData == "tab:logs:task:50:raw" {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("summary view must toggle to raw (查看明细 -> tab:logs:task:50:raw): %+v", kb.InlineKeyboard)
	}
	_, kb = renderLogsView("task", 50, "line one\nline two", true, nil, time.Now())
	found = false
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if btn.Text == "查看摘要" && btn.CallbackData == "tab:logs:task:50" {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("expanded view must toggle back to summary (查看摘要 -> tab:logs:task:50): %+v", kb.InlineKeyboard)
	}
}

func TestComfyPackLabelsCoverIndividualPacks(t *testing.T) {
	for _, pack := range []string{"noobai", "chroma", "illustrious", "anima", "zimage", "wan22_hq", "wan22_fp8"} {
		if got := comfyPackShortLabel(pack); got == "" || got == pack {
			t.Fatalf("short label missing for %s: %q", pack, got)
		}
		if got := comfyPackDisplayLabel(pack); got == "" || got == pack {
			t.Fatalf("display label missing for %s: %q", pack, got)
		}
	}
}

func TestConfigApplyStatusBootReadyNilDoesNotFalseGreen(t *testing.T) {
	base := colab.Snapshot{
		HealthOK:       true,
		ModelAlias:     "qwen4",
		Models:         []string{"qwen4"},
		RAG:            &colab.RAGHealthInfo{Enabled: false},
		ComfyUI:        &colab.ComfyUIHealthInfo{Enabled: false},
		ModelHFRepo:    "nokeepai/Qwen4-35B-A3B-Unbound-Basalt",
		ModelName:      "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt",
		ModelSource:    "hf",
		RAGEnabled:     false,
		ComfyUIEnabled: false,
		KVDtype:        "nvfp4",
	}
	base.Env.TunnelMode = "cf"
	base.Env.ModelSource = "hf"
	base.Env.ModelHFRepo = base.ModelHFRepo
	base.Env.ModelAlias = base.ModelAlias
	st := config.BotStateData{ModelPreset: "unbound-nvfp4-q8ple", ModelPresetSelected: true, RAGEnabled: "0", ComfyUIEnabled: "0", KVDtype: "nvfp4"}
	text, drift := configApplyStatus(base, st)
	if drift || !strings.HasPrefix(text, "🟢") {
		t.Fatalf("expected green in-sync when alias present, got %q drift=%v", text, drift)
	}
	base.Models = []string{"some-other-model"}
	text, drift = configApplyStatus(base, st)
	if !drift || !strings.Contains(text, "模型/别名") {
		t.Fatalf("expected model/alias drift when alias missing from /v1/models, got %q drift=%v", text, drift)
	}
}

func TestLiveCardEscapesRedactedStageHTML(t *testing.T) {
	dir := t.TempDir()
	skill := filepath.Join(dir, "skill")
	if err := os.MkdirAll(filepath.Join(skill, "scripts"), 0o700); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\necho 'stage <redacted> <b>bad</b>'\nsleep 2.2\n"
	if err := os.WriteFile(filepath.Join(skill, "scripts", "ctl_g4.sh"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var texts []string
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Text string `json:"text"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Text != "" {
			mu.Lock()
			texts = append(texts, req.Text)
			mu.Unlock()
		}
		if strings.HasSuffix(r.URL.Path, "sendMessage") {
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":9}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()
	cfg := &config.Config{WorkDir: dir, SkillDir: skill, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient(api.URL, "tok"), colab.NewManager(cfg, st))
	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
	defer cancel()
	b.launchStreamTask(ctx, 100, 0, true, "运维任务", "ctl_g4.sh", []string{"noop"})
	deadline := time.Now().Add(6 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		for _, txt := range texts {
			if strings.Contains(txt, "&lt;redacted&gt;") {
				mu.Unlock()
				return
			}
		}
		mu.Unlock()
		time.Sleep(25 * time.Millisecond)
	}
	mu.Lock()
	defer mu.Unlock()
	for _, txt := range texts {
		if strings.Contains(txt, "<redacted>") || strings.Contains(txt, "<b>bad</b>") {
			t.Fatalf("unescaped log HTML leaked into live card: %q", txt)
		}
	}
	t.Fatalf("expected escaped <redacted> stage output in live card, got %v", texts)
}
