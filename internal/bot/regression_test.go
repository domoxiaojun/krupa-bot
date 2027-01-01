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

func TestAllocationWaitCardTextUsesLiveTaskState(t *testing.T) {
	task := colab.TaskStatus{
		Running:       true,
		StartedAt:     time.Now().Add(-90 * time.Minute),
		AllocAttempts: 14,
		RecentLines:   []string{"[start_g4] G4 allocate attempt 14", "[start_g4] G4 retry attempt=14 http=503 ms=30250 range=300-600 delay=477 next=1760000000"},
	}
	got := allocationWaitCardText("domomidoo", task)
	for _, want := range []string{"domomidoo", "累计申请 14 次", "HTTP 503", "下次申请"} {
		if !strings.Contains(got, want) {
			t.Fatalf("live allocation card missing %q in %s", want, got)
		}
	}
}

func TestAllocationStagesDoNotConfusePollingWithPOST(t *testing.T) {
	ts := colab.TaskStatus{Running: true, StartedAt: time.Now().Add(-3 * time.Hour), AllocBackend: "public", AllocPosts: 2, AllocAttempts: 19, AllocResult: "NO_RUNTIMES", AllocHistory: "1/8", RecentLines: []string{"[start_g4] G4 retry attempt=19 http=0 ms=0 range=60-120 delay=90 next=1999999999"}}
	got := allocationWaitCardText("main", ts)
	for _, want := range []string{"公开 API", "创建请求 2 次", "24h 成功/提交 1/8", "暂无 G4 容量", "累计轮次 19"} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %q in %s", want, got)
		}
	}
	ts.G4Allocated = true
	if got = allocationWaitCardText("main", ts); strings.Contains(got, "暂未分配") || !strings.Contains(got, "已获得 G4") {
		t.Fatal(got)
	}
	ts.Running = false
	ts.LastErr = context.Canceled.Error()
	if got = allocationWaitCardText("main", ts); strings.Contains(got, "下次申请") || !strings.Contains(got, "已取消") {
		t.Fatal(got)
	}
}

func TestHasActiveLoginPurgesExpired(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
	msg, err := b.mgr.EnsureValidModelComfyCombo()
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
	t.Parallel()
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
	t.Parallel()
	for _, pack := range []string{"qwen_image", "qwen_image_unc", "noobai", "wan22_hq", "ltx25_unc", "wan22_fp8"} {
		if got := comfyPackShortLabel(pack); got == "" || got == pack {
			t.Fatalf("short label missing for %s: %q", pack, got)
		}
		if got := comfyPackDisplayLabel(pack); got == "" || got == pack {
			t.Fatalf("display label missing for %s: %q", pack, got)
		}
	}
}

func TestConfigApplyStatusBootReadyNilDoesNotFalseGreen(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
	dir := t.TempDir()
	skill := filepath.Join(dir, "skill")
	if err := os.MkdirAll(filepath.Join(skill, "scripts"), 0o700); err != nil {
		t.Fatal(err)
	}
	releaseFile := filepath.Join(dir, "release")
	script := "#!/bin/sh\necho 'stage <redacted> <b>bad</b>'\nwhile [ ! -f '" + releaseFile + "' ]; do sleep 0.02; done\n"
	if err := os.WriteFile(filepath.Join(skill, "scripts", "ctl_g4.sh"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	gotEscaped := make(chan struct{}, 1)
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
			if strings.Contains(req.Text, "&lt;redacted&gt;") {
				select {
				case gotEscaped <- struct{}{}:
				default:
				}
			}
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
	mgr := colab.NewManager(cfg, st)
	mgr.SetProgressIntervalForTest(20 * time.Millisecond)
	b := New(cfg, st, tgapi.NewClient(api.URL, "tok"), mgr)
	b.streamMinGap = 20 * time.Millisecond
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	b.launchStreamTask(ctx, 100, 0, true, "运维任务", "ctl_g4.sh", []string{"noop"})
	defer func() {
		_ = os.WriteFile(releaseFile, []byte("ok"), 0o600)
		_ = mgr.WaitTaskDone(context.Background())
	}()

	select {
	case <-gotEscaped:
		return
	case <-time.After(2 * time.Second):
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

func TestOAuthCodeMessageDeletedAndRedacted(t *testing.T) {
	dir := t.TempDir()
	binDir := filepath.Join(dir, "bin")
	if err := os.MkdirAll(binDir, 0o700); err != nil {
		t.Fatal(err)
	}
	// Fake colab CLI that echoes the passed --code back on stderr and fails.
	fakeColab := "#!/bin/sh\necho \"ERROR: invalid grant for code=$*\" >&2\nexit 1\n"
	if err := os.WriteFile(filepath.Join(binDir, "colab"), []byte(fakeColab), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+":"+os.Getenv("PATH"))

	const (
		uid       = int64(7070)
		oauthCode = "4/0AeaYSHB_testSecretOAuth+Code.12345"
	)
	var (
		mu         sync.Mutex
		deletedIDs []int
		sentTexts  []string
	)
	tgSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		switch {
		case strings.HasSuffix(r.URL.Path, "/deleteMessage"):
			if id, ok := body["message_id"].(float64); ok {
				deletedIDs = append(deletedIDs, int(id))
			}
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			if txt, ok := body["text"].(string); ok {
				sentTexts = append(sentTexts, txt)
			}
		}
		mu.Unlock()
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":50}}`))
	}))
	defer tgSrv.Close()

	cfg := &config.Config{WorkDir: dir, AllowedUsers: map[int64]bool{uid: true}, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient(tgSrv.URL, "dummy-tg"), colab.NewManager(cfg, st))
	b.pendingLogin[uid] = pendingLogin{account: "acc1", expiresAt: time.Now().Add(5 * time.Minute)}

	b.handleMessage(context.Background(), &tgapi.Message{
		MessageID: 321,
		From:      &tgapi.User{ID: uid},
		Chat:      tgapi.Chat{ID: uid, Type: "private"},
		Text:      oauthCode,
	})

	mu.Lock()
	defer mu.Unlock()
	if len(deletedIDs) == 0 || deletedIDs[0] != 321 {
		t.Fatalf("expected plaintext OAuth code message 321 deleted, got %v", deletedIDs)
	}
	for _, txt := range sentTexts {
		if strings.Contains(txt, oauthCode) {
			t.Fatalf("plaintext OAuth code leaked into reply message: %q", txt)
		}
	}
}
