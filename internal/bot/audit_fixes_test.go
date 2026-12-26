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

func TestFleetAddNeverPersistsPendingKeyAndMigratesOfflinePending(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2 acc3")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("BASALT_KEY", "")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	f, _ := settingsFixture(t, dir)
	if err := f.add([]string{"alpha", "acc2", "official-nvfp4", "cf:alpha.example.invalid"}); err != nil {
		t.Fatalf("add alpha failed: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "instances", "alpha", "instance.json"))
	if err != nil {
		t.Fatal(err)
	}
	var saved config.Instance
	if err := json.Unmarshal(raw, &saved); err != nil {
		t.Fatal(err)
	}
	if saved.Key == "" || saved.Key == "pending" || len(saved.Key) < 32 {
		t.Fatalf("expected generated non-pending BASALT_KEY, got %q", saved.Key)
	}

	// Create a legacy offline instance with Key=="pending" and verify EnableFleet migrates it.
	legacyDir := filepath.Join(dir, "instances", "legacy")
	if err := os.MkdirAll(filepath.Join(legacyDir, "logs"), 0o700); err != nil {
		t.Fatal(err)
	}
	legacyInst := config.Instance{Name: "legacy", Account: "acc3", Route: "cf:legacy.example.invalid", Key: "pending"}
	b, _ := json.Marshal(legacyInst)
	if err := os.WriteFile(filepath.Join(legacyDir, "instance.json"), b, 0o600); err != nil {
		t.Fatal(err)
	}
	st := config.DefaultState(filepath.Join(legacyDir, "bot_state.json"))
	if err := st.Update(func(d *config.BotStateData) {
		d.ActiveAccount = "acc3"
		d.SessionName = "g4_legacy"
	}); err != nil {
		t.Fatal(err)
	}

	cfg := &config.Config{
		WorkDir:      dir,
		SkillDir:     dir,
		AllowedUsers: map[int64]bool{10: true},
		Location:     time.UTC,
		TZ:           "UTC",
	}
	rootSt, _ := config.LoadState(dir)
	root := New(cfg, rootSt, tgapi.NewClient("http://127.0.0.1:1", "tok"), colab.NewManager(cfg, rootSt))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := root.EnableFleet(ctx); err != nil {
		t.Fatalf("EnableFleet failed: %v", err)
	}
	rawAfter, err := os.ReadFile(filepath.Join(legacyDir, "instance.json"))
	if err != nil {
		t.Fatal(err)
	}
	var migrated config.Instance
	if err := json.Unmarshal(rawAfter, &migrated); err != nil {
		t.Fatal(err)
	}
	if migrated.Key == "pending" || len(migrated.Key) < 32 {
		t.Fatalf("expected offline legacy pending key to be migrated, got %q", migrated.Key)
	}
}

func TestConfigApplyStatusDetectsKVPoolDrift(t *testing.T) {
	t.Parallel()
	snap := colab.Snapshot{
		HealthOK:       true,
		ModelsOK:       true,
		ModelName:      "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt",
		KVDtype:        "nvfp4",
		EngineFeatures: "nvfp4 KV · --kv-pool 786432",
		Env: colab.EnvStatus{
			BasaltKVPool: "786432",
		},
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Services: &colab.ServiceMetrics{
				BootReady: &colab.BootReadyInfo{
					Model:   "Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt",
					KVDtype: "nvfp4",
					KVPool:  "524288",
				},
			},
		},
	}
	st := config.BotStateData{
		ModelPreset:         "unbound-nvfp4-q8ple",
		ModelPresetSelected: true,
		KVDtype:             "nvfp4",
		RAGEnabled:          "0",
		ComfyUIEnabled:      "0",
	}
	text, drift := configApplyStatus(snap, st)
	if !drift || !strings.Contains(text, "KV底限") {
		t.Fatalf("expected KV底限 drift, got drift=%v text=%q", drift, text)
	}
	snap.Hardware.Services.BootReady.KVPool = "786432"
	text, drift = configApplyStatus(snap, st)
	if drift {
		t.Fatalf("expected no drift when KVPool matches, got text=%q", text)
	}
}

func TestRenderHomeCardMainCustomSessionHasNoRenameDeleteAndShowsAudio(t *testing.T) {
	t.Parallel()
	snap := colab.Snapshot{
		CollectedAt:    time.Now(),
		PublicURL:      "https://g4.example.com",
		AudioEnabled:   true,
		AudioPacks:     "standard",
		AudioResidency: "ondemand",
	}
	st := config.BotStateData{
		ActiveAccount:  "acc1",
		SessionName:    "g4_prod",
		AudioEnabled:   "1",
		AudioPacks:     "standard",
		AudioResidency: "ondemand",
	}
	body, kb := RenderHomeCardForInstance(snap, st, "main")
	if !strings.Contains(body, "语音:") {
		t.Fatalf("expected Audio status line in RenderHomeCard, got:\n%s", body)
	}
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if strings.HasPrefix(btn.CallbackData, "fleet:rename:") || strings.HasPrefix(btn.CallbackData, "fleet:delete:") {
				t.Fatalf("main instance with custom session g4_prod must not render rename/delete button: %+v", btn)
			}
		}
	}
	manageBody, _ := renderManageCard(snap, "qwen4", st)
	if !strings.Contains(manageBody, "/v1/audio/speech") {
		t.Fatalf("expected Audio endpoints in renderManageCard, got:\n%s", manageBody)
	}
}

func TestResolveComfyModelCorrectionTable(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name       string
		presetID   string
		modelName  string
		hfRepo     string
		packs      string
		selected   bool
		wantTarget string
		wantNeeded bool
	}{
		{"official mxfp8 + official packs", "official-mxfp8", "Qwen4-35B-A3B-MXFP8.basalt", "jesdga/Qwen4-35B-A3B-Basalt", "all", true, "official-nvfp4", true},
		{"official mxfp8 + adult packs", "official-mxfp8", "Qwen4-35B-A3B-MXFP8.basalt", "jesdga/Qwen4-35B-A3B-Basalt", "adult", true, "unbound-nvfp4-q8ple", true},
		{"unbound mxfp8 + official packs", "unbound-mxfp8", "nokeepai_Qwen4-35B-A3B-Unbound-MXFP8.basalt", "geoffsym/nokeepai_Qwen4-35B-A3B-Unbound-MXFP8-basalt", "krea2", true, "unbound-nvfp4-q8ple", true},
		{"unbound nvfp4 already valid", "unbound-nvfp4-q8ple", "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt", "nokeepai/Qwen4-35B-A3B-Unbound-Basalt", "adult", true, "", false},
		{"custom mxfp8 unselected + anime", "official-nvfp4", "custom-MXFP8.basalt", "org/custom", "anime", false, "unbound-nvfp4-q8ple", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotID, _, needed := config.ResolveComfyModelCorrection(tc.presetID, tc.modelName, tc.hfRepo, tc.packs, tc.selected)
			if needed != tc.wantNeeded || gotID != tc.wantTarget {
				t.Fatalf("got (%q, %v), want (%q, %v)", gotID, needed, tc.wantTarget, tc.wantNeeded)
			}
		})
	}
}

func TestRefreshHomeClearsSyncingSuffixWhenUnchanged(t *testing.T) {
	var mu sync.Mutex
	var edits []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		if strings.HasSuffix(r.URL.Path, "/editMessageText") {
			if txt, ok := payload["text"].(string); ok {
				mu.Lock()
				edits = append(edits, txt)
				mu.Unlock()
			}
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer srv.Close()

	dir := t.TempDir()
	t.Setenv("PATH", dir) // no colab binary -> deterministic fast snapshot
	cfg := &config.Config{
		WorkDir:      dir,
		SkillDir:     dir,
		AllowedUsers: map[int64]bool{10: true},
		Location:     time.UTC,
		TZ:           "UTC",
	}
	st := config.DefaultState(filepath.Join(dir, "bot_state.json"))
	mgr := colab.NewManager(cfg, st)
	// Prime snapshot cache so refresh:home hits hasCache==true.
	_ = mgr.CollectSnapshot(context.Background())

	b := New(cfg, st, tgapi.NewClient(srv.URL, "tok"), mgr)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	b.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq1",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 42, Chat: tgapi.Chat{ID: 10, Type: "private"}},
		Data:    "refresh:home",
	})

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := len(edits)
		last := ""
		if n > 0 {
			last = edits[n-1]
		}
		mu.Unlock()
		if n >= 2 && !strings.Contains(last, "正在同步最新状态") {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	mu.Lock()
	defer mu.Unlock()
	t.Fatalf("expected refresh:home SWR to clear syncing suffix even when snapshot unchanged; edits=%d last=%q", len(edits), func() string {
		if len(edits) == 0 {
			return ""
		}
		return edits[len(edits)-1]
	}())
}

func TestFleetGlobalHFRoutingAndDeletedInstanceToast(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	var mu sync.Mutex
	var lastText, lastToast string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		mu.Lock()
		if strings.HasSuffix(r.URL.Path, "/editMessageText") {
			if s, ok := payload["text"].(string); ok {
				lastText = s
			}
		} else if strings.HasSuffix(r.URL.Path, "/answerCallbackQuery") {
			if s, ok := payload["text"].(string); ok {
				lastToast = s
			}
		}
		mu.Unlock()
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer srv.Close()

	cfg := &config.Config{
		WorkDir:      dir,
		SkillDir:     dir,
		AllowedUsers: map[int64]bool{10: true},
		Location:     time.UTC,
		TZ:           "UTC",
	}
	st := config.DefaultState(filepath.Join(dir, "bot_state.json"))
	root := New(cfg, st, tgapi.NewClient(srv.URL, "tok"), colab.NewManager(cfg, st))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := root.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	if err := root.fleet.add([]string{"beta", "acc2", "official-nvfp4", "cf:b.example.invalid"}); err != nil {
		t.Fatal(err)
	}

	// 1. i:beta:hf:panel should route globally without instance header.
	root.handleUpdate(ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{
		ID:      "cb-hf",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 5, Chat: tgapi.Chat{ID: 10, Type: "private"}},
		Data:    "i:beta:hf:panel",
	}})
	mu.Lock()
	gotHF := lastText
	mu.Unlock()
	if strings.Contains(gotHF, "实例 · beta") || !strings.Contains(gotHF, "HuggingFace") {
		t.Fatalf("expected global HF panel without instance scope header, got %q", gotHF)
	}

	// 2. Deleted/missing instance callback should show explicit toast.
	root.handleUpdate(ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{
		ID:      "cb-gone",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 6, Chat: tgapi.Chat{ID: 10, Type: "private"}},
		Data:    "i:ghost:tab:home",
	}})
	mu.Lock()
	gotToast := lastToast
	mu.Unlock()
	if !strings.Contains(gotToast, "ghost") {
		t.Fatalf("expected explicit toast for missing instance ghost, got %q", gotToast)
	}
}

func TestCardTrackerBoundedAndMonotonic(t *testing.T) {
	t.Parallel()
	b := &Bot{cards: &cardTracker{seq: make(map[cardMsgKey]uint64)}}
	first := b.nextCardSeq(10, 1)
	for i := 2; i <= maxTrackedCards+50; i++ {
		b.nextCardSeq(10, i)
	}
	if b.isCardSeqCurrent(10, 1, first) {
		t.Fatal("expected evicted oldest card seq to be invalid")
	}
	if len(b.cards.seq) > maxTrackedCards {
		t.Fatalf("cardTracker exceeded cap: %d > %d", len(b.cards.seq), maxTrackedCards)
	}
	readded := b.nextCardSeq(10, 1)
	if readded <= first {
		t.Fatalf("expected strictly monotonic seq after eviction, got %d <= %d", readded, first)
	}
}

func TestScopedClientIdempotentAndCallbackLengthWithin64Bytes(t *testing.T) {
	t.Parallel()
	root := tgapi.NewClient("http://127.0.0.1:1", "tok")
	scoped := root.Scoped("maxlength12x")
	kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
		{Text: "Login", CallbackData: config.AccountCallback("acc:login:", strings.Repeat("a", 60))},
		{Text: "Stop", CallbackData: stopTarget(config.BotStateData{ActiveAccount: strings.Repeat("b", 60), SessionName: "g4_maxlength12x"})},
		{Text: "Cancel", CallbackData: "cancel:release:1770000000000000000"},
	}}}
	once := scoped.ScopeMarkup(kb)
	twice := scoped.ScopeMarkup(once)
	for i, btn := range twice.InlineKeyboard[0] {
		if btn.CallbackData != once.InlineKeyboard[0][i].CallbackData {
			t.Fatalf("ScopeMarkup not idempotent: %q vs %q", btn.CallbackData, once.InlineKeyboard[0][i].CallbackData)
		}
		if len(btn.CallbackData) > 64 {
			t.Fatalf("callback_data exceeds Telegram 64-byte limit (%d): %q", len(btn.CallbackData), btn.CallbackData)
		}
	}
	if scoped.ScopeText(scoped.ScopeText("hello")) != scoped.ScopeText("hello") {
		t.Fatal("ScopeText is not idempotent")
	}
}

func TestLoadStateNormalizesAudioFields(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	raw := `{"active_account":"acc1","session_name":"g4_main","audio_enabled":"ON","audio_packs":"STANDARD","audio_residency":"GPU_RESIDENT"}`
	if err := os.WriteFile(filepath.Join(dir, "bot_state.json"), []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	d := st.Snapshot()
	if d.AudioEnabled != "1" || d.AudioPacks != "standard" || d.AudioResidency != "resident" {
		t.Fatalf("unexpected normalized audio fields: %+v", d)
	}
}
