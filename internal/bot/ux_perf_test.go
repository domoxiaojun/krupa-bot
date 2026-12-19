package bot

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

func TestColdHardwareTabReturnsLoadingCardImmediately(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	var (
		mu      sync.Mutex
		edits   []string
		answers []string
	)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "answerCallbackQuery"):
			var req struct {
				Text string `json:"text"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			answers = append(answers, req.Text)
			mu.Unlock()
		case strings.HasSuffix(r.URL.Path, "editMessageText"):
			var req struct {
				Text string `json:"text"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			edits = append(edits, req.Text)
			mu.Unlock()
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()

	cfg := &config.Config{WorkDir: dir, AllowedUsers: map[int64]bool{10: true}, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient(api.URL, "token"), colab.NewManager(cfg, st))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	start := time.Now()
	b.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq-hw-cold",
		From:    tgapi.User{ID: 10},
		Data:    "tab:hw",
		Message: &tgapi.Message{MessageID: 42, Chat: tgapi.Chat{ID: 10, Type: "private"}},
	})
	elapsed := time.Since(start)
	if elapsed > 200*time.Millisecond {
		t.Fatalf("cold tab:hw blocked for %v; expected instant (<200ms) loading card", elapsed)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(answers) == 0 || len(edits) == 0 {
		t.Fatalf("expected immediate callback answer and loading edit; answers=%v edits=%d", answers, len(edits))
	}
	if !strings.Contains(edits[0], "正在采集远端 GPU") {
		t.Fatalf("expected hardware loading placeholder on first edit, got %q", edits[0])
	}
}

func TestStaleSWRDoesNotOverwriteNewerCardAndKeepaliveGuard(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	var (
		mu      sync.Mutex
		edits   []string
		answers []string
	)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "answerCallbackQuery"):
			var req struct {
				Text string `json:"text"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			answers = append(answers, req.Text)
			mu.Unlock()
		case strings.HasSuffix(r.URL.Path, "editMessageText"):
			var req struct {
				Text string `json:"text"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			edits = append(edits, req.Text)
			mu.Unlock()
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()

	cfg := &config.Config{WorkDir: dir, AllowedUsers: map[int64]bool{10: true}, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient(api.URL, "token"), colab.NewManager(cfg, st))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// 1. Out-of-order SWR update must be dropped once a newer seq arrives for the same card.
	oldSeq := b.nextCardSeq(10, 99)
	releaseSlow := make(chan struct{})
	doneSlow := make(chan struct{})
	b.scheduleSWRUpdate(ctx, 10, 99, oldSeq, "old-body", nil, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
		defer close(doneSlow)
		<-releaseSlow
		return "STALE-OVERWRITE", nil
	})
	_ = b.nextCardSeq(10, 99) // simulate user navigating to another tab on msg 99
	close(releaseSlow)
	<-doneSlow
	time.Sleep(30 * time.Millisecond)
	mu.Lock()
	for _, e := range edits {
		if strings.Contains(e, "STALE-OVERWRITE") {
			mu.Unlock()
			t.Fatalf("stale SWR overwrote newer card state: %v", edits)
		}
	}
	mu.Unlock()

	// 2. Concurrent keepalive click must be rejected immediately by atomic guard.
	b.keepaliveInFlight.Store(true)
	b.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq-ka-dup",
		From:    tgapi.User{ID: 10},
		Data:    "act:keepalive_now",
		Message: &tgapi.Message{MessageID: 99, Chat: tgapi.Chat{ID: 10, Type: "private"}},
	})
	b.keepaliveInFlight.Store(false)

	mu.Lock()
	gotDupGuard := false
	for _, a := range answers {
		if strings.Contains(a, "检测中") {
			gotDupGuard = true
			break
		}
	}
	mu.Unlock()
	if !gotDupGuard {
		t.Fatalf("expected duplicate keepalive guard toast, got answers=%v", answers)
	}
}

func TestMobileFriendlyButtonLayoutAndCallbackCompatibility(t *testing.T) {
	snap := colab.Snapshot{
		CollectedAt:    time.Now(),
		PublicURL:      "https://gpu.example.com",
		HealthOK:       true,
		ModelsOK:       true,
		HealthStatus:   200,
		ModelsStatus:   200,
		ModelAlias:     "qwen4",
		KVDtype:        "nvfp4",
		ComfyUIEnabled: true,
		ComfyUIPacks:   "adult",
		AudioEnabled:   true,
		AudioPacks:     "standard",
		AudioResidency: "ondemand",
		Env:            colab.EnvStatus{TunnelMode: "cf", HasBasaltKey: true, HasTunnelToken: true},
	}
	st := config.BotStateData{
		ActiveAccount:       "acc1",
		SessionName:         "g4_main",
		ModelPreset:         "unbound-nvfp4-q8ple",
		ModelPresetSelected: true,
		KVDtype:             "nvfp4",
		RAGEnabled:          "0",
		ComfyUIEnabled:      "1",
		ComfyUIPacks:        "adult",
		AudioEnabled:        "1",
		AudioPacks:          "standard",
		AudioResidency:      "ondemand",
	}

	// Verify key interactive cards never exceed 2 buttons per row (mobile truncation guard)
	// and preserve all backward-compatible callback_data payloads.
	twoColCards := []struct {
		name         string
		fn           func() (string, *tgapi.InlineKeyboardMarkup)
		wantCallback []string
	}{
		{
			"Home",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderHomeCard(snap, st) },
			[]string{"act:restart_basalt", "confirm:stop", "tab:models", "tab:schedule", "tab:hw", "tab:manage", "tab:logs:basalt:50", "tab:bench", "tab:accounts", "fleet:list"},
		},
		{
			"ModelsHub",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderModelsCard(snap, st) },
			[]string{"combo:plan_b_adult", "combo:plan_c_anime", "combo:plan_d_photo", "combo:plan_a", "combo:pure_unbound", "combo:pure_mxfp8", "tab:models:llm", "tab:models:comfy", "tab:models:audio", "tab:models:rag", "hf:panel", "act:prune_models", "act:restart_basalt", "act:rebuild_basalt"},
		},
		{
			"ModelsComfy",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderModelsComfyCard(snap, st) },
			[]string{"comfy:set:adult", "comfy:set:adult_fp8", "comfy:set:anime", "comfy:set:photo", "comfy:set:adult_img", "comfy:set:off", "comfy:set:all", "comfy:set:krea2", "comfy:set:ltx25", "hf:panel", "act:restart_basalt", "tab:models", "tab:home"},
		},
		{
			"ModelsRAG",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderModelsRAGCard(snap, st) },
			[]string{"rag:set:1", "rag:set:0", "act:restart_basalt", "tab:models", "tab:home"},
		},
		{
			"ModelsAudio",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderModelsAudioCard(snap, st) },
			[]string{"audio:set:standard", "audio:set:full", "audio:set:asr", "audio:set:tts", "audio:residency:ondemand", "audio:residency:resident", "audio:set:off", "act:restart_basalt"},
		},
		{
			"Schedule",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderScheduleCard(snap, st, "Asia/Shanghai") },
			[]string{"sched:set:ka:1", "sched:set:regrab:1", "sched:set:duty:1", "act:keepalive_now", "duty:edit", "setting:interval", "setting:ccu", "refresh:schedule"},
		},
		{
			"Bench",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderBenchCard(snap) },
			[]string{"act:smoke", "act:bench_quick", "refresh:bench"},
		},
	}

	for _, tc := range twoColCards {
		body, kb := tc.fn()
		if tgapi.UTF16Len(body) > tgapi.MaxMessageUTF16 {
			t.Fatalf("%s exceeds Telegram UTF-16 limit: %d", tc.name, tgapi.UTF16Len(body))
		}
		foundCB := map[string]bool{}
		for rIdx, row := range kb.InlineKeyboard {
			if len(row) > 2 {
				t.Fatalf("%s row %d has %d buttons (>2 mobile limit): %+v", tc.name, rIdx, len(row), row)
			}
			for _, btn := range row {
				if btn.CallbackData == "" {
					continue
				}
				foundCB[btn.CallbackData] = true
				scoped := btn.CallbackData
				if !strings.HasPrefix(scoped, "fleet:") {
					scoped = "i:prod-gpu-1:" + scoped
				}
				if len(scoped) > 64 {
					t.Fatalf("%s callback exceeds 64B: %q", tc.name, scoped)
				}
			}
		}
		for _, want := range tc.wantCallback {
			if !foundCB[want] {
				t.Fatalf("%s missing backward-compatible callback %q", tc.name, want)
			}
		}
	}

	// Verify Fleet card also keeps instance action rows concise (<=2 cols when online/idle).
	_, fleetKB := RenderFleetCard([]FleetInstanceSummary{{
		Name:    "main",
		State:   st,
		Snap:    snap,
		HasSnap: true,
	}}, nil, 0, "webhook", time.Now())
	if len(fleetKB.InlineKeyboard[0]) > 2 {
		t.Fatalf("fleet online instance row has %d buttons (>2): %+v", len(fleetKB.InlineKeyboard[0]), fleetKB.InlineKeyboard[0])
	}
}

func TestCallbackDuringLong429CooldownAlertsImmediately(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	var (
		mu         sync.Mutex
		editCalls  int
		alertTexts []string
		alertFlags []bool
	)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "answerCallbackQuery"):
			var req struct {
				Text      string `json:"text"`
				ShowAlert bool   `json:"show_alert"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			alertTexts = append(alertTexts, req.Text)
			alertFlags = append(alertFlags, req.ShowAlert)
			mu.Unlock()
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		case strings.HasSuffix(r.URL.Path, "editMessageText"), strings.HasSuffix(r.URL.Path, "sendMessage"):
			mu.Lock()
			editCalls++
			mu.Unlock()
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 12000","parameters":{"retry_after":12000}}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		}
	}))
	defer api.Close()

	cfg := &config.Config{WorkDir: dir, AllowedUsers: map[int64]bool{10: true}, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	client := tgapi.NewClient(api.URL, "token")
	b := New(cfg, st, client, colab.NewManager(cfg, st))
	ctx := context.Background()

	// Prime long cooldown via one 429 response.
	_, _ = client.SendMessage(ctx, tgapi.SendMessageReq{ChatID: 10, Text: "prime"})

	t0 := time.Now()
	b.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq-429-alert",
		From:    tgapi.User{ID: 10},
		Data:    "tab:home",
		Message: &tgapi.Message{MessageID: 42, Chat: tgapi.Chat{ID: 10, Type: "private"}},
	})
	if elapsed := time.Since(t0); elapsed > 500*time.Millisecond {
		t.Fatalf("callback during 429 cooldown blocked for %v", elapsed)
	}

	mu.Lock()
	defer mu.Unlock()
	if editCalls != 1 {
		t.Fatalf("expected 0 extra editMessageText calls during active cooldown (only 1 priming send), got %d", editCalls)
	}
	if len(alertTexts) != 1 || !alertFlags[0] || !strings.Contains(alertTexts[0], "限流冷却中") {
		t.Fatalf("expected single show_alert cooldown notice, got texts=%v flags=%v", alertTexts, alertFlags)
	}
}
