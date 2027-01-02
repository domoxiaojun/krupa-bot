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
			[]string{"combo:plan_c_anime", "combo:plan_anime_audio", "combo:plan_b_adult", "combo:plan_d_photo", "combo:plan_a", "combo:pure_unbound", "combo:pure_mxfp8", "tab:models:llm", "tab:models:comfy", "tab:models:audio", "tab:models:rag", "hf:panel", "act:prune_models", "act:restart_basalt", "act:rebuild_basalt"},
		},
		{
			"ModelsComfy",
			func() (string, *tgapi.InlineKeyboardMarkup) { return RenderModelsComfyCard(snap, st) },
			[]string{"comfy:toggle:anima", "comfy:toggle:illustrious", "comfy:toggle:qwen_image_unc", "comfy:toggle:qwen_image", "comfy:toggle:noobai", "comfy:toggle:ltx25_unc", "comfy:toggle:wan22_hq", "comfy:set:anime_silent", "comfy:set:anime_audio", "comfy:set:adult", "comfy:set:adult_omni", "comfy:set:photo", "comfy:set:omni_img", "comfy:set:off", "comfy:set:all", "hf:panel", "act:restart_basalt", "tab:models", "tab:home"},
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
	if editCalls > 3 {
		t.Fatalf("expected bounded direct calls (no 30s retry storm), got %d", editCalls)
	}
	if len(alertTexts) != 1 || alertFlags[0] {
		t.Fatalf("expected single non-blocking callback ack without cooldown popup, got texts=%v flags=%v", alertTexts, alertFlags)
	}
}

func TestResourceBudgetEstimatorWarnsOnVRAMAndDiskOverflow(t *testing.T) {
	t.Parallel()
	snap := colab.Snapshot{
		Preset: config.BuiltinModelPresets[3], // unbound-nvfp4-q8ple (44.6G)
	}
	// 1. Comfortable custom combo: NVFP4 + Qwen-Image Uncensored + LTX-2.5 Uncensored, RAG off.
	stOK := config.BotStateData{
		ModelPreset:         "unbound-nvfp4-q8ple",
		ModelPresetSelected: true,
		KVDtype:             "nvfp4",
		RAGEnabled:          "0",
		ComfyUIEnabled:      "1",
		ComfyUIPacks:        "qwen_image_unc,ltx25_unc",
		AudioEnabled:        "0",
	}
	estOK := estimateComboResources(snap, stOK)
	if !strings.Contains(estOK.VRAMLevel, "充裕") || !strings.Contains(estOK.DiskLevel, "充裕") {
		t.Fatalf("expected comfortable VRAM/disk for qwen_image_unc+ltx25_unc, got %+v", estOK)
	}
	if len(estOK.Warnings) != 0 {
		t.Fatalf("expected no warnings for balanced combo, got %+v", estOK.Warnings)
	}

	// 2. Disk-overflow combo: selecting all image + both video models + RAG + full audio exceeds 185G disk.
	stDiskOver := stOK
	stDiskOver.ComfyUIPacks = "qwen_image_unc,qwen_image,noobai,wan22_hq,ltx25_unc"
	stDiskOver.RAGEnabled = "1"
	stDiskOver.AudioEnabled = "1"
	stDiskOver.AudioPacks = "full"
	estDisk := estimateComboResources(snap, stDiskOver)
	if !strings.Contains(estDisk.DiskLevel, "爆盘") || len(estDisk.Warnings) == 0 {
		t.Fatalf("expected disk overflow warning, got %+v", estDisk)
	}

	// 3. VRAM-overflow combo: Wan 720p (52G) + resident full audio (17.2G) + NVFP4 (22G) leaves < 8G KV.
	stVRAMOver := stOK
	stVRAMOver.ComfyUIPacks = "noobai,wan22_hq"
	stVRAMOver.AudioEnabled = "1"
	stVRAMOver.AudioPacks = "full"
	stVRAMOver.AudioResidency = "resident"
	estVRAM := estimateComboResources(snap, stVRAMOver)
	if !strings.Contains(estVRAM.VRAMLevel, "挤爆") {
		t.Fatalf("expected VRAM overflow warning, got %+v", estVRAM)
	}

	// 4. Shared encoder disk deduplication: qwen_image + qwen_image_unc deducts ~10G shared Qwen3-VL-8B+VAE.
	singleSum := comfyPackDiskGiB("qwen_image", "quality") + comfyPackDiskGiB("qwen_image_unc", "quality")
	combined := comfyPackDiskGiB("qwen_image,qwen_image_unc", "quality")
	if combined >= singleSum-5.0 {
		t.Fatalf("expected shared Qwen-Image encoder/VAE deduplication, singleSum=%.1f combined=%.1f", singleSum, combined)
	}

	// 4b. Plan B anime-max presets with Muse Glimmer 1.5 Unbound NVFP4 must both be comfortable in VRAM and disk.
	for _, cid := range []string{"plan_c_anime", "plan_anime_audio"} {
		spec, ok := lookupComboSpec(cid)
		if !ok {
			t.Fatalf("missing combo %q", cid)
		}
		var stAnime config.BotStateData
		spec.Apply(&stAnime)
		estAnime := estimateComboResources(colab.Snapshot{}, stAnime)
		if !strings.Contains(estAnime.VRAMLevel, "充裕") || !strings.Contains(estAnime.DiskLevel, "充裕") || len(estAnime.Warnings) != 0 {
			t.Fatalf("expected %s (Muse Unbound + %s) to be comfortable with zero warnings, got %+v", cid, spec.ComfyUIPacks, estAnime)
		}
	}

	// 5. RenderModelsComfyCard, RenderModelsImageCard, RenderModelsVideoCard include feature guide, resource estimate & valid Telegram HTML.
	body, kb := RenderModelsComfyCard(snap, stOK)
	if len(kb.InlineKeyboard) > 12 {
		t.Fatalf("RenderModelsComfyCard exceeded 12 rows: %d", len(kb.InlineKeyboard))
	}
	for _, want := range []string{"资源预估", "Qwen图·无审查", "LTX2.5 音视频", "NoobAI 二次元"} {
		if !strings.Contains(body, want) {
			t.Fatalf("expected %q in RenderModelsComfyCard, got:\n%s", want, body)
		}
	}

	// 6. Verify separate Image & Video cards + strict Telegram HTML escaping (no raw "<8G" / "< 16G" tags) under overflow states.
	imgBody, imgKB := RenderModelsImageCard(snap, stVRAMOver)
	vidBody, vidKB := RenderModelsVideoCard(snap, stDiskOver)
	hubBody, _ := RenderModelsCard(snap, stVRAMOver)
	for name, htmlBody := range map[string]string{
		"ModelsHub(VRAMOver)":   hubBody,
		"ModelsImage(VRAMOver)": imgBody,
		"ModelsVideo(DiskOver)": vidBody,
	} {
		if strings.Contains(htmlBody, "<8G") || strings.Contains(htmlBody, "< 16G") || strings.Contains(htmlBody, ">100G") {
			t.Fatalf("%s contains unescaped HTML comparison operator that Telegram rejects:\n%s", name, htmlBody)
		}
		if tgapi.UTF16Len(htmlBody) > tgapi.MaxMessageUTF16 {
			t.Fatalf("%s exceeds Telegram UTF-16 limit: %d", name, tgapi.UTF16Len(htmlBody))
		}
	}
	if len(imgKB.InlineKeyboard) > 12 || len(vidKB.InlineKeyboard) > 12 {
		t.Fatalf("image/video cards exceeded 12 rows: img=%d vid=%d", len(imgKB.InlineKeyboard), len(vidKB.InlineKeyboard))
	}
	// 7. Verify all 8 builtin preset combos round-trip cleanly and stay comfortably within VRAM & disk budgets.
	for _, c := range builtinCombos {
		var stC config.BotStateData
		stC.AudioEnabled = "1"
		stC.AudioPacks = "standard"
		stC.AudioResidency = "resident"
		c.Apply(&stC)
		if id, _ := detectActiveCombo(snap, stC); id != c.ID {
			t.Fatalf("combo %q failed detectActiveCombo round-trip: got %q (st=%+v)", c.ID, id, stC)
		}
		if c.ComfyUIEnabled == "1" && config.ComfyUIPacksHasHeavyVideo(c.ComfyUIPacks) && stC.AudioResidency == "resident" {
			t.Fatalf("combo %q should auto-soften resident audio to ondemand for heavy video", c.ID)
		}
		estC := estimateComboResources(snap, stC)
		if strings.Contains(estC.VRAMLevel, "挤爆") || strings.Contains(estC.VRAMLevel, "冲突") {
			t.Fatalf("combo %q has unsafe VRAM budget: %+v", c.ID, estC)
		}
		if strings.Contains(estC.DiskLevel, "爆盘") {
			t.Fatalf("combo %q has unsafe disk budget: %+v", c.ID, estC)
		}
	}
}
