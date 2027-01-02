package bot

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

func TestWhitelistAndStatePersistenceAndEnvUpdate(t *testing.T) {
	tmp := t.TempDir()
	cfg := &config.Config{
		AllowedUsers:      map[int64]bool{123456789: true},
		AllowedUsersSlice: []int64{123456789},
		WorkDir:           tmp,
		TZ:                "Asia/Singapore",
		Location:          time.FixedZone("SGT", 8*3600),
	}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	b := New(cfg, st, tgapi.NewClient("https://api.telegram.org", "tok"), colab.NewManager(cfg, st))
	if !b.IsAllowed(123456789) || b.IsAllowed(999999) {
		t.Fatalf("whitelist check failed")
	}

	if err := st.Update(func(s *config.BotStateData) {
		s.ActiveAccount = "acc2"
		s.ScheduleEnabled = true
	}); err != nil {
		t.Fatalf("state update: %v", err)
	}
	st2, err := config.LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState reload: %v", err)
	}
	st2Data := st2.Snapshot()
	if st2Data.ActiveAccount != "acc2" || !st2Data.ScheduleEnabled {
		t.Fatalf("state reload mismatch: %+v", st2Data)
	}

	if err := config.UpdateWorkEnv(tmp, map[string]string{
		"MODEL_SOURCE":  "hf",
		"MODEL_HF_REPO": "jesdga/Qwen4-35B-A3B-Basalt",
		"MODEL_NAME":    "Qwen4-35B-A3B-NVFP4.basalt",
	}); err != nil {
		t.Fatalf("UpdateWorkEnv: %v", err)
	}
	envMap := config.ReadEnvFile(filepath.Join(tmp, ".env"))
	if envMap["MODEL_HF_REPO"] != "jesdga/Qwen4-35B-A3B-Basalt" {
		t.Fatalf("unexpected env map: %+v", envMap)
	}
	info, err := os.Stat(filepath.Join(tmp, ".env"))
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("expected .env mode 0600, got %v err=%v", info.Mode().Perm(), err)
	}
}

func TestParseUsageOutputAndCardRendering(t *testing.T) {
	raw := "Available compute units: 2479.99\nConsumption rate: 12.50/hr\n"
	bal, hasBal, rate, hasRate := colab.ParseUsageOutput(raw)
	if !hasBal || bal != 2479.99 || !hasRate || rate != 12.50 {
		t.Fatalf("ParseUsageOutput unexpected: bal=%v(%v) rate=%v(%v)", bal, hasBal, rate, hasRate)
	}

	st := config.DefaultState("")
	snap := colab.Snapshot{
		CollectedAt:     time.Now(),
		TZ:              "Asia/Singapore",
		PublicURL:       "https://example.org",
		HealthOK:        true,
		HealthStatus:    200,
		HealthLatencyMS: 95,
		ModelsOK:        true,
		ModelsStatus:    200,
		Models:          []string{"qwen4"},
		Preset:          config.BuiltinModelPresets[0],
		ModelSource:     "hf",
		ModelHFRepo:     config.BuiltinModelPresets[0].HFRepo,
		ModelName:       config.BuiltinModelPresets[0].FileName,
		Accounts: []colab.AccountUsage{
			{Account: "acc1", Email: "alice@gmail.com", Note: "主力卡", Registered: true, AuthProvider: "oauth2", AuthStorage: "file", DriveLabel: "已就绪", AuthState: "ok", Balance: bal, HasBalance: true, RatePerHr: rate, HasRate: true, ActiveG4: true, UsageRaw: raw},
			{Account: "acc2", Email: "bob@gmail.com", Registered: true, AuthProvider: "oauth2", AuthState: "ok", Balance: 500, HasBalance: true},
		},
		Keepalive: &colab.KeepaliveResult{
			OK: true, TFE: "200", Kernel: "ok", Token: "kept", Health: "200", RunMS: 850, WallGapSec: 240, Timestamp: time.Now(),
		},
		Env: colab.EnvStatus{
			InDocker:       true,
			RuntimeLabel:   "Docker (linux/amd64)",
			BotUptime:      12 * time.Minute,
			ColabCLIPath:   "/usr/local/bin/colab",
			HasColabExt:    true,
			TunnelMode:     "cf",
			HasTunnelToken: true,
			HasBasaltKey:   true,
			HasHFToken:     true,
		},
	}

	snapData := st.Snapshot()
	cards := []struct {
		name string
		fn   func() (string, *tgapi.InlineKeyboardMarkup)
	}{
		{"home", func() (string, *tgapi.InlineKeyboardMarkup) { return RenderHomeCard(snap, snapData) }},
		{"accounts", func() (string, *tgapi.InlineKeyboardMarkup) { return RenderAccountsCard(snap, snapData) }},
		{"models", func() (string, *tgapi.InlineKeyboardMarkup) { return RenderModelsCard(snap, snapData) }},
		{"logs", func() (string, *tgapi.InlineKeyboardMarkup) {
			return RenderLogsCard("basalt", 50, strings.Repeat("line <ok>\n", 80))
		}},
		{"schedule", func() (string, *tgapi.InlineKeyboardMarkup) {
			return RenderScheduleCard(snap, snapData, "Asia/Singapore")
		}},
		{"bench", func() (string, *tgapi.InlineKeyboardMarkup) { return RenderBenchCard(snap) }},
		{"stop", func() (string, *tgapi.InlineKeyboardMarkup) { return RenderStopConfirmCard(snapData) }},
	}

	for _, tc := range cards {
		txt, kb := tc.fn()
		if tgapi.UTF16Len(txt) > tgapi.MaxMessageUTF16 {
			t.Fatalf("card %s exceeds 4096 UTF-16 units: %d", tc.name, tgapi.UTF16Len(txt))
		}
		if kb == nil || len(kb.InlineKeyboard) == 0 {
			t.Fatalf("card %s missing keyboard", tc.name)
		}
		if strings.Contains(txt, "--image-remote-only") && tc.name != "models" {
			t.Fatalf("unexpected --image-remote-only in %s", tc.name)
		}
		if strings.Contains(txt, "────") {
			t.Fatalf("card %s still contains ASCII divider line: %q", tc.name, txt)
		}
	}

	homeTxt, homeKB := RenderHomeCard(snap, snapData)
	if len(homeKB.InlineKeyboard) != 5 || !strings.Contains(homeTxt, "<blockquote") {
		t.Fatalf("expected 5 mobile-friendly 2-col rows and structured quote blocks in RenderHomeCard:\n%s", homeTxt)
	}
	for _, want := range []string{"接口在线", "当前方案与接口", "显卡、账号与保活", "qwen4", "acc1", "alice@gmail.com", "主力卡", "2480.0 CCU", "~198h"} {
		if !strings.Contains(homeTxt, want) {
			t.Fatalf("missing %q in RenderHomeCard:\n%s", want, homeTxt)
		}
	}
	if homeKB.InlineKeyboard[0][0].CallbackData != "act:restart_basalt" || homeKB.InlineKeyboard[1][0].CallbackData != "tab:models" || homeKB.InlineKeyboard[4][0].CallbackData != "tab:accounts" || homeKB.InlineKeyboard[4][1].CallbackData != "fleet:list" {
		t.Fatalf("unexpected RenderHomeCard button layout: %+v", homeKB.InlineKeyboard)
	}
	manageTxt, manageKB := renderManageCard(snap, "qwen4", snapData)
	if !strings.Contains(manageTxt, "alice@gmail.com") || manageKB.InlineKeyboard[0][0].CopyText.Text != snap.PublicURL+"/v1" || manageKB.InlineKeyboard[0][1].CopyText.Text != snap.PublicURL || manageKB.InlineKeyboard[0][2].CopyText.Text != "qwen4" {
		t.Fatalf("wrong connection settings: txt=%q kb=%+v", manageTxt, manageKB.InlineKeyboard[0])
	}

	// Verify offline 502 + missing colab-ext + unauthenticated + task failure diagnostics.
	snapBlocked := snap
	snapBlocked.HealthOK = false
	snapBlocked.HealthStatus = 502
	snapBlocked.ModelsOK = false
	snapBlocked.ModelsStatus = 502
	snapBlocked.Accounts = []colab.AccountUsage{
		{Account: "acc1", AuthState: "unauthenticated", AuthNote: "未登录"},
		{Account: "acc2", AuthState: "no_colab_ext", AuthNote: "需安装 colab-ext"},
	}
	snapBlocked.Env = colab.EnvStatus{
		RuntimeLabel:   "本机 (darwin/arm64)",
		BotUptime:      2 * time.Minute,
		ColabCLIPath:   "/usr/local/bin/colab",
		HasColabExt:    false,
		TunnelMode:     "cf",
		HasTunnelToken: true,
		HasBasaltKey:   true,
	}
	snapBlocked.Task = colab.TaskStatus{
		Name:        "grab_g4_dual.sh",
		FinishedAt:  time.Now(),
		LastErr:     "exit status 10",
		RecentLines: []string{"ERROR: multi-account mode requires colab-ext"},
	}
	blkTxt, _ := RenderHomeCard(snapBlocked, snapData)
	if tgapi.UTF16Len(blkTxt) > tgapi.MaxMessageUTF16 {
		t.Fatalf("blocked home card exceeds 4096 UTF-16 units: %d", tgapi.UTF16Len(blkTxt))
	}
	for _, want := range []string{"502", "绑定账号待登录", "🔑 未登录", "缺少 colab-ext"} {
		if !strings.Contains(blkTxt, want) {
			t.Fatalf("expected %q in blocked home overview:\n%s", want, blkTxt)
		}
	}
	snapNetErr := snapBlocked
	snapNetErr.Accounts = []colab.AccountUsage{{Account: "acc1", AuthState: "ok", Balance: 100, HasBalance: true}}
	netErrTxt, _ := RenderHomeCard(snapNetErr, snapData)
	if !strings.Contains(netErrTxt, "接口检查异常") {
		t.Fatalf("expected network error verdict when account ok but 502:\n%s", netErrTxt)
	}

	// Verify idle (rc=3) and unauthenticated (rc=4) keepalive renderings have zero blank TFE/Kernel.
	snapIdle := snap
	snapIdle.Keepalive = &colab.KeepaliveResult{ExitCode: 3, Status: "idle_no_session", Timestamp: time.Now()}
	idleTxt, _ := RenderHomeCard(snapIdle, snapData)
	if !strings.Contains(idleTxt, "待机（当前无运行中的机器）") || strings.Contains(idleTxt, "TFE=") {
		t.Fatalf("unexpected idle home keepalive rendering: %q", idleTxt)
	}

	snapUnauth := snap
	snapUnauth.Keepalive = &colab.KeepaliveResult{ExitCode: 4, Status: "unauthenticated", Timestamp: time.Now()}
	unauthTxt, _ := RenderHomeCard(snapUnauth, snapData)
	if !strings.Contains(unauthTxt, "待登录") || strings.Contains(unauthTxt, "TFE=") {
		t.Fatalf("unexpected unauth home keepalive rendering: %q", unauthTxt)
	}

	logsTxt, _ := RenderLogsCard("basalt", 40, "\x1b[31m╭─ Error ─╮\n│ No such option: -a │\n╰─────────╯")
	if strings.Contains(logsTxt, "╭") || strings.Contains(logsTxt, "\x1b") {
		t.Fatalf("expected RenderLogsCard to clean ANSI and Rich borders, got %q", logsTxt)
	}

	// Verify PreferredAccount + StandbyRace + BenchSummary + ManualStopLocked unlock button.
	snapData2 := snapData

	snapData2.ActiveAccount = "acc2"
	snapAdv := snap
	snapAdv.Env.ManualStopLocked = true
	snapAdv.Task = colab.TaskStatus{
		Running:   true,
		Name:      "grab_g4_dual.sh",
		StartedAt: time.Now().Add(-30 * time.Second),

		RecentLines: []string{"[EVENT] SECONDARY_LIVE account=acc2 preferred=acc1"},
	}
	snapAdv.Bench = &colab.BenchSummary{
		Tag: "tg-quick", Model: "qwen4", HasQuality: true, GatePassed: true, QualityPassed: 5, QualityTotal: 5,
		HasPrefix: true, ColdTTFTMS: 410, WarmTTFTMS: 65, WarmDecodeTPS: 84.2,
		HasBurst: true, BurstPeakTPS: 305.5, HasMTP: true, MTPMeanTokens: 3.31,
	}

	advHomeTxt, _ := RenderHomeCard(snapAdv, snapData2)
	if !strings.Contains(advHomeTxt, "显卡、账号与保活") || !strings.Contains(advHomeTxt, "acc2") {
		t.Fatalf("expected bound account and task block in home card:\n%s", advHomeTxt)
	}
	accTxt, accKB := RenderAccountsCard(snapAdv, snapData2)
	if !strings.Contains(accTxt, "配额") || !strings.Contains(accTxt, "alice@gmail.com") || len(accKB.InlineKeyboard) < 2 {
		t.Fatalf("expected enriched accounts card with email & buttons:\n%s", accTxt)
	}
	schedTxt, schedKB := RenderScheduleCard(snapAdv, snapData2, "Asia/Singapore")
	if !strings.Contains(schedTxt, "停机保护") || len(schedKB.InlineKeyboard[4]) != 2 {
		t.Fatalf("expected manual_stop unlock button in schedule card:\n%s", schedTxt)
	}
	benchTxt, _ := RenderBenchCard(snapAdv)
	if !strings.Contains(benchTxt, "最近基准摘要") || !strings.Contains(benchTxt, "305.5 tok/s") {
		t.Fatalf("expected bench summary metrics in bench card:\n%s", benchTxt)
	}

	// Verify Hardware card (live + offline) and Home card compact hardware block.
	snapHW := snap
	snapHW.Hardware = &colab.HardwareTelemetry{
		OK:      true,
		Status:  "online",
		Account: "acc1",
		Session: "g4_unbound",
		GPU: &colab.GPUInfo{
			Name:          "NVIDIA RTX PRO 6000 Blackwell Server Edition",
			DriverVersion: "570.124",
			CUDAVersion:   "12.8",
			MemUsedMiB:    23761,
			MemTotalMiB:   97887,
			MemFreeMiB:    73490,
			TempC:         29,
			PState:        "P0",
			UtilGPUPct:    0,
			UtilMemPct:    1,
			PowerW:        84.23,
			PowerLimitW:   600.00,
			ClockSMMHz:    240,
		},
		Host: &colab.HostMetrics{
			CPUCores:       32,
			Load1m:         1.2,
			Load5m:         1.0,
			Load15m:        0.8,
			UptimeSec:      3600,
			MemTotalBytes:  176 * (1 << 30),
			MemUsedBytes:   40 * (1 << 30),
			MemCacheBytes:  57 * (1 << 30),
			MemAvailBytes:  136 * (1 << 30),
			DiskMount:      "/content",
			DiskTotalBytes: 236 * (1 << 30),
			DiskUsedBytes:  34 * (1 << 30),
			DiskFreeBytes:  203 * (1 << 30),
			DiskUsedPct:    14.4,
			ModelBytes:     21 * (1 << 30),
		},
		Services: &colab.ServiceMetrics{
			TmuxSessions:  []string{"basalt-server", "cf-tunnel"},
			Port18060Open: true,
			BootReady:     &colab.BootReadyInfo{Alias: "qwen4", Model: "Qwen4.basalt", TunnelMode: "cf"},
			Processes:     []colab.ProcInfo{{PID: 1001, Name: "basalt", RSSMiB: 2048, CPUPct: 2.5, Elapsed: "10:00"}},
		},
	}
	homeHWTxt, _ := RenderHomeCard(snapHW, snapData)
	if tgapi.UTF16Len(homeHWTxt) > tgapi.MaxMessageUTF16 {
		t.Fatalf("home card with hardware block exceeds 4096 UTF-16 units: %d", tgapi.UTF16Len(homeHWTxt))
	}
	if !strings.Contains(homeHWTxt, "23.2/95.6G") || !strings.Contains(homeHWTxt, "84W") {
		t.Fatalf("expected compact hardware block in HomeCard:\n%s", homeHWTxt)
	}

	hwTxt, hwKB := RenderHardwareCard(snapHW, snapData)
	if tgapi.UTF16Len(hwTxt) > tgapi.MaxMessageUTF16 || hwKB == nil {
		t.Fatalf("hardware card UTF-16=%d or nil keyboard", tgapi.UTF16Len(hwTxt))
	}
	for _, want := range []string{"NVIDIA RTX PRO 6000 Blackwell Server Edition", "23761 / 97887 MiB", "84.23 W", "600.00 W", "40Gi / 176Gi", "34 GiB / 236 GiB", "18060 监听中"} {
		if !strings.Contains(hwTxt, want) {
			t.Fatalf("expected %q in RenderHardwareCard:\n%s", want, hwTxt)
		}
	}

	// ActiveG4=true with nil hardware telemetry must still report G4 allocated (never falsely say offline).
	allocHWTxt, _ := RenderHardwareCard(snap, snapData)
	if !strings.Contains(allocHWTxt, "G4 机器资源已抢占") {
		t.Fatalf("expected allocated G4 banner in RenderHardwareCard:\n%s", allocHWTxt)
	}
	offSnap := snap
	offSnap.Accounts = []colab.AccountUsage{{Account: "acc1", ActiveG4: false}}
	offHWTxt, _ := RenderHardwareCard(offSnap, snapData)
	if !strings.Contains(offHWTxt, "当前无活跃") {
		t.Fatalf("expected clean offline message in RenderHardwareCard:\n%s", offHWTxt)
	}
}

func TestWebhookHandlerAuthAndDedup(t *testing.T) {
	tmp := t.TempDir()
	cfg := &config.Config{
		AllowedUsers:      map[int64]bool{123456: true},
		AllowedUsersSlice: []int64{123456},
		WorkDir:           tmp,
		Location:          time.UTC,
	}
	st, _ := config.LoadState(tmp)
	b := New(cfg, st, tgapi.NewClient("https://api.telegram.org", "tok"), colab.NewManager(cfg, st))
	h := b.WebhookHandler(context.Background(), "secret-xyz")

	// 1. Non-POST -> 405
	reqGet := httptest.NewRequest(http.MethodGet, "/telegram/webhook", nil)
	recGet := httptest.NewRecorder()
	h.ServeHTTP(recGet, reqGet)
	if recGet.Code != http.StatusMethodNotAllowed {
		t.Fatalf("expected 405 for GET, got %d", recGet.Code)
	}

	// 2. Missing/wrong secret -> 401
	reqUnauth := httptest.NewRequest(http.MethodPost, "/telegram/webhook", strings.NewReader(`{"update_id":1}`))
	reqUnauth.Header.Set("X-Telegram-Bot-Api-Secret-Token", "wrong")
	recUnauth := httptest.NewRecorder()
	h.ServeHTTP(recUnauth, reqUnauth)
	if recUnauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 for bad secret, got %d", recUnauth.Code)
	}

	// 3. Invalid JSON with valid secret -> 400
	reqBad := httptest.NewRequest(http.MethodPost, "/telegram/webhook", strings.NewReader(`{not-json`))
	reqBad.Header.Set("X-Telegram-Bot-Api-Secret-Token", "secret-xyz")
	recBad := httptest.NewRecorder()
	h.ServeHTTP(recBad, reqBad)
	if recBad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for malformed json, got %d", recBad.Code)
	}

	// 4. Valid secret + update -> 200, then same update_id -> duplicate:true
	payload := `{"update_id":999,"message":{"message_id":1,"chat":{"id":123456,"type":"private"},"date":1,"text":"hi"}}`
	reqOK := httptest.NewRequest(http.MethodPost, "/telegram/webhook", strings.NewReader(payload))
	reqOK.Header.Set("X-Telegram-Bot-Api-Secret-Token", "secret-xyz")
	recOK := httptest.NewRecorder()
	h.ServeHTTP(recOK, reqOK)
	if recOK.Code != http.StatusOK || strings.Contains(recOK.Body.String(), `"duplicate":true`) {
		t.Fatalf("unexpected first webhook response code=%d body=%s", recOK.Code, recOK.Body.String())
	}

	reqDup := httptest.NewRequest(http.MethodPost, "/telegram/webhook", strings.NewReader(payload))
	reqDup.Header.Set("X-Telegram-Bot-Api-Secret-Token", "secret-xyz")
	recDup := httptest.NewRecorder()
	h.ServeHTTP(recDup, reqDup)
	if recDup.Code != http.StatusOK || !strings.Contains(recDup.Body.String(), `"duplicate":true`) {
		t.Fatalf("expected duplicate flag on second identical update_id, got code=%d body=%s", recDup.Code, recDup.Body.String())
	}
}

func TestCancelPendingLoginLeavesTaskAlone(t *testing.T) {
	var response string
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/sendMessage") {
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			response = req.Text
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1}}`))
	}))
	defer api.Close()
	// A nil manager also detects any accidental call to global task cancellation.
	b := New(&config.Config{AllowedUsers: map[int64]bool{10: true}}, config.DefaultState(""), tgapi.NewClient(api.URL, "test"), nil)
	b.pendingLogin[10] = pendingLogin{account: "acc1", expiresAt: time.Now().Add(time.Minute)}
	b.handleMessage(context.Background(), &tgapi.Message{Chat: tgapi.Chat{ID: 10}, From: &tgapi.User{ID: 10}, Text: "/cancel"})
	if len(b.pendingLogin) != 0 || !strings.Contains(response, "已取消本次账号登录") {
		t.Fatal("login cancellation was not acknowledged")
	}
}

func TestPrivateGrabMenu(t *testing.T) {
	type request struct {
		Method     string
		Text       string `json:"text"`
		MenuButton struct {
			Type string `json:"type"`
		} `json:"menu_button"`
		Markup struct {
			Persistent bool `json:"is_persistent"`
			Keys       [][]struct {
				Text string `json:"text"`
			} `json:"keyboard"`
			Inline [][]tgapi.InlineKeyboardButton `json:"inline_keyboard"`
		} `json:"reply_markup"`
	}
	sent := make(chan request, 16)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req request
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		req.Method = filepath.Base(r.URL.Path)
		sent <- req
		if req.Method == "sendMessage" {
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":2}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_PREFERRED_ACCOUNT", "acc2")
	b := New(&config.Config{AllowedUsers: map[int64]bool{1: true}, WorkDir: t.TempDir()}, config.DefaultState(""), tgapi.NewClient(api.URL, "test"), nil)
	b.RegisterCommands(context.Background())
	<-sent
	menu := <-sent
	if menu.Method != "setChatMenuButton" || menu.MenuButton.Type != "commands" {
		t.Fatalf("menu: %+v", menu)
	}
	msg := &tgapi.Message{MessageID: 1, Chat: tgapi.Chat{ID: 1, Type: "private"}, From: &tgapi.User{ID: 1}, Text: "/menu"}
	b.handleMessage(context.Background(), msg)
	var keyboard request
	for i := 0; i < 2; i++ {
		req := <-sent
		if req.Method == "sendMessage" {
			keyboard = req
			break
		}
	}
	if !keyboard.Markup.Persistent || len(keyboard.Markup.Keys) != 2 ||
		keyboard.Markup.Keys[0][0].Text != menuHome ||
		keyboard.Markup.Keys[0][1].Text != menuGrab ||
		keyboard.Markup.Keys[1][0].Text != menuAccounts ||
		keyboard.Markup.Keys[1][1].Text != menuHardware {
		t.Fatalf("missing 2x2 private keyboard: %+v", keyboard.Markup.Keys)
	}

}

func TestHomeAndGrabCardsSurfaceLoginAndAuthChecks(t *testing.T) {
	st := config.DefaultState("").Snapshot()

	st.ActiveAccount = "acc1"
	collectCallbacks := func(kb *tgapi.InlineKeyboardMarkup) map[string]tgapi.InlineKeyboardButton {
		out := make(map[string]tgapi.InlineKeyboardButton)
		for _, row := range kb.InlineKeyboard {
			for _, btn := range row {
				if btn.CallbackData != "" {
					out[btn.CallbackData] = btn
				}
			}
		}
		return out
	}

	// 1. Both unauthenticated: RenderHomeCard promotes login buttons to top row; RenderGrabChoiceCard blocks with login buttons.
	snapNone := colab.Snapshot{
		CollectedAt: time.Now(),
		PublicURL:   "https://example.org",
		Preset:      config.BuiltinModelPresets[0],
		Accounts: []colab.AccountUsage{
			{Account: "acc1", AuthState: "unauthenticated", AuthNote: "未登录"},
			{Account: "acc2", AuthState: "unauthenticated", AuthNote: "未登录"},
		},
		Env: colab.EnvStatus{RuntimeLabel: "Docker", ColabCLIPath: "/usr/local/bin/colab", HasColabExt: true},
	}
	_, homeKB := RenderHomeCard(snapNone, st)
	if len(homeKB.InlineKeyboard) == 0 || homeKB.InlineKeyboard[0][0].CallbackData != "acc:login:acc1" {
		t.Fatalf("expected top-row direct login button when all accounts unauthenticated, got %+v", homeKB.InlineKeyboard[0])
	}
	homeCBs := collectCallbacks(homeKB)
	if _, ok := homeCBs["tab:accounts"]; !ok {
		t.Fatalf("missing accounts button")
	}

	// 3. Inline cancel_login callback clears pending login state cleanly.
	var editedText string
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/editMessageText") {
			var req tgapi.EditMessageTextReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			editedText = req.Text
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()

	b := New(&config.Config{AllowedUsers: map[int64]bool{10: true}}, config.DefaultState(""), tgapi.NewClient(api.URL, "tok"), nil)
	b.pendingLogin[10] = pendingLogin{account: "acc1", expiresAt: time.Now().Add(time.Minute)}
	b.handleCallback(context.Background(), &tgapi.CallbackQuery{
		ID:      "cq-1",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 99, Chat: tgapi.Chat{ID: 10}},
		Data:    "act:cancel_login",
	})
	if len(b.pendingLogin) != 0 || !strings.Contains(editedText, "已取消本次账号登录") {
		t.Fatalf("expected act:cancel_login to clear pending login and update message, got len=%d text=%q", len(b.pendingLogin), editedText)
	}
}

func TestTwoAdminsRegisterAccountsAndSharePool(t *testing.T) {
	work := t.TempDir()
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(work, "cli-cfg"))
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("PATH", work+string(os.PathListSeparator)+os.Getenv("PATH"))
	cli := `#!/bin/sh
case "$2" in
  --help) exit 0 ;;
  list) echo '{"accounts":[]}' ;;
  add) echo "https://example.invalid/auth/$3" ;;
  login) [ "$4" = --code ] && [ "$5" = "fixture-$3" ] ;;
  *) exit 1 ;;
esac
`
	if err := os.WriteFile(filepath.Join(work, "colab"), []byte(cli), 0700); err != nil {
		t.Fatal(err)
	}
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/sendMessage") {
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()
	cfg := &config.Config{WorkDir: work, AllowedUsers: map[int64]bool{10: true, 20: true}}
	state, err := config.LoadState(work)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, state, tgapi.NewClient(api.URL, "fixture"), colab.NewManager(cfg, state))
	send := func(uid int64, text string) {
		b.handleMessage(context.Background(), &tgapi.Message{From: &tgapi.User{ID: uid}, Chat: tgapi.Chat{ID: uid, Type: "private"}, Text: text})
	}
	send(30, "/login blocked")
	send(10, "/login acc3")
	send(20, "/login acc3")
	if len(b.pendingLogin) != 1 || b.pendingLogin[10].account != "acc3" {
		t.Fatal("login owner changed")
	}
	send(20, "/login team_gpu")
	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); send(20, "fixture-team_gpu") }()
	go func() { defer wg.Done(); send(10, "fixture-acc3") }()
	wg.Wait()
	cfg = &config.Config{WorkDir: work}
	pool := cfg.EffectiveDeployment().KeepalivePeers
	_, err = cfg.ResolveAccount("team_gpu")
	if err != nil || len(pool) != 4 || !slices.Contains(pool, "team_gpu") || !slices.Contains(pool, "acc3") || len(b.pendingLogin) != 0 {
		t.Fatalf("unexpected shared pool %v, %v", pool, err)
	}
}

func TestMultiAccountPagesAndStopTarget(t *testing.T) {
	var snap colab.Snapshot
	var names []string
	for _, name := range []string{"a", "b", "c", "d", strings.Repeat("x", 64)} {
		names = append(names, name)
		snap.Accounts = append(snap.Accounts, colab.AccountUsage{Account: name, AuthState: "ok"})
	}
	st := config.BotStateData{ActiveAccount: "a", SessionName: "test"}
	{
		kind := "accounts"
		body, kb := renderAccountsPage(snap, st, 1)
		if !strings.Contains(body, names[4]) || tgapi.UTF16Len(body) > 4096 {
			t.Fatal("bad second page", kind)
		}
		for _, row := range kb.InlineKeyboard {
			for _, btn := range row {
				if len(btn.CallbackData) > 64 {
					t.Fatal("oversized callback", btn)
				}
			}
		}
	}
	previous := stopTarget(st)
	st.ActiveAccount = "b"
	if previous == stopTarget(st) {
		t.Fatal("old confirmation still targets new active account")
	}
}

func TestThreeLayerCardsFleetAccountsAndNotes(t *testing.T) {
	now := time.Now()
	pool := []colab.AccountUsage{
		{
			Account:      "acc1",
			Email:        "alice@gmail.com",
			Note:         "主力Pro",
			Registered:   true,
			AuthProvider: "oauth2",
			AuthStorage:  "file",
			DriveLabel:   "已就绪",
			Sessions:     []string{"g4_unbound (G4)"},
			AuthState:    "ok",
			Balance:      2400,
			HasBalance:   true,
			RatePerHr:    12,
			HasRate:      true,
			ActiveG4:     true,
		},
		{
			Account:    "acc2",
			AuthState:  "unauthenticated",
			AuthNote:   "未登录",
			Registered: false,
		},
	}

	// 1. Empty fleet state renders 2-step onboarding + action buttons (non-nil keyboard).
	emptyTxt, emptyKB := RenderFleetCard(nil, pool, 0, "webhook", now)
	if !strings.Contains(emptyTxt, "尚无配置实例") || emptyKB == nil || len(emptyKB.InlineKeyboard) < 2 {
		t.Fatalf("unexpected empty fleet card: txt=%q kb=%+v", emptyTxt, emptyKB)
	}

	// 2. Mixed running + idle instances: running instance displays rich GPU/host/model/email telemetry.
	liveSnap := colab.Snapshot{
		CollectedAt:     now,
		PublicURL:       "https://your-domain.example.com",
		HealthOK:        true,
		HealthStatus:    200,
		HealthLatencyMS: 88,
		ModelsOK:        true,
		ModelsStatus:    200,
		Models:          []string{"qwen4"},
		Preset:          config.BuiltinModelPresets[0],
		Accounts:        []colab.AccountUsage{pool[0]},
		Keepalive:       &colab.KeepaliveResult{OK: true, TFE: "200", Kernel: "ok", WallGapSec: 240, Timestamp: now},
		Env:             colab.EnvStatus{TunnelMode: "cf"},
		Hardware: &colab.HardwareTelemetry{
			OK:       true,
			GPU:      &colab.GPUInfo{Name: "NVIDIA RTX PRO 6000 Blackwell Server Edition", MemUsedMiB: 23761, MemTotalMiB: 97887, TempC: 29, UtilGPUPct: 0, PowerW: 84, PowerLimitW: 600},
			Host:     &colab.HostMetrics{MemUsedBytes: 40 * (1 << 30), MemTotalBytes: 176 * (1 << 30), DiskUsedBytes: 34 * (1 << 30), DiskTotalBytes: 236 * (1 << 30), DiskUsedPct: 14.4},
			Services: &colab.ServiceMetrics{TmuxSessions: []string{"basalt-server", "cf-tunnel"}},
		},
	}
	idleSnap := colab.Snapshot{
		CollectedAt: now,
		PublicURL:   "http://127.0.0.1:18061",
		Preset:      config.BuiltinModelPresets[1],
		Accounts:    []colab.AccountUsage{pool[1]},
		Env:         colab.EnvStatus{TunnelMode: "ssh"},
	}
	items := []FleetInstanceSummary{
		{Name: "main", State: config.BotStateData{ActiveAccount: "acc1", SessionName: "g4_unbound", KeepaliveEnabled: true}, Snap: liveSnap, HasSnap: true},
		{Name: "beta", State: config.BotStateData{ActiveAccount: "acc2", SessionName: "g4_beta"}, Snap: idleSnap, HasSnap: true},
	}

	fleetTxt, fleetKB := RenderFleetCard(items, pool, 0, "polling", now)
	if tgapi.UTF16Len(fleetTxt) > tgapi.MaxMessageUTF16 {
		t.Fatalf("fleet card exceeds 4096 UTF-16 units: %d", tgapi.UTF16Len(fleetTxt))
	}
	for _, want := range []string{"1/2 运行中", "alice@gmail.com", "主力Pro", "~200h", "RTX PRO 6000", "23.2/95.6G", "40Gi/176Gi", "basalt-server", "账号待登录"} {
		if !strings.Contains(fleetTxt, want) {
			t.Fatalf("missing %q in RenderFleetCard:\n%s", want, fleetTxt)
		}
	}
	if fleetKB.InlineKeyboard[0][1].CallbackData != "i:main:tab:hw" || fleetKB.InlineKeyboard[1][1].CallbackData != "acc:login:acc2" {
		t.Fatalf("unexpected smart row actions in fleet card: %+v", fleetKB.InlineKeyboard)
	}

	// 3. Global account pool & single account detail enforce UTF-16 <= 4096 and callback_data <= 64.
	longAcc := strings.Repeat("z", 64)
	gEntries := []GlobalAccountEntry{
		{Usage: pool[0], BoundInstance: "main", SessionName: "g4_unbound"},
		{Usage: pool[1]},
		{Usage: colab.AccountUsage{Account: longAcc, AuthState: "ok", Email: "long@example.com", Registered: true}},
	}
	gaTxt, gaKB := RenderGlobalAccountsCard(gEntries, 0, now)
	if tgapi.UTF16Len(gaTxt) > tgapi.MaxMessageUTF16 {
		t.Fatalf("global accounts card exceeds 4096 UTF-16: %d", tgapi.UTF16Len(gaTxt))
	}
	for _, want := range []string{"alice@gmail.com", "主力Pro", "main", "~200h", "尚未登录（默认占位槽）"} {
		if !strings.Contains(gaTxt, want) {
			t.Fatalf("missing %q in RenderGlobalAccountsCard:\n%s", want, gaTxt)
		}
	}
	for _, row := range gaKB.InlineKeyboard {
		for _, btn := range row {
			if len(btn.CallbackData) > 64 {
				t.Fatalf("oversized callback %d > 64: %q", len(btn.CallbackData), btn.CallbackData)
			}
		}
	}

	detTxt, detKB := RenderAccountDetailCard(gEntries[0], now)
	if !strings.Contains(detTxt, "alice@gmail.com") || !strings.Contains(detTxt, "主力Pro") || detKB.InlineKeyboard[1][0].CallbackData != "fleet:note:acc1" {
		t.Fatalf("unexpected account detail card: txt=%q kb=%+v", detTxt, detKB)
	}

	addInstTxt, addInstKB := RenderAddInstanceGuideCard(gEntries[:1], true, "18090", 0)
	if !strings.Contains(addInstTxt, "alice@gmail.com") || addInstKB == nil || len(addInstKB.InlineKeyboard) < 2 {
		t.Fatalf("unexpected add instance guide: txt=%q kb=%+v", addInstTxt, addInstKB)
	}
	addAccTxt, addAccKB := RenderAddAccountGuideCard([]string{"acc2"}, "acc3")
	if !strings.Contains(addAccTxt, "无需手动输入邮箱") || addAccKB == nil || len(addAccKB.InlineKeyboard) < 3 {
		t.Fatalf("unexpected add account guide: txt=%q kb=%+v", addAccTxt, addAccKB)
	}
	foundAcc3Btn := false
	for _, row := range addAccKB.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "acc:login:acc3" {
				foundAcc3Btn = true
			}
		}
	}
	if !foundAcc3Btn {
		t.Fatalf("expected 1-tap acc:login:acc3 button in add account guide: %+v", addAccKB.InlineKeyboard)
	}

	if got := nextAutoAccountAlias(gEntries[:2]); got != "acc3" {
		t.Fatalf("nextAutoAccountAlias([acc1,acc2]) = %q, want acc3", got)
	}
	gapEntries := []GlobalAccountEntry{
		{Usage: colab.AccountUsage{Account: "acc1"}},
		{Usage: colab.AccountUsage{Account: "acc3"}},
	}
	if got := nextAutoAccountAlias(gapEntries); got != "acc2" {
		t.Fatalf("nextAutoAccountAlias([acc1,acc3]) = %q, want acc2", got)
	}

	metaMap := map[string]config.ColabAccountMeta{
		"Acc1": {Email: "exactcase@gmail.com"},
		"acc2": {Email: ""},
	}
	if got := lookupMetaEmail(map[string]config.ColabAccountMeta{"acc1": {Email: "alice@gmail.com"}}, "acc1", ""); got != "alice@gmail.com" {
		t.Fatalf("exact lookupMetaEmail = %q", got)
	}
	if got := lookupMetaEmail(metaMap, "acc1", ""); got != "exactcase@gmail.com" {
		t.Fatalf("case-insensitive lookupMetaEmail = %q", got)
	}
	if got := lookupMetaEmail(metaMap, "acc2", "[account] Logged in 'acc2' (user@gmail.com) [storage: file]"); got != "user@gmail.com" {
		t.Fatalf("cli fallback lookupMetaEmail = %q", got)
	}
}

func TestScheduleShowAndSetBoundAccount(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	t.Setenv("COLAB_ACCOUNT", "acc2")
	t.Setenv("TUNNEL_MODE", "cf")
	tmp := t.TempDir()
	var sent []string
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/sendMessage") {
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			sent = append(sent, req.Text)
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()
	t.Setenv("PUBLIC_URL", api.URL)

	cfg := &config.Config{WorkDir: tmp, AllowedUsers: map[int64]bool{10: true}, TZ: "UTC", Location: time.UTC}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient(api.URL, "tok"), colab.NewManager(cfg, st))
	b.handleMessage(context.Background(), &tgapi.Message{
		From: &tgapi.User{ID: 10},
		Chat: tgapi.Chat{ID: 10, Type: "private"},
		Text: "/schedule 09:00 09:00",
	})
	if st.Snapshot().ScheduleEnabled {
		t.Fatal("expected /schedule 09:00 09:00 to be rejected")
	}
	if len(sent) == 0 || !strings.Contains(sent[0], "不能相同") {
		t.Fatalf("expected rejection hint, got %+v", sent)
	}
	b.handleMessage(context.Background(), &tgapi.Message{From: &tgapi.User{ID: 10}, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: "/schedule"})
	if got := sent[len(sent)-1]; !strings.Contains(got, "绑定账号: <code>acc2</code>") || st.Snapshot().ScheduleEnabled {
		t.Fatalf("view changed settings or missed account: %s", got)
	}
	b.handleMessage(context.Background(), &tgapi.Message{From: &tgapi.User{ID: 10}, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: "/schedule 09:00 02:00"})
	state := st.Snapshot()
	if !state.ScheduleEnabled || state.ActiveAccount != "acc2" || state.ScheduleStartHHMM != "09:00" || !strings.Contains(sent[len(sent)-1], "抢卡账号 <code>acc2</code>") {
		t.Fatal("unexpected updated schedule", state, sent)
	}

}

func TestAccountFiltersAndInstanceOutputCapacity(t *testing.T) {
	entries := []GlobalAccountEntry{{Usage: colab.AccountUsage{Account: "bound-account", AnyActiveG4: true, AuthState: "ok", HasBalance: true, Balance: 2325}, BoundInstance: "alpha"}, {Usage: colab.AccountUsage{Account: "needs-login", AuthState: "unauthenticated"}}}
	for _, filter := range []string{"all", "bound", "free", "login"} {
		text, kb := renderAccountPool(entries, 0, filter, time.Now())
		expectBound := filter == "all" || filter == "bound"
		expectFree := filter != "bound"
		if strings.Contains(text, "bound-account") != expectBound || strings.Contains(text, "needs-login") != expectFree || strings.Contains(text, "93%") || strings.Contains(text, "▰") {
			t.Fatalf("filter %s returned incorrect accounts or a fabricated quota: %s", filter, text)
		}
		if filter == "all" && (!strings.Contains(text, "1/2 个账号") || !strings.Contains(text, "2325.0 CCU") || !strings.Contains(text, "有 G4 会话 1")) {
			t.Fatal("unexpected coverage or G4 count", text)
		}
		refresh := kb.InlineKeyboard[len(kb.InlineKeyboard)-1][1].CallbackData
		if refresh != "refresh:pool:"+filter+":0" {
			t.Fatal("refresh lost the filter", refresh)
		}
	}
	for _, window := range []int{0, 65536} {
		homeText, _ := RenderHomeCard(colab.Snapshot{MaxContextTokens: window}, config.BotStateData{})
		if strings.Contains(homeText, "65536") != (window > 0) || strings.Contains(homeText, "2048") {
			t.Fatal("incorrect engine capacity on home card", homeText)
		}
		text, kb := RenderModelsCard(colab.Snapshot{MaxContextTokens: window}, config.BotStateData{})
		if strings.Contains(text, "65536") != (window > 0) || strings.Contains(text, "2048") {
			t.Fatal("incorrect engine capacity on models card", text)
		}
		for _, row := range kb.InlineKeyboard {
			for _, btn := range row {
				if strings.Contains(btn.CallbackData, "maxtokens") || strings.Contains(btn.CallbackData, "test_chat") {
					t.Fatal("obsolete chat action", btn)
				}
			}
		}
	}
}

func TestBothCardsIdentifyWorkingRoute(t *testing.T) {
	for _, tc := range []struct {
		cf, ssh bool
		want    string
	}{
		{true, true, "CF 和 SSH 均可用"}, {true, false, "CF 可用 · SSH 回源未就绪"},
		{false, true, "SSH 回源可用 · CF 未就绪"}, {false, false, "CF 和 SSH 均未就绪"},
	} {
		snap := colab.Snapshot{PublicURL: "https://models.example", HealthOK: tc.cf, ModelsOK: tc.cf, Env: colab.EnvStatus{TunnelMode: "both"}, SSHRoute: &colab.ModelRoute{URL: "http://127.0.0.1:18095", OK: tc.ssh}}
		st := config.BotStateData{}
		home, _ := RenderHomeCard(snap, st)
		manage, _ := renderManageCard(snap, "qwen4", st)
		for _, text := range []string{home, manage} {
			if !strings.Contains(text, tc.want) || !strings.Contains(text, "127.0.0.1:18095") {
				t.Fatalf("missing dual-route status %q: %s", tc.want, text)
			}
		}
	}
}

func TestDispatchUpdateRecoversPanicAndWebhookFailClosed(t *testing.T) {
	tmp := t.TempDir()
	cfg := &config.Config{
		AllowedUsers:      map[int64]bool{123456: true},
		AllowedUsersSlice: []int64{123456},
		WorkDir:           tmp,
		Location:          time.UTC,
	}
	st, _ := config.LoadState(tmp)
	b := New(cfg, st, tgapi.NewClient("https://api.telegram.org", "tok"), colab.NewManager(cfg, st))

	// 1. Empty webhook secret must fail-closed with 500 Internal Server Error.
	h := b.WebhookHandler(context.Background(), "")
	req := httptest.NewRequest(http.MethodPost, "/telegram/webhook", strings.NewReader(`{"update_id":1}`))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("expected 500 fail-closed when secretToken is empty, got %d", rec.Code)
	}

	// 2. Panic inside update handler goroutine is recovered safely without crashing.
	recoveredCh := make(chan any, 1)
	b.updateRecover = func(r any) { recoveredCh <- r }
	b.updateFn = func(context.Context, tgapi.Update) { panic("boom-test-panic") }
	b.dispatchUpdate(context.Background(), tgapi.Update{UpdateID: 42})
	select {
	case r := <-recoveredCh:
		if r != "boom-test-panic" {
			t.Fatalf("unexpected recovered value: %v", r)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for panic recovery")
	}
}

func TestBuildQuickBenchArgsPrefersSSHTunnelURLInBothMode(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("BASALT_KEY", "bench-key")
	t.Setenv("PUBLIC_URL", "https://cf.example.com")
	t.Setenv("SSH_TUNNEL_URL", "http://127.0.0.1:18090")
	t.Setenv("TUNNEL_MODE", "both")

	cfg := &config.Config{WorkDir: tmp, Location: time.UTC}
	st, _ := config.LoadState(tmp)
	b := New(cfg, st, tgapi.NewClient("http://127.0.0.1:1", "tok"), colab.NewManager(cfg, st))

	argsBoth, err := b.buildQuickBenchArgs()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(argsBoth, "http://127.0.0.1:18090/v1") {
		t.Fatalf("expected both mode quick bench to prefer local SSH loopback, got %v", argsBoth)
	}

	t.Setenv("TUNNEL_MODE", "cf")
	argsCF, err := b.buildQuickBenchArgs()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(argsCF, "https://cf.example.com/v1") {
		t.Fatalf("expected cf mode quick bench to use PublicURL, got %v", argsCF)
	}
}

func TestModelsCardDynamicEngineFeaturesAndPruneButton(t *testing.T) {
	snap := colab.Snapshot{
		ModelHFRepo:    "geoffsym/nokeepai_Qwen4-35B-A3B-Unbound-MXFP8-basalt",
		ModelName:      "nokeepai_Qwen4-35B-A3B-Unbound-MXFP8.basalt",
		EngineFeatures: "fp8 KV · mtp · max-running 4 · 16G 会话缓存 · --vision off",
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Host: &colab.HostMetrics{
				ModelBytes: 100 << 30,
				ModelFiles: []colab.ModelFileInfo{
					{Name: "a.basalt", Bytes: 60 << 30},
					{Name: "old.basalt", Bytes: 40 << 30},
				},
			},
		},
	}
	body, kb := RenderModelsCard(snap, config.BotStateData{ModelPreset: "unbound-mxfp8"})
	if !strings.Contains(body, "fp8 KV · mtp · max-running 4 · 16G 会话缓存 · --vision off") {
		t.Fatalf("expected dynamic EngineFeatures in RenderModelsCard, got %s", body)
	}
	if !strings.Contains(body, "2 个文件") {
		t.Fatalf("expected multi-model disk warning, got %s", body)
	}
	foundPrune := false
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "act:prune_models" {
				foundPrune = true
			}
		}
	}
	if !foundPrune {
		t.Fatalf("missing act:prune_models button in RenderModelsCard: %+v", kb.InlineKeyboard)
	}
}

func TestModelsCardKVDtypeButtonsAndLength(t *testing.T) {
	snap := colab.Snapshot{
		CollectedAt: time.Now(),
		ModelHFRepo: config.BuiltinModelPresets[0].HFRepo,
		ModelName:   config.BuiltinModelPresets[0].FileName,
		ModelAlias:  config.BuiltinModelPresets[0].Alias,
		Preset:      config.BuiltinModelPresets[0],
		KVDtype:     "fp16",
		Env:         colab.EnvStatus{TunnelMode: "cf", HasBasaltKey: true, HasTunnelToken: true},
	}
	st := config.BotStateData{ActiveAccount: "acc1", SessionName: "g4_unbound", ModelPreset: "unbound-mxfp8", KVDtype: "fp16"}
	body, kb := RenderModelsCard(snap, st)
	if tgapi.UTF16Len(body) > tgapi.MaxMessageUTF16 {
		t.Fatalf("RenderModelsCard exceeds 4096 UTF-16 units: %d", tgapi.UTF16Len(body))
	}
	if !strings.Contains(body, "fp16 KV") {
		t.Fatalf("expected fp16 KV in RenderModelsCard, got %s", body)
	}
	var gotLLMSub, gotRestart bool
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			switch btn.CallbackData {
			case "tab:models:llm":
				gotLLMSub = true
			case "act:restart_basalt":
				gotRestart = true
			}
		}
	}
	if !gotLLMSub || !gotRestart {
		t.Fatalf("missing expected L3 LLM sub-page/restart buttons: llm=%v restart=%v", gotLLMSub, gotRestart)
	}

	llmBody, llmKB := RenderModelsLLMCard(snap, st)
	if tgapi.UTF16Len(llmBody) > tgapi.MaxMessageUTF16 {
		t.Fatalf("RenderModelsLLMCard exceeds 4096 UTF-16 units: %d", tgapi.UTF16Len(llmBody))
	}
	var gotInt8, gotFP16, gotLLMRestart bool
	for _, row := range llmKB.InlineKeyboard {
		for _, btn := range row {
			switch btn.CallbackData {
			case "kv:set:int8":
				gotInt8 = true
				if strings.HasPrefix(btn.Text, "✅") {
					t.Fatalf("did not expect int8 checked when fp16 is active: %+v", btn)
				}
			case "kv:set:fp16":
				gotFP16 = true
				if !strings.HasPrefix(btn.Text, "✅") || btn.Style != "success" {
					t.Fatalf("expected fp16 active checked button, got %+v", btn)
				}
			case "act:restart_basalt":
				gotLLMRestart = true
			}
		}
	}
	if !gotInt8 || !gotFP16 || !gotLLMRestart {
		t.Fatalf("missing expected KV/restart buttons in RenderModelsLLMCard: int8=%v fp16=%v restart=%v", gotInt8, gotFP16, gotLLMRestart)
	}

	homeTxt, _ := RenderHomeCard(snap, st)
	if tgapi.UTF16Len(homeTxt) > tgapi.MaxMessageUTF16 || !strings.Contains(homeTxt, "fp16 KV") {
		t.Fatalf("expected valid RenderHomeCard with fp16 KV, len=%d body=%s", tgapi.UTF16Len(homeTxt), homeTxt)
	}
}

func TestRenderNoSessionLogsCard(t *testing.T) {
	cst := time.FixedZone("CST", 8*3600)
	now := time.Date(2026, 12, 15, 10, 35, 54, 0, cst)
	st := config.BotStateData{ActiveAccount: "acc1", SessionName: "g4_unbound"}
	body, kb := renderNoSessionLogsView("boot", 50, false, st, now)
	for _, want := range []string{"当前没有活动的 Colab 会话", "acc1", "g4_unbound", "🚀 抢占部署", "10:35:54 CST"} {
		if !strings.Contains(body, want) {
			t.Fatalf("no-session logs card missing %q:\n%s", want, body)
		}
	}
	for _, unwanted := range []string{"读取日志失败", "exit status", "not found"} {
		if strings.Contains(body, unwanted) {
			t.Fatalf("no-session logs card should not contain %q:\n%s", unwanted, body)
		}
	}
	foundDeploy := false
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "act:deploy" {
				foundDeploy = true
			}
		}
	}
	if !foundDeploy {
		t.Fatalf("expected deploy button in no-session logs card: %+v", kb.InlineKeyboard)
	}
}

func TestRenderLogsCardExpandableFormattedAndTimestamp(t *testing.T) {
	var rawLines []string
	for i := 0; i < 10; i++ {
		pp := 145743 + i
		cached := 145188 + i
		rawLines = append(rawLines,
			fmt.Sprintf("2026-12-11T08:05:%02dZ [server] request prompt %d cached %d output 0", i, pp, cached),
			fmt.Sprintf("2026-12-11T08:05:%02dZ [server] s1 done pp=%d/%dc 0.1s 6719t/s tg=91 557.9t/s acc=70%% dl=4.5 ttft=0.1s end=stop", i, pp, cached),
		)
	}
	raw := strings.Join(rawLines, "\n")

	sumBody, sumKB := RenderLogsCard("basalt", 50, raw)
	if tgapi.UTF16Len(sumBody) > tgapi.MaxMessageUTF16 {
		t.Fatalf("summary logs card exceeded 4096 UTF-16: %d", tgapi.UTF16Len(sumBody))
	}
	for _, want := range []string{"<blockquote expandable>", "</blockquote>", "🕒 采集于 ", "[s1] 输入 145.7K (缓存 99.6%) → 输出 91"} {
		if !strings.Contains(sumBody, want) {
			t.Fatalf("summary logs card missing %q:\n%s", want, sumBody)
		}
	}
	if strings.Contains(sumBody, "输出 0 tokens") {
		t.Fatalf("expected redundant output 0 lines merged in summary card:\n%s", sumBody)
	}
	if strings.Count(sumBody, "• ") != 10 {
		t.Fatalf("expected 10 formatted request lines (>4), got %d:\n%s", strings.Count(sumBody, "• "), sumBody)
	}
	if sumKB.InlineKeyboard[2][1].Text != "最近 200 行" {
		t.Fatalf("expected toggle to 200 lines from 50, got %+v", sumKB.InlineKeyboard[2])
	}

	cst := time.FixedZone("CST", 8*3600)
	now := time.Date(2026, 12, 11, 16, 10, 30, 0, cst)
	rawBody, rawKB := renderLogsView("basalt", 200, raw, true, nil, now)
	if tgapi.UTF16Len(rawBody) > tgapi.MaxMessageUTF16 {
		t.Fatalf("expanded logs card exceeded 4096 UTF-16: %d", tgapi.UTF16Len(rawBody))
	}
	for _, want := range []string{"<blockquote expandable><pre>", "</pre></blockquote>", "16:05:09 [server] s1 done", "<i>🕒 采集于 16:10:30 CST</i>"} {
		if !strings.Contains(rawBody, want) {
			t.Fatalf("expanded logs card missing %q:\n%s", want, rawBody)
		}
	}
	if rawKB.InlineKeyboard[2][1].Text != "最近 50 行" {
		t.Fatalf("expected toggle to 50 lines from 100, got %+v", rawKB.InlineKeyboard[2])
	}
}

func TestModelsCardRAGButtonsHomeAndLogs(t *testing.T) {
	snap := colab.Snapshot{
		CollectedAt: time.Now(),
		PublicURL:   "https://gpu.example.com",
		ModelHFRepo: config.BuiltinModelPresets[0].HFRepo,
		ModelName:   config.BuiltinModelPresets[0].FileName,
		ModelAlias:  config.BuiltinModelPresets[0].Alias,
		Preset:      config.BuiltinModelPresets[0],
		KVDtype:     "int8",
		RAGEnabled:  true,
		EmbedAlias:  "qwen3-embed",
		RerankAlias: "qwen3-rerank",
		RAG: &colab.RAGHealthInfo{
			Enabled: true,
			Embed:   colab.RAGServiceStatus{OK: true, Alias: "qwen3-embed"},
			Rerank:  colab.RAGServiceStatus{OK: true, Alias: "qwen3-rerank"},
		},
		Env: colab.EnvStatus{TunnelMode: "cf", HasBasaltKey: true, HasTunnelToken: true},
	}
	st := config.BotStateData{ActiveAccount: "acc1", SessionName: "g4_unbound", ModelPreset: "unbound-mxfp8"}
	body, kb := RenderModelsCard(snap, st)
	if tgapi.UTF16Len(body) > tgapi.MaxMessageUTF16 {
		t.Fatalf("RenderModelsCard exceeds 4096 UTF-16: %d", tgapi.UTF16Len(body))
	}
	if !strings.Contains(body, "🟢 开启 · 标准 Q8 (qwen3-embed + qwen3-rerank)") {
		t.Fatalf("expected active RAG status in RenderModelsCard, got %s", body)
	}
	var gotRAGSub bool
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "tab:models:rag" {
				gotRAGSub = true
			}
		}
	}
	if !gotRAGSub {
		t.Fatalf("missing tab:models:rag button in RenderModelsCard")
	}

	ragBody, ragKB := RenderModelsRAGCard(snap, st)
	if tgapi.UTF16Len(ragBody) > tgapi.MaxMessageUTF16 {
		t.Fatalf("RenderModelsRAGCard exceeds 4096 UTF-16: %d", tgapi.UTF16Len(ragBody))
	}
	var gotOn, gotOff bool
	for _, row := range ragKB.InlineKeyboard {
		for _, btn := range row {
			switch btn.CallbackData {
			case "rag:set:1":
				gotOn = true
				if !strings.HasPrefix(btn.Text, "✅") || btn.Style != "success" {
					t.Fatalf("expected rag:set:1 active success button, got %+v", btn)
				}
			case "rag:set:0":
				gotOff = true
				if strings.HasPrefix(btn.Text, "✅") {
					t.Fatalf("did not expect rag:set:0 checked when enabled: %+v", btn)
				}
			}
		}
	}
	if !gotOn || !gotOff {
		t.Fatalf("missing RAG toggle buttons in RenderModelsRAGCard: on=%v off=%v", gotOn, gotOff)
	}

	homeBody, _ := RenderHomeCard(snap, st)
	if tgapi.UTF16Len(homeBody) > tgapi.MaxMessageUTF16 {
		t.Fatalf("RenderHomeCard exceeds 4096 UTF-16: %d", tgapi.UTF16Len(homeBody))
	}
	for _, want := range []string{"🟢 <code>qwen3-embed</code>", "🟢 <code>qwen3-rerank</code>"} {
		if !strings.Contains(homeBody, want) {
			t.Fatalf("expected %q in RenderHomeCard, got %s", want, homeBody)
		}
	}

	manageBody, _ := renderManageCard(snap, "qwen4", st)
	for _, want := range []string{"/v1/embeddings", "/v1/rerank"} {
		if !strings.Contains(manageBody, want) {
			t.Fatalf("expected %q in renderManageCard, got %s", want, manageBody)
		}
	}

	ragLogBody, ragLogKB := RenderLogsCard("rag", 50, "2026-12-11T08:05:12Z [rag-gateway] POST /v1/rerank -> rerank status=200 18.2ms")
	if !strings.Contains(ragLogBody, "运行日志 · RAG") || !strings.Contains(ragLogBody, "[网关] POST /v1/rerank → rerank · 200 (18.2ms)") {
		t.Fatalf("unexpected RAG logs card body: %s", ragLogBody)
	}
	var gotRAGTab bool
	for _, btn := range ragLogKB.InlineKeyboard[0] {
		if btn.CallbackData == "tab:logs:rag:50" && btn.Style == "primary" {
			gotRAGTab = true
		}
	}
	if !gotRAGTab {
		t.Fatalf("expected active RAG log source button, got %+v", ragLogKB.InlineKeyboard[0])
	}
}

func TestPlanAComfyUICardsAndCallbacks(t *testing.T) {
	nvfp4Preset, ok := config.LookupPreset("unbound-nvfp4-q8ple")
	if !ok {
		t.Fatalf("missing unbound-nvfp4-q8ple preset")
	}
	snap := colab.Snapshot{
		CollectedAt:    time.Now(),
		PublicURL:      "https://gpu.example.com",
		ModelHFRepo:    nvfp4Preset.HFRepo,
		ModelName:      nvfp4Preset.FileName,
		ModelAlias:     nvfp4Preset.Alias,
		Preset:         nvfp4Preset,
		KVDtype:        "int8",
		RAGEnabled:     true,
		EmbedAlias:     "qwen3-embed",
		RerankAlias:    "qwen3-rerank",
		ComfyUIEnabled: true,
		ComfyUIPacks:   "all",
		ComfyUI:        &colab.ComfyUIHealthInfo{Enabled: true, OK: true, Packs: "all"},
		EngineFeatures: "int8 KV · dflash2 · max-running 4 · 24G 会话缓存 · 16G 检查点池 · --vision dynamic · 45G VRAM预留 · RAG 精简Q6 (qwen3-embed+qwen3-rerank) · ComfyUI(all)",
		Env:            colab.EnvStatus{TunnelMode: "both", HasBasaltKey: true, HasTunnelToken: true},
	}
	st := config.BotStateData{
		ActiveAccount:       "acc1",
		SessionName:         "g4_unbound",
		ModelPreset:         "unbound-nvfp4-q8ple",
		ModelPresetSelected: true,
		KVDtype:             "int8",
		RAGEnabled:          "1",
		ComfyUIEnabled:      "1",
		ComfyUIPacks:        "all",
	}

	body, kb := RenderModelsCard(snap, st)
	if tgapi.UTF16Len(body) > tgapi.MaxMessageUTF16 {
		t.Fatalf("Plan A RenderModelsCard exceeds 4096 UTF-16: %d", tgapi.UTF16Len(body))
	}
	if !strings.Contains(body, "🟢 开启 · 正常全套 (Qwen图2.1+LTX-2.5音视频)") {
		t.Fatalf("expected active ComfyUI line in RenderModelsCard, got %s", body)
	}
	if !strings.Contains(body, "自定义组合") {
		t.Fatalf("expected unbound-nvfp4-q8ple + int8 to show 自定义组合 rather than false Plan A match, got %s", body)
	}
	wantL3CBs := map[string]bool{
		"combo:plan_b_adult": false,
		"combo:plan_c_anime": false,
		"combo:plan_d_photo": false,
		"combo:plan_a":       false,
		"combo:pure_unbound": false,
		"combo:pure_mxfp8":   false,
		"tab:models:llm":     false,
		"tab:models:comfy":   false,
		"tab:models:rag":     false,
	}
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if len(btn.CallbackData) > 64 {
				t.Fatalf("callback_data exceeds 64 bytes: %q (%d)", btn.CallbackData, len(btn.CallbackData))
			}
			if _, ok := wantL3CBs[btn.CallbackData]; ok {
				wantL3CBs[btn.CallbackData] = true
			}
		}
	}
	for cb, found := range wantL3CBs {
		if !found {
			t.Fatalf("missing button %q in RenderModelsCard", cb)
		}
	}

	// Verify L4 LLM and ComfyUI sub-pages expose the granular controls cleanly.
	_, llmKB := RenderModelsLLMCard(snap, st)
	_, comfyKB := RenderModelsComfyCard(snap, st)
	wantL4CBs := map[string]bool{
		"model:set:unbound-nvfp4-q8ple": false,
		"kv:set:nvfp4":                  false,
		"comfy:set:off":                 false,
		"comfy:set:all":                 false,
		"comfy:toggle:anima":            false,
		"comfy:toggle:illustrious":      false,
		"comfy:toggle:qwen_image":       false,
		"comfy:toggle:qwen_image_unc":   false,
		"comfy:toggle:noobai":           false,
		"comfy:toggle:ltx25_unc":        false,
		"comfy:toggle:wan22_hq":         false,
		"comfy:set:anime_silent":        false,
		"comfy:set:anime_audio":         false,
		"comfy:set:adult":               false,
		"tab:models":                    false,
	}
	for _, subKB := range []*tgapi.InlineKeyboardMarkup{llmKB, comfyKB} {
		for _, row := range subKB.InlineKeyboard {
			for _, btn := range row {
				if len(btn.CallbackData) > 64 {
					t.Fatalf("L4 callback_data exceeds 64 bytes: %q (%d)", btn.CallbackData, len(btn.CallbackData))
				}
				if _, ok := wantL4CBs[btn.CallbackData]; ok {
					wantL4CBs[btn.CallbackData] = true
				}
			}
		}
	}
	for cb, found := range wantL4CBs {
		if !found {
			t.Fatalf("missing button %q across L4 model sub-pages", cb)
		}
	}

	homeBody, _ := RenderHomeCard(snap, st)
	if !strings.Contains(homeBody, "ComfyUI: 🟢 <code>正常全套 (Qwen图2.1+LTX-2.5音视频)</code>") {
		t.Fatalf("expected ComfyUI online status in RenderHomeCard, got %s", homeBody)
	}
	manageBody, _ := renderManageCard(snap, "qwen4", st)
	if !strings.Contains(manageBody, "生图工作台 (ComfyUI)") {
		t.Fatalf("expected ComfyUI web endpoint in renderManageCard, got %s", manageBody)
	}
	_, logKB := RenderLogsCard("comfyui", 50, "2026-12-11T08:05:12Z Starting server")
	var gotComfyLog bool
	for _, btn := range logKB.InlineKeyboard[0] {
		if btn.CallbackData == "tab:logs:comfyui:50" && btn.Style == "primary" {
			gotComfyLog = true
		}
	}
	if !gotComfyLog {
		t.Fatalf("expected active comfyui log tab, got %+v", logKB.InlineKeyboard[0])
	}
}

func TestBroadcastSuppressesRepeatedPermanentDeliveryErrors(t *testing.T) {
	tmp := t.TempDir()
	var (
		mu         sync.Mutex
		chat400Cnt int
	)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/sendMessage") {
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.ChatID == 222 {
				mu.Lock()
				chat400Cnt++
				mu.Unlock()
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"ok":false,"error_code":400,"description":"Bad Request: chat not found"}`))
				return
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()

	cfg := &config.Config{
		WorkDir:           tmp,
		AllowedUsers:      map[int64]bool{111: true, 222: true},
		AllowedUsersSlice: []int64{111, 222},
		Location:          time.UTC,
	}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient(api.URL, "tok"), colab.NewManager(cfg, st))

	b.Broadcast(context.Background(), "hello 1", nil)
	b.Broadcast(context.Background(), "hello 2", nil)
	b.Broadcast(context.Background(), "hello 3", nil)

	mu.Lock()
	got400 := chat400Cnt
	mu.Unlock()
	if got400 != 3 {
		t.Fatalf("expected all 3 broadcasts attempted, got %d", got400)
	}
	b.broadcastMu.Lock()
	supp := b.unreachedBroadcast[222]
	_, has111 := b.unreachedBroadcast[111]
	b.broadcastMu.Unlock()
	if !strings.Contains(supp, "chat not found") || has111 {
		t.Fatalf("unexpected unreachedBroadcast state: 222=%q 111_present=%v", supp, has111)
	}

	// Clearing after user interacts resets suppression.
	b.handleMessage(context.Background(), &tgapi.Message{
		From: &tgapi.User{ID: 222},
		Chat: tgapi.Chat{ID: 222, Type: "private"},
		Text: "/help",
	})
	b.broadcastMu.Lock()
	_, stillSupp := b.unreachedBroadcast[222]
	b.broadcastMu.Unlock()
	if stillSupp {
		t.Fatalf("expected user interaction to clear unreachedBroadcast suppression")
	}
}

func TestColabStartTaskOver512KiBLineDoesNotDeadlockAndEmitsG4Allocated(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	skill := filepath.Join(dir, "skill")
	if err := os.MkdirAll(filepath.Join(skill, "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	// Emit a 1 MiB single line without newline, followed by G4_ALLOCATED line.
	script := "#!/bin/sh\n" +
		"dd if=/dev/zero bs=1024 count=1024 2>/dev/null | tr '\\0' 'A'\n" +
		"printf '\\n[start_g4] G4 allocated on attempt 1\\n'\n" +
		"exit 0\n"
	if err := os.WriteFile(filepath.Join(skill, "scripts", "start_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: dir, SkillDir: skill, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	mgr := colab.NewManager(cfg, st)

	var (
		mu          sync.Mutex
		gotAllocEvt bool
	)
	mgr.SetTaskEventHook(func(event, _ string) {
		if event == "G4_ALLOCATED" {
			mu.Lock()
			gotAllocEvt = true
			mu.Unlock()
		}
	})

	doneCh := make(chan error, 1)
	var doneLines []string
	if err := mgr.StartTask(context.Background(), "超长行回归", "start_g4.sh", nil, nil, nil, func(err error, lines []string) {
		doneLines = lines
		doneCh <- err
	}); err != nil {
		t.Fatalf("StartTask failed: %v", err)
	}
	select {
	case err := <-doneCh:
		if err != nil {
			t.Fatalf("StartTask returned error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("StartTask deadlocked on >512KiB stdout line")
	}

	mu.Lock()
	allocEvt := gotAllocEvt
	mu.Unlock()
	if !allocEvt || !mgr.TaskState().G4Allocated {
		t.Fatalf("expected G4_ALLOCATED after >512KiB line, evt=%v state=%+v", allocEvt, mgr.TaskState())
	}
	if len(doneLines) < 2 {
		t.Fatalf("expected at least 2 output lines, got %d", len(doneLines))
	}
	if len(doneLines[0]) > 512*1024 {
		t.Fatalf("oversized line was not capped to 512KiB: got %d bytes", len(doneLines[0]))
	}
}

func TestSnapshotOverlayMuseSingleSlotCustomAliasAndBothRouteDrift(t *testing.T) {
	// 1. Custom MODEL_ALIAS in .env preserved when !ModelPresetSelected (P1-4).
	dirCustom := t.TempDir()
	t.Setenv("MODEL_HF_REPO", "")
	t.Setenv("MODEL_NAME", "")
	t.Setenv("MODEL_ALIAS", "")
	if err := os.WriteFile(filepath.Join(dirCustom, ".env"), []byte("MODEL_ALIAS=my-custom-alias\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfgCustom := &config.Config{WorkDir: dirCustom, SkillDir: dirCustom, Location: time.UTC}
	stCustom, _ := config.LoadState(dirCustom)
	mgrCustom := colab.NewManager(cfgCustom, stCustom)
	_, _, _, _, gotAlias := mgrCustom.ModelDeployment()
	if gotAlias != "my-custom-alias" {
		t.Fatalf("expected custom .env MODEL_ALIAS preserved when unselected, got %q", gotAlias)
	}

	// 2. QuickSnapshot & CollectSnapshot reflect MuseGlimmer + SingleSlotBoost in real time (P1-4)
	//    AND TUNNEL_MODE=both stays online while live server serves old alias qwen4 (P1-8 + P2-14).
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			_, _ = w.Write([]byte(`{"status":"ok","max_context":1048576}`))
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen4"}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "both")
	t.Setenv("BASALT_KEY", "test-key-123456")
	t.Setenv("PUBLIC_URL", srv.URL)
	t.Setenv("SSH_TUNNEL_URL", srv.URL)

	cfg := &config.Config{WorkDir: dir, SkillDir: dir, Location: time.UTC}
	st, _ := config.LoadState(dir)
	if err := st.Update(func(d *config.BotStateData) {
		d.ModelPreset = "muse-glimmer-nvfp4"
		d.ModelPresetSelected = true
		d.SingleSlotBoost = "1"
		d.RAGEnabled = "0"
	}); err != nil {
		t.Fatal(err)
	}
	mgr := colab.NewManager(cfg, st)

	qSnap := mgr.QuickSnapshot()
	if qSnap.Env.BasaltSingleSlotBoost != "1" {
		t.Fatalf("QuickSnapshot missing BasaltSingleSlotBoost=1: %q", qSnap.Env.BasaltSingleSlotBoost)
	}
	for _, want := range []string{"内置DFlash2", "max-running 1", "spec 16", "--vision dynamic"} {
		if !strings.Contains(qSnap.EngineFeatures, want) {
			t.Fatalf("QuickSnapshot EngineFeatures missing %q: %q", want, qSnap.EngineFeatures)
		}
	}

	liveSnap := mgr.CollectSnapshot(context.Background())
	if !liveSnap.HealthOK || !liveSnap.ModelsOK || liveSnap.SSHRoute == nil || !liveSnap.SSHRoute.OK {
		t.Fatalf("TUNNEL_MODE=both must stay online when pre-selecting muse-glimmer before hot restart: health=%v models=%v (%s) ssh=%+v",
			liveSnap.HealthOK, liveSnap.ModelsOK, liveSnap.ModelsErr, liveSnap.SSHRoute)
	}
	if liveSnap.Env.BasaltSingleSlotBoost != "1" || !strings.Contains(liveSnap.EngineFeatures, "spec 16") {
		t.Fatalf("CollectSnapshot overlay mismatch: ssb=%q feat=%q", liveSnap.Env.BasaltSingleSlotBoost, liveSnap.EngineFeatures)
	}

	stSnap := st.Snapshot()
	statusTxt, drift := configApplyStatus(liveSnap, stSnap)
	if !drift || !strings.Contains(statusTxt, "模型/别名") {
		t.Fatalf("expected alias drift against live qwen4, got status=%q drift=%v", statusTxt, drift)
	}
	homeBody, homeKB := RenderHomeCard(liveSnap, stSnap)
	if !strings.Contains(homeBody, "<code>muse-glimmer</code>") {
		t.Fatalf("expected RenderHomeCard to show muse-glimmer alias:\n%s", homeBody)
	}
	foundHotRestart := false
	for _, row := range homeKB.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "act:restart_basalt" {
				foundHotRestart = true
			}
		}
	}
	if !foundHotRestart {
		t.Fatalf("expected hot restart button to remain visible on online TUNNEL_MODE=both card: %+v", homeKB.InlineKeyboard)
	}
}

func TestStartAccountPoolProbeSurvivesShortCallerCancel(t *testing.T) {
	dir := t.TempDir()
	binDir := filepath.Join(dir, "bin")
	scriptsDir := filepath.Join(dir, "scripts")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(scriptsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Dummy colab binary so exec.LookPath("colab") succeeds.
	if err := os.WriteFile(filepath.Join(binDir, "colab"), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(scriptsDir, "colab_probe.py"), []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	probeStub := filepath.Join(dir, "probe_stub.sh")
	if err := os.WriteFile(probeStub, []byte("#!/bin/sh\nsleep 0.15\nprintf '{\"has_ext\":true,\"accounts\":[{\"account\":\"acc1\",\"auth_state\":\"ok\",\"has_balance\":true,\"balance\":123.4,\"sessions\":[]}]}\\n'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli-cfg"))

	cfg := &config.Config{WorkDir: dir, SkillDir: dir, ColabPython: probeStub, Location: time.UTC}
	st, _ := config.LoadState(dir)
	mgr := colab.NewManager(cfg, st)
	mgr.SetAccountProbeCache(colab.NewAccountProbeCache(30 * time.Second))

	shortCtx, shortCancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer shortCancel()
	wait1 := mgr.StartAccountPoolProbe(shortCtx, true)
	wait2 := mgr.StartAccountPoolProbe(context.Background(), false)

	// Caller 1 times out early; caller 2 must still receive complete result from shared flight.
	accs1, _ := wait1(shortCtx)
	if len(accs1) != 0 {
		t.Fatalf("expected caller 1 short ctx to time out early, got %+v", accs1)
	}
	longCtx, longCancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer longCancel()
	accs2, hasExt := wait2(longCtx)
	if !hasExt || len(accs2) != 1 || accs2[0].Account != "acc1" || !accs2[0].HasBalance {
		t.Fatalf("caller 2 failed after caller 1 cancelled short ctx: hasExt=%v accs=%+v", hasExt, accs2)
	}
}

func TestConfigApplyStatusWan720SingleSlotKVPoolUnitsAndStaleMusePreset(t *testing.T) {
	t.Parallel()
	// 1. Wan720 + MaxRunning=1 must not falsely flag single-slot boost drift.
	//    KVPool units 512k/1M/auto must match resolved numeric values without false drift.
	snapWan := colab.Snapshot{
		HealthOK: true,
		Env:      colab.EnvStatus{BasaltKVPool: "512k"},
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Services: &colab.ServiceMetrics{
				BootReady: &colab.BootReadyInfo{
					Model:           "Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt",
					KVDtype:         "nvfp4",
					RAGEnabled:      false,
					ComfyUIEnabled:  true,
					ComfyUIPacks:    "anime",
					MaxRunning:      1,
					SingleSlotBoost: false,
					KVPool:          "524288",
				},
			},
		},
	}
	stWan := config.BotStateData{
		ModelPreset:         "unbound-nvfp4-q8ple",
		ModelPresetSelected: true,
		KVDtype:             "nvfp4",
		RAGEnabled:          "0",
		ComfyUIEnabled:      "1",
		ComfyUIPacks:        "anime",
		SingleSlotBoost:     "1",
	}
	if txt, drift := configApplyStatus(snapWan, stWan); drift {
		t.Fatalf("expected no drift for Wan720(MaxRunning=1)+512k==524288, got (%q, %v)", txt, drift)
	}

	// BASALT_KV_POOL=auto matches Plan C calibrated default 524288.
	snapWan.Env.BasaltKVPool = "auto"
	if txt, drift := configApplyStatus(snapWan, stWan); drift {
		t.Fatalf("expected no drift for BASALT_KV_POOL=auto matching Plan C 524288, got (%q, %v)", txt, drift)
	}

	// BASALT_KV_POOL=1M matches 1048576.
	snapWan.Env.BasaltKVPool = "1M"
	snapWan.Hardware.Services.BootReady.KVPool = "1048576"
	if txt, drift := configApplyStatus(snapWan, stWan); drift {
		t.Fatalf("expected no drift for BASALT_KV_POOL=1M matching 1048576, got (%q, %v)", txt, drift)
	}

	// 2. Stale snapshot (qwen4) + switched st.ModelPreset (muse-glimmer-nvfp4) updates cards & drift immediately (P2-14).
	staleSnap := colab.Snapshot{
		HealthOK:   true,
		ModelAlias: "qwen4",
		Env: colab.EnvStatus{
			ModelSource: "hf",
			ModelHFRepo: "ukisai/Swift-Qwen4-35B-A3B-Basalt",
			ModelAlias:  "qwen4",
		},
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Services: &colab.ServiceMetrics{
				BootReady: &colab.BootReadyInfo{
					Model:      "Swift-Qwen4-35B-A3B-MXFP8.basalt",
					HFRepo:     "ukisai/Swift-Qwen4-35B-A3B-Basalt",
					Alias:      "qwen4",
					KVDtype:    "int8",
					RAGEnabled: true,
				},
			},
		},
	}
	stMuse := config.BotStateData{
		ModelPreset:         "muse-glimmer-nvfp4",
		ModelPresetSelected: true,
		KVDtype:             "int8",
		RAGEnabled:          "1",
		ComfyUIEnabled:      "0",
	}
	txt, drift := configApplyStatus(staleSnap, stMuse)
	if !drift || !strings.Contains(txt, "权重仓库") || !strings.Contains(txt, "模型别名") {
		t.Fatalf("expected HFRepo & Alias drift when switching to muse-glimmer, got (%q, %v)", txt, drift)
	}
	for name, body := range map[string]string{
		"home":   func() string { s, _ := RenderHomeCard(staleSnap, stMuse); return s }(),
		"models": func() string { s, _ := RenderModelsCard(staleSnap, stMuse); return s }(),
		"llm":    func() string { s, _ := RenderModelsLLMCard(staleSnap, stMuse); return s }(),
	} {
		if !strings.Contains(body, "<code>muse-glimmer</code>") {
			t.Fatalf("%s card failed to display updated muse-glimmer alias:\n%s", name, body)
		}
	}
}

func TestFleetWizardBothModeManualPortEntrySucceedsBeforeHost(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("G4BOT_SSH_RECEIVER", "")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli-cfg"))

	var (
		mu       sync.Mutex
		lastEdit tgapi.EditMessageTextReq
	)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "sendMessage"):
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":77}}`))
		case strings.HasSuffix(r.URL.Path, "editMessageText"):
			var req tgapi.EditMessageTextReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			lastEdit = req
			mu.Unlock()
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		}
	}))
	defer api.Close()

	cfg := &config.Config{WorkDir: dir, AllowedUsers: map[int64]bool{10: true}, Location: time.UTC}
	st, _ := config.LoadState(dir)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	root := New(cfg, st, tgapi.NewClient(api.URL, "tok"), colab.NewManager(cfg, st))
	if err := root.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	actor := cardActor{user: 10, chat: 10}
	draft := instanceSetup{
		id:      "setup1",
		name:    "model-1",
		account: "acc1",
		preset:  "official-nvfp4",
		mode:    "both",
		expires: time.Now().Add(time.Minute),
	}
	root.fleet.setupMu.Lock()
	root.fleet.setups[actor] = draft
	root.fleet.setupMu.Unlock()

	// Trigger manual port prompt, then reply with port "18097" before entering host.
	root.fleet.handleInstanceSetup(ctx, &tgapi.CallbackQuery{
		ID:      "cq-port",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 70, Chat: tgapi.Chat{ID: 10, Type: "private"}},
	}, "setup1:input:port")

	root.handleUpdate(ctx, tgapi.Update{Message: &tgapi.Message{
		From:           &tgapi.User{ID: 10},
		Chat:           tgapi.Chat{ID: 10, Type: "private"},
		ReplyToMessage: &tgapi.Message{MessageID: 77},
		Text:           "18097",
	}})

	root.fleet.setupMu.Lock()
	after := root.fleet.setups[actor]
	root.fleet.setupMu.Unlock()
	if after.port != "18097" || after.stage() != "host" {
		t.Fatalf("expected both mode manual port accepted and advanced to host stage, got %+v (stage=%s)", after, after.stage())
	}
	mu.Lock()
	editTxt := lastEdit.Text
	mu.Unlock()
	if strings.Contains(editTxt, "⚠️") || !strings.Contains(editTxt, "Cloudflare") {
		t.Fatalf("unexpected wizard edit after valid both-mode port input:\n%s", editTxt)
	}
}

func TestCancelCardClassificationAndFleetRootClientAndRenameRollback(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2 acc3 acc4 acc5 acc6 acc7")
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli-cfg"))

	var (
		mu    sync.Mutex
		edits []tgapi.EditMessageTextReq
	)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "editMessageText") {
			var req tgapi.EditMessageTextReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			edits = append(edits, req)
			mu.Unlock()
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1}}`))
	}))
	defer api.Close()

	cfg := &config.Config{WorkDir: dir, SkillDir: dir, AllowedUsers: map[int64]bool{10: true}, Location: time.UTC}
	st, _ := config.LoadState(dir)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	root := New(cfg, st, tgapi.NewClient(api.URL, "tok"), colab.NewManager(cfg, st))
	if err := root.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	// Create 6 instances so Fleet console renders a page:instances:1 pagination button.
	for i := 1; i <= 6; i++ {
		if err := root.fleet.add([]string{
			fmt.Sprintf("node%d", i),
			fmt.Sprintf("acc%d", i),
			"official-nvfp4",
			fmt.Sprintf("ssh:%d", 18100+i),
		}); err != nil {
			t.Fatal(err)
		}
	}

	// 1. Stale cancel button on Home card containing "任务:" must refresh Home card, NOT Log card (P2-10).
	node1 := root.fleet.get("node1")
	node1.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq-home",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 81, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: "🖥 实例总览\n任务: 🔄 部署模型"},
		Data:    "cancel:task:999",
	})
	mu.Lock()
	homeEdit := edits[len(edits)-1]
	mu.Unlock()
	if !strings.Contains(homeEdit.Text, "实例总览") || strings.Contains(homeEdit.Text, "运行日志") {
		t.Fatalf("Home card with '任务:' was misclassified as log card:\n%s", homeEdit.Text)
	}

	// 2. Stale cancel button on Fleet Console routed to child bot must edit via root.tg (no i:node1:page:instances:* pollution).
	node1.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq-fleet",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 82, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: "🗂 实例控制台\nnode1"},
		Data:    "cancel:task:999",
	})
	mu.Lock()
	fleetEdit := edits[len(edits)-1]
	mu.Unlock()
	if !strings.Contains(fleetEdit.Text, "实例控制台") || fleetEdit.ReplyMarkup == nil {
		t.Fatalf("expected Fleet console card edit, got:\n%s", fleetEdit.Text)
	}
	foundCleanPage := false
	for _, row := range fleetEdit.ReplyMarkup.InlineKeyboard {
		for _, btn := range row {
			if strings.Contains(btn.CallbackData, "page:instances:") {
				if strings.HasPrefix(btn.CallbackData, "i:") {
					t.Fatalf("Fleet pagination button polluted with child scope prefix: %q", btn.CallbackData)
				}
				foundCleanPage = true
			}
		}
	}
	if !foundCleanPage {
		t.Fatalf("expected clean page:instances:* button on Fleet console: %+v", fleetEdit.ReplyMarkup.InlineKeyboard)
	}

	// 3. Fleet.rename refuses active task and preserves SessionName = "g4_" + oldName (P2-11).
	scriptsDir := filepath.Join(dir, "scripts")
	if err := os.MkdirAll(scriptsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(scriptsDir, "ctl_g4.sh"), []byte("#!/bin/sh\nsleep 2\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := node1.mgr.StartTask(ctx, "busy", "ctl_g4.sh", []string{"noop"}, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if err := root.fleet.rename("node1", "node1x"); err == nil {
		t.Fatal("expected Fleet.rename to reject instance with active task")
	}
	_, _ = node1.mgr.CancelTaskWithMode(false)
	_ = node1.mgr.WaitTaskDone(ctx)
	stCheck, err := config.LoadState(filepath.Join(dir, "instances", "node1"))
	if err != nil {
		t.Fatalf("LoadState after rejected rename: %v", err)
	}
	if stCheck.Snapshot().SessionName != "g4_node1" {
		t.Fatalf("expected preserved session g4_node1, got %q", stCheck.Snapshot().SessionName)
	}
}

func TestCardsResourcesWan720RAG42GiBAndPlainTextAudioConflict(t *testing.T) {
	t.Parallel()
	if got := comfyReserveGiB("photo", true); got != 42.0 {
		t.Fatalf("expected wan720 && ragOn reserve 42.0 GiB (43008 MiB), got %.1f", got)
	}
	if got := comfyReserveGiB("anime", true); got != 42.0 {
		t.Fatalf("expected anime && ragOn reserve 42.0 GiB (43008 MiB), got %.1f", got)
	}

	snap := colab.Snapshot{
		HealthOK:       true,
		AudioEnabled:   true,
		AudioPacks:     "standard",
		AudioResidency: "resident",
		Env:            colab.EnvStatus{ModelHFRepo: "ukisai/Swift-Qwen4-35B-A3B-Basalt"},
	}
	st := config.BotStateData{
		ModelPreset:         "official-mxfp8",
		ModelPresetSelected: true,
		RAGEnabled:          "1",
		AudioEnabled:        "1",
		AudioPacks:          "standard",
		AudioResidency:      "resident",
	}
	reason := audioResidentBudgetConflict(snap, st, "standard")
	if !strings.Contains(reason, "< 16G") || strings.Contains(reason, "&lt;") {
		t.Fatalf("audioResidentBudgetConflict must output plain-text '< 16G' without '&lt;', got %q", reason)
	}

	audioCard, _ := RenderModelsAudioCard(snap, st)
	if err := validateTelegramHTML(audioCard); err != nil {
		t.Fatalf("RenderModelsAudioCard invalid HTML: %v\n%s", err, audioCard)
	}
	if !strings.Contains(audioCard, "&lt; 16G") {
		t.Fatalf("expected HTML-escaped '&lt; 16G' in RenderModelsAudioCard:\n%s", audioCard)
	}
	if strings.Count(audioCard, "显存预算不足") != 1 {
		t.Fatalf("expected audio conflict warning rendered once (not duplicated), got %d occurrences:\n%s", strings.Count(audioCard, "显存预算不足"), audioCard)
	}
	if strings.Contains(audioCard, "🟡 ⚠️") || strings.Contains(audioCard, "保留常驻显存") {
		t.Fatalf("audio card still contains duplicate emoji or contradictory wording:\n%s", audioCard)
	}
}

func TestLaunchStreamTaskDraftCancelWritesReleaseMarker(t *testing.T) {
	dir := t.TempDir()
	skill := filepath.Join(dir, "skill")
	if err := os.MkdirAll(filepath.Join(skill, "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
set -u
LOG_DIR="$COLAB_WORKDIR/logs"
mkdir -p "$LOG_DIR"
on_term() {
  if ls "$LOG_DIR"/cancel_release_* >/dev/null 2>&1; then
    echo "RELEASED" > "$LOG_DIR/draft_cancel_outcome.txt"
  else
    echo "MISSING_MARKER" > "$LOG_DIR/draft_cancel_outcome.txt"
  fi
  exit 143
}
trap on_term TERM INT
touch "$LOG_DIR/started"
i=0
while [ "$i" -lt 100 ]; do
  sleep 0.05
  i=$((i + 1))
done
exit 1
`
	if err := os.WriteFile(filepath.Join(skill, "scripts", "start_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	draftCBCh := make(chan string, 2)
	finalizedCh := make(chan struct{}, 2)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "sendMessage") {
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			if strings.Contains(req.Text, "已取消") {
				select {
				case finalizedCh <- struct{}{}:
				default:
				}
			}
			if req.ReplyMarkup != nil {
				for _, row := range req.ReplyMarkup.InlineKeyboard {
					for _, btn := range row {
						if strings.HasPrefix(btn.CallbackData, "cancel:draft:") {
							select {
							case draftCBCh <- btn.CallbackData:
							default:
							}
						}
					}
				}
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":91}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()

	cfg := &config.Config{WorkDir: dir, SkillDir: skill, AllowedUsers: map[int64]bool{10: true}, Location: time.UTC}
	st, _ := config.LoadState(dir)
	b := New(cfg, st, tgapi.NewClient(api.URL, "tok"), colab.NewManager(cfg, st))
	b.streamMinGap = 20 * time.Millisecond

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	b.launchStreamTask(ctx, 10, 0, true, "部署模型", "start_g4.sh", nil)

	var draftCB string
	select {
	case draftCB = <-draftCBCh:
	case <-ctx.Done():
		t.Fatal("timed out waiting for cancel:draft callback button")
	}
	// Wait for start_g4.sh to install trap before clicking draft cancel.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(filepath.Join(dir, "logs", "started")); err == nil {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	b.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq-draft-cancel",
		From:    tgapi.User{ID: 10},
		Message: &tgapi.Message{MessageID: 91, Chat: tgapi.Chat{ID: 10, Type: "private"}},
		Data:    draftCB,
	})
	if err := b.mgr.WaitTaskDone(ctx); err != nil {
		t.Fatalf("WaitTaskDone: %v", err)
	}
	select {
	case <-finalizedCh:
	case <-ctx.Done():
	}
	b.bgWG.Wait()
	raw, err := os.ReadFile(filepath.Join(dir, "logs", "draft_cancel_outcome.txt"))
	if err != nil {
		t.Fatalf("read outcome: %v", err)
	}
	if strings.TrimSpace(string(raw)) != "RELEASED" {
		t.Fatalf("expected cancel_release marker written on draft cancel, got %q", strings.TrimSpace(string(raw)))
	}
}
