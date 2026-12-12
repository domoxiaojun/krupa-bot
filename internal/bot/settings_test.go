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

func TestSettingsCardsPersistPerInstance(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	f, cards := settingsFixture(t, dir)
	if err := f.add([]string{"beta", "acc2", "official-mxfp8", "cf:b.example.invalid"}); err != nil {
		t.Fatal(err)
	}
	beta := f.get("beta")
	if !f.selectInstance(10, "main") {
		t.Fatal("missing main")
	}
	const scope = "i:beta:"
	cards.click(10, 7, scope+"tab:settings")
	cards.click(10, 7, cards.buttonContaining("保活重抢"))
	cards.click(10, 7, cards.button("编辑启停时间"))
	cards.click(10, 7, cards.button("启动小时"))
	cards.click(10, 7, cards.button("09"))
	cards.click(10, 7, cards.button("启动分钟"))
	cards.click(10, 7, cards.button("17"))
	save := cards.button("保存时段")
	cards.click(10, 7, save)
	if got := beta.state.Snapshot(); got.ScheduleStartHHMM != "09:17" || got.ScheduleEnabled || f.get("main").state.Snapshot().ScheduleStartHHMM == "09:17" {
		t.Fatalf("time picker changed the wrong settings: %+v", got)
	}
	cards.click(10, 7, scope+"sched:set:duty:1")
	cards.click(10, 7, scope+"sched:set:duty:1")
	cards.click(10, 7, scope+"setting:interval")
	cards.click(10, 7, cards.button("600 秒"))
	if beta.state.Snapshot().KeepaliveIntervalSec != 600 {
		t.Fatal("interval preset was not saved")
	}
	cards.click(10, 7, scope+"setting:interval")
	cards.click(10, 7, cards.button("自定义数值"))
	promptID := cards.replyPrompt()
	cards.reply(20, 7, promptID, "300")
	cards.reply(10, 8, promptID, "300")
	if beta.state.Snapshot().KeepaliveIntervalSec == 300 {
		t.Fatal("another admin or topic used the prompt")
	}
	cards.reply(10, 7, promptID, "305")
	cards.reply(10, 7, promptID, "999")
	cards.click(10, 7, scope+"setting:ccu")
	cards.click(10, 7, cards.button("自定义数值"))
	cards.reply(10, 7, cards.replyPrompt(), "75.25")
	st, err := config.LoadState(beta.cfg.WorkDir)
	if err != nil {
		t.Fatal(err)
	}
	got := st.Snapshot()
	if got.ScheduleStartHHMM != "09:17" || got.ScheduleStopHHMM != "02:00" || !got.ScheduleEnabled || got.KeepaliveIntervalSec != 305 || got.CCUAlertThreshold != 75.25 {
		t.Fatalf("incorrect saved settings: %+v", got)
	}
	if err := config.SetAccountNote(dir, "acc1", "旧备注"); err != nil {
		t.Fatal(err)
	}
	cards.click(10, 7, "fleet:note:acc1")
	cards.reply(10, 7, cards.replyPrompt(), "主实例")
	if config.LoadAccountNotes(dir)["acc1"] != "主实例" {
		t.Fatal("edited note not saved")
	}
	cards.click(10, 7, "fleet:clear_note:acc1")
	if len(config.LoadAccountNotes(dir)) != 0 {
		t.Fatal("note not cleared")
	}
	if err := beta.saveDuty(dutyHours{"10:00", "12:00"}, nil, true); err != nil {
		t.Fatal(err)
	}
	cards.click(10, 7, save)
	if got := beta.state.Snapshot().ScheduleStartHHMM; got != "10:00" {
		t.Fatalf("stale card overwrote a newer schedule: %s", got)
	}
}

func TestCreateInstanceThroughCards(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "both")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2 acc3")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "1")
	t.Setenv("SSH_TUNNEL_REMOTE_PORT", "18090")
	t.Setenv("SSH_TUNNEL_LISTEN_PORTS", "18090,18095,18096")
	cli := `#!/bin/sh
case "${3:-}" in
  usage) printf 'Available compute units: 1200.0\nUsage rate: 0.00/h\n' ;;
  sessions) printf '[colab] No active sessions found on server.\n' ;;
  '') exit 0 ;;
  *) exit 2 ;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "colab"), []byte(cli), 0700); err != nil {
		t.Fatal(err)
	}
	f, cards := settingsFixture(t, dir)
	cards.click(10, 7, "fleet:add")
	cards.click(10, 7, cards.button("选择 acc2"))
	preset := cards.buttonContaining("Official MXFP8")
	cards.click(20, 7, preset)
	if len(f.list()) != 1 {
		t.Fatal("another admin used the draft")
	}
	cards.click(10, 7, preset)
	cards.click(10, 7, cards.button("CF + SSH"))
	cards.click(10, 7, cards.button("18095"))
	cards.click(10, 7, cards.button("填写 CF 域名"))
	cards.reply(10, 7, cards.replyPrompt(), "beta.example.invalid")
	cards.click(10, 7, cards.button("修改实例名"))
	cards.reply(10, 7, cards.replyPrompt(), "beta")
	create := cards.button("确认创建")
	if f.get("beta") != nil {
		t.Fatal("draft created an instance before confirmation")
	}
	cards.click(10, 7, create)
	cards.click(10, 7, create)
	beta := f.get("beta")
	if beta == nil || f.selected(10) != beta || f.selected(20) != nil || beta.cfg.SSHRemotePort() != "18095" || beta.state.Snapshot().ActiveAccount != "acc2" || beta.state.Snapshot().ModelPreset != "official-mxfp8" || !strings.Contains(beta.cfg.EffectiveDeployment().PublicURL, "beta.example.invalid") {
		t.Fatal("invalid saved binding after card setup")
	}
	if got := f.exampleSSHPort(); got != "18096" {
		t.Fatalf("used port still offered: %s", got)
	}
	if beta.mgr.TaskState().Running {
		t.Fatal("save should not request a GPU")
	}
}

func TestManualSSHPortInputRejectsConflictEarly(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "ssh")
	t.Setenv("SSH_TUNNEL_HOST", "vps.example.invalid")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2 acc3")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	cli := `#!/bin/sh
case "${3:-}" in
  usage) printf 'Available compute units: 1200.0\nUsage rate: 0.00/h\n' ;;
  sessions) printf '[colab] No active sessions found on server.\n' ;;
  '') exit 0 ;;
  *) exit 2 ;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "colab"), []byte(cli), 0700); err != nil {
		t.Fatal(err)
	}
	f, cards := settingsFixture(t, dir)
	if err := f.add([]string{"beta", "acc2", "unbound-mxfp8", "ssh:18095"}); err != nil {
		t.Fatal(err)
	}
	cards.click(10, 7, "fleet:add")
	cards.click(10, 7, cards.button("选择 acc3"))
	cards.click(10, 7, cards.buttonContaining("Unbound-v1.2-MXFP8"))
	cards.click(10, 7, cards.button("反向 SSH"))
	cards.click(10, 7, cards.button("输入端口"))
	promptID := cards.replyPrompt()
	// Port 18095 is already used by beta: manual input must be rejected immediately before review stage.
	cards.reply(10, 7, promptID, "18095")
	f.setupMu.Lock()
	draft := f.setups[cardActor{chat: -1, thread: 7, user: 10}]
	f.setupMu.Unlock()
	if draft.port != "" {
		t.Fatalf("expected conflicting manual port 18095 to be rejected, got port=%q", draft.port)
	}
}

type settingsCardsFixture struct {
	t      *testing.T
	root   *Bot
	ctx    context.Context
	mu     sync.Mutex
	nextID int
	prompt int
	text   string
	markup tgapi.InlineKeyboardMarkup
}

func settingsFixture(t *testing.T, dir string) (*Fleet, *settingsCardsFixture) {
	t.Helper()
	cards := &settingsCardsFixture{t: t}
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/sendMessage") || strings.HasSuffix(r.URL.Path, "/editMessageText") {
			var req struct {
				Text   string `json:"text"`
				Markup struct {
					tgapi.InlineKeyboardMarkup
					ForceReply bool `json:"force_reply"`
				} `json:"reply_markup"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			cards.mu.Lock()
			defer cards.mu.Unlock()
			cards.nextID++
			if req.Text != "" {
				cards.text = req.Text
			}
			if req.Markup.ForceReply {
				cards.prompt = cards.nextID
			}
			if req.Markup.InlineKeyboard != nil {
				cards.markup = req.Markup.InlineKeyboardMarkup
			}
			fmt.Fprintf(w, `{"ok":true,"result":{"message_id":%d}}`, cards.nextID)
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	t.Cleanup(api.Close)
	t.Setenv("PUBLIC_URL", api.URL)
	cfg := &config.Config{WorkDir: dir, SkillDir: dir, AllowedUsers: map[int64]bool{10: true, 20: true}, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	cards.ctx = ctx
	cards.root = New(cfg, st, tgapi.NewClient(api.URL, "fixture"), colab.NewManager(cfg, st))
	if err := cards.root.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	return cards.root.fleet, cards
}

func (c *settingsCardsFixture) click(user, thread int64, data string) {
	c.t.Helper()
	c.root.handleUpdate(c.ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{
		ID: "click", From: tgapi.User{ID: user}, Data: data,
		Message: &tgapi.Message{MessageID: 1, MessageThreadID: thread, Chat: tgapi.Chat{ID: -1, Type: "supergroup"}},
	}})
}

func (c *settingsCardsFixture) reply(user, thread int64, id int, text string) {
	c.root.handleUpdate(c.ctx, tgapi.Update{Message: &tgapi.Message{Text: text, From: &tgapi.User{ID: user}, MessageThreadID: thread,
		Chat: tgapi.Chat{ID: -1, Type: "supergroup"}, ReplyToMessage: &tgapi.Message{MessageID: id},
	}})
}

func (c *settingsCardsFixture) replyPrompt() int {
	c.t.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.prompt == 0 {
		c.t.Fatal("missing Telegram ForceReply prompt")
	}
	return c.prompt
}

func (c *settingsCardsFixture) button(text string) string {
	c.t.Helper()
	return c.findButton(func(label string) bool { return label == text })
}

func (c *settingsCardsFixture) buttonContaining(text string) string {
	c.t.Helper()
	return c.findButton(func(label string) bool { return strings.Contains(label, text) })
}

func (c *settingsCardsFixture) findButton(match func(string) bool) string {
	c.t.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, row := range c.markup.InlineKeyboard {
		for _, button := range row {
			if len(button.CallbackData) > 64 {
				c.t.Fatalf("oversized Telegram callback: %s", button.CallbackData)
			}
			if match(button.Text) {
				return button.CallbackData
			}
		}
	}
	c.t.Fatalf("button not found in %+v", c.markup)
	return ""
}

func (c *settingsCardsFixture) lastText() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.text
}

func TestKVDtypeSwitchPersistsPerInstance(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	f, cards := settingsFixture(t, dir)
	if err := f.add([]string{"beta", "acc2", "official-mxfp8", "cf:b.example.invalid"}); err != nil {
		t.Fatal(err)
	}
	const scope = "i:beta:"
	cards.click(10, 7, scope+"tab:models")
	cards.click(10, 7, scope+"kv:set:fp16")

	beta := f.get("beta")
	st, err := config.LoadState(beta.cfg.WorkDir)
	if err != nil {
		t.Fatal(err)
	}
	if st.Snapshot().KVDtype != "fp16" {
		t.Fatalf("expected beta persisted KVDtype=fp16, got %q", st.Snapshot().KVDtype)
	}
	if mainKV := f.get("main").state.Snapshot().KVDtype; mainKV != "" {
		t.Fatalf("expected main KVDtype untouched, got %q", mainKV)
	}
	if !strings.Contains(cards.lastText(), "fp16 KV") {
		t.Fatalf("expected models card text to reflect fp16 KV immediately, got %q", cards.lastText())
	}
	if cb := cards.buttonContaining("KV: fp16"); cb != scope+"kv:set:fp16" {
		t.Fatalf("unexpected fp16 button callback: %q", cb)
	}
	if cb := cards.button("🔄 热重启生效"); cb != scope+"act:restart_basalt" {
		t.Fatalf("expected scoped restart button, got %q", cb)
	}
}

func TestRAGSwitchPersistsPerInstance(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	f, cards := settingsFixture(t, dir)
	if err := f.add([]string{"beta", "acc2", "official-mxfp8", "cf:b.example.invalid"}); err != nil {
		t.Fatal(err)
	}
	const scope = "i:beta:"
	cards.click(10, 7, scope+"tab:models")
	cards.click(10, 7, scope+"rag:set:0")

	beta := f.get("beta")
	st, err := config.LoadState(beta.cfg.WorkDir)
	if err != nil {
		t.Fatal(err)
	}
	if st.Snapshot().RAGEnabled != "0" {
		t.Fatalf("expected beta persisted RAGEnabled=0, got %q", st.Snapshot().RAGEnabled)
	}
	if mainRAG := f.get("main").state.Snapshot().RAGEnabled; mainRAG != "" {
		t.Fatalf("expected main RAGEnabled untouched, got %q", mainRAG)
	}
	if !strings.Contains(cards.lastText(), "⚪ 关闭") {
		t.Fatalf("expected RAG sub-page text to reflect 关闭 immediately, got %q", cards.lastText())
	}
	if cb := cards.buttonContaining("RAG: 关闭"); cb != scope+"rag:set:0" {
		t.Fatalf("unexpected RAG off button callback: %q", cb)
	}
}

func TestComboAndComfyUICallbackAutoSwitchGuards(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	f, cards := settingsFixture(t, dir)
	b := f.get("main")
	const scope = "i:main:"

	// 1. Clicking comfy:set:krea2 while on default MXFP8 must auto-switch preset to official-nvfp4.
	cards.click(10, 7, scope+"comfy:set:krea2")
	st := b.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "krea2" || st.ModelPreset != "official-nvfp4" {
		t.Fatalf("expected auto-switch to official-nvfp4+ComfyUI(krea2), got %+v", st)
	}

	// 2. Switching model back to official-mxfp8 must auto-disable ComfyUI.
	cards.click(10, 7, scope+"model:set:official-mxfp8")
	st = b.state.Snapshot()
	if st.ModelPreset != "official-mxfp8" || st.ComfyUIEnabled != "0" {
		t.Fatalf("expected MXFP8 switch to auto-disable ComfyUI, got %+v", st)
	}

	// 3. Clicking combo:plan_a atomically applies full Plan A (jesdga official-nvfp4).
	cards.click(10, 7, scope+"combo:plan_a")
	st = b.state.Snapshot()
	if st.ModelPreset != "official-nvfp4" || st.KVDtype != "nvfp4" || st.RAGEnabled != "1" || st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "all" {
		t.Fatalf("expected combo:plan_a full Plan A state, got %+v", st)
	}

	// 4. Clicking combo:pure_mxfp8 atomically restores pure MXFP8 (jesdga official-mxfp8) + RAG with ComfyUI off.
	cards.click(10, 7, scope+"combo:pure_mxfp8")
	st = b.state.Snapshot()
	if st.ModelPreset != "official-mxfp8" || st.KVDtype != "int8" || st.RAGEnabled != "1" || st.ComfyUIEnabled != "0" {
		t.Fatalf("expected combo:pure_mxfp8 state, got %+v", st)
	}
}

func TestPlanBAdultComboAndPacksValidation(t *testing.T) {
	dir := t.TempDir()
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	cfg := &config.Config{
		WorkDir:      dir,
		AllowedUsers: map[int64]bool{1001: true},
	}
	b := New(cfg, st, nil, colab.NewManager(cfg, st))

	// Verify NormalizeComfyUIPacks accepts Plan B packs & combinations and rejects garbage.
	for _, valid := range []string{"adult", "adult_fp8", "adult_img", "chroma", "illustrious", "wan22_hq", "wan22_fp8", "chroma,illustrious"} {
		if got, ok := config.NormalizeComfyUIPacks(valid); !ok || got != valid {
			t.Fatalf("NormalizeComfyUIPacks(%q) = (%q, %v), want (%q, true)", valid, got, ok, valid)
		}
	}
	if _, ok := config.NormalizeComfyUIPacks("not_a_real_pack"); ok {
		t.Fatal("expected unknown pack to be rejected")
	}

	// Simulate combo:plan_b_adult state transition and verify EngineFeaturesSummary reflects heavy-video VRAM reserve.
	if err := b.updateSettings(func(d *config.BotStateData) {
		d.ModelPreset = "official-nvfp4"
		d.ModelPresetSelected = true
		d.KVDtype = "nvfp4"
		d.RAGEnabled = "0"
		d.ComfyUIEnabled = "1"
		d.ComfyUIPacks = "adult"
	}); err != nil {
		t.Fatalf("updateSettings: %v", err)
	}
	eff := config.EffectiveEnv{
		BasaltKVCache:   "nvfp4",
		LlamaRAGEnabled: "0",
		ComfyUIEnabled:  "1",
		ComfyUIPacks:    "adult",
	}
	sum := eff.EngineFeaturesSummary()
	for _, want := range []string{"nvfp4 KV", "max-running 2", "--vision dynamic", "42G VRAM预留", "RAG 关", "ComfyUI(adult)"} {
		if !strings.Contains(sum, want) {
			t.Fatalf("EngineFeaturesSummary() = %q, missing %q", sum, want)
		}
	}
}

func TestRenderFleetCardShowsScheduleRegrabAndTaskControls(t *testing.T) {
	now := time.Now()
	items := []FleetInstanceSummary{
		{
			Name: "main",
			State: config.BotStateData{
				ActiveAccount:     "acc1",
				SessionName:       "g4_unbound",
				ScheduleEnabled:   true,
				ScheduleStartHHMM: "08:50",
				ScheduleStopHHMM:  "02:00",
				AutoRegrab:        true,
			},
			Snap: colab.Snapshot{
				PublicURL: "https://example.test",
				Task: colab.TaskStatus{
					Running:     true,
					Name:        "scheduled_grab",
					StartedAt:   now.Add(-5 * time.Minute),
					RecentLines: []string{"[start_g4] G4 allocate attempt 2"},
				},
			},
		},
	}
	body, kb := RenderFleetCard(items, nil, 0, "webhook", now)
	for _, want := range []string{"08:50→02:00", "自动重抢", "申请 G4 · 第 2 轮"} {
		if !strings.Contains(body, want) {
			t.Fatalf("RenderFleetCard missing %q in body:\n%s", want, body)
		}
	}
	var hasTaskLog, hasCancel bool
	for _, row := range kb.InlineKeyboard {
		for _, btn := range row {
			if btn.CallbackData == "i:main:tab:logs:task:50" {
				hasTaskLog = true
			}
			if strings.HasPrefix(btn.CallbackData, "i:main:cancel:task:") {
				hasCancel = true
			}
		}
	}
	if !hasTaskLog || !hasCancel {
		t.Fatalf("expected fleet card running-task buttons (taskLog=%v cancel=%v)", hasTaskLog, hasCancel)
	}
}

func TestUIHierarchyAllLayersExactCombosAndUTF16Budget(t *testing.T) {
	now := time.Now()

	// 1. Exact combo detection: Unbound NVFP4 + ComfyUI(all) must NOT falsely match Plan A.
	snapUnbound := colab.Snapshot{ModelName: "nokeepai_Qwen4-35B-A3B-Unbound-NVFP4-Q8PLE.basalt", KVDtype: "nvfp4", RAGEnabled: true, ComfyUIEnabled: true, ComfyUIPacks: "all"}
	stUnbound := config.BotStateData{ModelPreset: "unbound-nvfp4-q8ple", KVDtype: "nvfp4", RAGEnabled: "1", ComfyUIEnabled: "1", ComfyUIPacks: "all"}
	if id, label := detectActiveCombo(snapUnbound, stUnbound); id != "" || !strings.Contains(label, "自定义") {
		t.Fatalf("expected unbound NVFP4 combo to be custom, got (%q, %q)", id, label)
	}

	// Exact Plan B match.
	stPlanB := config.BotStateData{ModelPreset: "official-nvfp4", KVDtype: "nvfp4", RAGEnabled: "0", ComfyUIEnabled: "1", ComfyUIPacks: "adult"}
	if id, _ := detectActiveCombo(colab.Snapshot{}, stPlanB); id != "plan_b_adult" {
		t.Fatalf("expected plan_b_adult exact match, got %q", id)
	}
	// Exact Plan A match.
	stPlanA := config.BotStateData{ModelPreset: "official-nvfp4", KVDtype: "nvfp4", RAGEnabled: "1", ComfyUIEnabled: "1", ComfyUIPacks: "all"}
	if id, _ := detectActiveCombo(colab.Snapshot{}, stPlanA); id != "plan_a" {
		t.Fatalf("expected plan_a exact match, got %q", id)
	}
	// Exact Pure MXFP8 match.
	stPure := config.BotStateData{ModelPreset: "official-mxfp8", KVDtype: "int8", RAGEnabled: "1", ComfyUIEnabled: "0"}
	if id, _ := detectActiveCombo(colab.Snapshot{}, stPure); id != "pure_mxfp8" {
		t.Fatalf("expected pure_mxfp8 exact match, got %q", id)
	}

	// Empty st with live snap must resolve from snap without misclassifying.
	livePlanBSnap := colab.Snapshot{
		Preset:         config.BuiltinModelPresets[1], // official-nvfp4
		KVDtype:        "nvfp4",
		RAG:            &colab.RAGHealthInfo{Enabled: false},
		ComfyUIEnabled: true,
		ComfyUIPacks:   "adult",
	}
	if id, _ := detectActiveCombo(livePlanBSnap, config.BotStateData{}); id != "plan_b_adult" {
		t.Fatalf("expected live snap with empty st to resolve plan_b_adult, got %q", id)
	}
	// Stale ComfyUIPacks="adult" must NOT block pure_mxfp8 match when ComfyUI is disabled.
	stPureStalePack := config.BotStateData{ModelPreset: "official-mxfp8", KVDtype: "int8", RAGEnabled: "1", ComfyUIEnabled: "0", ComfyUIPacks: "adult"}
	if id, _ := detectActiveCombo(livePlanBSnap, stPureStalePack); id != "pure_mxfp8" {
		t.Fatalf("expected pure_mxfp8 match despite stale ComfyUIPacks when ComfyUI=0, got %q", id)
	}
	// Staged st override over running snap immediately flips to custom combo.
	stOverride := config.BotStateData{ModelPreset: "unbound-nvfp4-q8ple", KVDtype: "nvfp4", RAGEnabled: "0", ComfyUIEnabled: "1", ComfyUIPacks: "adult"}
	if id, label := detectActiveCombo(livePlanBSnap, stOverride); id != "" || !strings.Contains(label, "自定义") {
		t.Fatalf("expected staged override over running snap to show custom combo, got (%q, %q)", id, label)
	}

	// 2. Worst-case full-page L1 RenderFleetCard (4 busy instances, long emails/URLs) stays <= 4096 UTF-16 & <= 64B scoped callbacks.
	var items []FleetInstanceSummary
	var pool []colab.AccountUsage
	for i := 1; i <= accountsPerPage; i++ {
		name := fmt.Sprintf("prod-gpu-%d", i)
		acc := fmt.Sprintf("acc%d", i)
		au := colab.AccountUsage{
			Account:    acc,
			Email:      fmt.Sprintf("long.operator.account.%d@example-corp.org", i),
			Note:       "主力高配",
			AuthState:  "ok",
			HasBalance: true,
			Balance:    1980.5,
			HasRate:    true,
			RatePerHr:  12.3,
			ActiveG4:   true,
		}
		pool = append(pool, au)
		items = append(items, FleetInstanceSummary{
			Name: name,
			State: config.BotStateData{
				ActiveAccount:     acc,
				SessionName:       "g4_" + name,
				ModelPreset:       "official-nvfp4",
				KVDtype:           "nvfp4",
				RAGEnabled:        "0",
				ComfyUIEnabled:    "1",
				ComfyUIPacks:      "adult",
				ScheduleEnabled:   true,
				ScheduleStartHHMM: "08:50",
				ScheduleStopHHMM:  "02:00",
				AutoRegrab:        true,
			},
			Snap: colab.Snapshot{
				PublicURL: fmt.Sprintf("https://long-subdomain-instance-%d.example-gateway.org", i),
				HealthOK:  true,
				ModelsOK:  true,
				Accounts:  []colab.AccountUsage{au},
				Hardware: &colab.HardwareTelemetry{
					OK:   true,
					GPU:  &colab.GPUInfo{Name: "NVIDIA RTX PRO 6000 Blackwell", MemUsedMiB: 45000, MemTotalMiB: 97887, TempC: 42, UtilGPUPct: 20, PowerW: 110, PowerLimitW: 600},
					Host: &colab.HostMetrics{MemUsedBytes: 40 << 30, MemTotalBytes: 177 << 30, DiskUsedBytes: 130 << 30, DiskTotalBytes: 180 << 30, DiskUsedPct: 72},
				},
			},
		})
	}
	fleetBody, fleetKB := RenderFleetCard(items, pool, 0, "webhook", now)
	if tgapi.UTF16Len(fleetBody) > tgapi.MaxMessageUTF16 {
		t.Fatalf("4-instance worst-case RenderFleetCard exceeds 4096 UTF-16: %d", tgapi.UTF16Len(fleetBody))
	}
	for _, row := range fleetKB.InlineKeyboard {
		for _, btn := range row {
			if len(btn.CallbackData) > 64 {
				t.Fatalf("fleet callback_data > 64B: %q", btn.CallbackData)
			}
		}
	}

	// 3. All L2-L4 + global cards: row budgets, breadcrumbs, UTF-16 limits & scoped 64B callback lengths.
	snapFull := colab.Snapshot{
		CollectedAt: now,
		PublicURL:   "https://gpu.example.com",
		ModelHFRepo: "jesdga/Qwen4-35B-A3B-Basalt",
		ModelName:   "Qwen4-35B-A3B-NVFP4.basalt",
		ModelAlias:  "qwen4",
		HealthOK:    true,
		ModelsOK:    true,
		Accounts:    pool[:1],
		Hardware:    items[0].Snap.Hardware,
	}
	type cardCheck struct {
		name    string
		body    string
		kb      *tgapi.InlineKeyboardMarkup
		maxRows int
	}
	makeCheck := func(name, body string, kb *tgapi.InlineKeyboardMarkup, maxRows int) cardCheck {
		return cardCheck{name: name, body: body, kb: kb, maxRows: maxRows}
	}
	bHome, kHome := RenderHomeCard(snapFull, stPlanB)
	bModels, kModels := RenderModelsCard(snapFull, stPlanB)
	bLLM, kLLM := RenderModelsLLMCard(snapFull, stPlanB)
	bComfy, kComfy := RenderModelsComfyCard(snapFull, stPlanB)
	bRAG, kRAG := RenderModelsRAGCard(snapFull, stPlanB)
	bSched, kSched := RenderScheduleCard(snapFull, stPlanB, "Asia/Shanghai")
	bManage, kManage := renderManageCard(snapFull, "qwen4", stPlanB)
	bHW, kHW := RenderHardwareCard(snapFull, stPlanB)
	bAccts, kAccts := RenderAccountsCard(snapFull, stPlanB)
	bLogs, kLogs := RenderLogsCard("task", 50, "running grab")
	bBench, kBench := RenderBenchCard(snapFull)
	bPool, kPool := RenderGlobalAccountsCard([]GlobalAccountEntry{{Usage: pool[0], BoundInstance: "main", SessionName: "g4_main"}}, 0, now)
	bAccDet, kAccDet := RenderAccountDetailCard(GlobalAccountEntry{Usage: pool[0], BoundInstance: "main", SessionName: "g4_main"}, now)
	bHF, kHF := RenderHFStatusCard(&config.Config{WorkDir: t.TempDir()}, nil)
	checks := []cardCheck{
		makeCheck("L2-Home", bHome, kHome, 5),
		makeCheck("L3-Models", bModels, kModels, 6),
		makeCheck("L4-LLM", bLLM, kLLM, 7),
		makeCheck("L4-Comfy", bComfy, kComfy, 6),
		makeCheck("L4-RAG", bRAG, kRAG, 4),
		makeCheck("L3-Schedule", bSched, kSched, 7),
		makeCheck("L3-Manage", bManage, kManage, 5),
		makeCheck("L3-HW", bHW, kHW, 4),
		makeCheck("L3-Accounts", bAccts, kAccts, 5),
		makeCheck("L3-Logs", bLogs, kLogs, 5),
		makeCheck("L3-Bench", bBench, kBench, 4),
		makeCheck("L1-Pool", bPool, kPool, 8),
		makeCheck("L2-AccDetail", bAccDet, kAccDet, 5),
		makeCheck("L1-HF", bHF, kHF, 5),
	}
	for _, tc := range checks {
		if tgapi.UTF16Len(tc.body) > tgapi.MaxMessageUTF16 {
			t.Fatalf("%s exceeds 4096 UTF-16: %d", tc.name, tgapi.UTF16Len(tc.body))
		}
		if !strings.Contains(tc.body, "控制台 ›") {
			t.Fatalf("%s missing unified breadcrumb: %s", tc.name, tc.body)
		}
		if len(tc.kb.InlineKeyboard) > tc.maxRows {
			t.Fatalf("%s has %d rows (max %d)", tc.name, len(tc.kb.InlineKeyboard), tc.maxRows)
		}
		for _, row := range tc.kb.InlineKeyboard {
			for _, btn := range row {
				if btn.CallbackData == "" {
					continue
				}
				scoped := btn.CallbackData
				if !strings.HasPrefix(scoped, "fleet:") {
					scoped = "i:prod-gpu-1:" + scoped
				}
				if len(scoped) > 64 {
					t.Fatalf("%s scoped callback > 64B: %q (%d)", tc.name, scoped, len(scoped))
				}
			}
		}
	}

	// 4. Interactive L3 -> L4 navigation & stay-on-subpage after clicking every L4 action.
	dir := t.TempDir()
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	_, cards := settingsFixture(t, dir)
	const scope = "i:main:"
	cards.click(10, 7, scope+"tab:models")
	cards.click(10, 7, cards.buttonContaining("模型/KV"))
	if !strings.Contains(cards.lastText(), "对话模型与 KV") {
		t.Fatalf("expected L4 LLM page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"model:set:official-nvfp4")
	if !strings.Contains(cards.lastText(), "对话模型与 KV") {
		t.Fatalf("expected model:set to stay on L4 LLM page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"kv:set:nvfp4")
	if !strings.Contains(cards.lastText(), "对话模型与 KV") || cards.buttonContaining("KV: nvfp4") != scope+"kv:set:nvfp4" {
		t.Fatalf("expected kv:set to stay on L4 LLM page, got %q", cards.lastText())
	}
	cards.click(10, 7, cards.buttonContaining("模型方案"))
	cards.click(10, 7, cards.buttonContaining("生图视频"))
	if !strings.Contains(cards.lastText(), "生图与视频包") {
		t.Fatalf("expected L4 ComfyUI page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"comfy:set:adult")
	if !strings.Contains(cards.lastText(), "生图与视频包") {
		t.Fatalf("expected comfy:set to stay on L4 ComfyUI page, got %q", cards.lastText())
	}
	cards.click(10, 7, cards.buttonContaining("模型方案"))
	cards.click(10, 7, cards.buttonContaining("RAG检索"))
	if !strings.Contains(cards.lastText(), "RAG 检索组件") {
		t.Fatalf("expected L4 RAG page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"rag:set:0")
	if !strings.Contains(cards.lastText(), "RAG 检索组件") {
		t.Fatalf("expected rag:set to stay on L4 RAG page, got %q", cards.lastText())
	}
}
