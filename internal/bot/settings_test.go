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
	cards.click(10, 7, cards.button("值班与保活"))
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
	if !strings.Contains(cards.lastText(), "RAG 关") {
		t.Fatalf("expected models card text to reflect RAG 关 immediately, got %q", cards.lastText())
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
