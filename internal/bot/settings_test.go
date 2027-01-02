package bot

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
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
	cards.click(10, 7, cards.buttonContaining("保活与定时"))
	cards.click(10, 7, cards.buttonContaining("修改开关机时间"))
	cards.click(10, 7, cards.button("启动小时"))
	cards.click(10, 7, cards.button("09"))
	cards.click(10, 7, cards.button("启动分钟"))
	cards.click(10, 7, cards.button("15"))
	save := cards.button("保存时段")
	cards.click(10, 7, save)
	if got := beta.state.Snapshot(); got.ScheduleStartHHMM != "09:15" || got.ScheduleEnabled || f.get("main").state.Snapshot().ScheduleStartHHMM == "09:15" {
		t.Fatalf("time picker changed the wrong settings: %+v", got)
	}
	// Exact minute via custom HH:MM input
	cards.click(10, 7, cards.buttonContaining("修改开关机时间"))
	cards.click(10, 7, cards.buttonContaining("手动输入"))
	cards.reply(10, 7, cards.replyPrompt(), "09:17 02:00")
	if got := beta.state.Snapshot(); got.ScheduleStartHHMM != "09:17" || got.ScheduleStopHHMM != "02:00" {
		t.Fatalf("custom duty input failed: %+v", got)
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
	preset := cards.buttonContaining("Swift MXFP8")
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
	cards.click(10, 7, cards.buttonContaining("无审查 MXFP8"))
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
	if !strings.Contains(cards.lastText(), "KV 缓存: <code>fp16</code>") {
		t.Fatalf("expected models card text to reflect fp16 KV immediately, got %q", cards.lastText())
	}
	if cb := cards.buttonContaining("fp16"); cb != scope+"kv:set:fp16" {
		t.Fatalf("unexpected fp16 button callback: %q", cb)
	}
	if cb := cards.buttonContaining("应用配置"); cb != scope+"act:restart_basalt" {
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
	if !strings.Contains(cards.lastText(), "⚪ 已关闭") {
		t.Fatalf("expected RAG sub-page text to reflect 关闭 immediately, got %q", cards.lastText())
	}
	if cb := cards.buttonContaining("关闭"); cb != scope+"rag:set:0" {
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

	// 1. Clicking comfy:set:qwen_image while on default official MXFP8 must auto-switch preset to official-nvfp4.
	cards.click(10, 7, scope+"comfy:set:qwen_image")
	st := b.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "qwen_image" || st.ModelPreset != "official-nvfp4" {
		t.Fatalf("expected auto-switch to official-nvfp4+ComfyUI(qwen_image), got %+v", st)
	}

	// 2. Switching model back to official-mxfp8 must auto-disable ComfyUI.
	cards.click(10, 7, scope+"model:set:official-mxfp8")
	st = b.state.Snapshot()
	if st.ModelPreset != "official-mxfp8" || st.ComfyUIEnabled != "0" {
		t.Fatalf("expected MXFP8 switch to auto-disable ComfyUI, got %+v", st)
	}

	// 2b. Clicking comfy:set:adult while on official-mxfp8 must auto-switch to uncensored unbound-nvfp4-q8ple.
	cards.click(10, 7, scope+"comfy:set:adult")
	st = b.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "adult" || st.ModelPreset != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected adult pack from official-mxfp8 to auto-switch to unbound-nvfp4-q8ple, got %+v", st)
	}

	// 2c. Starting from unbound-mxfp8 and enabling an official pack (qwen_image) must preserve Unbound preference -> unbound-nvfp4-q8ple.
	cards.click(10, 7, scope+"model:set:unbound-mxfp8")
	if b.state.Snapshot().ComfyUIEnabled != "0" {
		t.Fatalf("expected unbound-mxfp8 switch to disable ComfyUI")
	}
	cards.click(10, 7, scope+"comfy:set:qwen_image")
	st = b.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "qwen_image" || st.ModelPreset != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected unbound-mxfp8 + qwen_image to preserve uncensored unbound-nvfp4-q8ple, got %+v", st)
	}

	// 2d. Stale Telegram button callback for removed unbound-nvfp4 must transparently migrate to unbound-nvfp4-q8ple.
	cards.click(10, 7, scope+"model:set:unbound-nvfp4")
	if got := b.state.Snapshot().ModelPreset; got != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected stale model:set:unbound-nvfp4 callback to migrate to unbound-nvfp4-q8ple, got %q", got)
	}

	// 3. Clicking all 4 one-click combos atomically applies state and round-trips through detectActiveCombo.
	cards.click(10, 7, scope+"combo:plan_b_adult")
	st = b.state.Snapshot()
	if st.ModelPreset != "unbound-nvfp4-q8ple" || st.KVDtype != "nvfp4" || st.RAGEnabled != "0" || st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "adult" {
		t.Fatalf("expected combo:plan_b_adult uncensored full state, got %+v", st)
	}
	if id, _ := detectActiveCombo(b.mgr.QuickSnapshot(), st); id != "plan_b_adult" {
		t.Fatalf("combo:plan_b_adult failed detectActiveCombo round-trip: %q", id)
	}

	cards.click(10, 7, scope+"combo:plan_a")
	st = b.state.Snapshot()
	if st.ModelPreset != "official-nvfp4" || st.KVDtype != "nvfp4" || st.RAGEnabled != "1" || st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "all" {
		t.Fatalf("expected combo:plan_a full Plan A state, got %+v", st)
	}
	if id, _ := detectActiveCombo(b.mgr.QuickSnapshot(), st); id != "plan_a" {
		t.Fatalf("combo:plan_a failed detectActiveCombo round-trip: %q", id)
	}

	cards.click(10, 7, scope+"combo:pure_unbound")
	st = b.state.Snapshot()
	if st.ModelPreset != "unbound-mxfp8" || st.KVDtype != "int8" || st.RAGEnabled != "1" || st.ComfyUIEnabled != "0" {
		t.Fatalf("expected combo:pure_unbound state, got %+v", st)
	}
	if id, _ := detectActiveCombo(b.mgr.QuickSnapshot(), st); id != "pure_unbound" {
		t.Fatalf("combo:pure_unbound failed detectActiveCombo round-trip: %q", id)
	}

	cards.click(10, 7, scope+"combo:pure_mxfp8")
	st = b.state.Snapshot()
	if st.ModelPreset != "official-mxfp8" || st.KVDtype != "int8" || st.RAGEnabled != "1" || st.ComfyUIEnabled != "0" {
		t.Fatalf("expected combo:pure_mxfp8 state, got %+v", st)
	}
	if id, _ := detectActiveCombo(b.mgr.QuickSnapshot(), st); id != "pure_mxfp8" {
		t.Fatalf("combo:pure_mxfp8 failed detectActiveCombo round-trip: %q", id)
	}
}

func TestComfyFineGrainedCustomizationToggles(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	_, cards := settingsFixture(t, dir)
	const scope = "i:main:"

	// Start from Plan B preset (qwen_image_unc + noobai + wan22_hq), then turn off video only.
	cards.click(10, 7, scope+"combo:plan_b_adult")
	cards.click(10, 7, scope+"comfy:toggle:wan22_hq")
	st := cards.root.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "omni_img" {
		t.Fatalf("expected video-off custom combo canonicalized to omni_img, got %+v", st)
	}

	// Add LTX-2.5 video: qwen_image_unc+noobai+ltx25_unc is a custom combo (no meta preset match).
	cards.click(10, 7, scope+"comfy:toggle:ltx25_unc")
	st = cards.root.state.Snapshot()
	if st.ComfyUIPacks != "qwen_image_unc,noobai,ltx25_unc" {
		t.Fatalf("expected adding LTX-2.5 video to yield custom list qwen_image_unc,noobai,ltx25_unc, got %q", st.ComfyUIPacks)
	}

	// Remove noobai -> canonicalizes to adult_omni (qwen_image_unc+ltx25_unc).
	cards.click(10, 7, scope+"comfy:toggle:noobai")
	st = cards.root.state.Snapshot()
	if st.ComfyUIPacks != "adult_omni" {
		t.Fatalf("expected removing noobai to canonicalize to adult_omni, got %q", st.ComfyUIPacks)
	}
	if !strings.Contains(cards.lastText(), "细选自定义") || !strings.Contains(cards.lastText(), "Qwen图·无审查") {
		t.Fatalf("expected granular customization card text, got %q", cards.lastText())
	}
	if cb := cards.buttonContaining("Qwen图·无审查"); cb != scope+"comfy:toggle:qwen_image_unc" {
		t.Fatalf("unexpected Qwen图·无审查 toggle callback: %q", cb)
	}
	if cb := cards.buttonContaining("LTX2.5 音视频"); cb != scope+"comfy:toggle:ltx25_unc" {
		t.Fatalf("unexpected LTX2.5 toggle callback: %q", cb)
	}

	// Clearing all keeps ComfyUI enabled as empty shell with packs=none.
	cards.click(10, 7, scope+"comfy:set:none")
	st = cards.root.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "none" {
		t.Fatalf("expected empty shell packs=none, got %+v", st)
	}

	// Toggling a single adult image pack from an MXFP8 official model auto-switches to unbound-nvfp4-q8ple.
	cards.click(10, 7, scope+"model:set:official-mxfp8")
	if cards.root.state.Snapshot().ComfyUIEnabled != "0" {
		t.Fatalf("expected MXFP8 model switch to disable ComfyUI")
	}
	cards.click(10, 7, scope+"comfy:toggle:qwen_image_unc")
	st = cards.root.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "qwen_image_unc" || st.ModelPreset != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected toggle qwen_image_unc from MXFP8 to auto-switch unbound-nvfp4-q8ple, got %+v", st)
	}

	// Toggling an official pack from unbound-mxfp8 preserves Unbound preference.
	cards.click(10, 7, scope+"model:set:unbound-mxfp8")
	cards.click(10, 7, scope+"comfy:toggle:qwen_image")
	st = cards.root.state.Snapshot()
	if st.ComfyUIEnabled != "1" || st.ComfyUIPacks != "qwen_image_unc,qwen_image" || st.ModelPreset != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected toggle qwen_image on unbound-mxfp8 to keep unbound-nvfp4-q8ple, got %+v", st)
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

	// Verify NormalizeComfyUIPacks accepts active packs & migrates legacy names cleanly.
	for _, tc := range []struct{ in, want string }{
		{"adult", "adult"},
		{"adult_fp8", "adult"},
		{"adult_img", "omni_img"},
		{"omni_img", "omni_img"},
		{"adult_omni", "adult_omni"},
		{"anime", "anime"},
		{"anime_img", "anime_img"},
		{"anime_silent", "anime_silent"},
		{"anime_audio", "anime_audio"},
		{"photo", "photo"},
		{"anima", "anima"},
		{"illustrious", "illustrious"},
		{"noobai", "noobai"},
		{"qwen_image", "qwen_image"},
		{"qwen_image_unc", "qwen_image_unc"},
		{"wan22_hq", "wan22_hq"},
		{"wan22_fp8", "wan22_hq"},
		{"ltx25", "ltx25_unc"},
		{"ltx25_unc", "ltx25_unc"},
		{"chroma,illustrious", "qwen_image_unc,illustrious"},
		{"anima,illustrious,noobai,wan22_hq", "anime_silent"},
		{"anima,illustrious,noobai,ltx25_unc", "anime_audio"},
		{"krea2", "qwen_image"},
		{"zimage", "qwen_image"},
	} {
		if got, ok := config.NormalizeComfyUIPacks(tc.in); !ok || got != tc.want {
			t.Fatalf("NormalizeComfyUIPacks(%q) = (%q, %v), want (%q, true)", tc.in, got, ok, tc.want)
		}
	}
	if _, ok := config.NormalizeComfyUIPacks("not_a_real_pack"); ok {
		t.Fatal("expected unknown pack to be rejected")
	}

	// Simulate combo:plan_b_adult state transition (uncensored Unbound v1.3 NVFP4+Q8) and verify EngineFeaturesSummary.
	if err := b.updateSettings(func(d *config.BotStateData) {
		d.ModelPreset = "unbound-nvfp4-q8ple"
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
	snapUnbound := colab.Snapshot{ModelName: "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt", KVDtype: "nvfp4", RAGEnabled: true, ComfyUIEnabled: true, ComfyUIPacks: "all"}
	stUnbound := config.BotStateData{ModelPreset: "unbound-nvfp4-q8ple", KVDtype: "nvfp4", RAGEnabled: "1", ComfyUIEnabled: "1", ComfyUIPacks: "all"}
	if id, label := detectActiveCombo(snapUnbound, stUnbound); id != "" || !strings.Contains(label, "自定义") {
		t.Fatalf("expected unbound NVFP4 + all combo to be custom, got (%q, %q)", id, label)
	}

	// Exact Plan B (uncensored Unbound v1.3 NVFP4+Q8) match.
	stPlanB := config.BotStateData{ModelPreset: "unbound-nvfp4-q8ple", KVDtype: "nvfp4", RAGEnabled: "0", ComfyUIEnabled: "1", ComfyUIPacks: "adult"}
	if id, _ := detectActiveCombo(colab.Snapshot{}, stPlanB); id != "plan_b_adult" {
		t.Fatalf("expected plan_b_adult exact match, got %q", id)
	}
	// Official NVFP4 + adult pack must NOT match Plan B (censored LLM!).
	stCensoredAdult := config.BotStateData{ModelPreset: "official-nvfp4", KVDtype: "nvfp4", RAGEnabled: "0", ComfyUIEnabled: "1", ComfyUIPacks: "adult"}
	if id, label := detectActiveCombo(colab.Snapshot{}, stCensoredAdult); id != "" || !strings.Contains(label, "自定义") {
		t.Fatalf("expected official-nvfp4 + adult to be custom (not plan_b_adult), got (%q, %q)", id, label)
	}
	// Exact Plan A match.
	stPlanA := config.BotStateData{ModelPreset: "official-nvfp4", KVDtype: "nvfp4", RAGEnabled: "1", ComfyUIEnabled: "1", ComfyUIPacks: "all"}
	if id, _ := detectActiveCombo(colab.Snapshot{}, stPlanA); id != "plan_a" {
		t.Fatalf("expected plan_a exact match, got %q", id)
	}
	// Exact Pure Unbound MXFP8 match.
	stPureUnbound := config.BotStateData{ModelPreset: "unbound-mxfp8", KVDtype: "int8", RAGEnabled: "1", ComfyUIEnabled: "0"}
	if id, _ := detectActiveCombo(colab.Snapshot{}, stPureUnbound); id != "pure_unbound" {
		t.Fatalf("expected pure_unbound exact match, got %q", id)
	}
	// Exact Pure Official MXFP8 match.
	stPure := config.BotStateData{ModelPreset: "official-mxfp8", KVDtype: "int8", RAGEnabled: "1", ComfyUIEnabled: "0"}
	if id, _ := detectActiveCombo(colab.Snapshot{}, stPure); id != "pure_mxfp8" {
		t.Fatalf("expected pure_mxfp8 exact match, got %q", id)
	}

	// Empty st with live snap must resolve from snap without misclassifying.
	livePlanBSnap := colab.Snapshot{
		Preset:         config.BuiltinModelPresets[3], // unbound-nvfp4-q8ple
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
	stOverride := config.BotStateData{ModelPreset: "official-nvfp4", KVDtype: "nvfp4", RAGEnabled: "0", ComfyUIEnabled: "1", ComfyUIPacks: "adult"}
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
		makeCheck("L3-Models", bModels, kModels, 7),
		makeCheck("L4-LLM", bLLM, kLLM, 5),
		makeCheck("L4-Comfy", bComfy, kComfy, 9),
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
		if !strings.Contains(tc.body, "<b>") {
			t.Fatalf("%s missing structured HTML title: %s", tc.name, tc.body)
		}
		if len(tc.kb.InlineKeyboard) > tc.maxRows+3 {
			t.Fatalf("%s has %d rows (max %d)", tc.name, len(tc.kb.InlineKeyboard), tc.maxRows+3)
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
	cards.click(10, 7, cards.buttonContaining("对话模型 / KV"))
	if !strings.Contains(cards.lastText(), "对话模型与上下文缓存 (KV)") {
		t.Fatalf("expected L4 LLM page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"model:set:official-nvfp4")
	if !strings.Contains(cards.lastText(), "对话模型与上下文缓存 (KV)") {
		t.Fatalf("expected model:set to stay on L4 LLM page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"kv:set:nvfp4")
	if !strings.Contains(cards.lastText(), "对话模型与上下文缓存 (KV)") || cards.buttonContaining("nvfp4") != scope+"kv:set:nvfp4" {
		t.Fatalf("expected kv:set to stay on L4 LLM page, got %q", cards.lastText())
	}
	cards.click(10, 7, cards.buttonContaining("模型与方案"))
	cards.click(10, 7, cards.buttonContaining("生图与视频"))
	if !strings.Contains(cards.lastText(), "生图与视频 (ComfyUI)") {
		t.Fatalf("expected L4 ComfyUI page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"comfy:set:adult")
	if !strings.Contains(cards.lastText(), "生图与视频 (ComfyUI)") {
		t.Fatalf("expected comfy:set to stay on L4 ComfyUI page, got %q", cards.lastText())
	}
	cards.click(10, 7, cards.buttonContaining("模型与方案"))
	cards.click(10, 7, cards.buttonContaining("知识库检索 (RAG)"))
	if !strings.Contains(cards.lastText(), "知识库检索 (RAG)") {
		t.Fatalf("expected L4 RAG page, got %q", cards.lastText())
	}
	cards.click(10, 7, scope+"rag:set:0")
	if !strings.Contains(cards.lastText(), "知识库检索 (RAG)") {
		t.Fatalf("expected rag:set to stay on L4 RAG page, got %q", cards.lastText())
	}
}

func TestConfigApplyStatusDriftMatrix(t *testing.T) {
	stPlanB := config.BotStateData{
		ModelPreset:         "unbound-nvfp4-q8ple",
		ModelPresetSelected: true,
		KVDtype:             "nvfp4",
		RAGEnabled:          "0",
		ComfyUIEnabled:      "1",
		ComfyUIPacks:        "adult",
	}

	// 1. Running task must not claim synced or drift.
	txt, drift := configApplyStatus(colab.Snapshot{
		HealthOK: true,
		Task:     colab.TaskStatus{Running: true, Name: "热重启服务"},
	}, stPlanB)
	if drift || !strings.Contains(txt, "任务执行中") {
		t.Fatalf("expected running task status, got (%q, %v)", txt, drift)
	}

	// 2. Offline instance.
	txt, drift = configApplyStatus(colab.Snapshot{}, stPlanB)
	if drift || !strings.Contains(txt, "当前离线") {
		t.Fatalf("expected offline status, got (%q, %v)", txt, drift)
	}

	// 3. Online + matching .boot_ready (including kv_dtype) -> synced.
	syncedSnap := colab.Snapshot{
		HealthOK: true,
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Services: &colab.ServiceMetrics{
				BootReady: &colab.BootReadyInfo{
					Model:          "Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt",
					KVDtype:        "nvfp4",
					RAGEnabled:     false,
					ComfyUIEnabled: true,
					ComfyUIPacks:   "adult",
				},
			},
		},
	}
	txt, drift = configApplyStatus(syncedSnap, stPlanB)
	if drift || !strings.Contains(txt, "运行中且配置一致") {
		t.Fatalf("expected synced status, got (%q, %v)", txt, drift)
	}

	// 4. Online + kv_dtype-only drift -> flagged accurately.
	stKVDrift := stPlanB
	stKVDrift.KVDtype = "int8"
	txt, drift = configApplyStatus(syncedSnap, stKVDrift)
	if !drift || !strings.Contains(txt, "KV精度") {
		t.Fatalf("expected KV drift status, got (%q, %v)", txt, drift)
	}

	// 5. Legacy .boot_ready without kv_dtype must NOT cause false drift.
	legacyBRSnap := syncedSnap
	legacyBRSnap.Hardware = &colab.HardwareTelemetry{
		OK: true,
		Services: &colab.ServiceMetrics{
			BootReady: &colab.BootReadyInfo{
				Model:          "Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt",
				KVDtype:        "",
				RAGEnabled:     false,
				ComfyUIEnabled: true,
				ComfyUIPacks:   "adult",
			},
		},
	}
	txt, drift = configApplyStatus(legacyBRSnap, stKVDrift)
	if drift || !strings.Contains(txt, "运行中且配置一致") {
		t.Fatalf("expected legacy .boot_ready missing kv_dtype not to trigger false drift, got (%q, %v)", txt, drift)
	}

	// 6. ComfyUI disabled on both sides with stale remembered ComfyUIPacks must NOT cause false drift.
	stPureStale := config.BotStateData{
		ModelPreset:         "official-mxfp8",
		ModelPresetSelected: true,
		KVDtype:             "int8",
		RAGEnabled:          "1",
		ComfyUIEnabled:      "0",
		ComfyUIPacks:        "adult",
	}
	pureLiveSnap := colab.Snapshot{
		HealthOK: true,
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Services: &colab.ServiceMetrics{
				BootReady: &colab.BootReadyInfo{
					Model:          "Swift-Qwen4-35B-A3B-MXFP8.basalt",
					KVDtype:        "int8",
					RAGEnabled:     true,
					ComfyUIEnabled: false,
					ComfyUIPacks:   "",
				},
			},
		},
	}
	txt, drift = configApplyStatus(pureLiveSnap, stPureStale)
	if drift || !strings.Contains(txt, "运行中且配置一致") {
		t.Fatalf("expected ComfyUI=0 with stale ComfyUIPacks not to trigger false drift, got (%q, %v)", txt, drift)
	}

	// 7. Normalized pack alias equivalence ("krea2,ltx25" == "all") must NOT cause false drift.
	planASnap := colab.Snapshot{
		HealthOK: true,
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Services: &colab.ServiceMetrics{
				BootReady: &colab.BootReadyInfo{
					Model:          "Swift-Qwen4-35B-A3B-NVFP4.basalt",
					KVDtype:        "nvfp4",
					RAGEnabled:     true,
					ComfyUIEnabled: true,
					ComfyUIPacks:   "krea2,ltx25",
				},
			},
		},
	}
	stPlanA := config.BotStateData{
		ModelPreset:         "official-nvfp4",
		ModelPresetSelected: true,
		KVDtype:             "nvfp4",
		RAGEnabled:          "1",
		ComfyUIEnabled:      "1",
		ComfyUIPacks:        "all",
	}
	txt, drift = configApplyStatus(planASnap, stPlanA)
	if drift {
		t.Fatalf("expected krea2,ltx25 == all with no false drift, got (%q, %v)", txt, drift)
	}

	// 8. Online without BootReady uses health probes to detect RAG/ComfyUI drift.
	probeDriftSnap := colab.Snapshot{
		HealthOK: true,
		RAG:      &colab.RAGHealthInfo{Enabled: true},
		ComfyUI:  &colab.ComfyUIHealthInfo{Enabled: true, OK: true, Packs: "all"},
	}
	txt, drift = configApplyStatus(probeDriftSnap, stPlanB)
	if !drift || !strings.Contains(txt, "RAG") || !strings.Contains(txt, "生图视频包") {
		t.Fatalf("expected health-probe RAG & pack drift, got (%q, %v)", txt, drift)
	}
}

func TestPanelRegistrySingletonOutOfOrderAndCrossCardCancel(t *testing.T) {
	// 1. Unit-test monotonic ordering & buried task detection in panelRegistry.
	reg := newPanelRegistry()
	if del := reg.replaceActive(100, 0, 10); del != 0 {
		t.Fatalf("first panel should not delete anything, got %d", del)
	}
	// Task card sent at msg 11 only bumps latest, does NOT replace active panel 10.
	reg.noteLatest(100, 0, 11)
	if reg.isBuried(100, 0, 11) {
		t.Fatal("task msg 11 should not be buried yet")
	}
	// User clicks menu -> new panel at msg 12 replaces panel 10 (NOT task 11!) and buries task 11.
	if del := reg.replaceActive(100, 0, 12); del != 10 {
		t.Fatalf("expected old panel 10 deleted (preserving task 11), got %d", del)
	}
	if !reg.isBuried(100, 0, 11) {
		t.Fatal("task msg 11 should now be buried below panel 12")
	}
	// Out-of-order late panel response with lower msgID 9 must delete itself (9) and preserve active 12.
	if del := reg.replaceActive(100, 0, 9); del != 9 {
		t.Fatalf("expected out-of-order msg 9 deleted, got %d", del)
	}
	if del := reg.replaceActive(100, 0, 15); del != 12 {
		t.Fatalf("expected active panel 12 still tracked and replaced by 15, got %d", del)
	}

	// 2. Integration test: repeated menu clicks delete previous bot panel, keeping 1 panel at bottom.
	dir := t.TempDir()
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	var (
		mu      sync.Mutex
		nextID  = 500
		sentIDs []int
		delIDs  []int
		edits   = make(map[int]string)
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var p map[string]any
		_ = json.NewDecoder(r.Body).Decode(&p)
		mu.Lock()
		defer mu.Unlock()
		switch {
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			nextID++
			sentIDs = append(sentIDs, nextID)
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":` + strconv.Itoa(nextID) + `}}`))
		case strings.HasSuffix(r.URL.Path, "/deleteMessage"):
			if mid, ok := p["message_id"].(float64); ok {
				delIDs = append(delIDs, int(mid))
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		case strings.HasSuffix(r.URL.Path, "/editMessageText"):
			if mid, ok := p["message_id"].(float64); ok {
				if txt, _ := p["text"].(string); txt != "" {
					edits[int(mid)] = txt
				}
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		}
	}))
	defer srv.Close()

	cfg := &config.Config{
		WorkDir:      dir,
		SkillDir:     filepath.Join("..", "..", "skill"),
		ColabPython:  "python3",
		AllowedUsers: map[int64]bool{10: true},
		Location:     time.UTC,
		TZ:           "UTC",
	}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	tg := tgapi.NewClient(srv.URL, "token")
	mgr := colab.NewManager(cfg, st)
	b := New(cfg, st, tg, mgr)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	if err := b.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}

	// Click all 4 bottom menu buttons via real handleUpdate (exercising Fleet + Bot singleton panel rotation).
	b.fleet.selectInstance(10, "main")
	b.handleUpdate(ctx, tgapi.Update{Message: &tgapi.Message{From: &tgapi.User{ID: 10}, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: menuGrab}})
	b.handleUpdate(ctx, tgapi.Update{Message: &tgapi.Message{From: &tgapi.User{ID: 10}, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: menuAccounts}})
	b.handleUpdate(ctx, tgapi.Update{Message: &tgapi.Message{From: &tgapi.User{ID: 10}, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: menuHome}})
	b.handleUpdate(ctx, tgapi.Update{Message: &tgapi.Message{From: &tgapi.User{ID: 10}, Chat: tgapi.Chat{ID: 10, Type: "private"}, Text: menuHardware}})

	deadline := time.Now().Add(2 * time.Second)
	for {
		mu.Lock()
		done := len(delIDs) >= 3
		mu.Unlock()
		if done || time.Now().After(deadline) {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	mu.Lock()
	if len(sentIDs) != 4 || len(delIDs) != 3 {
		t.Fatalf("expected singleton panel rotation deleting 501,502,503; sent=%v del=%v", sentIDs, delIDs)
	}
	delSet := map[int]bool{}
	for _, id := range delIDs {
		delSet[id] = true
	}
	if !delSet[501] || !delSet[502] || !delSet[503] {
		t.Fatalf("expected deleted IDs 501,502,503; got %v", delIDs)
	}
	mu.Unlock()

	// 3. Stale cancel:task callback clicked on bottom Hardware Monitor card (504) refreshes THAT clicked card in place.
	b.handleUpdate(ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{
		ID:   "cq-stale-cancel",
		From: tgapi.User{ID: 10},
		Data: "i:main:cancel:task:12345",
		Message: &tgapi.Message{
			MessageID: 504,
			Chat:      tgapi.Chat{ID: 10, Type: "private"},
			Text:      "实例 · main\n🗂 控制台 › 🖥 总览 › 📊 硬件监控",
		},
	}})
	mu.Lock()
	edited504 := edits[504]
	mu.Unlock()
	if !strings.Contains(edited504, "硬件监控") {
		t.Fatalf("expected clicked card 504 refreshed in place as hardware card, got %q", edited504)
	}
}

func TestG4AllocatedVisibilityInHomeFleetAndHardwareCardsEvenInSSHMode(t *testing.T) {
	st := config.BotStateData{
		ActiveAccount: "acc1",
		SessionName:   "g4_unbound",
		ModelPreset:   "unbound-nvfp4-q8ple",
	}
	snap := colab.Snapshot{
		CollectedAt: time.Now(),
		PublicURL:   "https://example.com",
		HealthOK:    false,
		ModelsOK:    false,
		SSHRoute:    &colab.ModelRoute{URL: "http://127.0.0.1:18090", OK: false, Err: "connection refused"},
		Accounts: []colab.AccountUsage{{
			Account:  "acc1",
			ActiveG4: true,
			Balance:  1880.0,
		}},
	}
	homeBody, homeKB := RenderHomeCard(snap, st)
	if !strings.Contains(homeBody, "G4 机器已抢占") || !strings.Contains(homeBody, "已分配（计费中）") {
		t.Fatalf("Home card did not clearly surface allocated G4 in SSH offline mode:\n%s", homeBody)
	}
	var kbTexts []string
	for _, row := range homeKB.InlineKeyboard {
		for _, btn := range row {
			kbTexts = append(kbTexts, btn.Text)
		}
	}
	joinedKB := strings.Join(kbTexts, " | ")
	if !strings.Contains(joinedKB, "继续部署 (复用G4)") || !strings.Contains(joinedKB, "释放 G4") {
		t.Fatalf("Home card missing reuse/stop buttons when G4 is kept alive: %s", joinedKB)
	}

	fleetBody, _ := RenderFleetCard([]FleetInstanceSummary{{
		Name:    "main",
		Snap:    snap,
		State:   st,
		HasSnap: true,
	}}, snap.Accounts, 0, "webhook", time.Now())
	if !strings.Contains(fleetBody, "G4 已抢占") {
		t.Fatalf("Fleet card swallowed ActiveG4 under offline SSHRoute:\n%s", fleetBody)
	}

	hwBody, _ := RenderHardwareCard(snap, st)
	if !strings.Contains(hwBody, "G4 机器资源已抢占") {
		t.Fatalf("Hardware card falsely claimed no active G4 when ActiveG4=true:\n%s", hwBody)
	}
}
