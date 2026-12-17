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

// Use the same update dispatcher for polling and webhooks, with an offline Telegram transport.
func TestFleetCreationSelectionIsolationAndRestore(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli-cfg"))
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2 acc3")
	t.Setenv("COLAB_ACCOUNT", "")
	t.Setenv("COLAB_PREFERRED_ACCOUNT", "acc2")
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("PUBLIC_URL", "https://a.example.invalid")
	cfg := &config.Config{WorkDir: dir, AllowedUsers: map[int64]bool{10: true, 20: true}, Location: time.UTC}
	var mu sync.Mutex
	var last tgapi.SendMessageReq
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "editMessageText") {
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			last = req
			mu.Unlock()
		}
		if strings.HasSuffix(r.URL.Path, "sendMessage") {
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			last = req
			mu.Unlock()
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()
	newRoot := func(ctx context.Context) *Bot {
		st, err := config.LoadState(dir)
		if err != nil {
			t.Fatal(err)
		}
		b := New(cfg, st, tgapi.NewClient(api.URL, "test"), colab.NewManager(cfg, st))
		if err := b.EnableFleet(ctx); err != nil {
			t.Fatal(err)
		}
		return b
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	root := newRoot(ctx)
	send := func(uid int64, text string) {
		root.handleUpdate(ctx, tgapi.Update{Message: &tgapi.Message{Chat: tgapi.Chat{ID: uid, Type: "private"}, From: &tgapi.User{ID: uid}, Text: text}})
	}
	if len(root.InstanceNames()) != 0 {
		t.Fatal("fresh install bound an account")
	}
	send(99, "/instance add blocked acc3 unbound-mxfp8 ssh:18062")
	send(10, "/instance add alpha acc1 unbound-mxfp8 ssh:18060")
	send(20, "/instance add beta acc2 official-mxfp8 ssh:18061")
	if len(root.InstanceNames()) != 2 {
		t.Fatal(root.InstanceNames())
	}
	a, b := root.fleet.get("alpha"), root.fleet.get("beta")
	if a == nil || b == nil || a.mgr == b.mgr || a.cfg.WorkDir == b.cfg.WorkDir || root.fleet.selected(10) != a || root.fleet.selected(20) != b {
		t.Fatal("shared manager, directory, or selection")
	}
	for _, invalid := range [][]string{{"gamma", "acc3", "official-mxfp8", "ssh:18061"}, {"gamma", "acc2", "official-mxfp8", "ssh:18062"}} {
		if root.fleet.add(invalid) == nil {
			t.Fatal("duplicate resource accepted", invalid)
		}
	}
	if a.cfg.EffectiveDeployment().BasaltKey == "" || b.cfg.EffectiveDeployment().BasaltKey == "" || a.cfg.EffectiveDeployment().PublicURL == b.cfg.EffectiveDeployment().PublicURL {
		t.Fatal("missing endpoint credentials or shared PublicURL")
	}
	send(10, "/use alpha")
	// Stop isolation still enforces per-instance target scoping.
	root.handleUpdate(ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{ID: "cb", From: tgapi.User{ID: 10}, Message: &tgapi.Message{Chat: tgapi.Chat{ID: 10}}, Data: "i:beta:confirm:stop"}})
	mu.Lock()
	edited := last
	mu.Unlock()
	if !strings.Contains(edited.Text, "beta") || !strings.HasPrefix(edited.ReplyMarkup.InlineKeyboard[0][0].CallbackData, "i:beta:stop:confirm:") {
		t.Fatal("old beta card addressed another instance")
	}
	send(10, "/stop")
	mu.Lock()
	stop := last
	mu.Unlock()
	if !strings.Contains(stop.Text, "alpha") || !strings.HasPrefix(stop.ReplyMarkup.InlineKeyboard[0][0].CallbackData, "i:alpha:stop:confirm:") {
		t.Fatal("unbound stop confirmation", stop.Text)
	}

	// Verify /note command, fleet:accounts, fleet:acc, and fleet:add return structured cards + keyboards.
	send(10, "/note acc1 主力美区")
	mu.Lock()
	noteMsg := last
	mu.Unlock()
	if !strings.Contains(noteMsg.Text, "主力美区") {
		t.Fatalf("expected /note confirmation, got %q", noteMsg.Text)
	}
	send(10, "/accounts 主力")
	mu.Lock()
	searchText := last.Text
	mu.Unlock()
	if !strings.Contains(searchText, "账号池") || !strings.Contains(searchText, "acc1") || !strings.Contains(searchText, "alpha") {
		t.Fatal("note search did not open the matching account and binding", searchText)
	}
	root.handleUpdate(ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{ID: "cb-acc", From: tgapi.User{ID: 10}, Message: &tgapi.Message{Chat: tgapi.Chat{ID: 10}}, Data: "fleet:accounts"}})
	mu.Lock()
	accPoolCard := last
	mu.Unlock()
	if !strings.Contains(accPoolCard.Text, "全局账号池") || !strings.Contains(accPoolCard.Text, "主力美区") {
		t.Fatalf("expected global accounts pool with note, got %q", accPoolCard.Text)
	}
	root.handleUpdate(ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{ID: "cb-add", From: tgapi.User{ID: 10}, Message: &tgapi.Message{Chat: tgapi.Chat{ID: 10}}, Data: "fleet:add"}})
	mu.Lock()
	addCard := last
	mu.Unlock()
	if addCard.ReplyMarkup == nil || len(addCard.ReplyMarkup.InlineKeyboard) < 2 {
		t.Fatalf("expected non-nil action keyboard on fleet:add guide")
	}
	cancel()
	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	restored := newRoot(ctx2)
	rb := restored.fleet.get("beta")
	if rb.state.Snapshot().ModelPreset != "official-mxfp8" || rb.cfg.EffectiveDeployment().BasaltKey != b.cfg.EffectiveDeployment().BasaltKey {
		t.Fatal("lost instance configuration")
	}
	if restored.fleet.selected(10) != nil {
		t.Fatal("ambiguous default after restart")
	}
	// An existing legacy service retains its current account, even when the old preference disagrees.
	if err := os.WriteFile(filepath.Join(dir, "bot_state.json"), []byte(`{"active_account":"acc3","preferred_account":"acc1","session_name":"existing","keepalive_enabled":false}`), 0600); err != nil {
		t.Fatal(err)
	}
	legacy := newRoot(ctx2).fleet.get("main")
	if legacy == nil || legacy.cfg.BoundAccount != "acc3" || legacy.state.Snapshot().SessionName != "existing" {
		t.Fatal("legacy migration did not preserve the serving session")
	}
}

func TestBenchSendsCurrentReportInsteadOfTerminal(t *testing.T) {
	dir := t.TempDir()
	scripts := filepath.Join(dir, "scripts")
	logs := filepath.Join(dir, "logs")
	for _, d := range []string{scripts, logs} {
		if err := os.Mkdir(d, 0700); err != nil {
			t.Fatal(err)
		}
	}
	cli := filepath.Join(dir, "fixture")
	script := `#!/bin/sh
while [ "$1" != -o ]; do shift; done
printf '| raw TUI marker |\n'
printf '%s\n' '{"metadata":{"model":"qwen4"},"scenarios":{"quality":{"gate_passed":false,"passed":4,"total":5,"checks":[{"name":"strict_json_arg_types","passed":false}]},"burst":{"levels":[{"concurrency":4,"summary":{"aggregate_output_tps":312.5,"total_requests":8,"error_requests":1}}]}}}' >"$2"
`
	if err := os.WriteFile(cli, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	result := make(chan tgapi.EditMessageTextReq, 4)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/editMessageText") {
			var edit tgapi.EditMessageTextReq
			_ = json.NewDecoder(r.Body).Decode(&edit)
			result <- edit
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":42}}`))
	}))
	defer api.Close()
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: dir, SkillDir: dir, ColabPython: cli}
	b := New(cfg, st, tgapi.NewClient(api.URL, "fixture").Scoped("beta"), colab.NewManager(cfg, st))
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	b.launchStreamTask(ctx, 10, 0, false, "Agent 快速基准测试", "bench_agent.py", []string{"-o", filepath.Join(logs, "bench_quick.json")})
	for {
		select {
		case edit := <-result:
			if !strings.Contains(edit.Text, "基准测试完成") {
				continue
			}
			for _, piece := range []string{"beta", "4/5", "JSON 参数类型", "312.5 tok/s", "7/8"} {
				if !strings.Contains(edit.Text, piece) {
					t.Fatalf("missing %s from %s", piece, edit.Text)
				}
			}
			if strings.Contains(edit.Text, "raw TUI marker") {
				t.Fatal(edit.Text)
			}
			return
		case <-ctx.Done():
			t.Fatal("no benchmark card")
		}
	}
}

func TestFleetShortcutDuringPendingLoginAndInstanceRemove(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli-cfg"))
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "")
	t.Setenv("TUNNEL_MODE", "cf")

	var mu sync.Mutex
	var lastMsg tgapi.SendMessageReq
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "sendMessage") {
			var req tgapi.SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			lastMsg = req
			mu.Unlock()
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()

	cfg := &config.Config{WorkDir: dir, AllowedUsers: map[int64]bool{10: true}, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	root := New(cfg, st, tgapi.NewClient(api.URL, "test"), colab.NewManager(cfg, st))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := root.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	send := func(text string) {
		root.handleUpdate(ctx, tgapi.Update{
			Message: &tgapi.Message{Chat: tgapi.Chat{ID: 10, Type: "private"}, From: &tgapi.User{ID: 10}, Text: text},
		})
	}
	send("/instance add beta acc2 unbound-mxfp8 ssh:18061")

	// Activate pendingLogin for uid=10, then tap persistent menu shortcut menuAccounts.
	root.loginMu.Lock()
	root.pendingLogin[10] = pendingLogin{account: "acc1", expiresAt: time.Now().Add(time.Minute)}
	root.loginMu.Unlock()

	send(menuAccounts)
	mu.Lock()
	gotText := lastMsg.Text
	mu.Unlock()
	if !strings.Contains(gotText, "全局账号池") {
		t.Fatalf("expected menuAccounts to render global accounts card during pendingLogin, got %q", gotText)
	}
	root.loginMu.Lock()
	_, stillPending := root.pendingLogin[10]
	root.loginMu.Unlock()
	if !stillPending {
		t.Fatal("menu shortcut must not consume pendingLogin")
	}

	// Refuse removing main or unknown, allow removing beta cleanly.
	if err := root.fleet.remove("main"); err == nil {
		t.Fatal("expected removing main to fail")
	}
	send("/instance rm ghost")
	mu.Lock()
	errText := lastMsg.Text
	mu.Unlock()
	if !strings.Contains(errText, "未找到实例") {
		t.Fatalf("expected unknown instance remove error, got %q", errText)
	}

	send("/instance rm beta")
	mu.Lock()
	rmText := lastMsg.Text
	mu.Unlock()
	if !strings.Contains(rmText, "已移除实例") {
		t.Fatalf("expected removal confirmation, got %q", rmText)
	}
	if root.fleet.get("beta") != nil || root.fleet.selected(10) != nil {
		t.Fatal("expected removed instance and selection cleared")
	}
	if _, err := os.Stat(filepath.Join(dir, "instances", "beta")); !os.IsNotExist(err) {
		t.Fatalf("expected instance directory deleted, stat err=%v", err)
	}
}

func TestFleetUppercaseRenameAndDeleteButtons(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2 acc3")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	f, cards := settingsFixture(t, dir)
	if !config.ValidInstanceName("Model-1") || config.ValidInstanceName("Main") || config.ValidInstanceName("1bad") {
		t.Fatal("instance name validation should allow uppercase letters and reserve main case-insensitively")
	}
	if err := f.add([]string{"Model-1", "acc2", "official-mxfp8", "cf:m.example.invalid"}); err != nil {
		t.Fatalf("uppercase instance name rejected: %v", err)
	}
	if err := f.add([]string{"model-1", "acc3", "official-mxfp8", "cf:m2.example.invalid"}); err == nil {
		t.Fatal("case-insensitive duplicate instance name accepted")
	}
	// Rename & delete controls live inside the target instance's panel, not cluttering the fleet list.
	cards.click(10, 7, "fleet:list")
	cards.mu.Lock()
	for _, row := range cards.markup.InlineKeyboard {
		for _, btn := range row {
			if strings.HasPrefix(btn.CallbackData, "fleet:rename:") || strings.HasPrefix(btn.CallbackData, "fleet:delete:") {
				cards.mu.Unlock()
				t.Fatalf("fleet list should not expose per-instance rename/delete button: %+v", btn)
			}
		}
	}
	cards.mu.Unlock()

	cards.click(10, 7, "fleet:use:Model-1")
	if got := cards.buttonContaining("✏️ 重命名"); got != "fleet:rename:Model-1" {
		t.Fatalf("rename button missing on instance panel: %q", got)
	}
	if got := cards.buttonContaining("🗑 删除"); got != "fleet:delete:Model-1" {
		t.Fatalf("delete button missing on instance panel: %q", got)
	}
	cards.click(10, 7, "fleet:rename:Model-1")
	cards.reply(10, 7, cards.replyPrompt(), "Atlas-2")
	if f.get("Model-1") != nil || f.get("Atlas-2") == nil {
		t.Fatalf("rename failed, names=%v", f.list())
	}
	if got := cards.buttonContaining("✏️ 重命名"); got != "fleet:rename:Atlas-2" {
		t.Fatalf("post-rename instance panel button not updated: %q", got)
	}
	if !strings.Contains(cards.lastText(), "实例 · Atlas-2") {
		t.Fatalf("post-rename card should open renamed instance panel, got: %q", cards.lastText())
	}
	renamed := f.get("Atlas-2")
	if renamed.state.Snapshot().SessionName != "g4_Atlas-2" {
		t.Fatalf("session name not updated: %q", renamed.state.Snapshot().SessionName)
	}
	if f.selected(10) != renamed {
		t.Fatal("selection did not follow renamed instance")
	}
	if _, err := os.Stat(filepath.Join(dir, "instances", "Atlas-2", "instance.json")); err != nil {
		t.Fatalf("renamed directory missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "instances", "Model-1")); !os.IsNotExist(err) {
		t.Fatalf("old directory still exists: %v", err)
	}
	cards.click(10, 7, "fleet:delete:Atlas-2")
	if !strings.Contains(cards.lastText(), "确认删除实例") {
		t.Fatalf("missing delete confirmation: %q", cards.lastText())
	}
	cards.click(10, 7, "fleet:delete_confirm:Atlas-2")
	if f.get("Atlas-2") != nil {
		t.Fatal("instance still present after delete confirmation")
	}
	if _, err := os.Stat(filepath.Join(dir, "instances", "Atlas-2")); !os.IsNotExist(err) {
		t.Fatalf("instance directory not removed: %v", err)
	}
	if !strings.Contains(cards.lastText(), "已删除实例") {
		t.Fatalf("missing delete success notice: %q", cards.lastText())
	}
	// Main must not expose rename/delete actions even inside its own panel.
	cards.click(10, 7, "fleet:use:main")
	cards.mu.Lock()
	mainDelete := false
	for _, row := range cards.markup.InlineKeyboard {
		for _, btn := range row {
			if strings.Contains(btn.CallbackData, "fleet:delete:main") || strings.Contains(btn.CallbackData, "fleet:rename:main") {
				mainDelete = true
			}
		}
	}
	cards.mu.Unlock()
	if mainDelete {
		t.Fatal("main exposed destructive instance controls")
	}
}

func TestAccountPoolProbePreservesMainBinding(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli"))
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("COLAB_SESSION", "same")
	t.Setenv("TUNNEL_MODE", "cf")
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	t.Setenv("PUBLIC_URL", srv.URL)
	cli := `#!/bin/sh
case "$1:$2:$3" in
  account:--help:) exit 0 ;;
  -a:acc2:sessions) echo '[same] ep2 | Hardware: G4' ;;
  -a:acc1:sessions) echo '[colab] No active sessions found on server.' ;;
  *:usage) echo 'Available compute units: 100' ;;
  *) exit 1 ;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "colab"), []byte(cli), 0700); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: dir, SkillDir: dir, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Update(func(d *config.BotStateData) { d.KeepaliveEnabled = false; d.CCUAlertThreshold = 0 }); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b := New(cfg, st, tgapi.NewClient(srv.URL, "fixture"), colab.NewManager(cfg, st))
	if err := b.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	rows := b.fleet.gatherAccountEntries(ctx, true)
	restored, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 || !rows[1].Usage.ActiveG4 || restored.Snapshot().ActiveAccount != "acc1" || b.fleet.get("main").state.Snapshot().ActiveAccount != "acc1" {
		t.Fatal("account pool probe changed the target or missed the other G4", rows)
	}
}

func TestBundledReceiverPortsAcrossCreationAndDeployment(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("COLAB_CLI_CONFIG_DIR", dir)
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("G4BOT_SSH_RECEIVER", "1")
	t.Setenv("SSH_TUNNEL_LISTEN_PORTS", "18090, 18093")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cfg := &config.Config{WorkDir: dir, SkillDir: dir, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient("http://127.0.0.1:1", "fixture"), colab.NewManager(cfg, st))
	if err := b.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}
	if err := b.fleet.add([]string{"alpha", "acc1", "unbound-mxfp8", "both:a.example.org:18061"}); err == nil {
		t.Fatal("accepted unsupported SSH port")
	}
	if err := b.fleet.add([]string{"alpha", "acc1", "unbound-mxfp8", "both:a.example.org:18090"}); err != nil {
		t.Fatal(err)
	}
	if b.fleet.exampleSSHPort() != "18093" {
		t.Fatal("guide suggested an already reserved port")
	}
	t.Setenv("SSH_TUNNEL_LISTEN_PORTS", "18093")
	mgr := b.fleet.get("alpha").mgr
	if err := mgr.StartTask(ctx, "deploy", "start_g4.sh", nil, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "18090") {
		t.Fatalf("existing instance did not reject the removed port: %v", err)
	}
}

func TestFleetCardCoalescesSharedAccountProbes(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("COLAB_CLI_CONFIG_DIR", filepath.Join(dir, "cli"))
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("TUNNEL_MODE", "cf")

	callLog := filepath.Join(dir, "colab-calls.log")
	t.Setenv("TEST_CALL_LOG", callLog)
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	t.Setenv("PUBLIC_URL", srv.URL)

	cli := `#!/bin/sh
printf '%s\n' "$*" >> "$TEST_CALL_LOG"
case "$1:$2:$3" in
  account:--help:) exit 0 ;;
  -a:acc1:sessions) sleep 0.05; echo '[g4_unbound] ep1 | Hardware: G4' ;;
  -a:acc2:sessions) echo '[colab] No active sessions found on server.' ;;
  *:usage) echo 'Available compute units: 100' ;;
  *) exit 1 ;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "colab"), []byte(cli), 0700); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: dir, SkillDir: dir, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b := New(cfg, st, tgapi.NewClient(srv.URL, "fixture"), colab.NewManager(cfg, st))
	if err := b.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}

	// Render fleet card (with both poolAccounts and main instance present):
	// colab_probe fallback must only run once per wave across root + main.
	body, _ := b.fleet.card(ctx, 0, true)
	if !strings.Contains(body, "main") {
		t.Fatalf("expected main in fleet card, got %s", body)
	}
	rawCalls, err := os.ReadFile(callLog)
	if err != nil {
		t.Fatal(err)
	}
	acc1UsageCount := strings.Count(string(rawCalls), "-a acc1 usage")
	if acc1UsageCount != 1 {
		t.Fatalf("expected single coalesced usage probe for acc1, got %d calls:\n%s", acc1UsageCount, string(rawCalls))
	}
}
