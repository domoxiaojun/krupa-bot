package bot

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"colab-g4-tgbot/internal/tgapi"
)

func TestProjectSettingsPrivateFlow(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TUNNEL_MODE", "cf")
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("COLAB_ALLOC_PROJECT", "")
	t.Setenv("COLAB_ALLOC_BACKEND", "")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	// This process must never start an allocator, even if validation fails.
	stub := `#!/bin/sh
case "$*" in
 *"colab_allocator.py acc2 g4_beta "*" public probe") ;;
 *) echo 'unexpected command' > "$RECORD.bad"; exit 2;;
esac
echo "$COLAB_ALLOC_PROJECT" >> "$RECORD"
case "$COLAB_ALLOC_PROJECT" in
 disabled-123) echo '[g4-allocator] result=SERVICE_DISABLED HTTP 403';echo 'DO_NOT_ECHO';exit 21;;
 valid-123|second-123) echo '[g4-allocator] eligible=G4 backend=public';;
 *) exit 0;;
esac
`
	record := filepath.Join(dir, "record")
	t.Setenv("RECORD", record)
	if err := os.WriteFile(filepath.Join(dir, "uv"), []byte(stub), 0755); err != nil {
		t.Fatal(err)
	}
	f, cards := settingsFixture(t, dir)
	if err := f.add([]string{"beta", "acc2", "official-mxfp8", "cf:b.example.invalid"}); err != nil {
		t.Fatal(err)
	}
	f.selectInstance(10, "main")
	beta := f.get("beta")
	chat := tgapi.Chat{ID: 10, Type: "private"}
	user := tgapi.User{ID: 10}
	click := func(data string) {
		cards.root.handleUpdate(cards.ctx, tgapi.Update{CallbackQuery: &tgapi.CallbackQuery{From: user, ID: "test", Message: &tgapi.Message{MessageID: 1, Chat: chat}, Data: data}})
	}
	reply := func(id int, value string) {
		cards.root.handleUpdate(cards.ctx, tgapi.Update{Message: &tgapi.Message{From: &user, Chat: chat, Text: value, ReplyToMessage: &tgapi.Message{MessageID: id}}})
	}
	assertText := func(text string) {
		t.Helper()
		body := cards.lastText()
		assertValidTelegramHTML(t, "project", body)
		if !strings.Contains(body, text) || strings.Contains(body, "DO_NOT_ECHO") {
			t.Fatalf("want %q, got %s", text, body)
		}
	}
	cards.click(10, 7, "i:beta:gcp:edit")
	if cards.prompt != 0 {
		t.Fatal("group accepted project input")
	}
	click("i:beta:tab:settings")
	open := cards.buttonContaining("Colab 项目 ID")
	if open != "i:beta:gcp:open" {
		t.Fatal(open)
	}
	click(open)
	assertText("未填写")
	click(cards.buttonContaining("填写项目 ID"))
	reply(cards.replyPrompt(), "UPPER CASE")
	assertText("未保存")
	if _, err := os.Stat(record); !os.IsNotExist(err) {
		t.Fatal("invalid input ran probe")
	}
	click(cards.buttonContaining("填写项目 ID"))
	prompt := cards.replyPrompt()
	reply(prompt, "valid-123")
	assertText("已保存")
	if p := beta.mgr.AllocationProject(); p.ID != "valid-123" || p.Backend != "public" || f.get("main").mgr.AllocationProject().ID != "" {
		t.Fatalf("changed wrong instance: %+v", p)
	}
	click(cards.buttonContaining("验证权限"))
	assertText("具有标准 G4")
	click(cards.buttonContaining("修改项目 ID"))
	reply(cards.replyPrompt(), "disabled-123")
	assertText("未启用")
	if beta.mgr.AllocationProject().ID != "valid-123" {
		t.Fatal("lost good project after failed probe")
	}
	click(cards.buttonContaining("修改项目 ID"))
	reply(cards.replyPrompt(), "silent-123")
	assertText("未保存")
	click(cards.buttonContaining("清除项目"))
	stale := cards.button("确认清除")
	click(cards.button("取消"))
	assertText("valid-123")
	click(cards.buttonContaining("修改项目 ID"))
	reply(cards.replyPrompt(), "second-123")
	assertText("已保存")
	click(stale)
	assertText("设置已变化")
	if beta.mgr.AllocationProject().ID != "second-123" {
		t.Fatal("old clear removed new value")
	}
	click(cards.buttonContaining("清除项目"))
	click(cards.button("确认清除"))
	assertText("已清除")
	if p := beta.mgr.AllocationProject(); p.ID != "" || p.Backend != "auto" {
		t.Fatalf("not cleared: %+v", p)
	}
	click("i:beta:tab:manage")
	if cards.buttonContaining("Colab 项目 ID") != open {
		t.Fatal("missing maintenance entry")
	}
	if _, err := os.Stat(record + ".bad"); !os.IsNotExist(err) {
		t.Fatal("ran unsafe probe")
	}
}
