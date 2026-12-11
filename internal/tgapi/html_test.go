package tgapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestSafeExpandableLogUTF16AndClosing(t *testing.T) {
	// Include characters that expand under HTML escaping plus 2-unit UTF-16 emoji.
	chunk := "2026-12-09 [INFO] <tag> & \"quoted\" 🚀🟢 progress ok\n"
	raw := strings.Repeat(chunk, 500) // >25,000 chars
	out := SafeExpandableLog("<b>📜 日志</b>", raw, "<i>footer</i>", 3900)

	if UTF16Len(out) > 3900 {
		t.Fatalf("UTF16Len=%d exceeded 3900", UTF16Len(out))
	}
	if !strings.Contains(out, "<blockquote expandable><pre>") || !strings.Contains(out, "</pre></blockquote>") {
		t.Fatalf("missing balanced expandable blockquote/pre tags: %q", out[:120])
	}
	if !strings.Contains(out, "... (earlier lines truncated)\n") {
		t.Fatalf("expected truncation marker")
	}
	if !strings.Contains(out, "&lt;tag&gt; &amp; &#34;quoted&#34;") {
		t.Fatalf("expected escaped HTML entities inside log")
	}
}

func TestSafeCopyButtonAndProgressBar(t *testing.T) {
	longVal := strings.Repeat("a", 300)
	btn := SafeCopyButton("Copy", longVal)
	if btn.CopyText == nil || len([]rune(btn.CopyText.Text)) != 256 {
		t.Fatalf("expected copy_text clamped to 256 chars, got %+v", btn.CopyText)
	}

	bar := ProgressBar(0.6, 10)
	if !strings.Contains(bar, "60%") || !strings.HasPrefix(bar, "▰▰▰▰▰▰▱▱▱▱") {
		t.Fatalf("unexpected progress bar: %q", bar)
	}
}

func TestClientDowngradeStyleAndStreamDraftFallback(t *testing.T) {
	var sendCalls atomic.Int32
	var draftCalls atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "application/json")

		switch {
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			n := sendCalls.Add(1)
			if n == 1 {
				// Simulate older server/client rejecting `style` on first attempt.
				_ = json.NewEncoder(w).Encode(map[string]any{
					"ok":          false,
					"error_code":  400,
					"description": "Bad Request: unsupported button style field",
				})
				return
			}
			// Verify style was stripped on retry while copy_text remained.
			rm, _ := json.Marshal(body["reply_markup"])
			if strings.Contains(string(rm), `"style"`) {
				t.Fatalf("expected style stripped on retry, got %s", string(rm))
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":     true,
				"result": map[string]any{"message_id": 42, "chat": map[string]any{"id": 100, "type": "private"}},
			})

		case strings.HasSuffix(r.URL.Path, "/editMessageText"):
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":          false,
				"error_code":  400,
				"description": "Bad Request: message is not modified",
			})

		case strings.HasSuffix(r.URL.Path, "/sendMessageDraft"):
			draftCalls.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":          false,
				"error_code":  404,
				"description": "Not Found: method not found",
			})
		}
	}))
	defer srv.Close()

	c := NewClient(srv.URL, "dummy-token")
	kb := &InlineKeyboardMarkup{
		InlineKeyboard: [][]InlineKeyboardButton{
			{
				{Text: "Go", CallbackData: "go", Style: "success"},
				SafeCopyButton("Copy", "https://example.com"),
			},
		},
	}

	msg, err := c.SendMessage(context.Background(), SendMessageReq{
		ChatID:      100,
		Text:        "hello",
		ReplyMarkup: kb,
	})
	if err != nil || msg.MessageID != 42 {
		t.Fatalf("expected downgraded sendMessage success, got msg=%v err=%v", msg, err)
	}

	if err := c.EditMessageText(context.Background(), EditMessageTextReq{
		ChatID:    100,
		MessageID: 42,
		Text:      "hello",
	}); err != nil {
		t.Fatalf("expected 'message is not modified' treated as nil, got %v", err)
	}

	// StreamUpdater should try sendMessageDraft, detect 404, and fall back to sendMessage.
	upd := NewStreamUpdater(c, 100, 0, true)
	if err := upd.Start(context.Background(), "thinking", nil); err != nil {
		t.Fatalf("stream fallback start failed: %v", err)
	}
	if draftCalls.Load() != 1 {
		t.Fatalf("expected 1 draft probe call, got %d", draftCalls.Load())
	}
	if !c.draftUnsupported.Load() {
		t.Fatalf("expected client to cache draftUnsupported=true after 404")
	}
}

func TestCleanLogOutputAndDiagnoseLogError(t *testing.T) {
	raw := "\x1b[31m[grab_g4_dual 14:35:01]\x1b[0m workdir=/tmp/test-workdir\n" +
		"╭─ Error ──────────────────────────────────────╮\n" +
		"│ No such option: -a                           │\n" +
		"╰──────────────────────────────────────────────╯\n\n\n" +
		"done\n"
	cleaned := CleanLogOutput(raw, "/tmp/test-workdir")
	if strings.Contains(cleaned, "\x1b") || strings.Contains(cleaned, "╭") || strings.Contains(cleaned, "│") {
		t.Fatalf("expected ANSI and Rich box borders stripped, got: %q", cleaned)
	}
	if !strings.Contains(cleaned, "$WORKDIR") || !strings.Contains(cleaned, "[Error]") || !strings.Contains(cleaned, "No such option: -a") {
		t.Fatalf("unexpected cleaned log: %q", cleaned)
	}

	cases := []struct {
		log  string
		err  error
		want string
	}{
		{"No such option: -a", errors.New("exit status 10"), "colab-ext"},
		{"EOFError: EOF when reading a line", nil, "登录"},
		{"ERROR: Colab accounts (acc1, acc2) are not logged in / registered yet.", errors.New("exit status 11"), "登录"},
		{"Account 'acc1' not found (configured: default).", errors.New("exit status 1"), "登录"},
		{"HTTP 503 Service Unavailable", nil, "503"},
		{"HTTP 401 Unauthorized", nil, "鉴权失败"},
		{"HTTP 403 Forbidden", nil, "拒绝访问"},
		{"HTTP 403 error code: 1010", nil, "Cloudflare 1010"},
		{"request timeout after 30s", nil, "超时"},
		{"", context.Canceled, "取消"},
	}
	for _, tc := range cases {
		diag := DiagnoseLogError(tc.log, tc.err)
		if !strings.Contains(diag, tc.want) {
			t.Fatalf("DiagnoseLogError(%q, %v)=%q, want substring %q", tc.log, tc.err, diag, tc.want)
		}
	}
	if got := DiagnoseLogError("all normal", nil); got != "" {
		t.Fatalf("expected empty diagnostic for unknown/clean log, got %q", got)
	}
}

func TestClientRetry429(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if calls.Add(1) == 1 {
			w.WriteHeader(429)
			_, _ = w.Write([]byte(`{"ok":false,"error_code":429,"parameters":{"retry_after":1}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":{"pending_update_count":3}}`))
	}))
	defer srv.Close()
	info, err := NewClient(srv.URL, "fixture").GetWebhookInfo(context.Background())
	if err != nil || info.PendingUpdateCount != 3 || calls.Load() != 2 {
		t.Fatalf("retry failed: info=%v err=%v", info, err)
	}
}

func TestWebhookAPIMethods(t *testing.T) {
	var gotSet map[string]any
	var gotDel map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasSuffix(r.URL.Path, "/setWebhook"):
			_ = json.NewDecoder(r.Body).Decode(&gotSet)
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "result": true})
		case strings.HasSuffix(r.URL.Path, "/deleteWebhook"):
			_ = json.NewDecoder(r.Body).Decode(&gotDel)
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "result": true})
		case strings.HasSuffix(r.URL.Path, "/getWebhookInfo"):
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok": true,
				"result": map[string]any{
					"url":                    "https://bot.example.com/telegram/webhook",
					"has_custom_certificate": false,
					"pending_update_count":   2,
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	c := NewClient(srv.URL, "tok")
	err := c.SetWebhook(context.Background(), SetWebhookReq{
		URL:                "https://bot.example.com/telegram/webhook",
		SecretToken:        "sec-123",
		DropPendingUpdates: true,
	})
	if err != nil {
		t.Fatalf("SetWebhook: %v", err)
	}
	if gotSet["url"] != "https://bot.example.com/telegram/webhook" || gotSet["secret_token"] != "sec-123" {
		t.Fatalf("unexpected setWebhook payload: %+v", gotSet)
	}
	if err := c.DeleteWebhook(context.Background(), true); err != nil {
		t.Fatalf("DeleteWebhook: %v", err)
	}
	if gotDel["drop_pending_updates"] != true {
		t.Fatalf("expected drop_pending_updates=true, got %+v", gotDel)
	}
	info, err := c.GetWebhookInfo(context.Background())
	if err != nil || info.URL != "https://bot.example.com/telegram/webhook" || info.PendingUpdateCount != 2 {
		t.Fatalf("unexpected GetWebhookInfo: info=%+v err=%v", info, err)
	}
}

func TestTransportErrorsHideBotToken(t *testing.T) {
	server := httptest.NewServer(http.NotFoundHandler())
	server.Close()
	const marker = "credential-test-marker"
	c := NewClient(server.URL, marker)
	_, err := c.GetWebhookInfo(context.Background())
	if err == nil || strings.Contains(err.Error(), marker) {
		t.Fatal("unsafe or missing transport error")
	}

}

func TestRenderedOperationResults(t *testing.T) {
	lines := []string{"auth_gate: unauth=401 wrong_key=401 (expected 401/401)", "OpenAI /v1/chat/completions: HTTP 200", "/health: HTTP 503 {raw}"}
	if s := SmokeResult(lines); !strings.Contains(s, "✅ 鉴权") || !strings.Contains(s, "❌ 健康检查 · HTTP 503") || strings.Contains(s, "{raw}") {
		t.Fatal(s)
	}
	if reason := TaskFailure(lines, errors.New("exit status 1")); reason != "/health 返回 HTTP 503" {
		t.Fatal(reason)
	}
	if stage := Timeline([]string{"[Scenario 4: quality] prompt=...", "| Markdown | table |"}); !strings.Contains(stage, "工具调用") {
		t.Fatal(stage)
	}
	if s := DiagnosticLines("\x1b[32m{\"level\":\"warn\",\"msg\":\"load <x>\"}\x1b[0m\n| --- | --- |"); !strings.Contains(s, "load &lt;x&gt;") || strings.Contains(s, "---") {
		t.Fatal(s)
	}
}

func TestDiagnosticLinesSummarizesServiceLogs(t *testing.T) {
	raw := "11:18:12 ERR request failed <upstream>\n" +
		strings.Repeat("[425/444] Building CXX object CMakeFiles/model.dir/src/a.o\n", 25) +
		"[444/444] Linking CXX executable /content/work/basalt\n[boot_g4] Basalt build finished in 88.4s\n" +
		"2026-12-09T11:18:14Z INF Registered tunnel connection connIndex=0 event=0\n" +
		"2026-12-09T11:18:15Z INF Registered tunnel connection connIndex=1 event=0\n" +
		strings.Repeat("2026-12-09T11:18:20Z INF precheck component=DNS status=pass\n", 8) +
		"2026-12-09T11:18:20Z INF precheck complete hard_fail=false suggested_protocol=quic\n" +
		"[server] request prompt 14910 cached 11366 output 12 ttft=0.1s end=stop"
	text := DiagnosticLines(raw)
	for _, want := range []string{"⚠️", "&lt;upstream&gt;", "88.4s", "2 条隧道连接", "预检通过", "输入 14910 · 缓存 11366 · 输出 12", "首字 0.1s"} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %s: %s", want, text)
		}
	}
	if strings.Contains(text, "CMakeFiles") || strings.Contains(text, "status=pass") || strings.Count(text, "\n") > 6 {
		t.Fatal(text)
	}
}

func TestStreamUpdaterEmptyFallbackAndScopedDraftUnsupported(t *testing.T) {
	var draftCalls atomic.Int32
	var sentTexts []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasSuffix(r.URL.Path, "/sendMessageDraft"):
			draftCalls.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":          false,
				"error_code":  404,
				"description": "Not Found: method not found",
			})
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			var req SendMessageReq
			_ = json.NewDecoder(r.Body).Decode(&req)
			sentTexts = append(sentTexts, req.Text)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":     true,
				"result": map[string]any{"message_id": 77},
			})
		default:
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "result": true})
		}
	}))
	defer srv.Close()

	root := NewClient(srv.URL, "tok")
	scopedA := root.Scoped("alpha")
	upd := NewStreamUpdater(scopedA, 100, 0, true)
	if err := upd.Start(context.Background(), "", nil); err != nil {
		t.Fatalf("StreamUpdater.Start fallback failed: %v", err)
	}
	if len(sentTexts) != 1 || !strings.Contains(sentTexts[0], "思考中") {
		t.Fatalf("expected non-empty fallback placeholder, got %+v", sentTexts)
	}
	if !root.isDraftUnsupported() || !scopedA.isDraftUnsupported() {
		t.Fatalf("expected root and scoped clients to share draftUnsupported state")
	}
	scopedB := root.Scoped("beta")
	upd2 := NewStreamUpdater(scopedB, 100, 0, true)
	if err := upd2.Start(context.Background(), "", nil); err != nil {
		t.Fatalf("second scoped StreamUpdater.Start failed: %v", err)
	}
	if draftCalls.Load() != 1 {
		t.Fatalf("expected second scoped client to skip sendMessageDraft after parent 404, got draftCalls=%d", draftCalls.Load())
	}
}

func TestSmokeResultIncludesLastTunnelCheck(t *testing.T) {
	for _, tc := range []struct {
		line, summary string
		ok            bool
	}{
		{"SSH endpoint: connection failed", "SSH 回源连接失败", false},
		{"SSH endpoint: expected unauthenticated HTTP 401, got 200", "SSH 回源无密钥请求预期 401，实际 200", false},
		{"SSH endpoint: authenticated model qwen4 unavailable", "SSH 回源未能用实例密钥查到预期模型", false},
		{"SSH endpoint: authenticated model qwen4 available", "SSH 回源鉴权和模型列表通过", true},
	} {
		lines := []string{"/health: HTTP 200", tc.line}
		icon := "❌"
		if tc.ok {
			icon = "✅"
		}
		if got := SmokeResult(lines); got != "✅ 健康检查 · HTTP 200\n"+icon+" "+tc.summary {
			t.Fatal(got)
		}
		if !tc.ok && TaskFailure(lines, errors.New("exit status 1")) != tc.summary {
			t.Fatal("missing failure cause", tc.line)
		}
	}
}
