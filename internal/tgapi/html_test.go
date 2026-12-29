package tgapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestAllocationBackoffStageAndPause(t *testing.T) {
	next := time.Date(2026, 12, 29, 17, 18, 32, 0, time.Local)
	lines := []string{"[start_g4] G4 allocate attempt 110", fmt.Sprintf("[start_g4] G4 retry attempt=110 http=503 ms=30251 range=300-600 delay=477 next=%d", next.Unix())}
	want := "累计申请 110 次 · HTTP 503 · 30.3s\n⏳ 退避 5–10 分钟 · 下次申请 17:18:32"
	if got := Timeline(lines); got != want {
		t.Fatalf("got %q", got)
	}
	if got := Timeline(append(lines, "[start_g4] G4 allocate attempt 111")); got != "申请 G4 · 第 111 轮" {
		t.Fatal(got)
	}
	if got := Timeline([]string{"[start_g4] G4 retry attempt=1 http=429 ms=40 range=30-30 delay=930 next=1760000000"}); !strings.Contains(got, "退避 930 秒") {
		t.Fatal(got)
	}
	if got := Timeline([]string{"[start_g4] G4 retry attempt=1 http=503 ms=40 range=30-60 delay=2 next=0"}); strings.Contains(got, "下次申请") {
		t.Fatal(got)
	}
	lines = append(lines, "[start_g4] ERROR: G4_ALLOC_PAUSED 连续 5 次快速返回 HTTP 503，已暂停申请")
	if got := TaskFailure(lines, errors.New("exit status 2")); got != "连续 5 次快速返回 HTTP 503，已暂停申请" {
		t.Fatal(got)
	}
}

func TestSafeExpandableLogUTF16AndClosing(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
		{"Backend returned HTTP 503", nil, "503"},
		{"[colab] Backend returned HTTP 503 while allocating G4.", nil, "G4 分配暂时不可用"},
		{"[colab] Session 'g4_unbound' not found.", nil, "没有活动的 Colab 会话"},
		{"[start_g4] ERROR: GPU 分配状态未确认", nil, "会话状态瞬时失败"},
		{"[start_g4] 会话查询失败", nil, "会话状态瞬时失败"},
		{"HTTP 401 Unauthorized", nil, "鉴权失败"},
		{"/v1/models -> HTTP 401", nil, "鉴权失败"},
		{"401 Unauthorized", nil, "鉴权失败"},
		{"HTTP 403 Forbidden", nil, "拒绝访问"},
		{"status=403", nil, "拒绝访问"},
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
	for _, cleanLog := range []string{
		"all normal",
		"[server] s1 done pp=140125/140100c 0.1s tg=401 401.2t/s acc=82% dl=5.9 ttft=0.1s end=stop",
		"[server] s1 done pp=168725/167622c 0.1s tg=503 503.4t/s acc=80% dl=4.1 ttft=0.1s end=stop",
		"[server] s1 done pp=168725/167622c 0.1s tg=403 403.8t/s acc=80% dl=4.1 ttft=0.1s end=stop",
		"14:01:22 pid=40123 model loaded",
		"auth_gate: unauth=401 wrong_key=401 (expected 401/401)",
	} {
		if got := DiagnoseLogError(cleanLog, nil); got != "" {
			t.Fatalf("expected empty diagnostic for clean log %q, got %q", cleanLog, got)
		}
	}
}

func TestClientRetry429(t *testing.T) {
	t.Parallel()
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
	c := NewClient(srv.URL, "fixture")
	var slept []time.Duration
	c.sleepFn = func(ctx context.Context, d time.Duration) error {
		slept = append(slept, d)
		return ctx.Err()
	}
	info, err := c.GetWebhookInfo(context.Background())
	if err != nil || info.PendingUpdateCount != 3 || calls.Load() != 2 {
		t.Fatalf("retry failed: info=%v err=%v calls=%d", info, err, calls.Load())
	}
	if len(slept) != 1 || slept[0] != time.Second {
		t.Fatalf("expected single 1s retry_after sleep, got %v", slept)
	}
}

func TestWebhookAPIMethods(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
	server := httptest.NewServer(http.NotFoundHandler())
	server.Close()
	const marker = "credential-test-marker"
	c := NewClient(server.URL, marker)
	_, err := c.GetWebhookInfo(context.Background())
	if err == nil || strings.Contains(err.Error(), marker) {
		t.Fatal("unsafe or missing transport error")
	}

}

func TestTaskFailurePrefersConcreteReasonOverGenericHarnessLine(t *testing.T) {
	t.Parallel()
	alloc := []string{
		"[colab] Backend returned HTTP 503 while allocating G4.",
		"[start_g4] G4 allocate failed (rc=1, reason=[colab] Backend returned HTTP 503 while allocating G4.); retrying immediately",
		"[start_g4] ERROR: could not allocate G4 after retries ([colab] Backend returned HTTP 503 while allocating G4.). No other-GPU fallback.",
	}
	got := TaskFailure(alloc, errors.New("exit status 6"))
	if strings.Contains(got, "could not allocate G4") || !strings.Contains(got, "G4 分配暂时不可用") {
		t.Fatalf("allocation failure masked by generic line: %q", got)
	}
	if diag := DiagnoseLogError(strings.Join(alloc, "\n"), nil); !strings.Contains(diag, "G4 分配暂时不可用") {
		t.Fatalf("full-log diagnosis should keep specific allocation reason, got %q", diag)
	}
	boot := []string{
		"--- boot_g4.log tail ---",
		"[boot_g4] FATAL: CUDA driver mismatch: requires sm_120",
		"boot_pid_alive 123",
		"[start_g4] ERROR: boot reported fatal — aborting",
	}
	got = TaskFailure(boot, errors.New("exit status 4"))
	if !strings.Contains(got, "FATAL: CUDA driver mismatch") {
		t.Fatalf("boot fatal masked by generic line: %q", got)
	}
}

func TestRenderedOperationResults(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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

func TestTaskFailureContextCanceledIgnoresPrior503(t *testing.T) {
	t.Parallel()
	lines := []string{
		"[start_g4] G4 allocate attempt 22 (timeout=600s)",
		"[colab] Backend returned HTTP 503 while allocating G4.",
	}
	if got := TaskFailure(lines, context.Canceled); got != "任务已取消" {
		t.Fatalf("expected TaskFailure to prioritize context.Canceled, got %q", got)
	}
	if got := TaskFailure(lines, errors.New("context canceled")); got != "任务已取消" {
		t.Fatalf("expected TaskFailure to prioritize context canceled string, got %q", got)
	}
}

func TestFormatLogSummaryAndExpandableHTML(t *testing.T) {
	t.Parallel()
	loc := time.FixedZone("UTC+8", 8*3600)
	var lines []string
	// Historical untimed line + no-cache case
	lines = append(lines,
		"[server] request prompt 174 cached 0 output 0",
		"[server] s1 done pp=174/0c 0.1s tg=48 466.0t/s acc=79% dl=4.0 ttft=0.1s end=stop",
		`{"ts":"2026-12-11T08:05:12Z","ok":true,"tfe":"200","kernel":"ok","run_ms":850}`,
	)
	for i := 0; i < 14; i++ {
		pp := 145743 + i
		cached := 145188 + i
		sec := 10 + i
		lines = append(lines,
			fmt.Sprintf("2026-12-11T08:05:%02dZ [server] request prompt %d cached %d output 0", sec, pp, cached),
			fmt.Sprintf("2026-12-11T08:05:%02dZ [server] s1 done pp=%d/%dc 0.1s 6719t/s tg=91 557.9t/s acc=70%% dl=4.5 ttft=0.1s end=stop", sec, pp, cached),
		)
	}
	raw := strings.Join(lines, "\n")

	summary := FormatLogSummary(raw, loc, 12)
	if len(summary) != 12 {
		t.Fatalf("expected 12 events retained, got %d: %v", len(summary), summary)
	}
	joined := strings.Join(summary, "\n")
	if strings.Contains(joined, "输出 0 tokens") {
		t.Fatalf("expected output 0 placeholders merged/deduped, got: %s", joined)
	}
	if !strings.Contains(joined, "<code>16:05:23</code> [s1] 输入 145.8K (缓存 99.6%) → 输出 91 · 557.9t/s · 首字 0.1s · 投机 70%×4.5") {
		t.Fatalf("unexpected formatted server done line: %s", joined)
	}

	// Verify keepalive JSON formatting & UTC->+08 localization when within window.
	kaSummary := FormatLogSummary(`{"ts":"2026-12-11T08:05:12Z","ok":true,"tfe":"200","kernel":"ok","run_ms":850}`, loc, 12)
	if len(kaSummary) != 1 || !strings.Contains(kaSummary[0], "<code>16:05:12</code> 保活正常 · TFE 200 · Kernel ok · 850ms") {
		t.Fatalf("unexpected keepalive summary: %v", kaSummary)
	}

	// Verify no-cache untimed request formatting and non-stop finish reason.
	noCache := FormatLogSummary("[server] s2 done pp=174/0c 0.1s tg=48 466.0t/s acc=79% dl=4.0 ttft=0.1s end=length", loc, 12)
	if len(noCache) != 1 || !strings.Contains(noCache[0], "[s2] 输入 174 (无缓存) → 输出 48 · 466.0t/s · 首字 0.1s · 投机 79%×4.0 · length") {
		t.Fatalf("unexpected no-cache summary: %v", noCache)
	}

	// Verify LocalizeLogTimestamps converts UTC ISO timestamps and leaves untimed lines intact.
	locText := LocalizeLogTimestamps("2026-12-11T08:05:12Z [server] ready\nplain untimed line", loc)
	if locText != "16:05:12 [server] ready\nplain untimed line" {
		t.Fatalf("unexpected LocalizeLogTimestamps output: %q", locText)
	}

	// Verify SafeExpandableHTML truncates cleanly by lines with balanced tags and <= maxUTF16.
	var longLines []string
	for i := 0; i < 150; i++ {
		longLines = append(longLines, fmt.Sprintf("• <code>16:05:%02d</code> [s1] 输入 145.7K (缓存 99.6%%) → 输出 91 · 557.9t/s · 首字 0.1s · 投机 70%%×4.5", i%60))
	}
	card := SafeExpandableHTML("<b>日志</b>", longLines, "<i>🕒 采集于 16:10:00 CST</i>", 3850)
	if UTF16Len(card) > 3850 {
		t.Fatalf("SafeExpandableHTML exceeded budget: %d", UTF16Len(card))
	}
	if !strings.Contains(card, "<blockquote expandable><i>… 更早条目已折叠</i>\n") || !strings.Contains(card, "</blockquote>\n<i>🕒 采集于 16:10:00 CST</i>") {
		t.Fatalf("unexpected SafeExpandableHTML structure: %s", card)
	}
	if strings.Count(card, "<code>") != strings.Count(card, "</code>") {
		t.Fatalf("unbalanced <code> tags after truncation: %s", card)
	}

	ragRaw := strings.Join([]string{
		"=== /content/colab-g4-basalt/logs/rag_gateway.log ===",
		"2026-12-11T08:05:12Z [rag-gateway] POST /v1/embeddings -> embed status=200 12.4ms",
		"2026-12-11T08:05:13Z [rag-gateway] POST /v1/rerank -> rerank status=200 18.2ms",
		"=== /content/colab-g4-basalt/logs/llama_embed.log ===",
		"2026-12-11T08:04:59Z main: server is listening on http://127.0.0.1:18061",
		"............",
	}, "\n")
	ragSummary := strings.Join(FormatLogSummary(ragRaw, loc, 12), "\n")
	for _, want := range []string{"📄 rag_gateway.log", "[网关] POST /v1/embeddings → embed · 200 (12.4ms)", "[网关] POST /v1/rerank → rerank · 200 (18.2ms)", "[llama] 监听就绪 · http://127.0.0.1:18061"} {
		if !strings.Contains(ragSummary, want) {
			t.Fatalf("expected %q in RAG summary, got: %s", want, ragSummary)
		}
	}
	if strings.Contains(ragSummary, "............") {
		t.Fatalf("expected progress dots stripped in RAG summary: %s", ragSummary)
	}

	smokeOut := SmokeResult([]string{
		"auth_gate: unauth=401 wrong_key=401",
		"/v1/models: HTTP 200",
		"OpenAI /v1/chat/completions: HTTP 200",
		"Anthropic /v1/messages: HTTP 200",
		"/v1/embeddings: HTTP 200",
		"/v1/rerank: HTTP 200",
		"/health: HTTP 200",
	})
	for _, want := range []string{"模型列表 · HTTP 200", "向量编码 · HTTP 200", "语义重排 · HTTP 200"} {
		if !strings.Contains(smokeOut, want) {
			t.Fatalf("SmokeResult missing %q in %q", want, smokeOut)
		}
	}

	// Verify ComfyUI tqdm progress collapsing preserves multi-pass boundaries (Wan 2.2 High-Noise -> Low-Noise).
	comfyRaw := strings.Join([]string{
		"2026-12-12T18:24:24Z [INFO] Model WAN21 prepared for dynamic VRAM loading. 27251MB Staged.",
		"2026-12-12T18:26:45Z  10%|█         | 1/10 [02:21<21:09, 141.00s/it]",
		"2026-12-12T18:45:00Z  90%|█████████ | 9/10 [21:10<02:22, 142.59s/it]",
		"2026-12-12T18:47:21Z 100%|██████████| 10/10 [23:31<00:00, 141.12s/it]",
		"2026-12-12T18:49:42Z  10%|█         | 1/10 [02:20<21:00, 140.00s/it]",
		"2026-12-12T18:52:02Z  20%|██        | 2/10 [04:40<18:40, 140.00s/it]",
		"2026-12-12T19:10:50Z [INFO] Prompt executed in 2798.12 seconds",
	}, "\n")
	comfySummary := FormatLogSummary(comfyRaw, loc, 12)
	if len(comfySummary) != 4 {
		t.Fatalf("expected 4 collapsed comfy events (load + pass1 + pass2 + done), got %d: %v", len(comfySummary), comfySummary)
	}
	if !strings.Contains(comfySummary[1], "🎨 采样进度 100% · 10/10") {
		t.Fatalf("expected pass 1 completion preserved, got: %v", comfySummary)
	}
	if !strings.Contains(comfySummary[2], "🎨 采样进度 20% · 2/10") {
		t.Fatalf("expected pass 2 latest progress collapsed, got: %v", comfySummary)
	}
	if !strings.Contains(comfySummary[3], "✅ 生成完成 · 耗时 2798.12 seconds") {
		t.Fatalf("expected prompt executed summary, got: %v", comfySummary)
	}
	if diag := DiagnoseLogError("TimeoutError: ComfyUI prompt pid-1 timed out after 3600s", nil); !strings.Contains(diag, "ComfyUI 生成任务超时") {
		t.Fatalf("expected ComfyUI timeout diagnosis, got: %q", diag)
	}
	if diag := DiagnoseLogError("torch.OutOfMemoryError: CUDA out of memory", nil); !strings.Contains(diag, "CUDA OOM") {
		t.Fatalf("expected CUDA OOM diagnosis, got: %q", diag)
	}
}

func TestDiagnosePlanAAndComfyUIErrors(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		raw  string
		want string
	}{
		{
			name: "gated_ltx25",
			raw:  "[boot_g4] FATAL: failed to download gated model Lightricks/LTX-2.5/diffusion_models/x.safetensors (exit=1; HF_TOKEN is not set)",
			want: "HF_TOKEN",
		},
		{
			name: "disk_full",
			raw:  "[boot_g4] FATAL: insufficient disk space in /content/work: free=80.0 GiB < required≈110.0 GiB",
			want: "磁盘空间不足",
		},
		{
			name: "comfyui_exit",
			raw:  "[boot_g4] comfyui tmux exited early:\nModuleNotFoundError: No module named 'foo'",
			want: "ComfyUI 进程异常退出",
		},
		{
			name: "uv_resolve_conflict",
			raw:  "error: No solution found when resolving dependencies for torch==2.10.0+cu130",
			want: "依赖解析冲突",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := DiagnoseLogError(tc.raw, nil)
			if !strings.Contains(got, tc.want) {
				t.Fatalf("DiagnoseLogError(%q) = %q, want substring %q", tc.raw, got, tc.want)
			}
			if strings.Contains(got, "Krea2") {
				t.Fatalf("DiagnoseLogError(%q) must not reference removed Krea2 pack: %q", tc.raw, got)
			}
		})
	}
}

func TestTimelineStagesAndFallback(t *testing.T) {
	t.Parallel()
	if got := Timeline([]string{"[start_g4] G4 allocate attempt 3 timed out after 120s; reconciling sessions..."}); !strings.Contains(got, "超时") {
		t.Fatalf("expected timeout reconciliation stage, got %q", got)
	}
	if got := Timeline([]string{"[start_g4] G4 allocated on attempt 2"}); !strings.Contains(got, "已抢到 G4") {
		t.Fatalf("expected allocated stage, got %q", got)
	}
	if got := Timeline([]string{"[boot_g4] downloading Chroma1-HD.safetensors"}); !strings.Contains(got, "拉取模型权重") {
		t.Fatalf("expected downloading stage, got %q", got)
	}
	if got := Timeline([]string{"[boot_g4] downloading Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt: 14.2/41.6 GiB (185.0 MiB/s)"}); got != "拉取权重 · 14.2/41.6 GiB (185.0 MiB/s)" {
		t.Fatalf("expected live download progress in Timeline, got %q", got)
	}
	if got := Timeline([]string{"[boot_g4] downloading jesdga/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt (32.02 GiB) via HuggingFace hf_xet..."}); got != "拉取权重 · 32.02 GiB (连接中)" {
		t.Fatalf("expected initial download size in Timeline, got %q", got)
	}
	if got := Timeline([]string{"[boot_g4] installing ninja wheel (fast path, skipping apt-get)..."}); got != "安装 Ninja 编译工具" {
		t.Fatalf("expected ninja wheel stage, got %q", got)
	}
	if got := Timeline([]string{"[boot_g4] WARNING: download stalled for 300s on model.basalt"}); got != "下载卡顿，正在自动重试" {
		t.Fatalf("expected stalled retry stage, got %q", got)
	}
	if got := Timeline([]string{"superseding stale boot_g4.py pid=825"}); got != "清理残留启动进程" {
		t.Fatalf("expected supersede stage, got %q", got)
	}
	if got := Timeline([]string{"custom diagnostic output line"}); got != "custom diagnostic output line" {
		t.Fatalf("expected raw last-line fallback instead of opaque placeholder, got %q", got)
	}
	if got := Timeline(nil); got != "等待本阶段结果" {
		t.Fatalf("expected empty fallback, got %q", got)
	}
}
