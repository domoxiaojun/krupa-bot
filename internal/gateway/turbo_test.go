package gateway

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestJSONScannerEdgeCases(t *testing.T) {
	cases := []struct {
		name            string
		body            string
		wantOK          bool
		wantModel       string
		wantStream      bool
		wantHasSO       bool
		wantIncludeTrue bool
		wantFields      int
	}{
		{
			name:            "standard_chat",
			body:            `{"model":"qwen4-35b","stream":true,"messages":[{"role":"user","content":"quote \"here\" and \\\\ slash {nested}"}]}  `,
			wantOK:          true,
			wantModel:       "qwen4-35b",
			wantStream:      true,
			wantHasSO:       false,
			wantIncludeTrue: false,
			wantFields:      3,
		},
		{
			name:            "escaped_model_and_existing_stream_options",
			body:            `{"messages":[{"content":"a"}],"model":"qwen\u0034-pro","stream":true,"stream_options":{"include_usage":false}}`,
			wantOK:          true,
			wantModel:       "qwen4-pro",
			wantStream:      true,
			wantHasSO:       true,
			wantIncludeTrue: false,
			wantFields:      4,
		},
		{
			name:            "stream_options_include_usage_true",
			body:            `{"model":"qwen4","stream":true,"stream_options":{"include_usage":true}}`,
			wantOK:          true,
			wantModel:       "qwen4",
			wantStream:      true,
			wantHasSO:       true,
			wantIncludeTrue: true,
			wantFields:      3,
		},
		{
			name:       "empty_object",
			body:       ` { } `,
			wantOK:     true,
			wantFields: 0,
		},
		{
			name:   "trailing_garbage_rejected",
			body:   `{"model":"qwen4"} trailing`,
			wantOK: false,
		},
		{
			name:   "unclosed_string_rejected",
			body:   `{"model":"qwen4`,
			wantOK: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := scanTopLevelJSONMeta([]byte(tc.body))
			if ok != tc.wantOK {
				t.Fatalf("ok=%v want %v (got=%+v)", ok, tc.wantOK, got)
			}
			if !ok {
				return
			}
			if got.model != tc.wantModel || got.stream != tc.wantStream || got.hasStreamOptions != tc.wantHasSO || got.includeUsageTrue != tc.wantIncludeTrue || got.fieldCount != tc.wantFields {
				t.Fatalf("got %+v want model=%q stream=%v hasSO=%v includeTrue=%v fields=%d",
					got, tc.wantModel, tc.wantStream, tc.wantHasSO, tc.wantIncludeTrue, tc.wantFields)
			}
		})
	}
}

func TestProxyRateLimitsConcurrencyAndDailyQuota(t *testing.T) {
	gate := make(chan struct{})
	inFlightEntered := make(chan struct{}, 4)
	var blockNext atomic.Bool

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen4","task":"chat","weights":{"file":"qwen4.basalt"}}]}`))
			return
		}
		if blockNext.Load() {
			inFlightEntered <- struct{}{}
			<-gate
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chat-1","model":"qwen4","usage":{"prompt_tokens":60,"completion_tokens":60,"total_tokens":120}}`))
	}))
	defer upstream.Close()

	store, err := NewStore(t.TempDir(), 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	res := &stubResolver{
		order: []string{"main"},
		instances: map[string]InstanceTarget{
			"main": {Name: "main", UpstreamURL: upstream.URL, BasaltKey: "real-key", Online: true},
		},
	}
	proxy := NewProxy(store, res)
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	postChat := func(apiKey string) *http.Response {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Authorization", "Bearer "+apiKey)
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST chat: %v", err)
		}
		return resp
	}

	// 1. RPM limit = 2: 2 OK + 3rd returns 429 with rate limit headers and observability headers on 200.
	_, rawRPM, err := store.CreateKey(CreateKeyInput{Name: "RPM Key", RateLimitRPM: 2})
	if err != nil {
		t.Fatalf("CreateKey RPM: %v", err)
	}
	r1 := postChat(rawRPM)
	_, _ = io.ReadAll(r1.Body)
	_ = r1.Body.Close()
	if r1.StatusCode != 200 || r1.Header.Get("X-G4-Instance") != "main" || r1.Header.Get("X-G4-Request-Id") == "" || r1.Header.Get("X-RateLimit-Limit-Requests") != "2" {
		t.Fatalf("unexpected r1: status=%d hdr=%v", r1.StatusCode, r1.Header)
	}
	r2 := postChat(rawRPM)
	_, _ = io.ReadAll(r2.Body)
	_ = r2.Body.Close()
	if r2.StatusCode != 200 {
		t.Fatalf("expected r2 200, got %d", r2.StatusCode)
	}
	r3 := postChat(rawRPM)
	_, _ = io.ReadAll(r3.Body)
	_ = r3.Body.Close()
	if r3.StatusCode != http.StatusTooManyRequests || r3.Header.Get("Retry-After") == "" {
		t.Fatalf("expected r3 429 with Retry-After, got status=%d hdr=%v", r3.StatusCode, r3.Header)
	}

	// 2. Daily token limit = 100: first call succeeds (consumes 120), second is blocked with 429 quota_exceeded.
	_, rawQuota, err := store.CreateKey(CreateKeyInput{Name: "Quota Key", DailyTokenLimit: 100})
	if err != nil {
		t.Fatalf("CreateKey quota: %v", err)
	}
	rq1 := postChat(rawQuota)
	_, _ = io.ReadAll(rq1.Body)
	_ = rq1.Body.Close()
	if rq1.StatusCode != 200 {
		t.Fatalf("expected rq1 200, got %d", rq1.StatusCode)
	}
	rq2 := postChat(rawQuota)
	b2, _ := io.ReadAll(rq2.Body)
	_ = rq2.Body.Close()
	if rq2.StatusCode != http.StatusTooManyRequests || !strings.Contains(string(b2), "quota_exceeded") {
		t.Fatalf("expected rq2 429 quota_exceeded, got %d %s", rq2.StatusCode, string(b2))
	}

	// 3. MaxConcurrent = 1: second overlapping call returns 429 until first finishes.
	_, rawConc, err := store.CreateKey(CreateKeyInput{Name: "Conc Key", MaxConcurrent: 1})
	if err != nil {
		t.Fatalf("CreateKey conc: %v", err)
	}
	blockNext.Store(true)
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		rc1 := postChat(rawConc)
		_, _ = io.ReadAll(rc1.Body)
		_ = rc1.Body.Close()
	}()
	<-inFlightEntered

	rc2 := postChat(rawConc)
	_, _ = io.ReadAll(rc2.Body)
	_ = rc2.Body.Close()
	if rc2.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("expected overlapping call 429, got %d", rc2.StatusCode)
	}
	blockNext.Store(false)
	close(gate)
	wg.Wait()

	rc3 := postChat(rawConc)
	_, _ = io.ReadAll(rc3.Body)
	_ = rc3.Body.Close()
	if rc3.StatusCode != 200 {
		t.Fatalf("expected post-release call 200, got %d", rc3.StatusCode)
	}
}

func TestProxyTransparentFailoverAndCircuitBreaker(t *testing.T) {
	var mainHits atomic.Int32
	var betaHits atomic.Int32
	var betaLastBody atomic.Value

	mainUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen4","task":"chat","weights":{"file":"qwen4.basalt"}}]}`))
			return
		}
		mainHits.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":"overloaded"}`))
	}))
	defer mainUpstream.Close()

	betaUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen4","task":"chat","weights":{"file":"qwen4.basalt"}}]}`))
			return
		}
		betaHits.Add(1)
		raw, _ := io.ReadAll(r.Body)
		betaLastBody.Store(string(raw))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chat-beta","model":"qwen4","usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	}))
	defer betaUpstream.Close()

	store, err := NewStore(t.TempDir(), 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	res := &stubResolver{
		order: []string{"main", "beta"},
		instances: map[string]InstanceTarget{
			"main": {Name: "main", UpstreamURL: mainUpstream.URL, BasaltKey: "k-main", Online: true},
			"beta": {Name: "beta", UpstreamURL: betaUpstream.URL, BasaltKey: "k-beta", Online: true},
		},
	}
	proxy := NewProxy(store, res)
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	_, rawKey, err := store.CreateKey(CreateKeyInput{Name: "Multi Failover"})
	if err != nil {
		t.Fatalf("CreateKey: %v", err)
	}

	send := func(pin string) *http.Response {
		body := `{"model":"qwen4","messages":[{"role":"user","content":"failover payload"}]}`
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+rawKey)
		req.Header.Set("Content-Type", "application/json")
		if pin != "" {
			req.Header.Set("X-G4-Instance", pin)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST: %v", err)
		}
		return resp
	}

	// First request fails over transparently from 503 main -> 200 beta, preserving body.
	r1 := send("")
	_, _ = io.ReadAll(r1.Body)
	_ = r1.Body.Close()
	if r1.StatusCode != 200 || r1.Header.Get("X-G4-Instance") != "beta" || r1.Header.Get("X-G4-Failover") != "1" {
		t.Fatalf("expected transparent failover to beta, got status=%d inst=%q fo=%q",
			r1.StatusCode, r1.Header.Get("X-G4-Instance"), r1.Header.Get("X-G4-Failover"))
	}
	if gotBody, _ := betaLastBody.Load().(string); !strings.Contains(gotBody, "failover payload") {
		t.Fatalf("replayed body lost during failover: %q", gotBody)
	}

	// Pinned X-G4-Instance: main must NOT silently failover.
	rPin := send("main")
	_, _ = io.ReadAll(rPin.Body)
	_ = rPin.Body.Close()
	if rPin.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected pinned main to return 503, got %d", rPin.StatusCode)
	}

	// Trigger one more pinned main failure to reach circuitFailThreshold (3) and verify open circuit skips main.
	rPin2 := send("main")
	_, _ = io.ReadAll(rPin2.Body)
	_ = rPin2.Body.Close()

	snap := proxy.RouterSnapshot()
	if snap["main"].CircuitState != "open" {
		t.Fatalf("expected main circuit breaker open after 3 failures, got %+v", snap["main"])
	}

	mainBefore := mainHits.Load()
	rAfter := send("")
	_, _ = io.ReadAll(rAfter.Body)
	_ = rAfter.Body.Close()
	if rAfter.StatusCode != 200 || rAfter.Header.Get("X-G4-Instance") != "beta" || mainHits.Load() != mainBefore {
		t.Fatalf("expected open circuit to bypass main directly to beta: status=%d inst=%q mainHits=%d->%d",
			rAfter.StatusCode, rAfter.Header.Get("X-G4-Instance"), mainBefore, mainHits.Load())
	}
}

func TestStoreRotateKeyAndAuditHistory(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	k, oldRaw, err := store.CreateKey(CreateKeyInput{
		Name:            "Rotatable",
		RateLimitRPM:    60,
		MaxConcurrent:   4,
		DailyTokenLimit: 500000,
	})
	if err != nil {
		t.Fatalf("CreateKey: %v", err)
	}
	store.RecordUsage(UsageEvent{
		KeyID: k.ID, KeyName: k.Name, Instance: "main", Category: CatChat, Model: "qwen4",
		StatusCode: 200, DurationMs: 120, UsageKnown: true, PromptTokens: 100, CompletionTokens: 50, TotalTokens: 150,
	})
	store.RecordAudit("web:admin", "key.create", k.ID, "name=Rotatable")

	rotated, newRaw, err := store.RotateKey(k.ID)
	if err != nil {
		t.Fatalf("RotateKey: %v", err)
	}
	if newRaw == oldRaw || rotated.ID != k.ID || rotated.RateLimitRPM != 60 || rotated.DailyTokenLimit != 500000 {
		t.Fatalf("unexpected rotated key: %+v", rotated)
	}
	if _, st := store.AuthenticateKey(oldRaw, time.Now().UTC()); st != AuthNotFound {
		t.Fatalf("old key must be rejected after rotate, got %v", st)
	}
	if got, st := store.AuthenticateKey(newRaw, time.Now().UTC()); st != AuthOK || got.ID != k.ID {
		t.Fatalf("new key must authenticate after rotate, got st=%v key=%+v", st, got)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Reload from disk and verify rotated key, quotas, stats, and audit survive restart.
	reloaded, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("reload NewStore: %v", err)
	}
	defer func() { _ = reloaded.Close() }()
	if _, st := reloaded.AuthenticateKey(oldRaw, time.Now().UTC()); st != AuthNotFound {
		t.Fatalf("old key revived after reload")
	}
	if got, st := reloaded.AuthenticateKey(newRaw, time.Now().UTC()); st != AuthOK || got.RateLimitRPM != 60 || got.MaxConcurrent != 4 || got.DailyTokenLimit != 500000 {
		t.Fatalf("rotated key/quotas mismatch after reload: st=%v key=%+v", st, got)
	}
	if audit := reloaded.QueryAudit(10); len(audit) == 0 || audit[0].Action != "key.create" {
		t.Fatalf("expected audit history after reload, got %+v", audit)
	}
}

func TestPanelGzipETagStreamRotateFleetPlaygroundAndExport(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"qwen4"},{"id":"noobai-xl"}]}`))
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fl, _ := w.(http.Flusher)
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n"))
			if fl != nil {
				fl.Flush()
			}
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"G4!\"}}],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":2,\"total_tokens\":10}}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
			if fl != nil {
				fl.Flush()
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer upstream.Close()

	dir := t.TempDir()
	store, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	auth, err := NewPanelAuth(PanelAuthConfig{
		StoreDir:      dir,
		PanelAdminKey: "admin-secret",
	})
	if err != nil {
		t.Fatalf("NewPanelAuth: %v", err)
	}
	res := &stubResolver{
		order: []string{"main"},
		instances: map[string]InstanceTarget{
			"main": {Name: "main", UpstreamURL: upstream.URL, BasaltKey: "real-secret", Online: true},
		},
	}
	proxy := NewProxy(store, res)
	panel := NewPanelHandler(store, res, auth)
	panel.SetProxy(proxy)
	srv := httptest.NewServer(panel)
	defer srv.Close()

	// 1. Static asset precompressed gzip + ETag 304.
	reqGZ, _ := http.NewRequest(http.MethodGet, srv.URL+"/panel/app.js", nil)
	reqGZ.Header.Set("Accept-Encoding", "gzip")
	respGZ, err := http.DefaultClient.Do(reqGZ)
	if err != nil {
		t.Fatalf("GET app.js gzip: %v", err)
	}
	etag := respGZ.Header.Get("ETag")
	if respGZ.StatusCode != 200 || respGZ.Header.Get("Content-Encoding") != "gzip" || etag == "" {
		t.Fatalf("expected gzip + ETag for app.js, got status=%d ce=%q etag=%q",
			respGZ.StatusCode, respGZ.Header.Get("Content-Encoding"), etag)
	}
	gr, err := gzip.NewReader(respGZ.Body)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	decoded, _ := io.ReadAll(gr)
	_ = gr.Close()
	_ = respGZ.Body.Close()
	if !bytes.Contains(decoded, []byte("startLiveStream")) {
		t.Fatalf("decoded app.js missing expected content")
	}

	req304, _ := http.NewRequest(http.MethodGet, srv.URL+"/panel/app.js", nil)
	req304.Header.Set("If-None-Match", etag)
	resp304, err := http.DefaultClient.Do(req304)
	if err != nil {
		t.Fatalf("GET 304: %v", err)
	}
	_ = resp304.Body.Close()
	if resp304.StatusCode != http.StatusNotModified {
		t.Fatalf("expected 304 Not Modified, got %d", resp304.StatusCode)
	}

	// Authenticate session.
	token, _, err := auth.IssueSession("web:admin", "web", 0, "")
	if err != nil {
		t.Fatalf("IssueSession: %v", err)
	}
	doPanel := func(method, path string, body string) *http.Response {
		var rdr io.Reader
		if body != "" {
			rdr = strings.NewReader(body)
		}
		req, _ := http.NewRequest(method, srv.URL+"/panel/api/"+path, rdr)
		req.Header.Set("X-Panel-Token", token)
		req.Header.Set("X-Panel-CSRF", "1")
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s: %v", method, path, err)
		}
		return resp
	}

	// 2. Create key with limits & rotate it via API.
	rCreate := doPanel(http.MethodPost, "keys", `{"name":"Studio Test","rate_limit_rpm":30,"max_concurrent":2,"daily_token_limit":100000}`)
	var created struct {
		OK  bool   `json:"ok"`
		ID  string `json:"id"`
		Key string `json:"key"`
	}
	_ = json.NewDecoder(rCreate.Body).Decode(&created)
	_ = rCreate.Body.Close()
	if rCreate.StatusCode != http.StatusCreated || !created.OK || created.ID == "" {
		t.Fatalf("create key failed: status=%d resp=%+v", rCreate.StatusCode, created)
	}

	rRot := doPanel(http.MethodPost, "keys/"+created.ID+"/rotate", "")
	var rotated struct {
		OK  bool   `json:"ok"`
		Key string `json:"key"`
	}
	_ = json.NewDecoder(rRot.Body).Decode(&rotated)
	_ = rRot.Body.Close()
	if rRot.StatusCode != 200 || !rotated.OK || rotated.Key == "" || rotated.Key == created.Key {
		t.Fatalf("rotate key failed: status=%d resp=%+v", rRot.StatusCode, rotated)
	}

	// 3. Fleet, Audit, Models, Playground Chat, Export CSV/JSON.
	rFleet := doPanel(http.MethodGet, "fleet", "")
	bFleet, _ := io.ReadAll(rFleet.Body)
	_ = rFleet.Body.Close()
	if rFleet.StatusCode != 200 || !strings.Contains(string(bFleet), `"circuit_state":"closed"`) {
		t.Fatalf("fleet failed: %d %s", rFleet.StatusCode, string(bFleet))
	}

	rAudit := doPanel(http.MethodGet, "audit", "")
	bAudit, _ := io.ReadAll(rAudit.Body)
	_ = rAudit.Body.Close()
	if rAudit.StatusCode != 200 || !strings.Contains(string(bAudit), `"key.rotate"`) {
		t.Fatalf("audit missing key.rotate: %d %s", rAudit.StatusCode, string(bAudit))
	}

	rModels := doPanel(http.MethodGet, "models", "")
	bModels, _ := io.ReadAll(rModels.Body)
	_ = rModels.Body.Close()
	if rModels.StatusCode != 200 || !strings.Contains(string(bModels), `"qwen4"`) {
		t.Fatalf("models failed: %d %s", rModels.StatusCode, string(bModels))
	}

	rPG := doPanel(http.MethodPost, "playground/chat", `{"model":"qwen4","prompt":"hello"}`)
	bPG, _ := io.ReadAll(rPG.Body)
	_ = rPG.Body.Close()
	if rPG.StatusCode != 200 || rPG.Header.Get("X-G4-Instance") != "main" || !strings.Contains(string(bPG), "Hello ") {
		t.Fatalf("playground chat failed: %d inst=%q body=%s", rPG.StatusCode, rPG.Header.Get("X-G4-Instance"), string(bPG))
	}
	// Verify playground chat emitted both UsageEvent (panel:playground) and AuditEvent (playground.chat).
	pgDeadline := time.Now().Add(2 * time.Second)
	var pgLogs []UsageEvent
	for time.Now().Before(pgDeadline) {
		pgLogs = store.QueryLogs(LogFilter{KeyID: "panel:playground", Limit: 10})
		if len(pgLogs) > 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if len(pgLogs) != 1 || pgLogs[0].KeyName != "在线测速台" || pgLogs[0].TotalTokens != 10 || !pgLogs[0].UsageKnown {
		t.Fatalf("expected playground usage event recorded, got %+v", pgLogs)
	}
	pgAudit := store.QueryAudit(20)
	foundPGAudit := false
	for _, ev := range pgAudit {
		if ev.Action == "playground.chat" && ev.Target == "main" {
			foundPGAudit = true
			break
		}
	}
	if !foundPGAudit {
		t.Fatalf("expected playground.chat audit event, got %+v", pgAudit)
	}

	// 4. SSE live stream receives hello + usage push.
	sseCtx, sseCancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer sseCancel()
	reqSSE, _ := http.NewRequestWithContext(sseCtx, http.MethodGet, srv.URL+"/panel/api/stream", nil)
	reqSSE.Header.Set("X-Panel-Token", token)
	respSSE, err := http.DefaultClient.Do(reqSSE)
	if err != nil {
		t.Fatalf("GET stream: %v", err)
	}
	defer func() { _ = respSSE.Body.Close() }()

	gotUsage := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(respSSE.Body)
		for sc.Scan() {
			line := sc.Text()
			if strings.Contains(line, `"live-test-model"`) {
				gotUsage <- line
				return
			}
		}
	}()

	time.Sleep(40 * time.Millisecond)
	store.RecordUsage(UsageEvent{
		KeyID: created.ID, KeyName: "Studio Test", Instance: "main", Method: http.MethodPost,
		Path: "/v1/chat/completions", Category: CatChat, Model: "live-test-model", StatusCode: 200,
		DurationMs: 88, UsageKnown: true, PromptTokens: 12, CompletionTokens: 8, TotalTokens: 20,
	})
	select {
	case line := <-gotUsage:
		if !strings.Contains(line, `"live-test-model"`) {
			t.Fatalf("unexpected SSE payload: %s", line)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for SSE usage event")
	}
	sseCancel()

	// 5. CSV & JSON export.
	rCSV := doPanel(http.MethodGet, "logs/export?format=csv", "")
	bCSV, _ := io.ReadAll(rCSV.Body)
	_ = rCSV.Body.Close()
	if rCSV.StatusCode != 200 || !strings.Contains(string(bCSV), "live-test-model") || !bytes.HasPrefix(bCSV, []byte{0xEF, 0xBB, 0xBF}) {
		t.Fatalf("csv export failed: status=%d len=%d", rCSV.StatusCode, len(bCSV))
	}

	rJSON := doPanel(http.MethodGet, "logs/export?format=json", "")
	bJSON, _ := io.ReadAll(rJSON.Body)
	_ = rJSON.Body.Close()
	if rJSON.StatusCode != 200 || !strings.Contains(string(bJSON), `"live-test-model"`) {
		t.Fatalf("json export failed: status=%d", rJSON.StatusCode)
	}
}
