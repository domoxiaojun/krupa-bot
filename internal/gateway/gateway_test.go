package gateway

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

type stubResolver struct {
	instances map[string]InstanceTarget
	order     []string
}

func (r *stubResolver) ResolveInstance(name string) (InstanceTarget, bool) {
	if name == "" {
		name = "main"
	}
	t, ok := r.instances[name]
	return t, ok
}

func (r *stubResolver) DefaultInstance() (InstanceTarget, bool) {
	if t, ok := r.instances["main"]; ok {
		return t, true
	}
	for _, n := range r.order {
		if t, ok := r.instances[n]; ok {
			return t, true
		}
	}
	return InstanceTarget{}, false
}

func (r *stubResolver) ListInstances() []InstanceTarget {
	out := make([]InstanceTarget, 0, len(r.order))
	for _, n := range r.order {
		if t, ok := r.instances[n]; ok {
			out = append(out, t)
		}
	}
	return out
}

func (r *stubResolver) MatchMasterKey(token string) (InstanceTarget, bool) {
	if t, ok := r.instances["main"]; ok && t.BasaltKey == token {
		return t, true
	}
	for _, n := range r.order {
		if n == "main" {
			continue
		}
		if t, ok := r.instances[n]; ok && t.BasaltKey == token {
			return t, true
		}
	}
	return InstanceTarget{}, false
}

func buildSignedTGInitData(botToken string, user TGUser, authDate time.Time) string {
	userBytes, _ := json.Marshal(user)
	vals := url.Values{}
	vals.Set("auth_date", strconv.FormatInt(authDate.Unix(), 10))
	vals.Set("query_id", "AAHdF6IQAAAAAN0XohDhrOrc")
	vals.Set("user", string(userBytes))

	keys := make([]string, 0, len(vals))
	for k := range vals {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	lines := make([]string, 0, len(keys))
	for _, k := range keys {
		lines = append(lines, k+"="+vals.Get(k))
	}
	dcs := strings.Join(lines, "\n")

	skMac := hmac.New(sha256.New, []byte("WebAppData"))
	skMac.Write([]byte(botToken))
	checkMac := hmac.New(sha256.New, skMac.Sum(nil))
	checkMac.Write([]byte(dcs))
	vals.Set("hash", hex.EncodeToString(checkMac.Sum(nil)))
	return vals.Encode()
}

func TestStoreKeyCRUDPersistenceAndUsageResilience(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	exp := time.Now().UTC().Add(24 * time.Hour)
	k, plaintext, err := store.CreateKey(CreateKeyInput{
		Name:                "Client A",
		Instance:            "beta",
		AllowedModels:       []string{"qwen*", "wan2.2-hq"},
		AllowedCapabilities: []string{"chat", "video"},
		ExpiresAt:           &exp,
		Note:                "test note",
	})
	if err != nil {
		t.Fatalf("CreateKey: %v", err)
	}
	if !strings.HasPrefix(plaintext, "sk-g4-") {
		t.Fatalf("unexpected key prefix: %s", plaintext)
	}
	got, st := store.AuthenticateKey(plaintext, time.Now().UTC())
	if st != AuthOK || got.ID != k.ID {
		t.Fatalf("expected AuthOK, got %v", st)
	}
	if !MatchesModel(got, "qwen4-35b") || !MatchesModel(got, "wan2.2-hq") || MatchesModel(got, "chroma1-hd") {
		t.Fatalf("model whitelist check failed")
	}
	if !MatchesCapability(got, CatChat) || MatchesCapability(got, CatImage) {
		t.Fatalf("capability whitelist check failed")
	}

	// Disable and verify status.
	disabled := false
	if _, err := store.UpdateKey(k.ID, UpdateKeyInput{Enabled: &disabled}); err != nil {
		t.Fatalf("UpdateKey: %v", err)
	}
	if _, st := store.AuthenticateKey(plaintext, time.Now().UTC()); st != AuthDisabled {
		t.Fatalf("expected AuthDisabled, got %v", st)
	}

	// Enable with past expiry.
	enabled := true
	past := time.Now().UTC().Add(-time.Hour)
	if _, err := store.UpdateKey(k.ID, UpdateKeyInput{Enabled: &enabled, ExpiresAt: &past}); err != nil {
		t.Fatalf("UpdateKey expiry: %v", err)
	}
	if _, st := store.AuthenticateKey(plaintext, time.Now().UTC()); st != AuthExpired {
		t.Fatalf("expected AuthExpired, got %v", st)
	}

	// Record valid usage + inject a corrupt trailing JSONL line + an old file to prune.
	now := time.Now().UTC()
	store.RecordUsage(UsageEvent{
		Timestamp:        now,
		KeyID:            k.ID,
		KeyName:          k.Name,
		Instance:         "beta",
		Method:           "POST",
		Path:             "/v1/chat/completions",
		Category:         CatChat,
		Model:            "qwen4",
		StatusCode:       200,
		DurationMs:       320,
		UsageKnown:       true,
		PromptTokens:     100,
		CompletionTokens: 50,
		TotalTokens:      150,
	})
	dayPath := filepath.Join(dir, fmt.Sprintf("usage-%s.jsonl", now.Format("2006-01-02")))
	f, err := os.OpenFile(dayPath, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatalf("open jsonl: %v", err)
	}
	_, _ = f.WriteString("{corrupt truncated json line\n")
	_ = f.Close()

	oldPath := filepath.Join(dir, "usage-2020-01-01.jsonl")
	if err := os.WriteFile(oldPath, []byte(`{"ts":"2020-01-01T00:00:00Z","key_id":"old"}`+"\n"), 0o600); err != nil {
		t.Fatalf("write old jsonl: %v", err)
	}

	// Reopen store from disk: keys reload, corrupt line skipped, old file pruned.
	reloaded, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("reload NewStore: %v", err)
	}
	if _, err := os.Stat(oldPath); !os.IsNotExist(err) {
		t.Fatalf("expected old usage file to be pruned")
	}
	ov := reloaded.QueryOverview(StatsFilter{Range: "24h", Now: now})
	if ov.Totals.Requests != 1 || ov.Totals.TotalTokens != 150 {
		t.Fatalf("unexpected reloaded totals: %+v", ov.Totals)
	}
	if err := reloaded.DeleteKey(k.ID); err != nil {
		t.Fatalf("DeleteKey: %v", err)
	}
	if _, st := reloaded.AuthenticateKey(plaintext, now); st != AuthNotFound {
		t.Fatalf("expected AuthNotFound after delete, got %v", st)
	}
}

func TestProxyMultiInstanceMeteringAndHardening(t *testing.T) {
	var (
		mu              sync.Mutex
		mainSawAuth     string
		betaSawAuth     string
		mainSawStreamSO bool
	)

	mainUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		mainSawAuth = r.Header.Get("Authorization")
		mu.Unlock()
		switch r.URL.Path {
		case "/v1/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		case "/v1/chat/completions":
			body, _ := io.ReadAll(r.Body)
			var req map[string]any
			_ = json.Unmarshal(body, &req)
			if st, _ := req["stream"].(bool); st {
				if so, ok := req["stream_options"].(map[string]any); ok {
					if inc, _ := so["include_usage"].(bool); inc {
						mu.Lock()
						mainSawStreamSO = true
						mu.Unlock()
					}
				}
				w.Header().Set("Content-Type", "text/event-stream")
				fl, _ := w.(http.Flusher)
				_, _ = w.Write([]byte("data: {\"id\":\"1\",\"model\":\"qwen4-main\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"))
				if fl != nil {
					fl.Flush()
				}
				_, _ = w.Write([]byte("data: {\"id\":\"1\",\"model\":\"qwen4-main\",\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":12,\"total_tokens\":52,\"prompt_tokens_details\":{\"cached_tokens\":10}}}\n\n"))
				_, _ = w.Write([]byte("data: [DONE]\n\n"))
				return
			}
			// Non-streaming without usage field -> must keep usage_known=false.
			if req["model"] == "no-usage-model" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"2","model":"no-usage-model","choices":[{"message":{"content":"ok"}}]}`))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"3","model":"qwen4-main","usage":{"prompt_tokens":20,"completion_tokens":30,"total_tokens":50}}`))
		case "/v1/messages":
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"qwen4-anth\",\"usage\":{\"input_tokens\":80,\"cache_read_input_tokens\":25}}}\n\n"))
			_, _ = w.Write([]byte("event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":15}}\n\n"))
		case "/v1/images/generations":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"created":1,"data":[{"b64_json":"a"},{"b64_json":"b"}]}`))
		case "/v1/videos/generations":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"job-1","status":"queued"}`))
		case "/v1/videos/generations/job-1":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"job-1","status":"running"}`))
		default:
			w.WriteHeader(http.StatusInternalServerError)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
		}
	}))
	defer mainUpstream.Close()

	betaUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		betaSawAuth = r.Header.Get("Authorization")
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"b1","model":"qwen4-beta","usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	}))
	defer betaUpstream.Close()

	store, err := NewStore(t.TempDir(), 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	res := &stubResolver{
		order: []string{"main", "beta"},
		instances: map[string]InstanceTarget{
			"main": {Name: "main", UpstreamURL: mainUpstream.URL, BasaltKey: "real-main-secret", Online: true},
			"beta": {Name: "beta", UpstreamURL: betaUpstream.URL, BasaltKey: "real-beta-secret", Online: true},
		},
	}
	proxy := NewProxy(store, res)
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	kMain, rawMain, err := store.CreateKey(CreateKeyInput{Name: "Main Key", Instance: "main"})
	if err != nil {
		t.Fatalf("CreateKey main: %v", err)
	}
	_, rawBeta, err := store.CreateKey(CreateKeyInput{
		Name:                "Beta Restricted",
		Instance:            "beta",
		AllowedModels:       []string{"qwen*"},
		AllowedCapabilities: []string{"chat"},
	})
	if err != nil {
		t.Fatalf("CreateKey beta: %v", err)
	}

	// 1. Public /v1/health passes without auth and is not metered.
	resp, err := http.Get(srv.URL + "/v1/health")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/v1/health failed: %v %v", resp, err)
	}
	_ = resp.Body.Close()

	// 2. /v1/sys/* traversal & casing blocked with 403.
	for _, badPath := range []string{"/v1/sys/hw", "/v1/SYS/logs", "/v1//sys/hw", "/v1/models/../sys/hw"} {
		req, _ := http.NewRequest(http.MethodGet, srv.URL+badPath, nil)
		req.Header.Set("Authorization", "Bearer "+rawMain)
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("req %s: %v", badPath, err)
		}
		_ = r.Body.Close()
		if r.StatusCode != http.StatusForbidden {
			t.Fatalf("expected 403 for %s, got %d", badPath, r.StatusCode)
		}
	}

	// 3. OpenAI SSE stream on main key -> verifies stream_options injection, secret substitution, and token metering.
	doPost := func(path, key, body string) *http.Response {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		if key != "" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		_, _ = io.ReadAll(r.Body)
		_ = r.Body.Close()
		return r
	}

	r := doPost("/v1/chat/completions", rawMain, `{"model":"qwen4-main","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	if r.StatusCode != 200 {
		t.Fatalf("SSE status: %d", r.StatusCode)
	}
	mu.Lock()
	if mainSawAuth != "Bearer real-main-secret" {
		t.Fatalf("virtual key leaked or wrong upstream auth: %q", mainSawAuth)
	}
	if !mainSawStreamSO {
		t.Fatalf("expected stream_options.include_usage to be injected")
	}
	mu.Unlock()

	// 4. Non-streaming with missing usage -> usage_known=false, tokens=0.
	r = doPost("/v1/chat/completions", rawMain, `{"model":"no-usage-model","messages":[]}`)
	if r.StatusCode != 200 {
		t.Fatalf("no-usage status: %d", r.StatusCode)
	}

	// 5. Anthropic SSE metering.
	r = doPost("/v1/messages", rawMain, `{"model":"qwen4-anth","stream":true}`)
	if r.StatusCode != 200 {
		t.Fatalf("anthropic status: %d", r.StatusCode)
	}

	// 6. Image generation count = 2.
	r = doPost("/v1/images/generations", rawMain, `{"model":"chroma1-hd","prompt":"cat"}`)
	if r.StatusCode != 200 {
		t.Fatalf("image status: %d", r.StatusCode)
	}

	// 7. Video POST counted once, GET poll NOT counted.
	r = doPost("/v1/videos/generations", rawMain, `{"model":"wan2.2-hq","prompt":"ocean"}`)
	if r.StatusCode != 200 {
		t.Fatalf("video post status: %d", r.StatusCode)
	}
	pollReq, _ := http.NewRequest(http.MethodGet, srv.URL+"/v1/videos/generations/job-1", nil)
	pollReq.Header.Set("Authorization", "Bearer "+rawMain)
	pr, err := http.DefaultClient.Do(pollReq)
	if err != nil || pr.StatusCode != 200 {
		t.Fatalf("video poll failed: %v %v", pr, err)
	}
	_ = pr.Body.Close()

	// 8. Beta key routes to beta upstream with beta secret; forbidden model & capability rejected.
	r = doPost("/v1/chat/completions", rawBeta, `{"model":"qwen4-beta","messages":[]}`)
	if r.StatusCode != 200 {
		t.Fatalf("beta chat status: %d", r.StatusCode)
	}
	mu.Lock()
	if betaSawAuth != "Bearer real-beta-secret" {
		t.Fatalf("beta upstream auth mismatch: %q", betaSawAuth)
	}
	mu.Unlock()

	if r := doPost("/v1/chat/completions", rawBeta, `{"model":"forbidden-model"}`); r.StatusCode != 403 {
		t.Fatalf("expected 403 for forbidden model, got %d", r.StatusCode)
	}
	if r := doPost("/v1/images/generations", rawBeta, `{"model":"qwen-img"}`); r.StatusCode != 403 {
		t.Fatalf("expected 403 for forbidden capability, got %d", r.StatusCode)
	}

	// 9. Master BASALT_KEY backward compatibility.
	r = doPost("/v1/chat/completions", "real-main-secret", `{"model":"qwen4-main","messages":[]}`)
	if r.StatusCode != 200 {
		t.Fatalf("master key status: %d", r.StatusCode)
	}

	// 10. Verify aggregated metrics (briefly wait for the last handler goroutine to finish post-response RecordUsage).
	deadline := time.Now().Add(2 * time.Second)
	var ov OverviewStats
	for time.Now().Before(deadline) {
		ov = store.QueryOverview(StatsFilter{Range: "24h"})
		if ov.Totals.Requests >= 7 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	// Metered calls: SSE(1) + no-usage(1) + anthropic(1) + image(1) + video POST(1) + beta(1) + master(1) = 7
	if ov.Totals.Requests != 7 {
		t.Fatalf("expected 7 metered requests, got %d", ov.Totals.Requests)
	}
	// Tokens: SSE(52) + no-usage(0) + anthropic(80+15=95) + beta(15) + master(50) = 212
	if ov.Totals.TotalTokens != 212 {
		t.Fatalf("expected 212 total tokens, got %d", ov.Totals.TotalTokens)
	}
	// Media: image(2) + video(1) = 3
	if ov.Totals.MediaCount != 3 {
		t.Fatalf("expected 3 media count, got %d", ov.Totals.MediaCount)
	}
	// Check no-usage log entry has usage_known == false.
	noUsageLogs := store.QueryLogs(LogFilter{Model: "no-usage-model"})
	if len(noUsageLogs) != 1 || noUsageLogs[0].UsageKnown || noUsageLogs[0].TotalTokens != 0 {
		t.Fatalf("expected usage_known=false for no-usage-model, got %+v", noUsageLogs)
	}
	// Check main key filter.
	mainOv := store.QueryOverview(StatsFilter{Range: "24h", KeyID: kMain.ID})
	if mainOv.Totals.Requests != 5 {
		t.Fatalf("expected 5 requests for main virtual key, got %d", mainOv.Totals.Requests)
	}
}

func TestStoreLegacyInstanceKeyMigration(t *testing.T) {
	dir := t.TempDir()
	legacy := `{
  "version": 1,
  "keys": [{
    "id": "k_legacy",
    "name": "Legacy",
    "key_hash": "HASH_PLACEHOLDER",
    "prefix": "sk-g4-legacy",
    "instance": "main",
    "enabled": true,
    "created_at": "2026-01-01T00:00:00Z",
    "updated_at": "2026-01-01T00:00:00Z"
  }]
}`
	legacy = strings.ReplaceAll(legacy, "HASH_PLACEHOLDER", HashKey("sk-g4-legacysecret"))
	if err := os.WriteFile(filepath.Join(dir, "keys.json"), []byte(legacy), 0o600); err != nil {
		t.Fatalf("write legacy keys.json: %v", err)
	}
	st, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore legacy: %v", err)
	}
	k, stt := st.AuthenticateKey("sk-g4-legacysecret", time.Now().UTC())
	if stt != AuthOK || k.ID != "k_legacy" {
		t.Fatalf("legacy auth failed: %v %+v", stt, k)
	}
	if len(k.Instances) != 1 || k.Instances[0] != "main" || k.Instance != "" {
		t.Fatalf("legacy instance not migrated: %+v", k)
	}
	pub := st.ListPublicKeys(time.Now().UTC())
	if len(pub) != 1 || len(pub[0].Instances) != 1 || pub[0].Instances[0] != "main" {
		t.Fatalf("legacy public key mismatch: %+v", pub)
	}
}

func TestGatewayMultiInstanceDefaultAllAndReachableRouting(t *testing.T) {
	var mu sync.Mutex
	var betaSawAuth, betaSawPath string
	betaUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		betaSawAuth = r.Header.Get("Authorization")
		betaSawPath = r.URL.Path
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"beta-model"}]}`))
	}))
	defer betaUpstream.Close()

	store, err := NewStore(t.TempDir(), 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	res := &stubResolver{
		order: []string{"main", "beta"},
		instances: map[string]InstanceTarget{
			// Main tunnel is down (connection refused); beta is alive.
			"main": {Name: "main", UpstreamURL: "http://127.0.0.1:1", BasaltKey: "shared-master-key", Online: true},
			"beta": {Name: "beta", UpstreamURL: betaUpstream.URL, BasaltKey: "shared-master-key", Online: false},
		},
	}
	proxy := NewProxy(store, res)
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	// 1. Default key binds all instances and routes to the reachable one.
	kAll, rawAll, err := store.CreateKey(CreateKeyInput{Name: "All Instances"})
	if err != nil {
		t.Fatalf("CreateKey all: %v", err)
	}
	if len(kAll.Instances) != 0 {
		t.Fatalf("expected empty instances (all), got %v", kAll.Instances)
	}
	doGet := func(key, instanceHint string) *http.Response {
		req, _ := http.NewRequest(http.MethodGet, srv.URL+"/v1/models", nil)
		if key != "" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
		if instanceHint != "" {
			req.Header.Set("X-G4-Instance", instanceHint)
		}
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("GET /v1/models: %v", err)
		}
		_, _ = io.ReadAll(r.Body)
		_ = r.Body.Close()
		return r
	}
	if r := doGet(rawAll, ""); r.StatusCode != 200 {
		t.Fatalf("default-all key should route to reachable beta, got %d", r.StatusCode)
	}
	mu.Lock()
	if betaSawAuth != "Bearer shared-master-key" || betaSawPath != "/v1/models" {
		t.Fatalf("unexpected beta upstream request: auth=%q path=%q", betaSawAuth, betaSawPath)
	}
	mu.Unlock()

	// 2. Shared duplicate master BASALT_KEY also skips the dead main tunnel.
	if r := doGet("shared-master-key", ""); r.StatusCode != 200 {
		t.Fatalf("duplicate master key should route to reachable beta, got %d", r.StatusCode)
	}

	// 3. Multi-select key: allowed instances can be explicitly chosen; disallowed rejected.
	kMulti, rawMulti, err := store.CreateKey(CreateKeyInput{Name: "Multi", Instances: []string{"main", "beta"}})
	if err != nil {
		t.Fatalf("CreateKey multi: %v", err)
	}
	if len(kMulti.Instances) != 2 {
		t.Fatalf("expected 2 bound instances, got %v", kMulti.Instances)
	}
	if r := doGet(rawMulti, "beta"); r.StatusCode != 200 {
		t.Fatalf("explicit allowed instance beta failed: %d", r.StatusCode)
	}
	if r := doGet(rawMulti, "gamma"); r.StatusCode != 403 {
		t.Fatalf("expected 403 for disallowed instance hint, got %d", r.StatusCode)
	}
	// Explicitly selecting the dead main tunnel returns 502 (no silent reroute when pinned).
	if r := doGet(rawMulti, "main"); r.StatusCode != 502 {
		t.Fatalf("expected 502 for pinned dead main instance, got %d", r.StatusCode)
	}

	// 4. Single-select key remains pinned to its one instance.
	_, rawSingle, err := store.CreateKey(CreateKeyInput{Name: "Single", Instances: []string{"beta"}})
	if err != nil {
		t.Fatalf("CreateKey single: %v", err)
	}
	if r := doGet(rawSingle, ""); r.StatusCode != 200 {
		t.Fatalf("single-bound beta key failed: %d", r.StatusCode)
	}
	if r := doGet(rawSingle, "main"); r.StatusCode != 403 {
		t.Fatalf("single-bound key should reject main hint, got %d", r.StatusCode)
	}

	// 5. Persistence round-trip keeps multi-instance binding (and empty means all).
	reloaded, err := NewStore(store.Dir(), 30)
	if err != nil {
		t.Fatalf("reload store: %v", err)
	}
	pub := reloaded.ListPublicKeys(time.Now().UTC())
	byName := map[string]PublicAPIKey{}
	for _, k := range pub {
		byName[k.Name] = k
	}
	if len(byName["All Instances"].Instances) != 0 {
		t.Fatalf("all-instance key lost default-all after reload: %v", byName["All Instances"].Instances)
	}
	if got := byName["Multi"].Instances; len(got) != 2 || got[0] != "main" || got[1] != "beta" {
		t.Fatalf("multi binding lost after reload: %v", got)
	}
}

func TestPanelAuthTGInitDataWebLoginAndAPI(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	const botToken = "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11"
	auth, err := NewPanelAuth(PanelAuthConfig{
		StoreDir:      dir,
		TGBotToken:    botToken,
		AllowedUsers:  map[int64]bool{42: true},
		PanelAdminKey: "super-panel-secret",
		BotAPIKey:     "old-bot-api-key",
	})
	if err != nil {
		t.Fatalf("NewPanelAuth: %v", err)
	}
	res := &stubResolver{
		order: []string{"main"},
		instances: map[string]InstanceTarget{
			"main": {Name: "main", UpstreamURL: "http://127.0.0.1:18090", BasaltKey: "k", Online: true},
		},
	}
	panel := NewPanelHandler(store, res, auth)
	srv := httptest.NewServer(panel)
	defer srv.Close()

	// 1. /panel redirects to /panel/, /panel/ returns HTML with strict CSP.
	clientNoRedirect := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	r, err := clientNoRedirect.Get(srv.URL + "/panel")
	if err != nil || r.StatusCode != http.StatusFound {
		t.Fatalf("expected 302 for /panel, got %v %v", r, err)
	}
	_ = r.Body.Close()

	r, err = http.Get(srv.URL + "/panel/")
	if err != nil || r.StatusCode != 200 {
		t.Fatalf("GET /panel/ failed: %v %v", r, err)
	}
	csp := r.Header.Get("Content-Security-Policy")
	_ = r.Body.Close()
	if !strings.Contains(csp, "script-src 'self' https://telegram.org") || strings.Contains(csp, "'unsafe-inline'") {
		t.Fatalf("unexpected CSP: %q", csp)
	}

	// 2. PANEL_ADMIN_KEY takes precedence over BOT_API_KEY.
	postJSON := func(path, token string, body any, csrf bool) *http.Response {
		b, _ := json.Marshal(body)
		req, _ := http.NewRequest(http.MethodPost, srv.URL+path, bytes.NewReader(b))
		req.Header.Set("Content-Type", "application/json")
		if csrf {
			req.Header.Set("X-Panel-CSRF", "1")
		}
		if token != "" {
			req.Header.Set("X-Panel-Token", token)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		return resp
	}

	if resp := postJSON("/panel/api/auth/login", "", map[string]string{"key": "old-bot-api-key"}, true); resp.StatusCode != 401 {
		t.Fatalf("expected 401 for fallback BOT_API_KEY when PANEL_ADMIN_KEY is set, got %d", resp.StatusCode)
	}
	// Missing CSRF header rejected.
	if resp := postJSON("/panel/api/auth/login", "", map[string]string{"key": "super-panel-secret"}, false); resp.StatusCode != 403 {
		t.Fatalf("expected 403 without CSRF header, got %d", resp.StatusCode)
	}
	loginResp := postJSON("/panel/api/auth/login", "", map[string]string{"key": "super-panel-secret"}, true)
	if loginResp.StatusCode != 200 {
		t.Fatalf("web login failed: %d", loginResp.StatusCode)
	}
	var loginData struct {
		OK    bool   `json:"ok"`
		Token string `json:"token"`
	}
	_ = json.NewDecoder(loginResp.Body).Decode(&loginData)
	_ = loginResp.Body.Close()
	if !loginData.OK || loginData.Token == "" {
		t.Fatalf("missing session token: %+v", loginData)
	}

	// 3. Create key via Panel API, list, delete, then logout & verify token revoked.
	// Unknown instance is rejected.
	if bad := postJSON("/panel/api/keys", loginData.Token, map[string]any{"name": "Bad", "instances": []string{"ghost"}}, true); bad.StatusCode != 400 {
		_ = bad.Body.Close()
		t.Fatalf("expected 400 for unknown instance, got %d", bad.StatusCode)
	} else {
		_ = bad.Body.Close()
	}
	// Default (no instances) binds all instances.
	allResp := postJSON("/panel/api/keys", loginData.Token, map[string]any{"name": "All Key"}, true)
	if allResp.StatusCode != 201 {
		t.Fatalf("create all key status: %d", allResp.StatusCode)
	}
	var allCreated struct {
		Instances []string `json:"instances"`
	}
	_ = json.NewDecoder(allResp.Body).Decode(&allCreated)
	_ = allResp.Body.Close()
	if len(allCreated.Instances) != 0 {
		t.Fatalf("expected default-all key, got instances=%v", allCreated.Instances)
	}
	cr := postJSON("/panel/api/keys", loginData.Token, map[string]any{"name": "Panel Key", "instance": "main"}, true)
	if cr.StatusCode != 201 {
		t.Fatalf("create key status: %d", cr.StatusCode)
	}
	var created struct {
		ID  string `json:"id"`
		Key string `json:"key"`
	}
	_ = json.NewDecoder(cr.Body).Decode(&created)
	_ = cr.Body.Close()
	if created.ID == "" || !strings.HasPrefix(created.Key, "sk-g4-") {
		t.Fatalf("unexpected created key: %+v", created)
	}

	// Logout revokes token.
	lo := postJSON("/panel/api/auth/logout", loginData.Token, map[string]any{}, true)
	_ = lo.Body.Close()
	reqKeys, _ := http.NewRequest(http.MethodGet, srv.URL+"/panel/api/keys", nil)
	reqKeys.Header.Set("X-Panel-Token", loginData.Token)
	afterLogout, _ := http.DefaultClient.Do(reqKeys)
	_ = afterLogout.Body.Close()
	if afterLogout.StatusCode != 401 {
		t.Fatalf("expected 401 after logout, got %d", afterLogout.StatusCode)
	}

	// 4. Telegram Mini App initData verification + anti-replay + disallowed user + expired.
	validInit := buildSignedTGInitData(botToken, TGUser{ID: 42, Username: "alice"}, time.Now().UTC())
	tgResp := postJSON("/panel/api/auth/tg", "", map[string]string{"init_data": validInit}, true)
	if tgResp.StatusCode != 200 {
		t.Fatalf("expected 200 for valid TG initData, got %d", tgResp.StatusCode)
	}
	_ = tgResp.Body.Close()

	// Replay same initData -> must fail with 401.
	replayResp := postJSON("/panel/api/auth/tg", "", map[string]string{"init_data": validInit}, true)
	_ = replayResp.Body.Close()
	if replayResp.StatusCode != 401 {
		t.Fatalf("expected 401 on replayed TG initData, got %d", replayResp.StatusCode)
	}

	// Disallowed TG user -> 401.
	otherInit := buildSignedTGInitData(botToken, TGUser{ID: 999, Username: "eve"}, time.Now().UTC())
	otherResp := postJSON("/panel/api/auth/tg", "", map[string]string{"init_data": otherInit}, true)
	_ = otherResp.Body.Close()
	if otherResp.StatusCode != 401 {
		t.Fatalf("expected 401 for non-whitelisted TG user, got %d", otherResp.StatusCode)
	}

	// Expired initData (>15m old) -> 401.
	oldInit := buildSignedTGInitData(botToken, TGUser{ID: 42, Username: "alice"}, time.Now().UTC().Add(-20*time.Minute))
	oldResp := postJSON("/panel/api/auth/tg", "", map[string]string{"init_data": oldInit}, true)
	_ = oldResp.Body.Close()
	if oldResp.StatusCode != 401 {
		t.Fatalf("expected 401 for expired TG initData, got %d", oldResp.StatusCode)
	}
}
