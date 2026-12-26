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

func TestFeedSSEOversizedLineAcrossThreeChunks(t *testing.T) {
	// Case 1: Single oversized SSE line spanning 3 chunks:
	// chunk1 (100KiB) + chunk2 (200KiB, exceeds 256KiB cap) + chunk3 (tail + '\n' + valid SSE line).
	// Without sseOverflow, chunk1 + chunk3 would splice into valid JSON with bogus model/usage.
	rec := httptest.NewRecorder()
	mw := newMeteringResponseWriter(rec, true, CatChat)
	mw.Header().Set("Content-Type", "text/event-stream")
	mw.WriteHeader(http.StatusOK)

	chunk1 := append([]byte(`data: {"model":"bad-spliced","pad":"`), bytes.Repeat([]byte("A"), 100<<10)...)
	chunk2 := bytes.Repeat([]byte("B"), 200<<10)
	chunk3 := append(
		[]byte(`","usage":{"prompt_tokens":9999,"completion_tokens":9999,"total_tokens":19998}}`+"\n"),
		[]byte(`data: {"model":"good-model","usage":{"prompt_tokens":33,"completion_tokens":17,"total_tokens":50}}`+"\n")...,
	)

	if _, err := mw.Write(chunk1); err != nil {
		t.Fatalf("write chunk1: %v", err)
	}
	if _, err := mw.Write(chunk2); err != nil {
		t.Fatalf("write chunk2: %v", err)
	}
	if _, err := mw.Write(chunk3); err != nil {
		t.Fatalf("write chunk3: %v", err)
	}
	mw.finalize()

	if mw.model != "good-model" {
		t.Fatalf("expected model good-model (no cross-chunk splice), got %q", mw.model)
	}
	if !mw.usageKnown || mw.promptTokens != 33 || mw.completionTokens != 17 || mw.totalTokens != 50 {
		t.Fatalf("unexpected usage after oversized line: known=%v prompt=%d comp=%d total=%d",
			mw.usageKnown, mw.promptTokens, mw.completionTokens, mw.totalTokens)
	}

	// Case 2: Oversized line in a single chunk followed by a valid line.
	rec2 := httptest.NewRecorder()
	mw2 := newMeteringResponseWriter(rec2, true, CatChat)
	mw2.Header().Set("Content-Type", "text/event-stream")
	mw2.WriteHeader(http.StatusOK)
	singleBig := append([]byte(`data: {"model":"too-big","pad":"`), bytes.Repeat([]byte("X"), 300<<10)...)
	singleBig = append(singleBig, []byte(`"}`+"\n"+`data: {"model":"after-big","usage":{"prompt_tokens":7,"completion_tokens":8,"total_tokens":15}}`+"\n")...)
	_, _ = mw2.Write(singleBig)
	mw2.finalize()
	if mw2.model != "after-big" || mw2.totalTokens != 15 {
		t.Fatalf("single-chunk oversized line corrupted next line: model=%q total=%d", mw2.model, mw2.totalTokens)
	}

	// Case 3: Oversized line with no trailing newline before EOF must be discarded on finalize.
	rec3 := httptest.NewRecorder()
	mw3 := newMeteringResponseWriter(rec3, true, CatChat)
	mw3.Header().Set("Content-Type", "text/event-stream")
	mw3.WriteHeader(http.StatusOK)
	_, _ = mw3.Write(chunk1)
	_, _ = mw3.Write(chunk2)
	_, _ = mw3.Write([]byte(`","usage":{"prompt_tokens":123,"completion_tokens":456,"total_tokens":579}}`))
	mw3.finalize()
	if mw3.usageKnown || mw3.model != "" {
		t.Fatalf("expected EOF oversized line to be discarded, got model=%q usageKnown=%v", mw3.model, mw3.usageKnown)
	}
}

func TestInspectRequestBodyInjectsStreamOptionsPreservesAllFields(t *testing.T) {
	// 1. Streaming /v1/chat/completions without stream_options injects include_usage=true while preserving all other fields verbatim.
	orig := `{
  "model": "  qwen4-35b ",
  "stream": true,
  "temperature": 0.75,
  "max_tokens": 4096,
  "seed": 9007199254740991,
  "stop": null,
  "messages": [
    {"role": "system", "content": "你是资深助手 🚀"},
    {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
  ],
  "tools": [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
  ]
}`
	req := httptest.NewRequest(http.MethodPost, "http://example.com/v1/chat/completions", strings.NewReader(orig))
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	meta, body := inspectRequestBody(req, "/v1/chat/completions", true)
	outBytes, err := io.ReadAll(body)
	_ = body.Close()
	if err != nil {
		t.Fatalf("read inspected body: %v", err)
	}
	if meta.model != "qwen4-35b" || !meta.stream {
		t.Fatalf("unexpected meta: %+v", meta)
	}
	if req.ContentLength != int64(len(outBytes)) || meta.bytesRead() != int64(len(outBytes)) {
		t.Fatalf("content length mismatch: req=%d meta=%d actual=%d", req.ContentLength, meta.bytesRead(), len(outBytes))
	}

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(outBytes, &parsed); err != nil {
		t.Fatalf("patched JSON invalid: %v", err)
	}
	var so map[string]bool
	if err := json.Unmarshal(parsed["stream_options"], &so); err != nil || !so["include_usage"] {
		t.Fatalf("expected stream_options.include_usage=true, got %s", string(parsed["stream_options"]))
	}
	// Verify all original fields remain intact and exact.
	var origMap map[string]json.RawMessage
	if err := json.Unmarshal([]byte(orig), &origMap); err != nil {
		t.Fatalf("unmarshal orig: %v", err)
	}
	for k, wantRaw := range origMap {
		gotRaw, ok := parsed[k]
		if !ok {
			t.Fatalf("missing preserved field %q", k)
		}
		var wantComp, gotComp bytes.Buffer
		_ = json.Compact(&wantComp, wantRaw)
		_ = json.Compact(&gotComp, gotRaw)
		if wantComp.String() != gotComp.String() {
			t.Fatalf("field %q altered:\nwant: %s\ngot:  %s", k, wantComp.String(), gotComp.String())
		}
	}

	// 2. Existing stream_options is NOT overwritten.
	withSO := `{"model":"qwen4","stream":true,"stream_options":{"include_usage":false},"messages":[]}`
	req2 := httptest.NewRequest(http.MethodPost, "http://example.com/v1/chat/completions", strings.NewReader(withSO))
	req2.Header.Set("Content-Type", "application/json")
	_, body2 := inspectRequestBody(req2, "/v1/chat/completions", true)
	out2, _ := io.ReadAll(body2)
	_ = body2.Close()
	if string(out2) != withSO {
		t.Fatalf("existing stream_options should stay untouched, got %s", string(out2))
	}

	// 3. Non-streaming chat/completions does not inject stream_options.
	nonStream := `{"model":"qwen4","stream":false,"messages":[]}`
	req3 := httptest.NewRequest(http.MethodPost, "http://example.com/v1/chat/completions", strings.NewReader(nonStream))
	req3.Header.Set("Content-Type", "application/json")
	meta3, body3 := inspectRequestBody(req3, "/v1/chat/completions", true)
	out3, _ := io.ReadAll(body3)
	_ = body3.Close()
	if meta3.stream || string(out3) != nonStream {
		t.Fatalf("non-stream request unexpectedly modified: stream=%v body=%s", meta3.stream, string(out3))
	}

	// 4. Payload exceeding 2 MiB is streamed intact without truncation.
	bigPayload := `{"model":"big","stream":true,"blob":"` + strings.Repeat("Z", maxJSONInspectBytes+1024) + `"}`
	req4 := httptest.NewRequest(http.MethodPost, "http://example.com/v1/chat/completions", strings.NewReader(bigPayload))
	req4.Header.Set("Content-Type", "application/json")
	req4.ContentLength = -1 // simulate chunked transfer exceeding cap
	_, body4 := inspectRequestBody(req4, "/v1/chat/completions", true)
	out4, _ := io.ReadAll(body4)
	_ = body4.Close()
	if len(out4) != len(bigPayload) || string(out4) != bigPayload {
		t.Fatalf("oversized JSON payload corrupted: got len=%d want len=%d", len(out4), len(bigPayload))
	}
}

func TestProxyHealthMultiInstanceReachableRouting(t *testing.T) {
	betaHealth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true,"instance":"beta"}`))
	}))
	defer betaHealth.Close()

	store, err := NewStore(t.TempDir(), 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	// Main is offline; beta is online. /v1/health should succeed via pickReachableTarget.
	res := &stubResolver{
		order: []string{"main", "beta"},
		instances: map[string]InstanceTarget{
			"main": {Name: "main", UpstreamURL: "http://127.0.0.1:1", BasaltKey: "k1"},
			"beta": {Name: "beta", UpstreamURL: betaHealth.URL, BasaltKey: "k2"},
		},
	}
	proxy := NewProxy(store, res)
	srv := httptest.NewServer(proxy)
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/v1/health")
	if err != nil {
		t.Fatalf("GET /v1/health: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"beta"`) {
		t.Fatalf("expected /v1/health to route to reachable beta, got status=%d body=%s", resp.StatusCode, string(body))
	}

	// Verify health cache invalidation on live upstream failure:
	// Start with main online, warm cache, shut main down, next request fails & invalidates cache,
	// and subsequent request routes immediately to beta.
	mainHealth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true,"instance":"main"}`))
	}))
	res2 := &stubResolver{
		order: []string{"main", "beta"},
		instances: map[string]InstanceTarget{
			"main": {Name: "main", UpstreamURL: mainHealth.URL, BasaltKey: "k1"},
			"beta": {Name: "beta", UpstreamURL: betaHealth.URL, BasaltKey: "k2"},
		},
	}
	proxy2 := NewProxy(store, res2)
	srv2 := httptest.NewServer(proxy2)
	defer srv2.Close()

	r1, err := http.Get(srv2.URL + "/v1/health")
	if err != nil {
		t.Fatalf("r1: %v", err)
	}
	b1, _ := io.ReadAll(r1.Body)
	_ = r1.Body.Close()
	if r1.StatusCode != http.StatusOK || !strings.Contains(string(b1), `"main"`) {
		t.Fatalf("expected main when online, got %d %s", r1.StatusCode, string(b1))
	}

	// Take main down while its health cache entry is still fresh (<2s).
	mainHealth.Close()

	// Next request hits cached main -> proxy ErrorHandler returns 502 and invalidates main's health cache.
	r2, err := http.Get(srv2.URL + "/v1/health")
	if err != nil {
		t.Fatalf("r2: %v", err)
	}
	_ = r2.Body.Close()
	if r2.StatusCode != http.StatusBadGateway {
		t.Fatalf("expected 502 when cached main just died, got %d", r2.StatusCode)
	}

	// Immediately afterward, main's cache was invalidated so routing fails over to beta without waiting 2s.
	r3, err := http.Get(srv2.URL + "/v1/health")
	if err != nil {
		t.Fatalf("r3: %v", err)
	}
	b3, _ := io.ReadAll(r3.Body)
	_ = r3.Body.Close()
	if r3.StatusCode != http.StatusOK || !strings.Contains(string(b3), `"beta"`) {
		t.Fatalf("expected immediate failover to beta after health cache invalidation, got %d %s", r3.StatusCode, string(b3))
	}
}

// referenceOverview computes overview directly by scanning a slice of events to verify rollup accuracy.
func referenceOverview(events []UsageEvent, keys map[string]*APIKey, f StatsFilter) OverviewStats {
	now := f.Now.UTC()
	rng := strings.ToLower(strings.TrimSpace(f.Range))
	if rng == "" {
		rng = "24h"
	}
	var since time.Time
	hourly := false
	switch rng {
	case "24h":
		since = now.Add(-24 * time.Hour)
		hourly = true
	case "7d":
		since = now.AddDate(0, 0, -7)
	case "30d":
		since = now.AddDate(0, 0, -30)
	case "all":
		since = time.Time{}
	}

	var totals OverviewTotals
	totals.TotalKeys = len(keys)
	for _, k := range keys {
		if k.Enabled && (k.ExpiresAt == nil || !now.After(*k.ExpiresAt)) {
			totals.ActiveKeys++
		}
	}

	bucketIdx := make(map[string]int)
	var series []TimeBucket
	if hourly {
		startHour := now.Truncate(time.Hour).Add(-23 * time.Hour)
		for i := 0; i < 24; i++ {
			t := startHour.Add(time.Duration(i) * time.Hour)
			bucketIdx[t.Format("2006-01-02T15")] = len(series)
			series = append(series, TimeBucket{Label: t.Format("15:00"), Start: t.Format(time.RFC3339)})
		}
	} else if rng == "7d" || rng == "30d" {
		days := 7
		if rng == "30d" {
			days = 30
		}
		startDay := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.UTC).AddDate(0, 0, -(days - 1))
		for i := 0; i < days; i++ {
			t := startDay.AddDate(0, 0, i)
			bucketIdx[t.Format("2006-01-02")] = len(series)
			series = append(series, TimeBucket{Label: t.Format("01-02"), Start: t.Format(time.RFC3339)})
		}
	}

	byModel := make(map[string]*AggregateRow)
	byCategory := make(map[string]*AggregateRow)
	byInstance := make(map[string]*AggregateRow)
	byKey := make(map[string]*AggregateRow)
	var totalLatency int64

	for _, ev := range events {
		if !since.IsZero() && ev.Timestamp.Before(since) {
			continue
		}
		if f.Instance != "" && ev.Instance != f.Instance {
			continue
		}
		if f.KeyID != "" && ev.KeyID != f.KeyID {
			continue
		}
		if f.Category != "" && ev.Category != f.Category {
			continue
		}
		if f.Model != "" && !strings.EqualFold(ev.Model, f.Model) {
			continue
		}
		var errs int64
		if ev.StatusCode >= 400 || ev.StatusCode == 0 {
			errs = 1
		}
		rm := rollupMetrics{
			Requests:         1,
			Errors:           errs,
			PromptTokens:     ev.PromptTokens,
			CompletionTokens: ev.CompletionTokens,
			CachedTokens:     ev.CachedTokens,
			TotalTokens:      ev.TotalTokens,
			MediaCount:       int64(ev.MediaCount),
			ReqBytes:         ev.ReqBytes,
			RespBytes:        ev.RespBytes,
			TotalLatencyMs:   ev.DurationMs,
		}
		totals.Requests++
		totals.Errors += errs
		totals.PromptTokens += ev.PromptTokens
		totals.CompletionTokens += ev.CompletionTokens
		totals.CachedTokens += ev.CachedTokens
		totals.TotalTokens += ev.TotalTokens
		totals.MediaCount += int64(ev.MediaCount)
		totals.ReqBytes += ev.ReqBytes
		totals.RespBytes += ev.RespBytes
		totalLatency += ev.DurationMs

		bKey := ev.Timestamp.UTC().Format("2006-01-02")
		if hourly {
			bKey = ev.Timestamp.UTC().Format("2006-01-02T15")
		}
		if idx, ok := bucketIdx[bKey]; ok {
			series[idx].Requests++
			series[idx].Errors += errs
			series[idx].TotalTokens += ev.TotalTokens
			series[idx].MediaCount += int64(ev.MediaCount)
		} else if rng == "all" {
			t := time.Date(ev.Timestamp.UTC().Year(), ev.Timestamp.UTC().Month(), ev.Timestamp.UTC().Day(), 0, 0, 0, 0, time.UTC)
			bucketIdx[bKey] = len(series)
			series = append(series, TimeBucket{
				Label: t.Format("01-02"), Start: t.Format(time.RFC3339),
				Requests: 1, Errors: errs, TotalTokens: ev.TotalTokens, MediaCount: int64(ev.MediaCount),
			})
		}

		modelName := ev.Model
		if modelName == "" {
			modelName = "(未指定)"
		}
		addAggMetrics(byModel, modelName, "", ev.Category, rm)
		catName := ev.Category
		if catName == "" {
			catName = CatOther
		}
		addAggMetrics(byCategory, catName, "", catName, rm)
		instName := ev.Instance
		if instName == "" {
			instName = "main"
		}
		addAggMetrics(byInstance, instName, "", "", rm)
		keyLabel := ev.KeyName
		if k, ok := keys[ev.KeyID]; ok && k.Name != "" {
			keyLabel = k.Name
		}
		if keyLabel == "" {
			keyLabel = ev.KeyID
		}
		addAggMetrics(byKey, ev.KeyID, keyLabel, "", rm)
	}
	if totals.Requests > 0 {
		totals.SuccessRate = float64(totals.Requests-totals.Errors) * 100.0 / float64(totals.Requests)
		totals.AvgLatencyMs = totalLatency / totals.Requests
	}
	if rng == "all" {
		sort.Slice(series, func(i, j int) bool { return series[i].Start < series[j].Start })
	}
	if series == nil {
		series = []TimeBucket{}
	}
	return OverviewStats{
		Range:      rng,
		Totals:     totals,
		Series:     series,
		ByModel:    finalizeAgg(byModel),
		ByCategory: finalizeAgg(byCategory),
		ByInstance: finalizeAgg(byInstance),
		ByKey:      finalizeAgg(byKey),
	}
}

func TestStoreRollupMatchesOverviewAndPrune(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	k1, _, err := store.CreateKey(CreateKeyInput{Name: "Key One"})
	if err != nil {
		t.Fatalf("CreateKey 1: %v", err)
	}
	k2, _, err := store.CreateKey(CreateKeyInput{Name: "Key Two", Instances: []string{"beta"}})
	if err != nil {
		t.Fatalf("CreateKey 2: %v", err)
	}

	// Non-whole-hour "now" to exercise mid-hour boundary precision for 24h / 7d / 30d.
	now := time.Date(2026, 6, 15, 14, 35, 0, 0, time.UTC)
	events := []UsageEvent{
		// Older than 30d retention (will be removed by PruneOldFiles(now)).
		{Timestamp: now.AddDate(0, 0, -45), KeyID: k1.ID, KeyName: k1.Name, Instance: "main", Category: CatChat, Model: "qwen4", StatusCode: 200, DurationMs: 500, PromptTokens: 1000, CompletionTokens: 500, TotalTokens: 1500},
		// 20 days ago (in 30d & all).
		{Timestamp: now.AddDate(0, 0, -20), KeyID: k2.ID, KeyName: k2.Name, Instance: "beta", Category: CatImage, Model: "chroma1", StatusCode: 200, DurationMs: 1200, MediaCount: 2, ReqBytes: 400, RespBytes: 8000},
		// 5 days ago (in 7d, 30d & all), error event.
		{Timestamp: now.AddDate(0, 0, -5), KeyID: k1.ID, KeyName: k1.Name, Instance: "main", Category: CatChat, Model: "qwen4", StatusCode: 502, DurationMs: 200, ReqBytes: 120, RespBytes: 80},
		// Boundary hour for 24h: 10 minutes BEFORE since (excluded from 24h, included in 7d/30d/all).
		{Timestamp: now.Add(-24*time.Hour - 10*time.Minute), KeyID: k1.ID, KeyName: k1.Name, Instance: "main", Category: CatChat, Model: "qwen4", StatusCode: 200, DurationMs: 300, PromptTokens: 40, CompletionTokens: 10, TotalTokens: 50},
		// Boundary hour for 24h: 10 minutes AFTER since (included in 24h totals/by_*, outside 24-bar series).
		{Timestamp: now.Add(-24*time.Hour + 10*time.Minute), KeyID: k1.ID, KeyName: k1.Name, Instance: "main", Category: CatChat, Model: "qwen4", StatusCode: 200, DurationMs: 400, PromptTokens: 60, CompletionTokens: 20, TotalTokens: 80},
		// 3 hours ago on master:main.
		{Timestamp: now.Add(-3 * time.Hour), KeyID: "master:main", KeyName: "主密钥 (main)", Instance: "main", Category: CatRAG, Model: "qwen3-embed", StatusCode: 200, DurationMs: 50, PromptTokens: 200, TotalTokens: 200},
		// Current hour on beta.
		{Timestamp: now.Add(-5 * time.Minute), KeyID: k2.ID, KeyName: k2.Name, Instance: "beta", Category: CatVideo, Model: "wan2.2-hq", StatusCode: 200, DurationMs: 3000, MediaCount: 1, PromptTokens: 10, CompletionTokens: 5, CachedTokens: 3, TotalTokens: 15},
	}
	for _, ev := range events {
		store.RecordUsage(ev)
	}

	store.mu.RLock()
	keysCopy := make(map[string]*APIKey, len(store.keys))
	for id, k := range store.keys {
		keysCopy[id] = cloneKey(k)
	}
	store.mu.RUnlock()

	filters := []StatsFilter{
		{Range: "24h", Now: now},
		{Range: "7d", Now: now},
		{Range: "30d", Now: now},
		{Range: "all", Now: now},
		{Range: "24h", Instance: "main", Now: now},
		{Range: "30d", KeyID: k2.ID, Now: now},
		{Range: "all", Model: "QWEN4", Now: now},
		{Range: "all", Category: CatChat, Now: now},
	}
	for _, flt := range filters {
		got := store.QueryOverview(flt)
		want := referenceOverview(events, keysCopy, flt)
		gotJSON, _ := json.Marshal(got)
		wantJSON, _ := json.Marshal(want)
		if string(gotJSON) != string(wantJSON) {
			t.Fatalf("overview mismatch for filter %+v:\ngot:  %s\nwant: %s", flt, string(gotJSON), string(wantJSON))
		}
	}

	// Verify ListPublicKeys matches incremental keyTotals.
	pub := store.ListPublicKeys(now)
	byID := map[string]PublicAPIKey{}
	for _, p := range pub {
		byID[p.ID] = p
	}
	if byID[k1.ID].Stats.Requests != 4 || byID[k1.ID].Stats.Errors != 1 || byID[k1.ID].Stats.TotalTokens != 1630 {
		t.Fatalf("unexpected k1 keyTotals before prune: %+v", byID[k1.ID].Stats)
	}
	if byID[k2.ID].Stats.Requests != 2 || byID[k2.ID].Stats.MediaCount != 3 || byID[k2.ID].Stats.TotalTokens != 15 {
		t.Fatalf("unexpected k2 keyTotals before prune: %+v", byID[k2.ID].Stats)
	}

	// Prune expired events (>30d before now) and verify both QueryOverview and keyTotals drop the 45-day-old event.
	store.PruneOldFiles(now)
	ovAfterPrune := store.QueryOverview(StatsFilter{Range: "all", Now: now})
	wantAfterPrune := referenceOverview(events[1:], keysCopy, StatsFilter{Range: "all", Now: now})
	gotP, _ := json.Marshal(ovAfterPrune)
	wantP, _ := json.Marshal(wantAfterPrune)
	if string(gotP) != string(wantP) {
		t.Fatalf("overview mismatch after prune:\ngot:  %s\nwant: %s", string(gotP), string(wantP))
	}
	pubAfter := store.ListPublicKeys(now)
	for _, p := range pubAfter {
		if p.ID == k1.ID {
			if p.Stats.Requests != 3 || p.Stats.TotalTokens != 130 {
				t.Fatalf("expected k1 stats to exclude pruned 45d event, got %+v", p.Stats)
			}
		}
	}

	// Verify bounded s.events cap prevents unbounded memory growth while hourlyRollup keeps 100% totals.
	cappedStore, err := NewStore(t.TempDir(), 90)
	if err != nil {
		t.Fatalf("NewStore capped: %v", err)
	}
	defer func() { _ = cappedStore.Close() }()
	cappedStore.maxEvents = 20
	ck, _, err := cappedStore.CreateKey(CreateKeyInput{Name: "Capped Key"})
	if err != nil {
		t.Fatalf("CreateKey capped: %v", err)
	}
	for i := 0; i < 65; i++ {
		cappedStore.RecordUsage(UsageEvent{
			Timestamp:   now.Add(-time.Duration(65-i) * time.Hour),
			KeyID:       ck.ID,
			KeyName:     ck.Name,
			Instance:    "main",
			Category:    CatChat,
			Model:       "qwen4",
			StatusCode:  200,
			TotalTokens: 10,
		})
	}
	cappedStore.mu.RLock()
	retainedLen := len(cappedStore.events)
	cappedStore.mu.RUnlock()
	if retainedLen > 40 {
		t.Fatalf("expected s.events to be trimmed near maxEvents=20, got %d", retainedLen)
	}
	cappedOv := cappedStore.QueryOverview(StatsFilter{Range: "all", Now: now})
	if cappedOv.Totals.Requests != 65 || cappedOv.Totals.TotalTokens != 650 {
		t.Fatalf("rollup lost counts after s.events trim: %+v", cappedOv.Totals)
	}
	cappedPub := cappedStore.ListPublicKeys(now)
	if len(cappedPub) != 1 || cappedPub[0].Stats.Requests != 65 || cappedPub[0].Stats.TotalTokens != 650 {
		t.Fatalf("keyTotals lost counts after s.events trim: %+v", cappedPub)
	}
}

func TestStoreAuditLogRotation(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()
	store.auditMaxBytes = 400

	for i := 0; i < 20; i++ {
		store.RecordAudit("web:admin", "key.update", fmt.Sprintf("k_%02d", i), "detail="+strings.Repeat("x", 40))
	}

	curPath := filepath.Join(dir, "audit.jsonl")
	rotPath := filepath.Join(dir, "audit.jsonl.1")
	curBytes, err := os.ReadFile(curPath)
	if err != nil {
		t.Fatalf("read audit.jsonl: %v", err)
	}
	rotBytes, err := os.ReadFile(rotPath)
	if err != nil {
		t.Fatalf("expected rotated audit.jsonl.1 to exist: %v", err)
	}
	if int64(len(curBytes)) > store.auditMaxBytes {
		t.Fatalf("audit.jsonl exceeded max size: %d > %d", len(curBytes), store.auditMaxBytes)
	}
	if len(rotBytes) == 0 {
		t.Fatalf("audit.jsonl.1 should not be empty")
	}
	// Verify every line in both files is valid AuditEvent JSON.
	for name, raw := range map[string][]byte{"audit.jsonl": curBytes, "audit.jsonl.1": rotBytes} {
		lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
		if len(lines) == 0 {
			t.Fatalf("%s has no lines", name)
		}
		for idx, ln := range lines {
			var ev AuditEvent
			if err := json.Unmarshal([]byte(ln), &ev); err != nil {
				t.Fatalf("%s line %d invalid JSON: %v", name, idx+1, err)
			}
			if ev.Actor != "web:admin" || ev.Action != "key.update" {
				t.Fatalf("%s line %d unexpected audit event: %+v", name, idx+1, ev)
			}
		}
	}
	if !strings.Contains(string(curBytes), `"k_19"`) {
		t.Fatalf("latest audit entry k_19 missing from current audit.jsonl")
	}
}

func TestStoreConcurrentRecordUsageAndAuthenticateRace(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(dir, 30)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	k, rawKey, err := store.CreateKey(CreateKeyInput{Name: "Race Key"})
	if err != nil {
		t.Fatalf("CreateKey: %v", err)
	}
	// Force LastUsedAt sync throttle to fire during concurrent RecordUsage.
	store.mu.Lock()
	store.lastKeySync = time.Now().UTC().Add(-time.Minute)
	store.mu.Unlock()

	const (
		writers    = 8
		perWriter  = 40
		authLoops  = 120
		queryLoops = 40
	)
	now := time.Now().UTC()
	var wg sync.WaitGroup

	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < perWriter; i++ {
				ts := now
				if i%10 == 0 {
					// Cross-day writes exercise daily usage file handle switching under fileMu.
					ts = now.Add(-24 * time.Hour)
				}
				store.RecordUsage(UsageEvent{
					Timestamp:        ts,
					KeyID:            k.ID,
					KeyName:          k.Name,
					Instance:         "main",
					Method:           http.MethodPost,
					Path:             "/v1/chat/completions",
					Category:         CatChat,
					Model:            "qwen4",
					StatusCode:       200,
					DurationMs:       int64(10 + worker),
					UsageKnown:       true,
					PromptTokens:     10,
					CompletionTokens: 5,
					TotalTokens:      15,
				})
			}
		}(w)
	}

	for a := 0; a < 4; a++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < authLoops; i++ {
				got, st := store.AuthenticateKey(rawKey, now)
				if st != AuthOK || got == nil || got.ID != k.ID {
					t.Errorf("AuthenticateKey failed concurrently: st=%v got=%+v", st, got)
					return
				}
			}
		}()
	}

	for q := 0; q < 2; q++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < queryLoops; i++ {
				_ = store.QueryOverview(StatsFilter{Range: "7d", Now: now})
				_ = store.ListPublicKeys(now)
				_ = store.QueryLogs(LogFilter{Limit: 50, KeyID: k.ID})
			}
		}()
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 10; i++ {
			note := fmt.Sprintf("note-%d", i)
			if _, err := store.UpdateKey(k.ID, UpdateKeyInput{Note: &note}); err != nil {
				t.Errorf("concurrent UpdateKey: %v", err)
				return
			}
			store.RecordAudit("test", "key.update", k.ID, note)
		}
	}()

	wg.Wait()

	wantTotal := int64(writers * perWriter)
	ov := store.QueryOverview(StatsFilter{Range: "7d", Now: now})
	if ov.Totals.Requests != wantTotal || ov.Totals.TotalTokens != wantTotal*15 {
		t.Fatalf("concurrent totals mismatch: got req=%d tok=%d want req=%d tok=%d",
			ov.Totals.Requests, ov.Totals.TotalTokens, wantTotal, wantTotal*15)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("store.Close: %v", err)
	}
}

func BenchmarkInspectRequestBodyLarge(b *testing.B) {
	// Build a ~1.5 MiB chat/completions JSON body with large messages & tools arrays.
	var sb strings.Builder
	sb.WriteString(`{"model":"qwen4-35b-a3b","stream":true,"temperature":0.7,"messages":[`)
	msgChunk := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 25)
	for i := 0; i < 1200; i++ {
		if i > 0 {
			sb.WriteByte(',')
		}
		sb.WriteString(`{"role":"user","content":"`)
		sb.WriteString(msgChunk)
		sb.WriteString(`"}`)
	}
	sb.WriteString(`],"tools":[{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]}`)
	payload := []byte(sb.String())

	b.SetBytes(int64(len(payload)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1/v1/chat/completions", bytes.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		meta, rc := inspectRequestBody(req, "/v1/chat/completions", true)
		_ = rc.Close()
		if meta.model == "" || !meta.stream {
			b.Fatalf("unexpected meta: %+v", meta)
		}
	}
}

func BenchmarkParseSSELine(b *testing.B) {
	deltaLine := []byte(`data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1730000000,"model":"qwen4-35b","choices":[{"index":0,"delta":{"content":"hello world"},"finish_reason":null}]}`)
	usageLine := []byte(`data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1730000000,"model":"qwen4-35b","choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":340,"total_tokens":1540}}`)

	b.Run("delta_after_model_known", func(b *testing.B) {
		mw := newMeteringResponseWriter(httptest.NewRecorder(), true, CatChat)
		mw.parseSSELine(deltaLine) // capture model on chunk 1
		if mw.model == "" {
			b.Fatal("expected model to be captured")
		}
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			mw.parseSSELine(deltaLine)
		}
	})

	b.Run("usage_chunk", func(b *testing.B) {
		mw := newMeteringResponseWriter(httptest.NewRecorder(), true, CatChat)
		mw.model = "qwen4-35b"
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			mw.parseSSELine(usageLine)
		}
	})
}

func BenchmarkStoreQueryOverview(b *testing.B) {
	store, err := NewStore(b.TempDir(), 90)
	if err != nil {
		b.Fatalf("NewStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	now := time.Date(2026, 6, 15, 14, 0, 0, 0, time.UTC)
	models := []string{"qwen4-35b", "qwen4-nvfp4", "qwen3-embed", "wan2.2-hq", "chroma1-hd"}
	cats := []string{CatChat, CatChat, CatRAG, CatVideo, CatImage}
	insts := []string{"main", "beta"}
	keyIDs := []string{"k_1", "k_2", "k_3", "master:main"}

	// Seed 50,000 events across 30 days directly into in-memory store structures to benchmark query speed cleanly.
	const totalEvents = 50000
	store.mu.Lock()
	for i := 0; i < totalEvents; i++ {
		ts := now.Add(-time.Duration(totalEvents-i) * 52 * time.Second) // ~30 days
		mi := i % len(models)
		status := 200
		if i%50 == 0 {
			status = 502
		}
		store.appendEventLocked(UsageEvent{
			Timestamp:        ts,
			KeyID:            keyIDs[i%len(keyIDs)],
			KeyName:          keyIDs[i%len(keyIDs)],
			Instance:         insts[i%len(insts)],
			Method:           http.MethodPost,
			Path:             "/v1/chat/completions",
			Category:         cats[mi],
			Model:            models[mi],
			StatusCode:       status,
			DurationMs:       int64(80 + (i % 500)),
			UsageKnown:       true,
			PromptTokens:     120,
			CompletionTokens: 45,
			TotalTokens:      165,
		})
	}
	store.mu.Unlock()

	for _, rng := range []string{"24h", "30d", "all"} {
		b.Run(rng, func(b *testing.B) {
			flt := StatsFilter{Range: rng, Now: now}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ov := store.QueryOverview(flt)
				if ov.Totals.Requests == 0 {
					b.Fatal("expected non-zero requests")
				}
			}
		})
	}
}
