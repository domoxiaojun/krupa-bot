package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/modelroute"
)

type chatNode struct {
	target           InstanceTarget
	requests, probes atomic.Int32
	status           atomic.Int32
	expected         atomic.Value
}

func testNode(t *testing.T, name string, preset int) *chatNode {
	t.Helper()
	n := new(chatNode)
	p := config.BuiltinModelPresets[preset]
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			n.probes.Add(1)
			fmt.Fprintf(w, `{"data":[{"id":%q,"task":"chat","weights":{"file":%q,"hf_repo":%q},"context_length":8192},{"id":"voice","runtime":{"backend":"qwen3-audio-server"},"endpoints":["/v1/audio/speech"]}]}`, p.Alias, p.FileName, p.HFRepo)
			return
		}
		n.requests.Add(1)
		n.expected.Store(r.Header.Get("X-G4-Expected-Model"))
		_, _ = io.Copy(io.Discard, r.Body)
		if code := n.status.Load(); code != 0 {
			w.WriteHeader(int(code))
			return
		}
		w.Header().Set("X-G4-Served-Model", p.Alias)
		fmt.Fprintf(w, `{"model":%q,"usage":{"total_tokens":1}}`, p.Alias)
	}))
	t.Cleanup(s.Close)
	n.target = InstanceTarget{Name: name, UpstreamURL: s.URL, BasaltKey: "unit-test", Catalog: &modelroute.Cache{}}
	return n
}

func routeProxy(t *testing.T, nodes ...*chatNode) *Proxy {
	t.Helper()
	store, err := NewStore(t.TempDir(), 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	res := &stubResolver{instances: map[string]InstanceTarget{}}
	for _, n := range nodes {
		res.instances[n.target.Name] = n.target
		res.order = append(res.order, n.target.Name)
	}
	return NewProxy(store, res)
}
func routed(t *testing.T, p *Proxy, key, path, body, pin, session string, status int) *httptest.ResponseRecorder {
	t.Helper()
	method := "POST"
	if body == "" {
		method = "GET"
	}
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	r.Header.Set("Authorization", "Bearer "+key)
	r.Header.Set("Content-Type", "application/json")
	r.Header.Set("X-G4-Instance", pin)
	r.Header.Set("X-G4-Session-ID", session)
	w := httptest.NewRecorder()
	p.ServeHTTP(w, r)
	if w.Code != status {
		t.Fatalf("%s %s: got %d want %d: %s", method, path, w.Code, status, w.Body.String())
	}
	return w
}

func TestMediaJobInstancePin(t *testing.T) {
	main, peer := testNode(t, "main", 0), testNode(t, "Beta-1", 0)
	p := routeProxy(t, main, peer)
	for _, path := range []string{"/v1/images/generations/img_a.Beta-1", "/v1/videos/generations/vid_b.Beta-1"} {
		routed(t, p, "unit-test", path, "", "", "", 200)
		routed(t, p, "unit-test", path+"/cancel", "{}", "", "", 200)
		routed(t, p, "unit-test", path, "", "main", "", 409)
		routed(t, p, "unit-test", path+"missing", "", "", "", 403)
	}
	if peer.requests.Load() != 4 || main.requests.Load() != 0 {
		t.Fatal("poll/cancel left owner")
	}
	for _, method := range []string{"GET", "DELETE", "POST"} {
		path := "/v1/images/generations/img_123"
		if method == "POST" {
			path += "/cancel"
		}
		if r := classifyRoute(method, path); r.metered || r.category != CatImage || r.rateLimited != (method != "GET") {
			t.Fatal(r)
		}
	}
}

func TestStrictModelRouting(t *testing.T) {
	q, m := testNode(t, "main", 0), testNode(t, "muse", 7)
	p := routeProxy(t, q, m)
	const path = "/v1/chat/completions"
	const exact = "muse-glimmer-unbound-nvfp4"
	for _, dialect := range []string{path, "/v1/messages", "/v1/responses", "/v1/completions", "/v1/messages/count_tokens"} {
		w := routed(t, p, "unit-test", dialect, `{"model":"`+exact+`"}`, "", "", 200)
		if w.Header().Get("X-G4-Instance") != "muse" || w.Header().Get("X-G4-Model-Preset") != exact || m.expected.Load() != exact {
			t.Fatal(w.Header())
		}
	}
	routed(t, p, "unit-test", path, `{"model":"qwen4"}`, "muse", "", 503)
	routed(t, p, "unit-test", path, `{"model":"muse-glimmer-nvfp4"}`, "", "", 503)
	routed(t, p, "unit-test", path, `{"model":"typo"}`, "", "", 404)
	routed(t, p, "unit-test", path, `{"messages":[]}`, "", "", 400)
	routed(t, p, "unit-test", path, `{"model":"auto","mod\u0065l":"qwen4"}`, "", "", 400)
	if q.requests.Load() != 0 || m.requests.Load() != 5 || q.probes.Load() != 1 || m.probes.Load() != 1 {
		t.Fatalf("unexpected inference/probe count: %d/%d %d/%d", q.requests.Load(), q.probes.Load(), m.requests.Load(), m.probes.Load())
	}
	w := routed(t, p, "unit-test", "/v1/models", "", "", "", 200)
	for _, v := range []string{"auto", "qwen4", "muse-glimmer", exact, "voice"} {
		if !strings.Contains(w.Body.String(), `"`+v+`"`) {
			t.Error(w.Body.String())
		}
	}
	routed(t, p, "unit-test", "/v1/models/"+exact, "", "", "", 200)
	routed(t, p, "unit-test", "/v1/models/typo", "", "", "", 404)
	routed(t, p, "unit-test", "/v1/models/qwen4", "", "muse", "", 503)
	_, key, err := p.store.CreateKey(CreateKeyInput{Name: "restricted", AllowedModels: []string{"auto", exact}, AllowedCapabilities: []string{CatChat}})
	if err != nil {
		t.Fatal(err)
	}
	w = routed(t, p, key, "/v1/models", "", "", "", 200)
	if bytes.Contains(w.Body.Bytes(), []byte("qwen4")) || bytes.Contains(w.Body.Bytes(), []byte("voice")) || !strings.Contains(w.Body.String(), exact) {
		t.Fatal(w.Body.String())
	}
	routed(t, p, key, path, `{"model":"qwen4"}`, "", "", 403)
	routed(t, p, key, path, `{"model":"auto"}`, "main", "", 403)
	w = routed(t, p, key, path, `{"model":"auto"}`, "", "", 200)
	if w.Header().Get("X-G4-Instance") != "muse" {
		t.Fatal(w.Header())
	}
	logs := p.store.QueryLogs(LogFilter{Model: exact, Limit: 10})
	if len(logs) == 0 || logs[0].RequestedModel != "auto" || logs[0].ResolvedModel != "muse-glimmer" || logs[0].Model != "muse-glimmer" || logs[0].ModelPreset != exact {
		t.Fatalf("bad accounting: %+v", logs)
	}
}

func TestStickyAndSameWeightFailover(t *testing.T) {
	a, b, c := testNode(t, "main", 0), testNode(t, "variant", 1), testNode(t, "copy", 0)
	p := routeProxy(t, a, b, c)
	const path = "/v1/responses"
	const req = `{"model":"auto","input":"hi"}`
	first := routed(t, p, "unit-test", path, req, "", "session-one", 200)
	if first.Header().Get("X-G4-Instance") != "main" {
		t.Fatal(first.Header())
	}
	end := p.router.BeginRequest("main")
	second := routed(t, p, "unit-test", path, req, "", "session-one", 200)
	end()
	if second.Header().Get("X-G4-Instance") != "main" || second.Header().Get("X-G4-Affinity") != "hit" {
		t.Fatal(second.Header())
	}
	a.status.Store(503)
	next := routed(t, p, "unit-test", path, req, "", "session-one", 200)
	if next.Header().Get("X-G4-Instance") != "copy" || next.Header().Get("X-G4-Failover") != "1" || b.requests.Load() != 0 {
		t.Fatal(next.Header())
	}
	routed(t, p, "unit-test", path, req, "main", "session-one", 503)
	if b.requests.Load() != 0 || c.requests.Load() != 1 {
		t.Fatal("pin or failover changed weights")
	}
	w := routed(t, p, "unit-test", "/v1/models", "", "", "", 200)
	var listing struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &listing); err != nil {
		t.Fatal(err)
	}
	if listing.Data[0]["heterogeneous"] != true || listing.Data[0]["context_length"] != nil {
		t.Fatal(w.Body.String())
	}
}

func TestLargeTrailingModel(t *testing.T) {
	n := testNode(t, "main", 7)
	p := routeProxy(t, n)
	const path = "/v1/chat/completions"
	prefix := `{"messages":[{"model":"qwen4","content":"` + strings.Repeat("Z", maxJSONInspectBytes+64) + `"}],`
	routed(t, p, "unit-test", path, prefix+`"model":"qwen4"}`, "", "", 503)
	routed(t, p, "unit-test", path, prefix+`"model":"auto","model":"qwen4"}`, "", "", 400)
	routed(t, p, "unit-test", path, prefix+`"mod\u0065l":"muse-glimmer"}`, "", "", 200)
	if n.requests.Load() != 1 {
		t.Fatal(n.requests.Load())
	}
}

func TestPresetRouteIDs(t *testing.T) {
	for i, preset := range config.BuiltinModelPresets {
		node := testNode(t, "main", i)
		proxy := routeProxy(t, node)
		routed(t, proxy, "unit-test", "/v1/chat/completions", fmt.Sprintf(`{"model":%q}`, preset.RouteID()), "", "", 200)
		if node.expected.Load() != preset.RouteID() {
			t.Error(preset.ID)
		}
		node.target.Catalog.Invalidate()
		routed(t, proxy, "unit-test", "/v1/models", "", "", "", 200)
		if node.probes.Load() != 2 {
			t.Error("stale after invalidation")
		}
	}
}

func TestMediaDefaultsAndReadiness(t *testing.T) {
	raw := []byte(`{"data":[{"id":"pending","task":"chat","status":{"value":"loading"}},{"id":"missing","task":"image_generation","comfyui":{"assets_ready":false}},{"id":"img","task":"image_generation","default_for":["image"]},{"id":"vid","task":"video_generation","default_for":["video"]},{"id":"secondary","task":"image_generation"}]}`)
	rows := modelroute.Parse(raw)
	if len(rows) != 3 || !requestMatches(&rows[0], "auto", CatImage) || !requestMatches(&rows[1], "auto", CatVideo) || requestMatches(&rows[2], "auto", CatImage) {
		t.Fatalf("incorrect MCP default selection: %v", rows)
	}
}

func BenchmarkModelMatchWarm(b *testing.B) {
	e := modelroute.Parse([]byte(`{"data":[{"task":"chat","id":"muse-glimmer","weights":{"file":"Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt"}}]}`))
	c := new(modelroute.Cache)
	c.Observe("url", "", e)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		rows, ok := c.Current("url", "", false)
		if !ok {
			c.Observe("url", "", e)
			continue
		}
		if !matchesEntry(&rows[0], "muse-glimmer-unbound-nvfp4") {
			b.Fatal("missed exact weight")
		}
	}
}
