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
	if listing.Data[0]["heterogeneous"] != true || listing.Data[0]["weights"] != nil || listing.Data[0]["context_length"] != float64(8192) {
		t.Fatal(w.Body.String())
	}
}

func TestFleetMediaRoutingHeterogeneousEffortsAndOversizedMediaCount(t *testing.T) {
	p0, p1 := config.BuiltinModelPresets[6], config.BuiltinModelPresets[7] // muse-glimmer official & unbound
	mainSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			fmt.Fprintf(w, `{"data":[{"id":"muse-glimmer","task":"chat","weights":{"file":%q,"hf_repo":%q},"context_length":1048576,"architecture":{"input_modalities":["text","image","video"],"output_modalities":["text"]},"reasoning":{"supported_efforts":["xhigh","high","medium","low"],"default_effort":"high"},"capabilities":{"chat":true,"vision":true,"reasoning":true,"supported_efforts":["xhigh","high","medium","low"]},"supported_parameters":["max_tokens","reasoning","reasoning_effort"]}]}`, p0.FileName, p0.HFRepo)
			return
		}
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"error":{"message":"not on main"}}`))
	}))
	t.Cleanup(mainSrv.Close)

	var media1ViewQuery atomic.Value
	media1Srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.URL.Path == "/v1/models":
			fmt.Fprintf(w, `{"data":[`+
				`{"id":"muse-glimmer","task":"chat","weights":{"file":%q,"hf_repo":%q},"context_length":524288,"architecture":{"input_modalities":["text","image"],"output_modalities":["text"]},"reasoning":{"supported_efforts":["xhigh","high","medium","low"],"default_effort":"high"},"capabilities":{"chat":true,"vision":true,"reasoning":true,"supported_efforts":["xhigh","high","medium","low"]},"supported_parameters":["max_tokens","reasoning","reasoning_effort","tools"]},`+
				`{"id":"qwen-image-2.1-uncensored","task":"image_generation","default_for":["image"],"endpoints":["/v1/images/generations","/v1/images/edits"]},`+
				`{"id":"noobai-xl","task":"image_generation","aliases":["anime"],"endpoints":["/v1/images/generations","/v1/images/edits"]},`+
				`{"id":"wan2.2-hq","task":"video_generation","default_for":["video"],"endpoints":["/v1/videos/generations"]},`+
				`{"id":"qwen3-tts","task":"text_to_speech","aliases":["tts-1","tts-1-hd"],"default_for":["tts"],"endpoints":["/v1/audio/speech","/v1/audio/voices"]}`+
				`]}`, p1.FileName, p1.HFRepo)
		case r.Method == "POST" && r.URL.Path == "/v1/images/generations":
			bigB64 := strings.Repeat("A", 420*1024)
			fmt.Fprintf(w, `{"created":1,"model":"noobai-xl","data":[{"b64_json":%q},{"b64_json":%q},{"b64_json":%q}]}`, bigB64, bigB64, bigB64)
		case r.Method == "POST" && r.URL.Path == "/v1/videos/generations":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"id":"vid_job1","status":"queued","model":"wan2.2-hq"}`))
		case r.Method == "GET" && r.URL.Path == "/v1/videos/generations/vid_job1":
			_, _ = w.Write([]byte(`{"id":"vid_job1","status":"running","model":"wan2.2-hq"}`))
		case r.Method == "GET" && r.URL.Path == "/v1/videos/generations/vid_on_media2":
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"error":{"code":"job_not_found","message":"not here"}}`))
		case r.Method == "GET" && r.URL.Path == "/v1/media/view":
			media1ViewQuery.Store(r.URL.RawQuery)
			w.Header().Set("Content-Type", "image/png")
			_, _ = w.Write([]byte("PNGDATA"))
		case r.Method == "POST" && r.URL.Path == "/v1/audio/speech":
			w.Header().Set("Content-Type", "audio/mpeg")
			w.Header().Set("X-G4-Served-Model", "qwen3-tts")
			_, _ = w.Write([]byte("ID3AUDIO"))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(media1Srv.Close)

	media2Srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.URL.Path == "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"ltx-2.5-uncensored","task":"video_generation","default_for":["video"],"endpoints":["/v1/videos/generations"]}]}`))
		case r.Method == "GET" && r.URL.Path == "/v1/videos/generations/vid_on_media2":
			_, _ = w.Write([]byte(`{"id":"vid_on_media2","status":"completed","model":"ltx-2.5-uncensored","data":[{"url":"/view?filename=v2.mp4"}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(media2Srv.Close)

	store, err := NewStore(t.TempDir(), 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	res := &stubResolver{
		instances: map[string]InstanceTarget{
			"main":   {Name: "main", UpstreamURL: mainSrv.URL, BasaltKey: "unit-test", Catalog: &modelroute.Cache{}},
			"media1": {Name: "media1", UpstreamURL: media1Srv.URL, BasaltKey: "unit-test", Catalog: &modelroute.Cache{}},
			"media2": {Name: "media2", UpstreamURL: media2Srv.URL, BasaltKey: "unit-test", Catalog: &modelroute.Cache{}},
		},
		order: []string{"main", "media1", "media2"},
	}
	p := NewProxy(store, res)

	// 1. Heterogeneous muse-glimmer family preserves guaranteed lower-bound context, modalities & efforts.
	wModels := routed(t, p, "unit-test", "/v1/models", "", "", "", 200)
	var catResp struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.Unmarshal(wModels.Body.Bytes(), &catResp); err != nil {
		t.Fatal(err)
	}
	museRow := catResp.Data[0]
	if museRow["id"] != "muse-glimmer" || museRow["heterogeneous"] != true || museRow["weights"] != nil {
		t.Fatalf("unexpected heterogeneous muse row: %+v", museRow)
	}
	if museRow["context_length"] != float64(524288) {
		t.Fatalf("expected lower-bound context_length 524288, got %v", museRow["context_length"])
	}
	reasoningMap, _ := museRow["reasoning"].(map[string]any)
	effs, _ := reasoningMap["supported_efforts"].([]any)
	if len(effs) != 4 || effs[0] != "xhigh" || effs[3] != "low" {
		t.Fatalf("expected intersected supported_efforts, got %+v", reasoningMap)
	}
	archMap, _ := museRow["architecture"].(map[string]any)
	inMods, _ := archMap["input_modalities"].([]any)
	if len(inMods) != 2 || inMods[0] != "text" || inMods[1] != "image" {
		t.Fatalf("expected intersected input_modalities [text image], got %+v", archMap)
	}
	// Top-level Magpie/Codex/OpenRouter compat fields projected on heterogeneous & single rows.
	topLevels, _ := museRow["supported_reasoning_levels"].([]any)
	if len(topLevels) != 4 || topLevels[0] != "low" || topLevels[1] != "medium" || topLevels[2] != "high" || topLevels[3] != "xhigh" {
		t.Fatalf("expected low->high supported_reasoning_levels, got %+v", museRow["supported_reasoning_levels"])
	}
	topInMods, _ := museRow["input_modalities"].([]any)
	topOutMods, _ := museRow["output_modalities"].([]any)
	if len(topInMods) != 2 || topInMods[0] != "text" || topInMods[1] != "image" || len(topOutMods) != 1 || topOutMods[0] != "text" || museRow["supports_images"] != true {
		t.Fatalf("unexpected top-level modalities/supports_images on muse row: %+v", museRow)
	}
	byID := map[string]map[string]any{}
	for _, row := range catResp.Data {
		if id, _ := row["id"].(string); id != "" {
			byID[id] = row
		}
	}
	if byID["wan2.2-hq"]["type"] != "video" || byID["noobai-xl"]["type"] != "image" || byID["qwen3-tts"]["type"] != "speech" {
		t.Fatalf("expected top-level media type tags, got wan=%v noob=%v tts=%v", byID["wan2.2-hq"]["type"], byID["noobai-xl"]["type"], byID["qwen3-tts"]["type"])
	}
	if se, _ := byID["wan2.2-hq"]["supported_endpoints"].([]any); len(se) != 1 || se[0] != "/v1/videos/generations" {
		t.Fatalf("expected top-level supported_endpoints on wan2.2-hq, got %+v", byID["wan2.2-hq"]["supported_endpoints"])
	}

	// 2. Restricted virtual key without "auto" in AllowedModels still routes media "auto" & OpenAI TTS aliases.
	_, vKey, err := store.CreateKey(CreateKeyInput{
		Name:                "media-limited",
		AllowedCapabilities: []string{CatImage, CatVideo, CatAudio},
		AllowedModels:       []string{"noobai-xl", "wan2.2-hq", "qwen3-tts"},
	})
	if err != nil {
		t.Fatal(err)
	}
	wImg := routed(t, p, vKey, "/v1/images/generations", `{"model":"auto","prompt":"1girl"}`, "", "", 200)
	if wImg.Header().Get("X-G4-Instance") != "media1" || wImg.Header().Get("X-G4-Resolved-Model") != "noobai-xl" {
		t.Fatalf("unexpected image route headers: %+v", wImg.Header())
	}
	// Oversized (>1 MiB) 3-image b64_json payload must accurately record MediaCount=3.
	imgLogs := store.QueryLogs(LogFilter{Category: CatImage, Limit: 5})
	if len(imgLogs) != 1 || imgLogs[0].MediaCount != 3 || imgLogs[0].Model != "noobai-xl" {
		t.Fatalf("expected MediaCount=3 on >1MiB image response, got %+v", imgLogs)
	}

	wTTS := routed(t, p, vKey, "/v1/audio/speech", `{"model":"tts-1","input":"hello"}`, "", "", 200)
	if wTTS.Header().Get("X-G4-Instance") != "media1" || wTTS.Header().Get("X-G4-Resolved-Model") != "qwen3-tts" {
		t.Fatalf("unexpected tts route headers: %+v", wTTS.Header())
	}

	// 3. Async video job affinity + uncached multi-video-node 404 probe fallback + /v1/media/view instance routing.
	wVid := routed(t, p, vKey, "/v1/videos/generations", `{"model":"auto","prompt":"waves","async":true}`, "", "", 202)
	if wVid.Header().Get("X-G4-Instance") != "media1" {
		t.Fatalf("expected video submit on media1, got %s", wVid.Header().Get("X-G4-Instance"))
	}
	wPoll1 := routed(t, p, vKey, "/v1/videos/generations/vid_job1", "", "", "", 200)
	if wPoll1.Header().Get("X-G4-Instance") != "media1" {
		t.Fatalf("expected pinned poll on media1 (not main), got %s", wPoll1.Header().Get("X-G4-Instance"))
	}
	wPoll2 := routed(t, p, "unit-test", "/v1/videos/generations/vid_on_media2", "", "", "", 200)
	if wPoll2.Header().Get("X-G4-Instance") != "media2" {
		t.Fatalf("expected 404-probed poll to land on media2, got %s", wPoll2.Header().Get("X-G4-Instance"))
	}
	wView := routed(t, p, vKey, "/v1/media/view?instance=media1&filename=out.png&type=output", "", "", "", 200)
	if wView.Header().Get("X-G4-Instance") != "media1" || media1ViewQuery.Load() != "filename=out.png&type=output" {
		t.Fatalf("unexpected media view routing: inst=%s query=%v", wView.Header().Get("X-G4-Instance"), media1ViewQuery.Load())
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
