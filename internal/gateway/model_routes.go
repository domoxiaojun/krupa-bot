package gateway

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/modelroute"
)

// Only stable, explicitly supplied session identifiers participate. Never hash
// prompts, persist identifiers, or pin an entire key to a single deployment.
type affinityID [32]byte
type pin struct {
	name, identity string
	until          time.Time
}
type affinityCache struct {
	sync.Mutex
	pins map[affinityID]pin
}

func sessionID(r *http.Request, key, requested, cacheKey string) affinityID {
	for _, s := range []string{r.Header.Get("X-G4-Session-ID"), r.Header.Get("X-Session-ID"), r.Header.Get("Session-ID"), cacheKey} {
		if s = strings.TrimSpace(s); s != "" && len(s) <= 256 {
			return sha256.Sum256([]byte(key + "\x00" + requested + "\x00" + s))
		}
	}
	return affinityID{}
}

func (a *affinityCache) remember(id affinityID, t InstanceTarget) {
	if id == (affinityID{}) || t.chosen == nil {
		return
	}
	a.Lock()
	defer a.Unlock()
	if a.pins == nil {
		a.pins = make(map[affinityID]pin)
	}
	if len(a.pins) >= 4096 {
		for k, x := range a.pins {
			if time.Now().After(x.until) {
				delete(a.pins, k)
			}
		}
		if len(a.pins) >= 4096 {
			for k := range a.pins {
				delete(a.pins, k)
				break
			}
		}
	}
	a.pins[id] = pin{t.Name, identity(t), time.Now().Add(30 * time.Minute)}
}

func (p *Proxy) preferSession(id affinityID, ranked []InstanceTarget) bool {
	if id == (affinityID{}) {
		return false
	}
	p.affinity.Lock()
	prev := p.affinity.pins[id]
	p.affinity.Unlock()
	if time.Now().After(prev.until) {
		return false
	}
	for i, t := range ranked {
		if t.Name != prev.name || identity(t) != prev.identity {
			continue
		}
		if _, open := p.router.RouteScore(t.Name, time.Now()); open || !p.hostReachable(targetHost(t)) {
			return false
		}
		copy(ranked[1:i+1], ranked[:i])
		ranked[0] = t
		return true
	}
	return false
}

func identity(t InstanceTarget) string {
	m := t.chosen
	if m == nil {
		return ""
	}
	if m.Exact != "" {
		return m.Exact
	}
	if m.Task == "chat" && m.Weights.File == "" {
		return t.Name + "\x00" + m.ID
	}
	return m.ID + "\x00" + m.Weights.Repo + "\x00" + m.Weights.File
}

func (p *Proxy) discover(ctx context.Context, targets []InstanceTarget, warm bool) {
	var wg sync.WaitGroup
	for i := range targets {
		t := &targets[i]
		if t.UpstreamURL == "" {
			continue
		}
		if rows, ok := t.Catalog.Current(t.UpstreamURL, t.BasaltKey, warm); ok {
			t.models = rows
			continue
		}
		wg.Add(1)
		go func() { defer wg.Done(); t.models = t.Catalog.Load(ctx, p.transport, t.UpstreamURL, t.BasaltKey, warm) }()
	}
	wg.Wait()
}

// Warm the same snapshots as the bot. No separate directory service or disk DB.
func (p *Proxy) RefreshModels(ctx context.Context) {
	tick := time.NewTicker(5 * time.Second)
	defer tick.Stop()
	for {
		p.discover(ctx, p.resolver.ListInstances(), true)
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
	}
}

func modelCategory(m *modelroute.Entry) string {
	switch m.Task {
	case "chat":
		return CatChat
	case "rerank", "embedding":
		return CatRAG
	case "audio", "speech_to_text", "text_to_speech", "tts", "asr", "automatic_speech_recognition":
		return CatAudio
	case "image_generation":
		return CatImage
	case "video_generation":
		return CatVideo
	}
	return CatOther
}

func permitsModel(key *APIKey, m *modelroute.Entry) bool {
	cat := modelCategory(m)
	return cat != CatOther && MatchesCapability(key, cat) && (MatchesModel(key, m.ID) || (m.Exact != "" && MatchesModel(key, m.Exact)))
}

func matchesEntry(m *modelroute.Entry, name string) bool {
	if name == m.ID {
		return true
	}
	if m.Task == "chat" {
		return name == "auto" || name == m.Family || name != "" && name == m.Exact
	}
	if strings.EqualFold(name, m.ID) {
		return true
	}
	for _, a := range m.Aliases {
		if strings.EqualFold(name, a) {
			return true
		}
	}
	return false
}

func isGenericMediaDefault(name, cat string) bool {
	n := strings.ToLower(strings.TrimSpace(name))
	if cat == CatImage {
		return n == "" || n == "auto" || n == "default" || slices.Contains([]string{"dall-e-2", "dall-e-3", "gpt-image", "gpt-image-1"}, n)
	}
	if cat == CatVideo {
		return n == "" || n == "auto" || n == "default" || slices.Contains([]string{"sora", "sora-2", "video"}, n)
	}
	if cat == CatAudio {
		return n == "" || n == "auto" || n == "default"
	}
	return false
}

// Only infer the per-instance default advertised by that backend. In
// particular MCP sends "auto" for media, which is not the chat auto row.
func requestMatches(m *modelroute.Entry, name, cat string) bool {
	if cat == CatImage || cat == CatVideo {
		n := strings.ToLower(strings.TrimSpace(name))
		if isGenericMediaDefault(n, cat) {
			return slices.Contains(m.DefaultFor, cat)
		}
		return matchesEntry(m, n)
	}
	if cat == CatAudio {
		switch strings.ToLower(strings.TrimSpace(name)) {
		case "tts-1", "tts-1-hd", "gpt-4o-mini-tts", "tts":
			return m.ID == "qwen3-tts" || matchesEntry(m, name)
		case "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "asr", "stt":
			return m.ID == "qwen3-asr" || matchesEntry(m, name)
		case "tts-design", "voice-design":
			return m.ID == "qwen3-tts-design" || matchesEntry(m, name)
		case "tts-clone", "voice-clone":
			return m.ID == "qwen3-tts-clone" || matchesEntry(m, name)
		case "", "auto", "default":
			return m.ID == "qwen3-asr" || m.ID == "qwen3-tts" || len(m.DefaultFor) > 0
		}
		return matchesEntry(m, name)
	}
	return name == "" || matchesEntry(m, name)
}

func supportsPath(m *modelroute.Entry, path string) bool {
	if path == "/v1/messages/count_tokens" {
		path = "/v1/messages"
	}
	if path == "/v1/reranking" {
		path = "/v1/rerank"
	}
	return len(m.Endpoints) == 0 || slices.Contains(m.Endpoints, path)
}

func modelError(w http.ResponseWriter, status int, code, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"type": code, "code": code, "param": "model", "message": message}})
}

func modelMiss(w http.ResponseWriter, name string, denied, known bool) {
	switch {
	case denied:
		modelError(w, 403, "permission_error", "API key is not allowed to use this model")
	case known || modelroute.Known(name):
		modelError(w, 503, "model_unavailable", fmt.Sprintf("no available deployment for model %q", name))
	default:
		modelError(w, 404, "model_not_found", fmt.Sprintf("unknown model %q", name))
	}
}

func (p *Proxy) matchTargets(w http.ResponseWriter, r *http.Request, targets []InstanceTarget, key *APIKey, category, path, name string) []InstanceTarget {
	if category == CatChat && name == "" {
		modelError(w, 400, "invalid_request_error", "a non-empty model is required; use auto to follow deployment")
		return nil
	}
	if category == CatChat && strings.EqualFold(strings.TrimSpace(name), "auto") && !MatchesModel(key, "auto") {
		modelMiss(w, name, true, true)
		return nil
	}
	p.discover(r.Context(), targets, false)
	genericMedia := isGenericMediaDefault(name, category)
	var matched []InstanceTarget
	var denied, known bool
	for _, t := range targets {
		var fallback *modelroute.Entry
		picked := false
		for j := range t.models {
			m := &t.models[j]
			if modelCategory(m) != category || !supportsPath(m, path) {
				continue
			}
			directMatch := requestMatches(m, name, category)
			if !directMatch && !genericMedia {
				continue
			}
			known = true
			aliasAllowed := category != CatChat && !genericMedia && MatchesModel(key, name) && MatchesCapability(key, category)
			if !permitsModel(key, m) && !aliasAllowed {
				denied = true
				continue
			}
			if directMatch {
				t.chosen = m
				matched = append(matched, t)
				picked = true
				break
			}
			if fallback == nil {
				fallback = m
			}
		}
		if !picked && fallback != nil {
			t.chosen = fallback
			matched = append(matched, t)
		}
	}
	if len(matched) == 0 {
		if key != nil && len(key.AllowedModels) > 0 && !MatchesModel(key, name) {
			denied = true
		}
		modelMiss(w, name, denied, known || name == "")
		return nil
	}
	return p.rankCandidates(matched)
}

func (p *Proxy) filterTargetsByCategories(ctx context.Context, targets []InstanceTarget, key *APIKey, cats ...string) []InstanceTarget {
	if len(targets) <= 1 || len(cats) == 0 {
		return targets
	}
	p.discover(ctx, targets, false)
	var out []InstanceTarget
	for _, t := range targets {
		for j := range t.models {
			m := &t.models[j]
			if slices.Contains(cats, modelCategory(m)) && (key == nil || permitsModel(key, m)) {
				out = append(out, t)
				break
			}
		}
	}
	if len(out) > 0 {
		return out
	}
	return targets
}

func routeMode(name string, t InstanceTarget) string {
	if t.chosen == nil {
		return ""
	}
	if name == "auto" {
		return "auto"
	}
	if name == t.chosen.Exact {
		return "exact"
	}
	if t.chosen.Task == "chat" {
		return "family"
	}
	return "model"
}

func positiveRowInt(v any) (int64, bool) {
	switch x := v.(type) {
	case float64:
		if x > 0 && float64(int64(x)) == x {
			return int64(x), true
		}
	case int64:
		if x > 0 {
			return x, true
		}
	case int:
		if x > 0 {
			return int64(x), true
		}
	}
	return 0, false
}

func stringSliceField(v any) ([]string, bool) {
	switch raw := v.(type) {
	case []string:
		out := make([]string, 0, len(raw))
		for _, s := range raw {
			if s != "" {
				out = append(out, s)
			}
		}
		return out, true
	case []any:
		out := make([]string, 0, len(raw))
		for _, item := range raw {
			s, ok := item.(string)
			if ok && s != "" {
				out = append(out, s)
			}
		}
		return out, true
	}
	return nil, false
}

func intersectStrings(a, b []string) []string {
	var out []string
	for _, s := range a {
		if slices.Contains(b, s) && !slices.Contains(out, s) {
			out = append(out, s)
		}
	}
	return out
}

var reasoningEffortOrder = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

var taskToTopLevelType = map[string]string{
	"embedding":        "embedding",
	"rerank":           "rerank",
	"text_to_speech":   "speech",
	"speech_to_text":   "transcription",
	"image_generation": "image",
	"video_generation": "video",
}

func orderReasoningLevels(levels []string) []string {
	var seen []string
	for _, raw := range levels {
		lv := strings.ToLower(strings.TrimSpace(raw))
		if lv != "" && !slices.Contains(seen, lv) {
			seen = append(seen, lv)
		}
	}
	out := make([]string, 0, len(seen))
	for _, lv := range reasoningEffortOrder {
		if slices.Contains(seen, lv) {
			out = append(out, lv)
		}
	}
	for _, lv := range seen {
		if !slices.Contains(out, lv) {
			out = append(out, lv)
		}
	}
	return out
}

func rowInputOutputModalities(row map[string]any) (inMods, outMods []string) {
	if s, ok := stringSliceField(row["input_modalities"]); ok && len(s) > 0 {
		inMods = s
	}
	if s, ok := stringSliceField(row["output_modalities"]); ok && len(s) > 0 {
		outMods = s
	}
	if arch, ok := row["architecture"].(map[string]any); ok {
		if len(inMods) == 0 {
			if s, ok := stringSliceField(arch["input_modalities"]); ok && len(s) > 0 {
				inMods = s
			}
		}
		if len(outMods) == 0 {
			if s, ok := stringSliceField(arch["output_modalities"]); ok && len(s) > 0 {
				outMods = s
			}
		}
	}
	return inMods, outMods
}

func rowReasoningEfforts(row map[string]any) []string {
	if r, ok := row["reasoning"].(map[string]any); ok {
		if s, ok := stringSliceField(r["supported_efforts"]); ok && len(s) > 0 {
			return s
		}
	}
	if s, ok := stringSliceField(row["supported_reasoning_levels"]); ok && len(s) > 0 {
		return s
	}
	return nil
}

func rowEndpoints(row map[string]any) []string {
	if s, ok := stringSliceField(row["endpoints"]); ok && len(s) > 0 {
		return s
	}
	if s, ok := stringSliceField(row["supported_endpoints"]); ok && len(s) > 0 {
		return s
	}
	return nil
}

// normalizeModelRowCompat ensures top-level fields consumed by OpenRouter/Codex/Magpie
// clients (input_modalities, output_modalities, supports_images, supported_reasoning_levels,
// supported_endpoints, type) are present even when proxying an older backend instance.
func normalizeModelRowCompat(row map[string]any) {
	if row == nil {
		return
	}
	task, _ := row["task"].(string)
	inMods, outMods := rowInputOutputModalities(row)
	if task == "chat" {
		if caps, ok := row["capabilities"].(map[string]any); ok {
			if vis, ok := caps["vision"].(bool); ok {
				if len(inMods) == 0 {
					inMods = []string{"text"}
				}
				if vis && !slices.Contains(inMods, "image") {
					inMods = append(inMods, "image")
				}
			}
		}
		if len(inMods) > 0 {
			if !slices.Contains(inMods, "text") {
				inMods = append([]string{"text"}, inMods...)
			}
			if len(outMods) == 0 {
				outMods = []string{"text"}
			}
			row["supports_images"] = slices.Contains(inMods, "image")
		}
	}
	if len(inMods) > 0 {
		row["input_modalities"] = inMods
	}
	if len(outMods) > 0 {
		row["output_modalities"] = outMods
	}
	if eps := rowEndpoints(row); len(eps) > 0 {
		row["supported_endpoints"] = eps
	}
	if effs := rowReasoningEfforts(row); len(effs) > 0 {
		if ordered := orderReasoningLevels(effs); len(ordered) > 0 {
			row["supported_reasoning_levels"] = ordered
		}
	}
	if topType, ok := taskToTopLevelType[task]; ok {
		if cur, _ := row["type"].(string); cur == "" {
			row["type"] = topType
		}
	}
}

// intersectHeterogeneousChatRow retains only lower-bound / intersection metadata
// guaranteed by EVERY replica in the family, dropping per-replica weight/runtime facts.
func intersectHeterogeneousChatRow(a, b map[string]any, id string) map[string]any {
	out := map[string]any{
		"id":            id,
		"object":        "model",
		"task":          "chat",
		"owned_by":      "g4",
		"heterogeneous": true,
	}
	if ca, okA := positiveRowInt(a["context_length"]); okA {
		if cb, okB := positiveRowInt(b["context_length"]); okB {
			minCtx := min(ca, cb)
			out["context_length"] = minCtx
			out["max_model_len"] = minCtx
		}
	}
	if ea, eb := rowEndpoints(a), rowEndpoints(b); len(ea) > 0 && len(eb) > 0 {
		if inter := intersectStrings(ea, eb); len(inter) > 0 {
			out["endpoints"] = inter
		}
	}
	inA, outA := rowInputOutputModalities(a)
	inB, outB := rowInputOutputModalities(b)
	if len(inA) > 0 && len(inB) > 0 {
		if inInter := intersectStrings(inA, inB); len(inInter) > 0 {
			outInter := intersectStrings(outA, outB)
			if len(outInter) == 0 {
				outInter = []string{"text"}
			}
			out["architecture"] = map[string]any{
				"input_modalities":  inInter,
				"output_modalities": outInter,
			}
		}
	}
	if effA, effB := rowReasoningEfforts(a), rowReasoningEfforts(b); len(effA) > 0 && len(effB) > 0 {
		if effInter := intersectStrings(effA, effB); len(effInter) > 0 {
			rMerged := map[string]any{"supported_efforts": effInter}
			rA, _ := a["reasoning"].(map[string]any)
			rB, _ := b["reasoning"].(map[string]any)
			defA, _ := rA["default_effort"].(string)
			defB, _ := rB["default_effort"].(string)
			if defA != "" && defA == defB && slices.Contains(effInter, defA) {
				rMerged["default_effort"] = defA
			}
			out["reasoning"] = rMerged
		}
	}
	if spA, okA := stringSliceField(a["supported_parameters"]); okA {
		if spB, okB := stringSliceField(b["supported_parameters"]); okB {
			if inter := intersectStrings(spA, spB); len(inter) > 0 {
				out["supported_parameters"] = inter
			}
		}
	}
	if cA, okA := a["capabilities"].(map[string]any); okA {
		if cB, okB := b["capabilities"].(map[string]any); okB {
			cMerged := map[string]any{}
			for k, vA := range cA {
				vB, exists := cB[k]
				if !exists {
					continue
				}
				switch tA := vA.(type) {
				case bool:
					if tB, ok := vB.(bool); ok {
						cMerged[k] = tA && tB
					}
				case string:
					if tB, ok := vB.(string); ok && tA != "" && tA == tB {
						cMerged[k] = tA
					}
				default:
					if sA, okSA := stringSliceField(vA); okSA {
						if sB, okSB := stringSliceField(vB); okSB {
							if inter := intersectStrings(sA, sB); len(inter) > 0 {
								cMerged[k] = inter
							}
						}
					}
				}
			}
			if len(cMerged) > 0 {
				out["capabilities"] = cMerged
			}
		}
	}
	normalizeModelRowCompat(out)
	return out
}

// Discovery and inference use the same permissions and identities. A family
// spanning different weights must not advertise one replica's capabilities
// (or context length) as guarantees for every other replica.
func (p *Proxy) directory(ctx context.Context, targets []InstanceTarget, key *APIKey, want string) ([]map[string]any, bool, bool, bool) {
	p.discover(ctx, targets, false)
	type group struct {
		row      map[string]any
		identity string
		presets  []string
	}
	groups := map[string]*group{}
	var ids []string
	var online, denied, known, canAuto bool
	for _, t := range targets {
		if len(t.models) > 0 {
			online = true
		}
		for i := range t.models {
			m := &t.models[i]
			if want != "" && !matchesEntry(m, want) {
				continue
			}
			known = true
			if !permitsModel(key, m) {
				denied = true
				continue
			}
			if m.Task == "chat" && MatchesModel(key, "auto") {
				canAuto = true
			}
			if want == "auto" {
				continue
			}
			id := m.ID
			if !MatchesModel(key, id) {
				id = m.Exact
			}
			if want != "" {
				id = want
			}
			g := groups[id]
			t.chosen = m
			if g == nil {
				var row map[string]any
				if json.Unmarshal(m.Raw, &row) != nil {
					continue
				}
				row["id"] = id
				if m.Task == "chat" {
					delete(row, "aliases")
					delete(row, "presets")
				} else if key != nil && len(key.AllowedModels) > 0 {
					var aliases []string
					for _, a := range m.Aliases {
						if MatchesModel(key, a) {
							aliases = append(aliases, a)
						}
					}
					row["aliases"] = aliases
				}
				g = &group{row: row, identity: identity(t)}
				groups[id] = g
				ids = append(ids, id)
			} else if m.Task == "chat" && g.identity != identity(t) {
				var nextRow map[string]any
				if json.Unmarshal(m.Raw, &nextRow) != nil {
					nextRow = map[string]any{}
				}
				g.row = intersectHeterogeneousChatRow(g.row, nextRow, id)
			}
			if m.Exact != "" && MatchesModel(key, m.Exact) && !slices.Contains(g.presets, m.Exact) {
				g.presets = append(g.presets, m.Exact)
			}
		}
	}
	rows := make([]map[string]any, 0, len(ids)+1)
	for _, id := range ids {
		g := groups[id]
		if len(g.presets) > 0 {
			g.row["presets"] = g.presets
		}
		normalizeModelRowCompat(g.row)
		rows = append(rows, g.row)
	}
	if canAuto && (want == "" || want == "auto") {
		rows = append(rows, map[string]any{"id": "auto", "object": "model", "task": "chat", "owned_by": "g4", "dynamic": true})
	}
	return rows, online, denied, known
}

func (p *Proxy) serveDirectory(w http.ResponseWriter, r *http.Request, targets []InstanceTarget, key *APIKey, path string) {
	want := strings.TrimPrefix(strings.TrimPrefix(path, "/v1/models"), "/")
	if want != "" && !MatchesModel(key, want) {
		modelMiss(w, want, true, false)
		return
	}
	rows, online, denied, known := p.directory(r.Context(), targets, key, want)
	var payload any = map[string]any{"object": "list", "data": rows, "models": rows}
	if want != "" {
		if len(rows) == 0 {
			modelMiss(w, want, denied, known)
			return
		}
		payload = rows[0]
	} else if !online {
		writeJSONError(w, 502, "upstream_error", "no instance model catalog available")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "private, no-store")
	if len(targets) == 1 {
		w.Header().Set("X-G4-Instance", targets[0].Name)
	}
	if r.Method != http.MethodHead {
		_ = json.NewEncoder(w).Encode(payload)
	}
}
