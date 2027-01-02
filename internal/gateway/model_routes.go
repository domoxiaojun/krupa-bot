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
	case "audio":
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
	return slices.Contains(m.Aliases, name)
}

// Only infer the per-instance default advertised by that backend. In
// particular MCP sends "auto" for media, which is not the chat auto row.
func requestMatches(m *modelroute.Entry, name, cat string) bool {
	if cat == CatImage || cat == CatVideo {
		n := strings.ToLower(name)
		if n == "" || n == "auto" || n == "default" || (cat == CatImage && slices.Contains([]string{"dall-e-2", "dall-e-3", "gpt-image", "gpt-image-1"}, n)) || (cat == CatVideo && slices.Contains([]string{"sora", "sora-2", "video"}, n)) {
			return slices.Contains(m.DefaultFor, cat)
		}
		return matchesEntry(m, n)
	}
	if cat == CatAudio {
		switch name {
		case "tts-1", "tts-1-hd", "tts":
			return m.ID == "qwen3-tts"
		case "whisper-1", "asr":
			return m.ID == "qwen3-asr"
		case "tts-design", "voice-design":
			return m.ID == "qwen3-tts-design"
		case "tts-clone", "voice-clone":
			return m.ID == "qwen3-tts-clone"
		case "":
			return m.ID == "qwen3-asr" || m.ID == "qwen3-tts"
		}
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
	p.discover(r.Context(), targets, false)
	var matched []InstanceTarget
	var denied, known bool
	for _, t := range targets {
		for j := range t.models {
			m := &t.models[j]
			if modelCategory(m) != category || !requestMatches(m, name, category) {
				continue
			}
			known = true
			if !permitsModel(key, m) {
				denied = true
				continue
			}
			if !supportsPath(m, path) {
				continue
			}
			t.chosen = m
			matched = append(matched, t)
			break
		}
	}
	if len(matched) == 0 {
		modelMiss(w, name, denied, known || name == "")
		return nil
	}
	return p.rankCandidates(matched)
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
				g.row = map[string]any{"id": id, "object": "model", "task": "chat", "owned_by": "g4", "heterogeneous": true}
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
