// Package modelroute shares the immutable, observed /v1/models snapshot between
// Colab health probes and the fleet proxy. Desired bot settings are not a probe.
package modelroute

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/skill"
)

const MaxBytes = 2 << 20

type Entry struct {
	ID         string   `json:"id"`
	Task       string   `json:"task"`
	Aliases    []string `json:"aliases"`
	Endpoints  []string `json:"endpoints"`
	DefaultFor []string `json:"default_for"`
	Status     struct {
		Value string `json:"value"`
	} `json:"status"`
	Comfy struct {
		Ready *bool `json:"assets_ready"`
	} `json:"comfyui"`
	Weights struct {
		File string `json:"file"`
		Repo string `json:"hf_repo"`
	} `json:"weights"`
	Runtime struct {
		Backend string `json:"backend"`
	} `json:"runtime"`
	Raw    json.RawMessage `json:"-"`
	Exact  string          `json:"-"`
	Family string          `json:"-"`
}

func Known(name string) bool {
	if name == "auto" {
		return true
	}
	for _, p := range catalog.ChatPresets() {
		if name == p.Alias || name == p.RouteID() {
			return true
		}
	}
	return false
}

func Parse(body []byte) []Entry {
	var list struct {
		Data []json.RawMessage `json:"data"`
	}
	if json.Unmarshal(body, &list) != nil {
		return nil
	}
	entries := make([]Entry, 0, len(list.Data))
	for _, raw := range list.Data {
		var e Entry
		if json.Unmarshal(raw, &e) != nil || e.ID == "" || e.ID == "auto" {
			continue
		}
		if e.Status.Value == "loading" || e.Status.Value == "error" || (e.Comfy.Ready != nil && !*e.Comfy.Ready) {
			continue
		}
		e.Raw = raw
		if e.Runtime.Backend == "qwen3-audio-server" || e.Task == "speech_to_text" || e.Task == "text_to_speech" || e.Task == "tts" || e.Task == "asr" || e.Task == "automatic_speech_recognition" {
			e.Task = "audio"
		}
		if e.Task == "" {
			e.Task = "chat"
		}
		if e.Task == "chat" {
			e.Family = e.ID
			if p, ok := catalog.MatchChat(e.Weights.File, e.Weights.Repo); ok {
				if Known(e.ID) && e.ID != p.Alias && e.ID != p.RouteID() {
					continue
				}
				e.Exact = p.RouteID()
				e.Family = p.Alias
			}
		}
		entries = append(entries, e)
	}
	return entries
}

type Cache struct {
	mu         sync.Mutex
	base, key  string
	entries    []Entry
	until      time.Time
	busy       chan struct{}
	generation uint64
}

func (c *Cache) Invalidate() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.generation++
	c.until = time.Time{}
	c.entries = nil
}

// Observe reuses an already authenticated health probe for the same URL.
func (c *Cache) Observe(base, key string, entries []Entry) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.generation++
	c.publish(base, key, entries)
}

func (c *Cache) publish(base, key string, entries []Entry) {
	c.base, c.key, c.entries = base, key, entries
	ttl := 15 * time.Second
	if len(entries) == 0 {
		ttl = 2 * time.Second
	}
	c.until = time.Now().Add(ttl)
}

func (c *Cache) Current(base, key string, warm bool) ([]Entry, bool) {
	if c == nil {
		return nil, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	remaining := time.Until(c.until)
	return c.entries, c.base == base && c.key == key && remaining > 0 && (!warm || remaining > 6*time.Second || len(c.entries) == 0)
}

// Load shares one bounded refresh across concurrent cold callers. A late probe
// cannot undo an invalidation or replace a newer health snapshot.
func (c *Cache) Load(ctx context.Context, tr http.RoundTripper, base, key string, warm bool) []Entry {
	if c == nil {
		c = &Cache{}
	}
	for ctx.Err() == nil {
		c.mu.Lock()
		remaining := time.Until(c.until)
		if c.base == base && c.key == key && remaining > 0 && (!warm || remaining > 6*time.Second || len(c.entries) == 0) {
			result := c.entries
			c.mu.Unlock()
			return result
		}
		if wait := c.busy; wait != nil {
			c.mu.Unlock()
			select {
			case <-ctx.Done():
				return nil
			case <-wait:
				continue
			}
		}
		gen := c.generation
		c.busy = make(chan struct{})
		c.mu.Unlock()
		rows := fetch(ctx, tr, base, key)
		c.mu.Lock()
		if gen == c.generation && ctx.Err() == nil {
			c.publish(base, key, rows)
		}
		close(c.busy)
		c.busy = nil
		changed := gen != c.generation
		c.mu.Unlock()
		if !changed {
			return rows
		}
	}
	return nil
}

func fetch(ctx context.Context, tr http.RoundTripper, base, key string) []Entry {
	ctx, cancel := context.WithTimeout(ctx, 6*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(base, "/")+"/v1/models", nil)
	if err != nil {
		return nil
	}
	req.Host = "127.0.0.1"
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	// No redirects: never take an instance credential beyond the configured tunnel.
	resp, err := tr.RoundTrip(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, MaxBytes+1))
	if err != nil || len(raw) > MaxBytes {
		return nil
	}
	return Parse(raw)
}
