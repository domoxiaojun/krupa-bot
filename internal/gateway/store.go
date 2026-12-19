package gateway

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	defaultRetentionDays = 90
	maxRecentEvents      = 2000
	keyPrefixLiteral     = "sk-g4-"
)

// Category constants for metered endpoints.
const (
	CatChat  = "chat"
	CatRAG   = "rag"
	CatImage = "image"
	CatVideo = "video"
	CatAudio = "audio"
	CatOther = "other"
)

// ValidCapabilities lists allowed capability filter values.
var ValidCapabilities = map[string]bool{
	CatChat:  true,
	CatRAG:   true,
	CatImage: true,
	CatVideo: true,
	CatAudio: true,
}

// APIKey represents a virtual API key managed by the gateway.
type APIKey struct {
	ID                  string     `json:"id"`
	Name                string     `json:"name"`
	KeyHash             string     `json:"key_hash"`
	Prefix              string     `json:"prefix"`
	Instance            string     `json:"instance,omitempty"`  // legacy single-instance binding; migrated into Instances
	Instances           []string   `json:"instances,omitempty"` // empty => all instances
	AllowedModels       []string   `json:"allowed_models,omitempty"`
	AllowedCapabilities []string   `json:"allowed_capabilities,omitempty"`
	Enabled             bool       `json:"enabled"`
	ExpiresAt           *time.Time `json:"expires_at,omitempty"`
	CreatedAt           time.Time  `json:"created_at"`
	UpdatedAt           time.Time  `json:"updated_at"`
	LastUsedAt          *time.Time `json:"last_used_at,omitempty"`
	Note                string     `json:"note,omitempty"`
}

// PublicAPIKey is the safe external representation (never exposes KeyHash).
type PublicAPIKey struct {
	ID                  string     `json:"id"`
	Name                string     `json:"name"`
	Prefix              string     `json:"prefix"`
	Instances           []string   `json:"instances"`
	AllowedModels       []string   `json:"allowed_models"`
	AllowedCapabilities []string   `json:"allowed_capabilities"`
	Enabled             bool       `json:"enabled"`
	Expired             bool       `json:"expired"`
	ExpiresAt           *time.Time `json:"expires_at,omitempty"`
	CreatedAt           time.Time  `json:"created_at"`
	UpdatedAt           time.Time  `json:"updated_at"`
	LastUsedAt          *time.Time `json:"last_used_at,omitempty"`
	Note                string     `json:"note,omitempty"`
	Stats               KeyStats   `json:"stats"`
}

// KeyStats summarizes usage for a single key.
type KeyStats struct {
	Requests         int64 `json:"requests"`
	Errors           int64 `json:"errors"`
	PromptTokens     int64 `json:"prompt_tokens"`
	CompletionTokens int64 `json:"completion_tokens"`
	CachedTokens     int64 `json:"cached_tokens"`
	TotalTokens      int64 `json:"total_tokens"`
	MediaCount       int64 `json:"media_count"`
}

// CreateKeyInput specifies fields for creating a virtual API key.
type CreateKeyInput struct {
	Name                string     `json:"name"`
	Instance            string     `json:"instance,omitempty"` // legacy single binding
	Instances           []string   `json:"instances"`          // empty => all instances
	AllowedModels       []string   `json:"allowed_models"`
	AllowedCapabilities []string   `json:"allowed_capabilities"`
	ExpiresAt           *time.Time `json:"expires_at"`
	Note                string     `json:"note"`
}

// UpdateKeyInput specifies mutable fields for patching an existing key.
type UpdateKeyInput struct {
	Name                *string    `json:"name,omitempty"`
	Instance            *string    `json:"instance,omitempty"`  // legacy single binding
	Instances           *[]string  `json:"instances,omitempty"` // nil = unchanged; empty slice = all instances
	AllowedModels       *[]string  `json:"allowed_models,omitempty"`
	AllowedCapabilities *[]string  `json:"allowed_capabilities,omitempty"`
	Enabled             *bool      `json:"enabled,omitempty"`
	ExpiresAt           *time.Time `json:"expires_at,omitempty"`
	ClearExpiry         bool       `json:"clear_expiry,omitempty"`
	Note                *string    `json:"note,omitempty"`
}

// UsageEvent records one metered API request.
type UsageEvent struct {
	Timestamp        time.Time `json:"ts"`
	KeyID            string    `json:"key_id"`
	KeyName          string    `json:"key_name"`
	Instance         string    `json:"instance"`
	Method           string    `json:"method"`
	Path             string    `json:"path"`
	Category         string    `json:"category"`
	Model            string    `json:"model"`
	StatusCode       int       `json:"status"`
	DurationMs       int64     `json:"duration_ms"`
	ReqBytes         int64     `json:"req_bytes"`
	RespBytes        int64     `json:"resp_bytes"`
	Stream           bool      `json:"stream,omitempty"`
	UsageKnown       bool      `json:"usage_known"`
	PromptTokens     int64     `json:"prompt_tokens"`
	CompletionTokens int64     `json:"completion_tokens"`
	CachedTokens     int64     `json:"cached_tokens"`
	TotalTokens      int64     `json:"total_tokens"`
	MediaCount       int       `json:"media_count,omitempty"`
	ClientAborted    bool      `json:"client_aborted,omitempty"`
	Error            string    `json:"error,omitempty"`
}

// AuditEvent records an administrative mutation in the panel.
type AuditEvent struct {
	Timestamp time.Time `json:"ts"`
	Actor     string    `json:"actor"`
	Action    string    `json:"action"`
	Target    string    `json:"target,omitempty"`
	Detail    string    `json:"detail,omitempty"`
}

// AuthStatus categorizes virtual key authentication results.
type AuthStatus int

const (
	AuthNotFound AuthStatus = iota
	AuthOK
	AuthDisabled
	AuthExpired
)

// StatsFilter narrows overview queries.
type StatsFilter struct {
	Range    string // "24h", "7d", "30d", "all"
	Instance string
	KeyID    string
	Model    string
	Category string
	Now      time.Time
}

// LogFilter narrows recent log queries.
type LogFilter struct {
	Limit    int
	KeyID    string
	Instance string
	Model    string
	Category string
	Status   string // "ok", "error", or numeric status
}

// AggregateRow is a single grouped breakdown row.
type AggregateRow struct {
	Name             string `json:"name"`
	Label            string `json:"label,omitempty"`
	Category         string `json:"category,omitempty"`
	Requests         int64  `json:"requests"`
	Errors           int64  `json:"errors"`
	PromptTokens     int64  `json:"prompt_tokens"`
	CompletionTokens int64  `json:"completion_tokens"`
	CachedTokens     int64  `json:"cached_tokens"`
	TotalTokens      int64  `json:"total_tokens"`
	MediaCount       int64  `json:"media_count"`
	AvgLatencyMs     int64  `json:"avg_latency_ms"`
	ReqBytes         int64  `json:"req_bytes"`
	RespBytes        int64  `json:"resp_bytes"`
	totalLatencyMs   int64
}

// TimeBucket holds one time-series point.
type TimeBucket struct {
	Label       string `json:"label"`
	Start       string `json:"start"`
	Requests    int64  `json:"requests"`
	Errors      int64  `json:"errors"`
	TotalTokens int64  `json:"total_tokens"`
	MediaCount  int64  `json:"media_count"`
}

// OverviewTotals holds top-level KPI metrics.
type OverviewTotals struct {
	Requests         int64   `json:"requests"`
	Errors           int64   `json:"errors"`
	SuccessRate      float64 `json:"success_rate"`
	PromptTokens     int64   `json:"prompt_tokens"`
	CompletionTokens int64   `json:"completion_tokens"`
	CachedTokens     int64   `json:"cached_tokens"`
	TotalTokens      int64   `json:"total_tokens"`
	MediaCount       int64   `json:"media_count"`
	AvgLatencyMs     int64   `json:"avg_latency_ms"`
	ReqBytes         int64   `json:"req_bytes"`
	RespBytes        int64   `json:"resp_bytes"`
	ActiveKeys       int     `json:"active_keys"`
	TotalKeys        int     `json:"total_keys"`
}

// OverviewStats is returned by GET /panel/api/overview.
type OverviewStats struct {
	Range      string         `json:"range"`
	Totals     OverviewTotals `json:"totals"`
	Series     []TimeBucket   `json:"series"`
	ByModel    []AggregateRow `json:"by_model"`
	ByCategory []AggregateRow `json:"by_category"`
	ByInstance []AggregateRow `json:"by_instance"`
	ByKey      []AggregateRow `json:"by_key"`
}

// Store manages persistent API keys, usage logs, and in-memory analytics.
type Store struct {
	dir           string
	retentionDays int

	mu          sync.RWMutex
	keys        map[string]*APIKey // id -> key
	hashIndex   map[string]string  // sha256(raw) -> id
	events      []UsageEvent       // loaded retained events (chronological)
	recent      []UsageEvent       // ring-capped tail (chronological)
	lastKeySync time.Time

	fileMu sync.Mutex // serializes JSONL / audit file appends
}

type keysFilePayload struct {
	Version int       `json:"version"`
	Keys    []*APIKey `json:"keys"`
}

// NewStore opens or initializes the gateway data directory.
func NewStore(dir string, retentionDays int) (*Store, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, errors.New("gateway store dir is required")
	}
	if retentionDays <= 0 {
		retentionDays = defaultRetentionDays
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("create gateway dir %s: %w", dir, err)
	}
	s := &Store{
		dir:           dir,
		retentionDays: retentionDays,
		keys:          make(map[string]*APIKey),
		hashIndex:     make(map[string]string),
	}
	if err := s.loadKeys(); err != nil {
		return nil, err
	}
	s.PruneOldFiles(time.Now().UTC())
	if err := s.loadUsageFiles(); err != nil {
		log.Printf("[gateway] warn loading usage history: %v", err)
	}
	return s, nil
}

// Dir returns the store directory path.
func (s *Store) Dir() string {
	return s.dir
}

func (s *Store) keysPath() string {
	return filepath.Join(s.dir, "keys.json")
}

func (s *Store) loadKeys() error {
	raw, err := os.ReadFile(s.keysPath())
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return fmt.Errorf("read keys.json: %w", err)
	}
	var payload keysFilePayload
	if err := json.Unmarshal(raw, &payload); err != nil {
		return fmt.Errorf("parse keys.json: %w", err)
	}
	for _, k := range payload.Keys {
		if k == nil || k.ID == "" || k.KeyHash == "" {
			continue
		}
		cp := cloneKey(k)
		if len(cp.Instances) == 0 && strings.TrimSpace(cp.Instance) != "" {
			cp.Instances = []string{strings.TrimSpace(cp.Instance)}
		}
		cp.Instance = ""
		s.keys[cp.ID] = cp
		s.hashIndex[cp.KeyHash] = cp.ID
	}
	return nil
}

func (s *Store) saveKeysLocked() error {
	list := make([]*APIKey, 0, len(s.keys))
	for _, k := range s.keys {
		list = append(list, cloneKey(k))
	}
	sort.Slice(list, func(i, j int) bool {
		return list[i].CreatedAt.Before(list[j].CreatedAt)
	})
	data, err := json.MarshalIndent(keysFilePayload{
		Version: 1,
		Keys:    list,
	}, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := atomicWriteFile(s.keysPath(), data, 0o600); err != nil {
		return err
	}
	s.lastKeySync = time.Now().UTC()
	return nil
}

func atomicWriteFile(target string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(target)
	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(tmpName)
		}
	}()
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, target); err != nil {
		return err
	}
	ok = true
	return nil
}

func (s *Store) loadUsageFiles() error {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return err
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasPrefix(name, "usage-") && strings.HasSuffix(name, ".jsonl") {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	cutoff := time.Now().UTC().AddDate(0, 0, -s.retentionDays)
	var loaded []UsageEvent
	for _, name := range names {
		p := filepath.Join(s.dir, name)
		f, err := os.Open(p)
		if err != nil {
			log.Printf("[gateway] warn open %s: %v", name, err)
			continue
		}
		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		lineNo := 0
		for scanner.Scan() {
			lineNo++
			line := strings.TrimSpace(scanner.Text())
			if line == "" {
				continue
			}
			var ev UsageEvent
			if err := json.Unmarshal([]byte(line), &ev); err != nil {
				log.Printf("[gateway] warn corrupt jsonl %s:%d: %v (skipping)", name, lineNo, err)
				continue
			}
			if !ev.Timestamp.IsZero() && ev.Timestamp.Before(cutoff) {
				continue
			}
			loaded = append(loaded, ev)
		}
		if err := scanner.Err(); err != nil {
			log.Printf("[gateway] warn scan %s: %v", name, err)
		}
		_ = f.Close()
	}
	s.mu.Lock()
	s.events = loaded
	if len(loaded) > maxRecentEvents {
		s.recent = append([]UsageEvent(nil), loaded[len(loaded)-maxRecentEvents:]...)
	} else {
		s.recent = append([]UsageEvent(nil), loaded...)
	}
	s.mu.Unlock()
	return nil
}

// StartRetentionLoop periodically prunes expired JSONL files and old in-memory events.
func (s *Store) StartRetentionLoop(ctx context.Context) {
	ticker := time.NewTicker(6 * time.Hour)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			s.PruneOldFiles(now.UTC())
		}
	}
}

// PruneOldFiles removes daily JSONL files older than retentionDays and trims memory.
func (s *Store) PruneOldFiles(now time.Time) {
	cutoffDay := now.UTC().AddDate(0, 0, -s.retentionDays).Format("2006-01-02")
	entries, err := os.ReadDir(s.dir)
	if err == nil {
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			name := e.Name()
			if !strings.HasPrefix(name, "usage-") || !strings.HasSuffix(name, ".jsonl") {
				continue
			}
			day := strings.TrimSuffix(strings.TrimPrefix(name, "usage-"), ".jsonl")
			if len(day) == 10 && day < cutoffDay {
				if err := os.Remove(filepath.Join(s.dir, name)); err != nil && !os.IsNotExist(err) {
					log.Printf("[gateway] warn prune %s: %v", name, err)
				}
			}
		}
	}
	cutoffTime := now.UTC().AddDate(0, 0, -s.retentionDays)
	s.mu.Lock()
	if len(s.events) > 0 {
		idx := 0
		for idx < len(s.events) && s.events[idx].Timestamp.Before(cutoffTime) {
			idx++
		}
		if idx > 0 {
			s.events = append([]UsageEvent(nil), s.events[idx:]...)
		}
	}
	s.mu.Unlock()
}

// HashKey returns the lowercase hex SHA-256 hash of a raw API key.
func HashKey(raw string) string {
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])
}

func generateRandomHex(nBytes int) (string, error) {
	buf := make([]byte, nBytes)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(buf), nil
}

func maskKey(raw string) string {
	if len(raw) <= 14 {
		return raw
	}
	return raw[:10] + "..." + raw[len(raw)-4:]
}

func sanitizeStringSlice(in []string) []string {
	var out []string
	seen := make(map[string]bool)
	for _, s := range in {
		v := strings.TrimSpace(s)
		if v == "" || seen[v] {
			continue
		}
		seen[v] = true
		out = append(out, v)
	}
	return out
}

// NormalizeKeyInstances applies legacy single-instance input and normalizes the
// multi-instance binding. An empty/nil result means "all instances".
func NormalizeKeyInstances(list []string, legacySingle string) []string {
	if len(list) == 0 && strings.TrimSpace(legacySingle) != "" {
		list = []string{legacySingle}
	}
	out := sanitizeStringSlice(list)
	for _, v := range out {
		if v == "*" {
			return nil
		}
	}
	return out
}

func sanitizeCapabilities(in []string) ([]string, error) {
	var out []string
	seen := make(map[string]bool)
	for _, s := range in {
		v := strings.ToLower(strings.TrimSpace(s))
		if v == "" {
			continue
		}
		if !ValidCapabilities[v] {
			return nil, fmt.Errorf("未知能力类型: %s", v)
		}
		if !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	return out, nil
}

// CreateKey generates and persists a new virtual API key, returning the key record and one-time plaintext secret.
func (s *Store) CreateKey(in CreateKeyInput) (*APIKey, string, error) {
	name := strings.TrimSpace(in.Name)
	if name == "" {
		return nil, "", errors.New("Key 名称不能为空")
	}
	if len(name) > 80 {
		return nil, "", errors.New("Key 名称不能超过 80 个字符")
	}
	caps, err := sanitizeCapabilities(in.AllowedCapabilities)
	if err != nil {
		return nil, "", err
	}
	idHex, err := generateRandomHex(6)
	if err != nil {
		return nil, "", err
	}
	secHex, err := generateRandomHex(24)
	if err != nil {
		return nil, "", err
	}
	plaintext := keyPrefixLiteral + secHex
	now := time.Now().UTC()
	var exp *time.Time
	if in.ExpiresAt != nil {
		t := in.ExpiresAt.UTC()
		exp = &t
	}
	instances := NormalizeKeyInstances(in.Instances, in.Instance)
	k := &APIKey{
		ID:                  "k_" + idHex,
		Name:                name,
		KeyHash:             HashKey(plaintext),
		Prefix:              maskKey(plaintext),
		Instances:           instances,
		AllowedModels:       sanitizeStringSlice(in.AllowedModels),
		AllowedCapabilities: caps,
		Enabled:             true,
		ExpiresAt:           exp,
		CreatedAt:           now,
		UpdatedAt:           now,
		Note:                strings.TrimSpace(in.Note),
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.keys[k.ID] = k
	s.hashIndex[k.KeyHash] = k.ID
	if err := s.saveKeysLocked(); err != nil {
		delete(s.keys, k.ID)
		delete(s.hashIndex, k.KeyHash)
		return nil, "", err
	}
	return cloneKey(k), plaintext, nil
}

// UpdateKey modifies mutable properties of an existing virtual key.
func (s *Store) UpdateKey(id string, in UpdateKeyInput) (*APIKey, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	orig, ok := s.keys[id]
	if !ok {
		return nil, os.ErrNotExist
	}
	next := cloneKey(orig)
	if in.Name != nil {
		name := strings.TrimSpace(*in.Name)
		if name == "" {
			return nil, errors.New("Key 名称不能为空")
		}
		if len(name) > 80 {
			return nil, errors.New("Key 名称不能超过 80 个字符")
		}
		next.Name = name
	}
	if in.Instances != nil {
		next.Instances = NormalizeKeyInstances(*in.Instances, "")
		next.Instance = ""
	} else if in.Instance != nil {
		next.Instances = NormalizeKeyInstances(nil, *in.Instance)
		next.Instance = ""
	}
	if in.AllowedModels != nil {
		next.AllowedModels = sanitizeStringSlice(*in.AllowedModels)
	}
	if in.AllowedCapabilities != nil {
		caps, err := sanitizeCapabilities(*in.AllowedCapabilities)
		if err != nil {
			return nil, err
		}
		next.AllowedCapabilities = caps
	}
	if in.Enabled != nil {
		next.Enabled = *in.Enabled
	}
	if in.ClearExpiry {
		next.ExpiresAt = nil
	} else if in.ExpiresAt != nil {
		t := in.ExpiresAt.UTC()
		next.ExpiresAt = &t
	}
	if in.Note != nil {
		next.Note = strings.TrimSpace(*in.Note)
	}
	next.UpdatedAt = time.Now().UTC()
	s.keys[id] = next
	if err := s.saveKeysLocked(); err != nil {
		s.keys[id] = orig
		return nil, err
	}
	return cloneKey(next), nil
}

// DeleteKey permanently removes a virtual API key.
func (s *Store) DeleteKey(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	orig, ok := s.keys[id]
	if !ok {
		return os.ErrNotExist
	}
	delete(s.keys, id)
	delete(s.hashIndex, orig.KeyHash)
	if err := s.saveKeysLocked(); err != nil {
		s.keys[id] = orig
		s.hashIndex[orig.KeyHash] = id
		return err
	}
	return nil
}

// GetKey returns a copy of one API key by ID.
func (s *Store) GetKey(id string) (*APIKey, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	k, ok := s.keys[id]
	if !ok {
		return nil, false
	}
	return cloneKey(k), true
}

// AuthenticateKey validates a raw virtual key string and returns its status.
func (s *Store) AuthenticateKey(raw string, now time.Time) (*APIKey, AuthStatus) {
	if raw == "" {
		return nil, AuthNotFound
	}
	h := HashKey(raw)
	s.mu.RLock()
	id, ok := s.hashIndex[h]
	if !ok {
		s.mu.RUnlock()
		return nil, AuthNotFound
	}
	k := s.keys[id]
	if k == nil {
		s.mu.RUnlock()
		return nil, AuthNotFound
	}
	// Extra constant-time compare on hash bytes.
	if subtle.ConstantTimeCompare([]byte(k.KeyHash), []byte(h)) != 1 {
		s.mu.RUnlock()
		return nil, AuthNotFound
	}
	cp := cloneKey(k)
	s.mu.RUnlock()

	if !cp.Enabled {
		return cp, AuthDisabled
	}
	if cp.ExpiresAt != nil && now.UTC().After(*cp.ExpiresAt) {
		return cp, AuthExpired
	}
	return cp, AuthOK
}

// ListPublicKeys returns all keys enriched with aggregated usage stats.
func (s *Store) ListPublicKeys(now time.Time) []PublicAPIKey {
	s.mu.RLock()
	defer s.mu.RUnlock()

	statsByKey := make(map[string]KeyStats)
	for _, ev := range s.events {
		st := statsByKey[ev.KeyID]
		st.Requests++
		if ev.StatusCode >= 400 || ev.StatusCode == 0 {
			st.Errors++
		}
		st.PromptTokens += ev.PromptTokens
		st.CompletionTokens += ev.CompletionTokens
		st.CachedTokens += ev.CachedTokens
		st.TotalTokens += ev.TotalTokens
		st.MediaCount += int64(ev.MediaCount)
		statsByKey[ev.KeyID] = st
	}

	out := make([]PublicAPIKey, 0, len(s.keys))
	for _, k := range s.keys {
		instances := k.Instances
		if instances == nil {
			instances = []string{}
		}
		models := k.AllowedModels
		if models == nil {
			models = []string{}
		}
		caps := k.AllowedCapabilities
		if caps == nil {
			caps = []string{}
		}
		expired := k.ExpiresAt != nil && now.UTC().After(*k.ExpiresAt)
		out = append(out, PublicAPIKey{
			ID:                  k.ID,
			Name:                k.Name,
			Prefix:              k.Prefix,
			Instances:           instances,
			AllowedModels:       models,
			AllowedCapabilities: caps,
			Enabled:             k.Enabled,
			Expired:             expired,
			ExpiresAt:           k.ExpiresAt,
			CreatedAt:           k.CreatedAt,
			UpdatedAt:           k.UpdatedAt,
			LastUsedAt:          k.LastUsedAt,
			Note:                k.Note,
			Stats:               statsByKey[k.ID],
		})
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].CreatedAt.After(out[j].CreatedAt)
	})
	return out
}

// MatchesCapability returns true if the key is permitted to call the given category.
func MatchesCapability(k *APIKey, category string) bool {
	if k == nil || len(k.AllowedCapabilities) == 0 {
		return true
	}
	if category == "" || category == CatOther {
		return true
	}
	for _, allowed := range k.AllowedCapabilities {
		if strings.EqualFold(allowed, category) {
			return true
		}
	}
	return false
}

// MatchesModel returns true if the key is permitted to call the given model name.
func MatchesModel(k *APIKey, model string) bool {
	if k == nil || len(k.AllowedModels) == 0 {
		return true
	}
	m := strings.ToLower(strings.TrimSpace(model))
	if m == "" {
		// If request did not specify a model (e.g., default model), deny only if whitelist is set and no "*" wildcard exists.
		for _, p := range k.AllowedModels {
			if strings.TrimSpace(p) == "*" {
				return true
			}
		}
		return false
	}
	for _, pattern := range k.AllowedModels {
		p := strings.ToLower(strings.TrimSpace(pattern))
		if p == "" {
			continue
		}
		if p == "*" || p == m {
			return true
		}
		if strings.HasSuffix(p, "*") && strings.HasPrefix(m, strings.TrimSuffix(p, "*")) {
			return true
		}
		if strings.HasPrefix(p, "*") && strings.HasSuffix(m, strings.TrimPrefix(p, "*")) {
			return true
		}
	}
	return false
}

// RecordUsage persists a usage event to the daily JSONL file and updates in-memory state.
func (s *Store) RecordUsage(ev UsageEvent) {
	if ev.Timestamp.IsZero() {
		ev.Timestamp = time.Now().UTC()
	} else {
		ev.Timestamp = ev.Timestamp.UTC()
	}
	if ev.TotalTokens == 0 && (ev.PromptTokens > 0 || ev.CompletionTokens > 0) {
		ev.TotalTokens = ev.PromptTokens + ev.CompletionTokens
	}

	line, err := json.Marshal(ev)
	if err == nil {
		line = append(line, '\n')
		dayFile := filepath.Join(s.dir, fmt.Sprintf("usage-%s.jsonl", ev.Timestamp.Format("2006-01-02")))
		s.fileMu.Lock()
		f, ferr := os.OpenFile(dayFile, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if ferr != nil {
			log.Printf("[gateway] warn open usage log %s: %v", dayFile, ferr)
		} else {
			if _, werr := f.Write(line); werr != nil {
				log.Printf("[gateway] warn write usage log %s: %v", dayFile, werr)
			}
			_ = f.Close()
		}
		s.fileMu.Unlock()
	}

	s.mu.Lock()
	s.events = append(s.events, ev)
	s.recent = append(s.recent, ev)
	if len(s.recent) > maxRecentEvents {
		s.recent = s.recent[len(s.recent)-maxRecentEvents:]
	}
	if k, ok := s.keys[ev.KeyID]; ok {
		ts := ev.Timestamp
		k.LastUsedAt = &ts
		// Throttle keys.json sync for LastUsedAt updates to avoid write amplification.
		if time.Since(s.lastKeySync) > 30*time.Second {
			if err := s.saveKeysLocked(); err != nil {
				log.Printf("[gateway] warn sync keys.json last_used: %v", err)
			}
		}
	}
	s.mu.Unlock()
}

// RecordAudit appends an administrative audit event.
func (s *Store) RecordAudit(actor, action, target, detail string) {
	ev := AuditEvent{
		Timestamp: time.Now().UTC(),
		Actor:     actor,
		Action:    action,
		Target:    target,
		Detail:    detail,
	}
	line, err := json.Marshal(ev)
	if err != nil {
		return
	}
	line = append(line, '\n')
	auditFile := filepath.Join(s.dir, "audit.jsonl")
	s.fileMu.Lock()
	defer s.fileMu.Unlock()
	f, err := os.OpenFile(auditFile, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		log.Printf("[gateway] warn open audit.jsonl: %v", err)
		return
	}
	_, _ = f.Write(line)
	_ = f.Close()
}

// QueryOverview aggregates usage metrics for the requested window and filters.
func (s *Store) QueryOverview(f StatsFilter) OverviewStats {
	now := f.Now
	if now.IsZero() {
		now = time.Now().UTC()
	} else {
		now = now.UTC()
	}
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
	default:
		rng = "24h"
		since = now.Add(-24 * time.Hour)
		hourly = true
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	var totals OverviewTotals
	totals.TotalKeys = len(s.keys)
	for _, k := range s.keys {
		if k.Enabled && (k.ExpiresAt == nil || !now.After(*k.ExpiresAt)) {
			totals.ActiveKeys++
		}
	}

	// Pre-initialize time buckets for continuous charts.
	bucketIdx := make(map[string]int)
	var series []TimeBucket
	if hourly {
		startHour := now.Truncate(time.Hour).Add(-23 * time.Hour)
		for i := 0; i < 24; i++ {
			t := startHour.Add(time.Duration(i) * time.Hour)
			key := t.Format("2006-01-02T15")
			bucketIdx[key] = len(series)
			series = append(series, TimeBucket{
				Label: t.Format("15:00"),
				Start: t.Format(time.RFC3339),
			})
		}
	} else if rng == "7d" || rng == "30d" {
		days := 7
		if rng == "30d" {
			days = 30
		}
		startDay := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.UTC).AddDate(0, 0, -(days - 1))
		for i := 0; i < days; i++ {
			t := startDay.AddDate(0, 0, i)
			key := t.Format("2006-01-02")
			bucketIdx[key] = len(series)
			series = append(series, TimeBucket{
				Label: t.Format("01-02"),
				Start: t.Format(time.RFC3339),
			})
		}
	}

	byModel := make(map[string]*AggregateRow)
	byCategory := make(map[string]*AggregateRow)
	byInstance := make(map[string]*AggregateRow)
	byKey := make(map[string]*AggregateRow)
	var totalLatency int64

	for _, ev := range s.events {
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

		isErr := ev.StatusCode >= 400 || ev.StatusCode == 0
		totals.Requests++
		if isErr {
			totals.Errors++
		}
		totals.PromptTokens += ev.PromptTokens
		totals.CompletionTokens += ev.CompletionTokens
		totals.CachedTokens += ev.CachedTokens
		totals.TotalTokens += ev.TotalTokens
		totals.MediaCount += int64(ev.MediaCount)
		totals.ReqBytes += ev.ReqBytes
		totals.RespBytes += ev.RespBytes
		totalLatency += ev.DurationMs

		// Time-series bucket
		var bKey string
		if hourly {
			bKey = ev.Timestamp.UTC().Format("2006-01-02T15")
		} else {
			bKey = ev.Timestamp.UTC().Format("2006-01-02")
		}
		if idx, ok := bucketIdx[bKey]; ok {
			series[idx].Requests++
			if isErr {
				series[idx].Errors++
			}
			series[idx].TotalTokens += ev.TotalTokens
			series[idx].MediaCount += int64(ev.MediaCount)
		} else if rng == "all" {
			t := time.Date(ev.Timestamp.UTC().Year(), ev.Timestamp.UTC().Month(), ev.Timestamp.UTC().Day(), 0, 0, 0, 0, time.UTC)
			bucketIdx[bKey] = len(series)
			b := TimeBucket{
				Label:       t.Format("01-02"),
				Start:       t.Format(time.RFC3339),
				Requests:    1,
				TotalTokens: ev.TotalTokens,
				MediaCount:  int64(ev.MediaCount),
			}
			if isErr {
				b.Errors = 1
			}
			series = append(series, b)
		}

		modelName := ev.Model
		if modelName == "" {
			modelName = "(未指定)"
		}
		addAgg(byModel, modelName, "", ev.Category, ev, isErr)

		catName := ev.Category
		if catName == "" {
			catName = CatOther
		}
		addAgg(byCategory, catName, "", catName, ev, isErr)

		instName := ev.Instance
		if instName == "" {
			instName = "main"
		}
		addAgg(byInstance, instName, "", "", ev, isErr)

		keyLabel := ev.KeyName
		if k, ok := s.keys[ev.KeyID]; ok && k.Name != "" {
			keyLabel = k.Name
		}
		if keyLabel == "" {
			keyLabel = ev.KeyID
		}
		addAgg(byKey, ev.KeyID, keyLabel, "", ev, isErr)
	}

	if totals.Requests > 0 {
		totals.SuccessRate = float64(totals.Requests-totals.Errors) * 100.0 / float64(totals.Requests)
		totals.AvgLatencyMs = totalLatency / totals.Requests
	}

	if rng == "all" {
		sort.Slice(series, func(i, j int) bool {
			return series[i].Start < series[j].Start
		})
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

func addAgg(m map[string]*AggregateRow, name, label, category string, ev UsageEvent, isErr bool) {
	row := m[name]
	if row == nil {
		row = &AggregateRow{Name: name, Label: label, Category: category}
		m[name] = row
	}
	row.Requests++
	if isErr {
		row.Errors++
	}
	row.PromptTokens += ev.PromptTokens
	row.CompletionTokens += ev.CompletionTokens
	row.CachedTokens += ev.CachedTokens
	row.TotalTokens += ev.TotalTokens
	row.MediaCount += int64(ev.MediaCount)
	row.ReqBytes += ev.ReqBytes
	row.RespBytes += ev.RespBytes
	row.totalLatencyMs += ev.DurationMs
}

func finalizeAgg(m map[string]*AggregateRow) []AggregateRow {
	out := make([]AggregateRow, 0, len(m))
	for _, r := range m {
		if r.Requests > 0 {
			r.AvgLatencyMs = r.totalLatencyMs / r.Requests
		}
		out = append(out, *r)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Requests != out[j].Requests {
			return out[i].Requests > out[j].Requests
		}
		return out[i].TotalTokens > out[j].TotalTokens
	})
	return out
}

// QueryLogs returns recent usage events matching the filter, newest first.
func (s *Store) QueryLogs(f LogFilter) []UsageEvent {
	limit := f.Limit
	if limit <= 0 || limit > 500 {
		limit = 100
	}
	s.mu.RLock()
	defer s.mu.RUnlock()

	out := make([]UsageEvent, 0, min(limit, len(s.recent)))
	for i := len(s.recent) - 1; i >= 0 && len(out) < limit; i-- {
		ev := s.recent[i]
		if f.KeyID != "" && ev.KeyID != f.KeyID {
			continue
		}
		if f.Instance != "" && ev.Instance != f.Instance {
			continue
		}
		if f.Category != "" && ev.Category != f.Category {
			continue
		}
		if f.Model != "" && !strings.Contains(strings.ToLower(ev.Model), strings.ToLower(f.Model)) {
			continue
		}
		switch strings.ToLower(strings.TrimSpace(f.Status)) {
		case "ok":
			if ev.StatusCode < 200 || ev.StatusCode >= 400 {
				continue
			}
		case "error":
			if ev.StatusCode >= 200 && ev.StatusCode < 400 {
				continue
			}
		}
		out = append(out, ev)
	}
	return out
}

func cloneKey(k *APIKey) *APIKey {
	if k == nil {
		return nil
	}
	cp := *k
	if k.Instances != nil {
		cp.Instances = append([]string(nil), k.Instances...)
	}
	if k.AllowedModels != nil {
		cp.AllowedModels = append([]string(nil), k.AllowedModels...)
	}
	if k.AllowedCapabilities != nil {
		cp.AllowedCapabilities = append([]string(nil), k.AllowedCapabilities...)
	}
	if k.ExpiresAt != nil {
		t := *k.ExpiresAt
		cp.ExpiresAt = &t
	}
	if k.LastUsedAt != nil {
		t := *k.LastUsedAt
		cp.LastUsedAt = &t
	}
	return &cp
}
