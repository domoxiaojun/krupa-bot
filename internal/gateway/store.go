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
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	defaultRetentionDays = 90
	maxRecentEvents      = 2000
	maxRecentAudit       = 300
	maxRetainedEvents    = 100000
	retainedEventsSlack  = 4096
	maxAuditFileBytes    = 8 << 20 // 8 MiB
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
	RateLimitRPM        int        `json:"rate_limit_rpm,omitempty"`    // 0 => unlimited
	MaxConcurrent       int        `json:"max_concurrent,omitempty"`    // 0 => unlimited
	DailyTokenLimit     int64      `json:"daily_token_limit,omitempty"` // 0 => unlimited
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
	RateLimitRPM        int        `json:"rate_limit_rpm"`
	MaxConcurrent       int        `json:"max_concurrent"`
	DailyTokenLimit     int64      `json:"daily_token_limit"`
	TodayTokens         int64      `json:"today_tokens"`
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
	RateLimitRPM        int        `json:"rate_limit_rpm"`
	MaxConcurrent       int        `json:"max_concurrent"`
	DailyTokenLimit     int64      `json:"daily_token_limit"`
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
	RateLimitRPM        *int       `json:"rate_limit_rpm,omitempty"`
	MaxConcurrent       *int       `json:"max_concurrent,omitempty"`
	DailyTokenLimit     *int64     `json:"daily_token_limit,omitempty"`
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
	RequestedModel   string    `json:"requested_model,omitempty"`
	ResolvedModel    string    `json:"resolved_model,omitempty"`
	ModelPreset      string    `json:"model_preset,omitempty"`
	RouteMode        string    `json:"route_mode,omitempty"`
	AffinityHit      bool      `json:"affinity_hit,omitempty"`
	FailedOver       bool      `json:"failed_over,omitempty"`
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
	Label          string `json:"label"`
	Start          string `json:"start"`
	Requests       int64  `json:"requests"`
	Errors         int64  `json:"errors"`
	TotalTokens    int64  `json:"total_tokens"`
	CachedTokens   int64  `json:"cached_tokens,omitempty"`
	MediaCount     int64  `json:"media_count"`
	AvgLatencyMs   int64  `json:"avg_latency_ms"`
	totalLatencyMs int64
}

// OverviewTotals holds top-level KPI metrics.
type OverviewTotals struct {
	Requests         int64   `json:"requests"`
	Errors           int64   `json:"errors"`
	SuccessRate      float64 `json:"success_rate"`
	PromptTokens     int64   `json:"prompt_tokens"`
	CompletionTokens int64   `json:"completion_tokens"`
	CachedTokens     int64   `json:"cached_tokens"`
	CacheHitRate     float64 `json:"cache_hit_rate"`
	TotalTokens      int64   `json:"total_tokens"`
	MediaCount       int64   `json:"media_count"`
	AvgLatencyMs     int64   `json:"avg_latency_ms"`
	P50LatencyMs     int64   `json:"p50_latency_ms"`
	P95LatencyMs     int64   `json:"p95_latency_ms"`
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

type rollupDimKey struct {
	Instance string
	KeyID    string
	Category string
	Model    string
}

type rollupMetrics struct {
	Requests         int64
	Errors           int64
	PromptTokens     int64
	CompletionTokens int64
	CachedTokens     int64
	TotalTokens      int64
	MediaCount       int64
	ReqBytes         int64
	RespBytes        int64
	TotalLatencyMs   int64
	KeyName          string
}

type hourlyBucket struct {
	HourUnix int64
	Rows     map[rollupDimKey]*rollupMetrics
}

// Store manages persistent API keys, usage logs, and in-memory analytics.
type Store struct {
	dir           string
	retentionDays int
	auditMaxBytes int64
	maxEvents     int

	mu             sync.RWMutex
	keys           map[string]*APIKey // id -> key
	hashIndex      map[string]string  // sha256(raw) -> id
	events         []UsageEvent       // bounded retained events (for boundary-hour precision)
	eventsSorted   bool               // true if events are non-decreasing by Timestamp
	eventsTrimmed  bool               // true if older events were dropped due to maxEvents cap
	recent         []UsageEvent       // ring-capped tail (chronological)
	recentAudit    []AuditEvent       // ring-capped recent audit entries (chronological)
	hourlyRollup   map[int64]*hourlyBucket
	dailyRollup    map[int64]*hourlyBucket
	dailyKeyTokens map[int64]map[string]int64
	maxHourUnix    int64
	keyTotals      map[string]*KeyStats
	lastKeySync    time.Time
	keySyncing     bool

	subMu     sync.RWMutex
	nextSubID uint64
	eventSubs map[uint64]chan UsageEvent

	keyWriteMu sync.Mutex // serializes keys.json atomic writes outside s.mu

	fileMu    sync.Mutex // serializes JSONL / audit file appends and daily usageFile handle
	usageDay  string
	usageFile *os.File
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
		dir:            dir,
		retentionDays:  retentionDays,
		auditMaxBytes:  maxAuditFileBytes,
		maxEvents:      maxRetainedEvents,
		keys:           make(map[string]*APIKey),
		hashIndex:      make(map[string]string),
		eventsSorted:   true,
		hourlyRollup:   make(map[int64]*hourlyBucket),
		dailyRollup:    make(map[int64]*hourlyBucket),
		dailyKeyTokens: make(map[int64]map[string]int64),
		keyTotals:      make(map[string]*KeyStats),
		eventSubs:      make(map[uint64]chan UsageEvent),
	}
	if err := s.loadKeys(); err != nil {
		return nil, err
	}
	s.PruneOldFiles(time.Now().UTC())
	if err := s.loadUsageFiles(); err != nil {
		log.Printf("[gateway] warn loading usage history: %v", err)
	}
	s.loadAuditHistory()
	return s, nil
}

// Close closes any open daily usage log file handle.
func (s *Store) Close() error {
	s.fileMu.Lock()
	defer s.fileMu.Unlock()
	if s.usageFile == nil {
		return nil
	}
	err := s.usageFile.Close()
	s.usageFile = nil
	s.usageDay = ""
	return err
}

func (s *Store) effectiveMaxEvents() int {
	if s.maxEvents > 0 {
		return s.maxEvents
	}
	return maxRetainedEvents
}

func (s *Store) effectiveAuditMaxBytes() int64 {
	if s.auditMaxBytes > 0 {
		return s.auditMaxBytes
	}
	return maxAuditFileBytes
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
		normalizeAPIKeyInstances(cp)
		s.keys[cp.ID] = cp
		s.hashIndex[cp.KeyHash] = cp.ID
	}
	return nil
}

// marshalKeysLocked serializes a deep-copied snapshot of keys.json while s.mu is held (read or write).
func (s *Store) marshalKeysLocked() ([]byte, error) {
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
		return nil, err
	}
	return append(data, '\n'), nil
}

// flushKeysSnapshot writes the latest keys.json snapshot to disk outside s.mu.
func (s *Store) flushKeysSnapshot() {
	s.keyWriteMu.Lock()
	defer s.keyWriteMu.Unlock()

	s.mu.RLock()
	data, err := s.marshalKeysLocked()
	s.mu.RUnlock()

	if err == nil {
		err = atomicWriteFile(s.keysPath(), data, 0o600)
	}

	s.mu.Lock()
	if err != nil {
		log.Printf("[gateway] warn sync keys.json last_used: %v", err)
	} else {
		s.lastKeySync = time.Now().UTC()
	}
	s.keySyncing = false
	s.mu.Unlock()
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

func (s *Store) addToRollupLocked(ev UsageEvent) {
	ts := ev.Timestamp.UTC()
	hourUnix := ts.Truncate(time.Hour).Unix()
	dayUnix := utcDayStartUnix(hourUnix)
	dim := rollupDimKey{
		Instance: ev.Instance,
		KeyID:    ev.KeyID,
		Category: ev.Category,
		Model:    ev.Model,
	}
	isErr := ev.StatusCode >= 400 || ev.StatusCode == 0

	addBucket := func(m map[int64]*hourlyBucket, key int64) {
		bucket := m[key]
		if bucket == nil {
			bucket = &hourlyBucket{
				HourUnix: key,
				Rows:     make(map[rollupDimKey]*rollupMetrics),
			}
			m[key] = bucket
		}
		rm := bucket.Rows[dim]
		if rm == nil {
			rm = &rollupMetrics{KeyName: ev.KeyName}
			bucket.Rows[dim] = rm
		} else if ev.KeyName != "" && rm.KeyName == "" {
			rm.KeyName = ev.KeyName
		}
		rm.Requests++
		if isErr {
			rm.Errors++
		}
		rm.PromptTokens += ev.PromptTokens
		rm.CompletionTokens += ev.CompletionTokens
		rm.CachedTokens += ev.CachedTokens
		rm.TotalTokens += ev.TotalTokens
		rm.MediaCount += int64(ev.MediaCount)
		rm.ReqBytes += ev.ReqBytes
		rm.RespBytes += ev.RespBytes
		rm.TotalLatencyMs += ev.DurationMs
	}

	if s.hourlyRollup == nil {
		s.hourlyRollup = make(map[int64]*hourlyBucket)
	}
	if s.dailyRollup == nil {
		s.dailyRollup = make(map[int64]*hourlyBucket)
	}
	if s.dailyKeyTokens == nil {
		s.dailyKeyTokens = make(map[int64]map[string]int64)
	}
	addBucket(s.hourlyRollup, hourUnix)
	addBucket(s.dailyRollup, dayUnix)
	if hourUnix > s.maxHourUnix {
		s.maxHourUnix = hourUnix
	}

	if ev.TotalTokens > 0 {
		dk := s.dailyKeyTokens[dayUnix]
		if dk == nil {
			dk = make(map[string]int64)
			s.dailyKeyTokens[dayUnix] = dk
		}
		dk[ev.KeyID] += ev.TotalTokens
	}

	kt := s.keyTotals[ev.KeyID]
	if kt == nil {
		kt = &KeyStats{}
		s.keyTotals[ev.KeyID] = kt
	}
	kt.Requests++
	if isErr {
		kt.Errors++
	}
	kt.PromptTokens += ev.PromptTokens
	kt.CompletionTokens += ev.CompletionTokens
	kt.CachedTokens += ev.CachedTokens
	kt.TotalTokens += ev.TotalTokens
	kt.MediaCount += int64(ev.MediaCount)
}

func (s *Store) rebuildDerivedRollupsLocked() {
	totals := make(map[string]*KeyStats, len(s.keyTotals))
	daily := make(map[int64]*hourlyBucket)
	dailyTok := make(map[int64]map[string]int64)
	var maxHour int64
	for hourUnix, bucket := range s.hourlyRollup {
		if hourUnix > maxHour {
			maxHour = hourUnix
		}
		dayUnix := utcDayStartUnix(hourUnix)
		db := daily[dayUnix]
		if db == nil {
			db = &hourlyBucket{
				HourUnix: dayUnix,
				Rows:     make(map[rollupDimKey]*rollupMetrics),
			}
			daily[dayUnix] = db
		}
		for dim, rm := range bucket.Rows {
			kt := totals[dim.KeyID]
			if kt == nil {
				kt = &KeyStats{}
				totals[dim.KeyID] = kt
			}
			kt.Requests += rm.Requests
			kt.Errors += rm.Errors
			kt.PromptTokens += rm.PromptTokens
			kt.CompletionTokens += rm.CompletionTokens
			kt.CachedTokens += rm.CachedTokens
			kt.TotalTokens += rm.TotalTokens
			kt.MediaCount += rm.MediaCount

			dm := db.Rows[dim]
			if dm == nil {
				dm = &rollupMetrics{KeyName: rm.KeyName}
				db.Rows[dim] = dm
			} else if dm.KeyName == "" && rm.KeyName != "" {
				dm.KeyName = rm.KeyName
			}
			dm.Requests += rm.Requests
			dm.Errors += rm.Errors
			dm.PromptTokens += rm.PromptTokens
			dm.CompletionTokens += rm.CompletionTokens
			dm.CachedTokens += rm.CachedTokens
			dm.TotalTokens += rm.TotalTokens
			dm.MediaCount += rm.MediaCount
			dm.ReqBytes += rm.ReqBytes
			dm.RespBytes += rm.RespBytes
			dm.TotalLatencyMs += rm.TotalLatencyMs

			if rm.TotalTokens > 0 {
				dk := dailyTok[dayUnix]
				if dk == nil {
					dk = make(map[string]int64)
					dailyTok[dayUnix] = dk
				}
				dk[dim.KeyID] += rm.TotalTokens
			}
		}
	}
	s.keyTotals = totals
	s.dailyRollup = daily
	s.dailyKeyTokens = dailyTok
	s.maxHourUnix = maxHour
}

func (s *Store) appendEventLocked(ev UsageEvent) {
	s.addToRollupLocked(ev)

	if len(s.events) > 0 && ev.Timestamp.Before(s.events[len(s.events)-1].Timestamp) {
		s.eventsSorted = false
	}
	s.events = append(s.events, ev)
	limit := s.effectiveMaxEvents()
	slack := retainedEventsSlack
	if slack > limit {
		slack = limit
	}
	if len(s.events) >= limit+slack {
		if !s.eventsSorted {
			sort.SliceStable(s.events, func(i, j int) bool {
				return s.events[i].Timestamp.Before(s.events[j].Timestamp)
			})
			s.eventsSorted = true
		}
		drop := len(s.events) - limit
		copy(s.events, s.events[drop:])
		clear(s.events[limit:])
		s.events = s.events[:limit]
		s.eventsTrimmed = true
	}

	s.recent = append(s.recent, ev)
	if len(s.recent) > maxRecentEvents {
		drop := len(s.recent) - maxRecentEvents
		copy(s.recent, s.recent[drop:])
		clear(s.recent[maxRecentEvents:])
		s.recent = s.recent[:maxRecentEvents]
	}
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

	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = nil
	s.recent = nil
	s.eventsSorted = true
	s.eventsTrimmed = false
	s.hourlyRollup = make(map[int64]*hourlyBucket)
	s.dailyRollup = make(map[int64]*hourlyBucket)
	s.dailyKeyTokens = make(map[int64]map[string]int64)
	s.maxHourUnix = 0
	s.keyTotals = make(map[string]*KeyStats)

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
			if !ev.Timestamp.IsZero() {
				ev.Timestamp = ev.Timestamp.UTC()
				if ev.Timestamp.Before(cutoff) {
					continue
				}
			}
			s.appendEventLocked(ev)
		}
		if err := scanner.Err(); err != nil {
			log.Printf("[gateway] warn scan %s: %v", name, err)
		}
		_ = f.Close()
	}

	limit := s.effectiveMaxEvents()
	if len(s.events) > limit {
		if !s.eventsSorted {
			sort.SliceStable(s.events, func(i, j int) bool {
				return s.events[i].Timestamp.Before(s.events[j].Timestamp)
			})
			s.eventsSorted = true
		}
		drop := len(s.events) - limit
		copy(s.events, s.events[drop:])
		clear(s.events[limit:])
		s.events = s.events[:limit]
		s.eventsTrimmed = true
	}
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
				s.fileMu.Lock()
				if s.usageFile != nil && s.usageDay == day {
					_ = s.usageFile.Close()
					s.usageFile = nil
					s.usageDay = ""
				}
				s.fileMu.Unlock()
				if err := os.Remove(filepath.Join(s.dir, name)); err != nil && !os.IsNotExist(err) {
					log.Printf("[gateway] warn prune %s: %v", name, err)
				}
			}
		}
	}

	cutoffTime := now.UTC().AddDate(0, 0, -s.retentionDays)
	cutoffHour := cutoffTime.Truncate(time.Hour)
	cutoffHourUnix := cutoffHour.Unix()
	cutoffHourEnd := cutoffHour.Add(time.Hour)

	s.mu.Lock()
	defer s.mu.Unlock()

	boundaryCovered := !s.eventsTrimmed || (len(s.events) > 0 && !s.events[0].Timestamp.After(cutoffTime))

	if len(s.events) > 0 {
		if s.eventsSorted {
			idx := sort.Search(len(s.events), func(i int) bool {
				return !s.events[i].Timestamp.Before(cutoffTime)
			})
			if idx > 0 {
				remain := len(s.events) - idx
				copy(s.events, s.events[idx:])
				clear(s.events[remain:])
				s.events = s.events[:remain]
			}
		} else {
			w := 0
			for _, ev := range s.events {
				if !ev.Timestamp.Before(cutoffTime) {
					s.events[w] = ev
					w++
				}
			}
			if w < len(s.events) {
				clear(s.events[w:])
				s.events = s.events[:w]
			}
		}
	}

	if len(s.recent) > 0 {
		w := 0
		for _, ev := range s.recent {
			if !ev.Timestamp.Before(cutoffTime) {
				s.recent[w] = ev
				w++
			}
		}
		if w < len(s.recent) {
			clear(s.recent[w:])
			s.recent = s.recent[:w]
		}
	}

	rollupChanged := false
	for hourUnix := range s.hourlyRollup {
		if hourUnix < cutoffHourUnix {
			delete(s.hourlyRollup, hourUnix)
			rollupChanged = true
		}
	}

	// Recompute the boundary hour rollup precisely if cutoffTime falls mid-hour and events cover it.
	if !cutoffTime.Equal(cutoffHour) && boundaryCovered {
		if _, exists := s.hourlyRollup[cutoffHourUnix]; exists {
			rebuilt := &hourlyBucket{
				HourUnix: cutoffHourUnix,
				Rows:     make(map[rollupDimKey]*rollupMetrics),
			}
			addEv := func(ev UsageEvent) {
				dim := rollupDimKey{
					Instance: ev.Instance,
					KeyID:    ev.KeyID,
					Category: ev.Category,
					Model:    ev.Model,
				}
				rm := rebuilt.Rows[dim]
				if rm == nil {
					rm = &rollupMetrics{KeyName: ev.KeyName}
					rebuilt.Rows[dim] = rm
				} else if ev.KeyName != "" && rm.KeyName == "" {
					rm.KeyName = ev.KeyName
				}
				isErr := ev.StatusCode >= 400 || ev.StatusCode == 0
				rm.Requests++
				if isErr {
					rm.Errors++
				}
				rm.PromptTokens += ev.PromptTokens
				rm.CompletionTokens += ev.CompletionTokens
				rm.CachedTokens += ev.CachedTokens
				rm.TotalTokens += ev.TotalTokens
				rm.MediaCount += int64(ev.MediaCount)
				rm.ReqBytes += ev.ReqBytes
				rm.RespBytes += ev.RespBytes
				rm.TotalLatencyMs += ev.DurationMs
			}
			if s.eventsSorted {
				start := sort.Search(len(s.events), func(i int) bool {
					return !s.events[i].Timestamp.Before(cutoffTime)
				})
				for i := start; i < len(s.events) && s.events[i].Timestamp.Before(cutoffHourEnd); i++ {
					addEv(s.events[i])
				}
			} else {
				for _, ev := range s.events {
					if !ev.Timestamp.Before(cutoffTime) && ev.Timestamp.Before(cutoffHourEnd) {
						addEv(ev)
					}
				}
			}
			if len(rebuilt.Rows) == 0 {
				delete(s.hourlyRollup, cutoffHourUnix)
			} else {
				s.hourlyRollup[cutoffHourUnix] = rebuilt
			}
			rollupChanged = true
		}
	}

	if rollupChanged {
		s.rebuildDerivedRollupsLocked()
	}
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

func normalizeUpdateKeyInstances(instances *[]string, legacySingle *string) ([]string, bool) {
	if instances != nil {
		return NormalizeKeyInstances(*instances, ""), true
	}
	if legacySingle != nil {
		return NormalizeKeyInstances(nil, *legacySingle), true
	}
	return nil, false
}

func normalizeAPIKeyInstances(k *APIKey) {
	if k == nil {
		return
	}
	k.Instances = NormalizeKeyInstances(k.Instances, k.Instance)
	k.Instance = ""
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
	if in.RateLimitRPM < 0 || in.MaxConcurrent < 0 || in.DailyTokenLimit < 0 {
		return nil, "", errors.New("限流与配额参数不能为负数")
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
		RateLimitRPM:        in.RateLimitRPM,
		MaxConcurrent:       in.MaxConcurrent,
		DailyTokenLimit:     in.DailyTokenLimit,
		Enabled:             true,
		ExpiresAt:           exp,
		CreatedAt:           now,
		UpdatedAt:           now,
		Note:                strings.TrimSpace(in.Note),
	}

	s.keyWriteMu.Lock()
	defer s.keyWriteMu.Unlock()

	s.mu.Lock()
	s.keys[k.ID] = k
	s.hashIndex[k.KeyHash] = k.ID
	data, err := s.marshalKeysLocked()
	if err != nil {
		delete(s.keys, k.ID)
		delete(s.hashIndex, k.KeyHash)
		s.mu.Unlock()
		return nil, "", err
	}
	cp := cloneKey(k)
	s.mu.Unlock()

	if err := atomicWriteFile(s.keysPath(), data, 0o600); err != nil {
		s.mu.Lock()
		delete(s.keys, k.ID)
		delete(s.hashIndex, k.KeyHash)
		s.mu.Unlock()
		return nil, "", err
	}
	s.mu.Lock()
	s.lastKeySync = time.Now().UTC()
	s.mu.Unlock()
	return cp, plaintext, nil
}

// UpdateKey modifies mutable properties of an existing virtual key.
func (s *Store) UpdateKey(id string, in UpdateKeyInput) (*APIKey, error) {
	s.keyWriteMu.Lock()
	defer s.keyWriteMu.Unlock()

	s.mu.Lock()
	orig, ok := s.keys[id]
	if !ok {
		s.mu.Unlock()
		return nil, os.ErrNotExist
	}
	next := cloneKey(orig)
	if in.Name != nil {
		name := strings.TrimSpace(*in.Name)
		if name == "" {
			s.mu.Unlock()
			return nil, errors.New("Key 名称不能为空")
		}
		if len(name) > 80 {
			s.mu.Unlock()
			return nil, errors.New("Key 名称不能超过 80 个字符")
		}
		next.Name = name
	}
	if insts, ok := normalizeUpdateKeyInstances(in.Instances, in.Instance); ok {
		next.Instances = insts
		next.Instance = ""
	}
	if in.AllowedModels != nil {
		next.AllowedModels = sanitizeStringSlice(*in.AllowedModels)
	}
	if in.AllowedCapabilities != nil {
		caps, err := sanitizeCapabilities(*in.AllowedCapabilities)
		if err != nil {
			s.mu.Unlock()
			return nil, err
		}
		next.AllowedCapabilities = caps
	}
	if in.RateLimitRPM != nil {
		if *in.RateLimitRPM < 0 {
			s.mu.Unlock()
			return nil, errors.New("RPM 限流不能为负数")
		}
		next.RateLimitRPM = *in.RateLimitRPM
	}
	if in.MaxConcurrent != nil {
		if *in.MaxConcurrent < 0 {
			s.mu.Unlock()
			return nil, errors.New("并发上限不能为负数")
		}
		next.MaxConcurrent = *in.MaxConcurrent
	}
	if in.DailyTokenLimit != nil {
		if *in.DailyTokenLimit < 0 {
			s.mu.Unlock()
			return nil, errors.New("日 Token 配额不能为负数")
		}
		next.DailyTokenLimit = *in.DailyTokenLimit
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
	data, err := s.marshalKeysLocked()
	if err != nil {
		s.keys[id] = orig
		s.mu.Unlock()
		return nil, err
	}
	cp := cloneKey(next)
	s.mu.Unlock()

	if err := atomicWriteFile(s.keysPath(), data, 0o600); err != nil {
		s.mu.Lock()
		s.keys[id] = orig
		s.mu.Unlock()
		return nil, err
	}
	s.mu.Lock()
	s.lastKeySync = time.Now().UTC()
	s.mu.Unlock()
	return cp, nil
}

// DeleteKey permanently removes a virtual API key.
func (s *Store) DeleteKey(id string) error {
	s.keyWriteMu.Lock()
	defer s.keyWriteMu.Unlock()

	s.mu.Lock()
	orig, ok := s.keys[id]
	if !ok {
		s.mu.Unlock()
		return os.ErrNotExist
	}
	delete(s.keys, id)
	delete(s.hashIndex, orig.KeyHash)
	data, err := s.marshalKeysLocked()
	if err != nil {
		s.keys[id] = orig
		s.hashIndex[orig.KeyHash] = id
		s.mu.Unlock()
		return err
	}
	s.mu.Unlock()

	if err := atomicWriteFile(s.keysPath(), data, 0o600); err != nil {
		s.mu.Lock()
		s.keys[id] = orig
		s.hashIndex[orig.KeyHash] = id
		s.mu.Unlock()
		return err
	}
	s.mu.Lock()
	s.lastKeySync = time.Now().UTC()
	s.mu.Unlock()
	return nil
}

// RotateKey replaces the secret value of an existing key while preserving its ID, policies, and usage history.
func (s *Store) RotateKey(id string) (*APIKey, string, error) {
	secHex, err := generateRandomHex(24)
	if err != nil {
		return nil, "", err
	}
	plaintext := keyPrefixLiteral + secHex
	newHash := HashKey(plaintext)
	newPrefix := maskKey(plaintext)

	s.keyWriteMu.Lock()
	defer s.keyWriteMu.Unlock()

	s.mu.Lock()
	orig, ok := s.keys[id]
	if !ok {
		s.mu.Unlock()
		return nil, "", os.ErrNotExist
	}
	next := cloneKey(orig)
	next.KeyHash = newHash
	next.Prefix = newPrefix
	next.UpdatedAt = time.Now().UTC()

	delete(s.hashIndex, orig.KeyHash)
	s.keys[id] = next
	s.hashIndex[newHash] = id
	data, err := s.marshalKeysLocked()
	if err != nil {
		delete(s.hashIndex, newHash)
		s.keys[id] = orig
		s.hashIndex[orig.KeyHash] = id
		s.mu.Unlock()
		return nil, "", err
	}
	cp := cloneKey(next)
	s.mu.Unlock()

	if err := atomicWriteFile(s.keysPath(), data, 0o600); err != nil {
		s.mu.Lock()
		delete(s.hashIndex, newHash)
		s.keys[id] = orig
		s.hashIndex[orig.KeyHash] = id
		s.mu.Unlock()
		return nil, "", err
	}
	s.mu.Lock()
	s.lastKeySync = time.Now().UTC()
	s.mu.Unlock()
	return cp, plaintext, nil
}

// TodayTokens returns the total tokens consumed by keyID during the current UTC day in O(1).
func (s *Store) TodayTokens(keyID string, now time.Time) int64 {
	if keyID == "" {
		return 0
	}
	dayUnix := utcDayStartUnix(now.UTC().Unix())
	s.mu.RLock()
	defer s.mu.RUnlock()
	if dk := s.dailyKeyTokens[dayUnix]; dk != nil {
		return dk[keyID]
	}
	return 0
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

	todayUnix := utcDayStartUnix(now.UTC().Unix())
	todayMap := s.dailyKeyTokens[todayUnix]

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
		var stats KeyStats
		if kt := s.keyTotals[k.ID]; kt != nil {
			stats = *kt
		}
		var todayTok int64
		if todayMap != nil {
			todayTok = todayMap[k.ID]
		}
		out = append(out, PublicAPIKey{
			ID:                  k.ID,
			Name:                k.Name,
			Prefix:              k.Prefix,
			Instances:           instances,
			AllowedModels:       models,
			AllowedCapabilities: caps,
			RateLimitRPM:        k.RateLimitRPM,
			MaxConcurrent:       k.MaxConcurrent,
			DailyTokenLimit:     k.DailyTokenLimit,
			TodayTokens:         todayTok,
			Enabled:             k.Enabled,
			Expired:             expired,
			ExpiresAt:           k.ExpiresAt,
			CreatedAt:           k.CreatedAt,
			UpdatedAt:           k.UpdatedAt,
			LastUsedAt:          k.LastUsedAt,
			Note:                k.Note,
			Stats:               stats,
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

func (s *Store) appendUsageLine(day string, line []byte) {
	s.fileMu.Lock()
	defer s.fileMu.Unlock()

	if s.usageFile != nil && s.usageDay != day {
		_ = s.usageFile.Close()
		s.usageFile = nil
		s.usageDay = ""
	}
	if s.usageFile == nil {
		dayFile := filepath.Join(s.dir, fmt.Sprintf("usage-%s.jsonl", day))
		f, err := os.OpenFile(dayFile, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			log.Printf("[gateway] warn open usage log %s: %v", dayFile, err)
			return
		}
		s.usageFile = f
		s.usageDay = day
	}
	if _, err := s.usageFile.Write(line); err != nil {
		log.Printf("[gateway] warn write usage log usage-%s.jsonl: %v", day, err)
		_ = s.usageFile.Close()
		s.usageFile = nil
		s.usageDay = ""
	}
}

// SubscribeEvents registers a non-blocking live subscriber for newly recorded usage events.
func (s *Store) SubscribeEvents(bufSize int) (uint64, <-chan UsageEvent) {
	if bufSize <= 0 {
		bufSize = 64
	}
	ch := make(chan UsageEvent, bufSize)
	s.subMu.Lock()
	if s.eventSubs == nil {
		s.eventSubs = make(map[uint64]chan UsageEvent)
	}
	s.nextSubID++
	id := s.nextSubID
	s.eventSubs[id] = ch
	s.subMu.Unlock()
	return id, ch
}

// UnsubscribeEvents removes a live subscriber without blocking producers.
func (s *Store) UnsubscribeEvents(id uint64) {
	s.subMu.Lock()
	delete(s.eventSubs, id)
	s.subMu.Unlock()
}

func (s *Store) broadcastEvent(ev UsageEvent) {
	s.subMu.RLock()
	if len(s.eventSubs) == 0 {
		s.subMu.RUnlock()
		return
	}
	for _, ch := range s.eventSubs {
		select {
		case ch <- ev:
		default:
			// Slow subscriber: drop rather than stall proxy path.
		}
	}
	s.subMu.RUnlock()
}

func (s *Store) loadAuditHistory() {
	var list []AuditEvent
	for _, name := range []string{"audit.jsonl.1", "audit.jsonl"} {
		auditFile := filepath.Join(s.dir, name)
		f, err := os.Open(auditFile)
		if err != nil {
			continue
		}
		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 0, 16*1024), 256*1024)
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line == "" {
				continue
			}
			var ev AuditEvent
			if json.Unmarshal([]byte(line), &ev) == nil {
				list = append(list, ev)
			}
		}
		_ = f.Close()
	}
	if len(list) > maxRecentAudit {
		list = list[len(list)-maxRecentAudit:]
	}
	s.mu.Lock()
	s.recentAudit = list
	s.mu.Unlock()
}

// QueryAudit returns recent admin audit events, newest first.
func (s *Store) QueryAudit(limit int) []AuditEvent {
	if limit <= 0 || limit > maxRecentAudit {
		limit = 80
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	n := min(limit, len(s.recentAudit))
	out := make([]AuditEvent, 0, n)
	for i := len(s.recentAudit) - 1; i >= 0 && len(out) < n; i-- {
		out = append(out, s.recentAudit[i])
	}
	return out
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

	if line, err := json.Marshal(ev); err == nil {
		line = append(line, '\n')
		s.appendUsageLine(ev.Timestamp.Format("2006-01-02"), line)
	}

	needKeySync := false
	s.mu.Lock()
	s.appendEventLocked(ev)
	if k, ok := s.keys[ev.KeyID]; ok {
		ts := ev.Timestamp
		k.LastUsedAt = &ts
		// Throttle keys.json sync for LastUsedAt updates to avoid write amplification,
		// and perform fsync outside s.mu so /v1/* auth is never blocked.
		if !s.keySyncing && time.Since(s.lastKeySync) > 30*time.Second {
			s.keySyncing = true
			needKeySync = true
		}
	}
	s.mu.Unlock()

	s.broadcastEvent(ev)

	if needKeySync {
		s.flushKeysSnapshot()
	}
}

// RecordAudit appends an administrative audit event, atomically rotating audit.jsonl at 8 MiB.
func (s *Store) RecordAudit(actor, action, target, detail string) {
	ev := AuditEvent{
		Timestamp: time.Now().UTC(),
		Actor:     actor,
		Action:    action,
		Target:    target,
		Detail:    detail,
	}
	s.mu.Lock()
	s.recentAudit = append(s.recentAudit, ev)
	if len(s.recentAudit) > maxRecentAudit {
		drop := len(s.recentAudit) - maxRecentAudit
		copy(s.recentAudit, s.recentAudit[drop:])
		clear(s.recentAudit[maxRecentAudit:])
		s.recentAudit = s.recentAudit[:maxRecentAudit]
	}
	s.mu.Unlock()

	line, err := json.Marshal(ev)
	if err != nil {
		return
	}
	line = append(line, '\n')
	auditFile := filepath.Join(s.dir, "audit.jsonl")
	limit := s.effectiveAuditMaxBytes()

	s.fileMu.Lock()
	defer s.fileMu.Unlock()
	if info, serr := os.Stat(auditFile); serr == nil && info.Size() > 0 {
		if info.Size() >= limit || info.Size()+int64(len(line)) > limit {
			if rerr := os.Rename(auditFile, auditFile+".1"); rerr != nil {
				log.Printf("[gateway] warn rotate audit.jsonl: %v", rerr)
			}
		}
	}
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

	// Pre-initialize time buckets for continuous charts using integer Unix keys
	// to avoid repeated time.Format allocations in the hot rollup loop.
	bucketIdx := make(map[int64]int)
	var series []TimeBucket
	if hourly {
		startHour := now.Truncate(time.Hour).Add(-23 * time.Hour)
		series = make([]TimeBucket, 0, 24)
		for i := 0; i < 24; i++ {
			t := startHour.Add(time.Duration(i) * time.Hour)
			bucketIdx[t.Unix()] = len(series)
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
		series = make([]TimeBucket, 0, days)
		for i := 0; i < days; i++ {
			t := startDay.AddDate(0, 0, i)
			bucketIdx[t.Unix()] = len(series)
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

	matchesDim := func(instance, keyID, category, model string) bool {
		if f.Instance != "" && instance != f.Instance {
			return false
		}
		if f.KeyID != "" && keyID != f.KeyID {
			return false
		}
		if f.Category != "" && category != f.Category {
			return false
		}
		if f.Model != "" && !strings.EqualFold(model, f.Model) {
			return false
		}
		return true
	}

	addSeriesBucket := func(bKey int64, reqs, errs, tokens, cached, media, latencyMs int64) {
		if idx, ok := bucketIdx[bKey]; ok {
			series[idx].Requests += reqs
			series[idx].Errors += errs
			series[idx].TotalTokens += tokens
			series[idx].CachedTokens += cached
			series[idx].MediaCount += media
			series[idx].totalLatencyMs += latencyMs
		} else if rng == "all" {
			t := time.Unix(bKey, 0).UTC()
			bucketIdx[bKey] = len(series)
			series = append(series, TimeBucket{
				Label:          t.Format("01-02"),
				Start:          t.Format(time.RFC3339),
				Requests:       reqs,
				Errors:         errs,
				TotalTokens:    tokens,
				CachedTokens:   cached,
				MediaCount:     media,
				totalLatencyMs: latencyMs,
			})
		}
	}

	accumulateMetrics := func(bKey int64, dim rollupDimKey, rm rollupMetrics) {
		totals.Requests += rm.Requests
		totals.Errors += rm.Errors
		totals.PromptTokens += rm.PromptTokens
		totals.CompletionTokens += rm.CompletionTokens
		totals.CachedTokens += rm.CachedTokens
		totals.TotalTokens += rm.TotalTokens
		totals.MediaCount += rm.MediaCount
		totals.ReqBytes += rm.ReqBytes
		totals.RespBytes += rm.RespBytes
		totalLatency += rm.TotalLatencyMs

		addSeriesBucket(bKey, rm.Requests, rm.Errors, rm.TotalTokens, rm.CachedTokens, rm.MediaCount, rm.TotalLatencyMs)

		modelName := dim.Model
		if modelName == "" {
			modelName = "(未指定)"
		}
		addAggMetrics(byModel, modelName, "", dim.Category, rm)

		catName := dim.Category
		if catName == "" {
			catName = CatOther
		}
		addAggMetrics(byCategory, catName, "", catName, rm)

		instName := dim.Instance
		if instName == "" {
			instName = "main"
		}
		addAggMetrics(byInstance, instName, "", "", rm)

		keyLabel := rm.KeyName
		if k, ok := s.keys[dim.KeyID]; ok && k.Name != "" {
			keyLabel = k.Name
		}
		if keyLabel == "" {
			keyLabel = dim.KeyID
		}
		addAggMetrics(byKey, dim.KeyID, keyLabel, "", rm)
	}

	sinceHour := since.Truncate(time.Hour)
	sinceHourUnix := sinceHour.Unix()
	skipBoundaryRollup := false

	// When since falls mid-hour and retained events cover that boundary hour,
	// compute the boundary hour precisely from s.events to match nanosecond cutoff semantics.
	if !since.IsZero() && !since.Equal(sinceHour) {
		if _, hasBoundaryBucket := s.hourlyRollup[sinceHourUnix]; hasBoundaryBucket {
			boundaryCovered := !s.eventsTrimmed || (len(s.events) > 0 && !s.events[0].Timestamp.After(since))
			if boundaryCovered {
				skipBoundaryRollup = true
				sinceHourEnd := sinceHour.Add(time.Hour)
				bKey := utcDayStartUnix(sinceHourUnix)
				if hourly {
					bKey = sinceHourUnix
				}
				processBoundaryEv := func(ev UsageEvent) {
					if !matchesDim(ev.Instance, ev.KeyID, ev.Category, ev.Model) {
						return
					}
					var errs int64
					if ev.StatusCode >= 400 || ev.StatusCode == 0 {
						errs = 1
					}
					accumulateMetrics(
						bKey,
						rollupDimKey{
							Instance: ev.Instance,
							KeyID:    ev.KeyID,
							Category: ev.Category,
							Model:    ev.Model,
						},
						rollupMetrics{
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
							KeyName:          ev.KeyName,
						},
					)
				}
				if s.eventsSorted {
					start := sort.Search(len(s.events), func(i int) bool {
						return !s.events[i].Timestamp.Before(since)
					})
					for i := start; i < len(s.events) && s.events[i].Timestamp.Before(sinceHourEnd); i++ {
						processBoundaryEv(s.events[i])
					}
				} else {
					for _, ev := range s.events {
						if !ev.Timestamp.Before(since) && ev.Timestamp.Before(sinceHourEnd) {
							processBoundaryEv(ev)
						}
					}
				}
			}
		}
	}

	accumulateBucket := func(bKey int64, bucket *hourlyBucket) {
		if bucket == nil {
			return
		}
		for dim, rm := range bucket.Rows {
			if !matchesDim(dim.Instance, dim.KeyID, dim.Category, dim.Model) {
				continue
			}
			accumulateMetrics(bKey, dim, *rm)
		}
	}

	switch {
	case since.IsZero():
		// "all" range: iterate O(days) dailyRollup instead of O(hours) hourlyRollup (~24x fewer buckets).
		for dayUnix, bucket := range s.dailyRollup {
			accumulateBucket(dayUnix, bucket)
		}
	case hourly:
		// "24h" range: direct O(25) hourly lookups when the span to maxHourUnix is bounded.
		maxHour := s.maxHourUnix
		if maxHour >= sinceHourUnix && (maxHour-sinceHourUnix)/3600 <= 72 {
			startH := sinceHourUnix
			if skipBoundaryRollup {
				startH += 3600
			}
			for h := startH; h <= maxHour; h += 3600 {
				accumulateBucket(h, s.hourlyRollup[h])
			}
		} else {
			for hourUnix, bucket := range s.hourlyRollup {
				if hourUnix < sinceHourUnix {
					continue
				}
				if hourUnix == sinceHourUnix && skipBoundaryRollup {
					continue
				}
				accumulateBucket(hourUnix, bucket)
			}
		}
	default:
		// "7d" / "30d" range: combine boundary-day hourly buckets + full-day dailyRollup buckets (~20x speedup).
		sinceDayUnix := utcDayStartUnix(since.Unix())
		if since.Unix() == sinceDayUnix && !skipBoundaryRollup {
			for dayUnix, bucket := range s.dailyRollup {
				if dayUnix < sinceDayUnix {
					continue
				}
				accumulateBucket(dayUnix, bucket)
			}
		} else {
			sinceDayEnd := sinceDayUnix + 86400
			startH := sinceHourUnix
			if skipBoundaryRollup {
				startH += 3600
			}
			for h := startH; h < sinceDayEnd; h += 3600 {
				accumulateBucket(sinceDayUnix, s.hourlyRollup[h])
			}
			for dayUnix, bucket := range s.dailyRollup {
				if dayUnix < sinceDayEnd {
					continue
				}
				accumulateBucket(dayUnix, bucket)
			}
		}
	}

	if totals.Requests > 0 {
		totals.SuccessRate = float64(totals.Requests-totals.Errors) * 100.0 / float64(totals.Requests)
		totals.AvgLatencyMs = totalLatency / totals.Requests
	}
	if totals.PromptTokens > 0 && totals.CachedTokens > 0 {
		hit := float64(totals.CachedTokens) * 100.0 / float64(totals.PromptTokens)
		if hit > 100.0 {
			hit = 100.0
		}
		totals.CacheHitRate = hit
	}

	// Zero-allocation recent latency percentile sample (P50 / P95) over stack buffer.
	if totals.Requests > 0 && len(s.recent) > 0 {
		var latBuf [256]int64
		latCount := 0
		scanned := 0
		for i := len(s.recent) - 1; i >= 0 && latCount < len(latBuf) && scanned < 512; i-- {
			scanned++
			ev := s.recent[i]
			if !since.IsZero() && ev.Timestamp.Before(since) {
				continue
			}
			if !matchesDim(ev.Instance, ev.KeyID, ev.Category, ev.Model) {
				continue
			}
			latBuf[latCount] = ev.DurationMs
			latCount++
		}
		if latCount > 0 {
			sample := latBuf[:latCount]
			slices.Sort(sample)
			totals.P50LatencyMs = sample[(latCount-1)*50/100]
			totals.P95LatencyMs = sample[(latCount-1)*95/100]
		}
	}

	for i := range series {
		if series[i].Requests > 0 {
			series[i].AvgLatencyMs = series[i].totalLatencyMs / series[i].Requests
		}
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

func utcDayStartUnix(sec int64) int64 {
	rem := sec % 86400
	if rem < 0 {
		rem += 86400
	}
	return sec - rem
}

func addAggMetrics(m map[string]*AggregateRow, name, label, category string, rm rollupMetrics) {
	row := m[name]
	if row == nil {
		row = &AggregateRow{Name: name, Label: label, Category: category}
		m[name] = row
	} else {
		if (row.Label == "" || row.Label == row.Name) && label != "" && label != row.Name {
			row.Label = label
		}
		if row.Category == "" && category != "" {
			row.Category = category
		}
	}
	row.Requests += rm.Requests
	row.Errors += rm.Errors
	row.PromptTokens += rm.PromptTokens
	row.CompletionTokens += rm.CompletionTokens
	row.CachedTokens += rm.CachedTokens
	row.TotalTokens += rm.TotalTokens
	row.MediaCount += rm.MediaCount
	row.ReqBytes += rm.ReqBytes
	row.RespBytes += rm.RespBytes
	row.totalLatencyMs += rm.TotalLatencyMs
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
		if out[i].TotalTokens != out[j].TotalTokens {
			return out[i].TotalTokens > out[j].TotalTokens
		}
		return out[i].Name < out[j].Name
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
		if f.Model != "" && !strings.Contains(strings.ToLower(ev.Model+"\n"+ev.RequestedModel+"\n"+ev.ModelPreset+"\n"+ev.ResolvedModel), strings.ToLower(f.Model)) {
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
