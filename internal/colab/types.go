package colab

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/modelroute"
)

var (
	reToken           = regexp.MustCompile(`[A-Za-z0-9_=-]{36,}`)
	reBearer          = regexp.MustCompile(`(?i)(bearer\s+)[^\s"']+`)
	reBasicAuth       = regexp.MustCompile(`(?i)(basic\s+)[A-Za-z0-9+/=]{8,}`)
	reAPIKeyHdr       = regexp.MustCompile(`(?i)(x-api-key\s*:\s*)[^\s"',;]+`)
	reTGSecretHdr     = regexp.MustCompile(`(?i)(x-telegram-bot-api-secret-token\s*:\s*)[^\s"',;]+`)
	reQuerySecret     = regexp.MustCompile(`(?i)([?&](?:code|access_token|client_secret|token)=)[^&\s"'<>]+`)
	reKVSecret        = regexp.MustCompile(`(?i)(\b(?:access_token|client_secret|token)=)[^&\s"'<>]+`)
	reGoogleOAuthCode = regexp.MustCompile(`\b4/[A-Za-z0-9_./+-]{16,}`)
	reJWT             = regexp.MustCompile(`\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]{8,})?`)
	rePrefixedToken   = regexp.MustCompile(`\b(?:hf_[A-Za-z0-9]{10,}|sk-g4-[A-Za-z0-9_-]{8,})`)
	reURL             = regexp.MustCompile(`https://[^\s<>"']+`)
	reCCUBalance      = regexp.MustCompile(`(?i)(?:available\s+compute\s+units|balance|ccu|remaining)\D{0,20}([0-9]+(?:\.[0-9]+)?)`)
	reCCURate         = regexp.MustCompile(`(?i)(?:consumption\s+rate|burn\s+rate|rate)\D{0,20}([0-9]+(?:\.[0-9]+)?)\s*/\s*h`)
	rePlainNumber     = regexp.MustCompile(`([0-9]+(?:\.[0-9]+)?)\s*(?:CCU|units)\b`)
)

// RedactSecrets masks bearer/basic/header tokens, OAuth codes, JWTs, query secrets,
// and long credential-like strings while preserving .basalt model stems and repos.
func RedactSecrets(s string, extraSecrets ...string) string {
	out := s
	for _, sec := range extraSecrets {
		if len(sec) >= 6 {
			out = strings.ReplaceAll(out, sec, "<redacted>")
		}
	}
	out = reBearer.ReplaceAllString(out, "${1}<redacted>")
	out = reBasicAuth.ReplaceAllString(out, "${1}<redacted>")
	out = reAPIKeyHdr.ReplaceAllString(out, "${1}<redacted>")
	out = reTGSecretHdr.ReplaceAllString(out, "${1}<redacted>")
	out = reQuerySecret.ReplaceAllString(out, "${1}<redacted>")
	out = reKVSecret.ReplaceAllString(out, "${1}<redacted>")
	out = reGoogleOAuthCode.ReplaceAllString(out, "<redacted>")
	out = reJWT.ReplaceAllString(out, "<redacted>")
	out = rePrefixedToken.ReplaceAllString(out, "<redacted>")
	locs := reToken.FindAllStringIndex(out, -1)
	if len(locs) == 0 {
		return out
	}
	var b strings.Builder
	b.Grow(len(out))
	last := 0
	for _, loc := range locs {
		start, end := loc[0], loc[1]
		if start < last {
			continue
		}
		segLow := strings.ToLower(out[start:end])
		if strings.HasPrefix(strings.ToLower(out[end:]), ".basalt") ||
			strings.HasSuffix(segLow, "-basalt") ||
			strings.HasSuffix(segLow, "_basalt") {
			continue
		}
		b.WriteString(out[last:start])
		b.WriteString("<redacted>")
		last = end
	}
	b.WriteString(out[last:])
	return b.String()
}

// redactSnapshot collects known runtime secrets once into memory so tight log-scanning loops
// never re-read .env / hf.token on every output line.
func (r *Manager) redactSnapshot(extra ...string) []string {
	var raw []string
	if r != nil && r.cfg != nil {
		vars := r.cfg.DeploymentVars()
		eff := r.cfg.EffectiveDeployment()
		hfToken, _ := r.cfg.HFToken()
		raw = append(raw,
			eff.BasaltKey,
			r.cfg.APIKey,
			r.cfg.TGWebhookSecret,
			r.cfg.PanelAdminKey,
			vars["PANEL_ADMIN_KEY"],
			vars["COMFYUI_KEY"],
			hfToken,
		)
	}
	raw = append(raw,
		os.Getenv("TG_BOT_TOKEN"),
		os.Getenv("HF_TOKEN"),
		os.Getenv("BOT_API_KEY"),
		os.Getenv("TG_WEBHOOK_SECRET"),
		os.Getenv("PANEL_ADMIN_KEY"),
		os.Getenv("COMFYUI_KEY"),
	)
	raw = append(raw, extra...)

	seen := make(map[string]struct{}, len(raw))
	out := make([]string, 0, len(raw))
	for _, sec := range raw {
		sec = strings.TrimSpace(sec)
		if len(sec) < 6 {
			continue
		}
		if _, ok := seen[sec]; ok {
			continue
		}
		seen[sec] = struct{}{}
		out = append(out, sec)
	}
	return out
}

func (r *Manager) redact(s string) string {
	return RedactSecrets(s, r.redactSnapshot()...)
}

// RingLog stores the latest N lines in a fixed-capacity circular buffer across goroutines.
type RingLog struct {
	mu    sync.Mutex
	max   int
	buf   []string
	head  int
	count int
}

// NewRingLog creates a circular ring buffer retaining up to maxLines lines.
func NewRingLog(maxLines int) *RingLog {
	if maxLines <= 0 {
		maxLines = 200
	}
	return &RingLog{
		max: maxLines,
		buf: make([]string, maxLines),
	}
}

// Append adds a line, overwriting the oldest entry when full without reallocating.
func (r *RingLog) Append(line string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.max <= 0 {
		return
	}
	if len(r.buf) != r.max {
		r.buf = make([]string, r.max)
		r.head = 0
		r.count = 0
	}
	r.buf[r.head] = line
	r.head = (r.head + 1) % r.max
	if r.count < r.max {
		r.count++
	}
}

// Tail returns up to n most recent lines in chronological order.
func (r *RingLog) Tail(n int) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.count == 0 || r.max <= 0 {
		return nil
	}
	want := r.count
	if n > 0 && n < want {
		want = n
	}
	out := make([]string, want)
	start := (r.head - want + r.max) % r.max
	for i := 0; i < want; i++ {
		out[i] = r.buf[(start+i)%r.max]
	}
	return out
}

// TaskStatus describes the current or last heavy operation.
type TaskStatus struct {
	Running                                 bool
	Name                                    string
	StartedAt                               time.Time
	FinishedAt                              time.Time
	LastErr                                 string
	RecentLines                             []string
	LogPath                                 string
	G4Allocated                             bool   // sticky: true as soon as start_g4.sh allocates or reuses a G4 runtime
	G4Reused                                bool   // true when reusing a pre-existing G4 session (not newly allocated)
	G4GPUName                               string // e.g. "NVIDIA RTX PRO 6000 Blackwell Server Edition" once verified
	AllocAttempts                           int    // highest G4 allocation round seen so far
	AllocPosts                              int
	AllocSince                              time.Time
	AllocBackend, AllocResult, AllocHistory string
}

// BenchLevel captures metrics for one concurrency tier in bench_agent.py.
type BenchLevel struct {
	Concurrency  int
	OK, Total    int
	TPS          float64
	DecodeTPSP50 float64
}

// BenchSummary holds condensed metrics extracted from WORKDIR/logs/bench_quick.json.
type BenchSummary struct {
	Levels                                  []BenchLevel
	ContextTokens                           int
	FailedChecks                            []string
	BurstTotal, BurstErrors, IsolationLeaks int
	Tag                                     string
	Model                                   string
	TimestampUTC                            string
	QualityPassed                           int
	QualityTotal                            int
	GatePassed                              bool
	HasQuality                              bool
	ColdTTFTMS                              float64
	WarmTTFTMS                              float64
	WarmCachedRatio                         float64
	HasWarmCachedRatio                      bool
	WarmDecodeTPS                           float64
	HasPrefix                               bool
	TrajectoryAvgTTFT                       float64
	TrajectoryDecodeTPS                     float64
	HasTrajectory                           bool
	BurstPeakTPS                            float64
	MTPMeanTokens                           float64
	HasMTP                                  bool
	HasBurst                                bool
}

// KeepaliveResult captures one run of scripts/keepalive_3layer.py.
type KeepaliveResult struct {
	OK         bool      `json:"ok"`
	Status     string    `json:"status,omitempty"`
	Reason     string    `json:"reason,omitempty"`
	Account    string    `json:"account,omitempty"`
	Session    string    `json:"session,omitempty"`
	Token      string    `json:"token,omitempty"`
	TFE        string    `json:"tfe,omitempty"`
	Kernel     string    `json:"kernel,omitempty"`
	Health     string    `json:"health,omitempty"`
	Partial    bool      `json:"partial,omitempty"`
	Error      string    `json:"error,omitempty"`
	ExitCode   int       `json:"-"`
	RunMS      int64     `json:"-"`
	WallGapSec int64     `json:"-"`
	Timestamp  time.Time `json:"-"`
}

// EnvStatus captures local/container runtime readiness and deployment prerequisites.
type EnvStatus struct {
	InDocker              bool
	RuntimeLabel          string
	BotMode               string
	BotUptime             time.Duration
	ColabCLIPath          string
	HasColabExt           bool
	ColabExtCheckFailed   bool `json:",omitempty"`
	TunnelMode            string
	HasTunnelToken        bool
	HasBasaltKey          bool
	HasHFToken            bool
	HFUsername            string
	HFTokenSource         string
	ManualStopLocked      bool
	WorkEnvExists         bool
	ModelSource           string
	ModelHFRepo           string
	ModelAlias            string
	BasaltKVPool          string
	BasaltSingleSlotBoost string
}

// AccountUsage summarizes colab usage & active sessions for one account.
type AccountUsage struct {
	Account      string
	Email        string
	Note         string
	Registered   bool
	AuthProvider string
	AuthStorage  string
	DriveLabel   string
	Sessions     []string
	AuthState    string
	AuthNote     string
	Balance      float64
	HasBalance   bool
	RatePerHr    float64
	HasRate      bool
	ActiveG4     bool
	AnyActiveG4  bool
	ActiveHW     string
	UsageRaw     string
	SessionsRaw  string
}

// GPUInfo holds remote NVIDIA GPU telemetry parsed from ctl_g4.sh hw --json.
type GPUInfo struct {
	Name          string  `json:"name"`
	DriverVersion string  `json:"driver_version,omitempty"`
	CUDAVersion   string  `json:"cuda_version,omitempty"`
	MemUsedMiB    int     `json:"mem_used_mib"`
	MemTotalMiB   int     `json:"mem_total_mib"`
	MemFreeMiB    int     `json:"mem_free_mib"`
	TempC         int     `json:"temp_c"`
	PState        string  `json:"pstate"`
	UtilGPUPct    int     `json:"util_gpu_pct"`
	UtilMemPct    int     `json:"util_mem_pct"`
	PowerW        float64 `json:"power_w"`
	PowerLimitW   float64 `json:"power_limit_w"`
	ClockSMMHz    int     `json:"clock_sm_mhz,omitempty"`
	ClockMemMHz   int     `json:"clock_mem_mhz,omitempty"`
}

// ModelFileInfo describes one .basalt file found in /content/work on the Colab VM.
type ModelFileInfo struct {
	Name  string `json:"name"`
	Bytes int64  `json:"bytes"`
}

// HostMetrics captures remote Colab VM CPU, load, RAM, and disk usage.
type HostMetrics struct {
	CPUCores        int             `json:"cpu_cores"`
	Load1m          float64         `json:"load_1m"`
	Load5m          float64         `json:"load_5m"`
	Load15m         float64         `json:"load_15m"`
	UptimeSec       float64         `json:"uptime_sec"`
	MemTotalBytes   int64           `json:"mem_total_bytes"`
	MemUsedBytes    int64           `json:"mem_used_bytes"`
	MemCacheBytes   int64           `json:"mem_cache_bytes"`
	MemAvailBytes   int64           `json:"mem_avail_bytes"`
	DiskMount       string          `json:"disk_mount"`
	DiskTotalBytes  int64           `json:"disk_total_bytes"`
	DiskUsedBytes   int64           `json:"disk_used_bytes"`
	DiskFreeBytes   int64           `json:"disk_free_bytes"`
	DiskUsedPct     float64         `json:"disk_used_pct"`
	ModelBytes      int64           `json:"model_bytes"`
	RAGModelBytes   int64           `json:"rag_model_bytes,omitempty"`
	ComfyModelBytes int64           `json:"comfy_model_bytes,omitempty"`
	ModelFiles      []ModelFileInfo `json:"model_files,omitempty"`
}

// ProcInfo describes one active remote inference or tunnel process.
type ProcInfo struct {
	PID     int     `json:"pid"`
	Name    string  `json:"name"`
	RSSMiB  float64 `json:"rss_mib"`
	CPUPct  float64 `json:"cpu_pct"`
	Elapsed string  `json:"etime"`
}

// RAGServiceStatus captures individual companion llama-server health reported by rag_gateway.
type RAGServiceStatus struct {
	OK    bool   `json:"ok"`
	Alias string `json:"alias"`
}

// RAGHealthInfo mirrors the `rag` object emitted by /health when unified gateway is active.
type RAGHealthInfo struct {
	Enabled bool             `json:"enabled"`
	Embed   RAGServiceStatus `json:"embed"`
	Rerank  RAGServiceStatus `json:"rerank"`
}

// ComfyUIHealthInfo mirrors the `comfyui` object emitted by /health when unified gateway serves ComfyUI.
type ComfyUIHealthInfo struct {
	H3Precision string `json:"h3_precision,omitempty"`
	Enabled     bool   `json:"enabled"`
	OK          bool   `json:"ok"`
	Packs       string `json:"packs,omitempty"`
}

// AudioHealthInfo mirrors the `audio` object emitted by /health when unified gateway serves audio_server.
type AudioHealthInfo struct {
	Enabled         bool     `json:"enabled"`
	OK              bool     `json:"ok"`
	Packs           string   `json:"packs,omitempty"`
	Residency       string   `json:"residency,omitempty"`
	State           string   `json:"state,omitempty"`
	ActiveModel     string   `json:"active_model,omitempty"`
	LoadedModels    []string `json:"loaded_models,omitempty"`
	AvailableModels []string `json:"available_models,omitempty"`
}

// BootReadyInfo mirrors remote /content/work/.boot_ready summary fields.
type BootReadyInfo struct {
	Alias           string `json:"alias"`
	Model           string `json:"model"`
	ModelArch       string `json:"model_arch,omitempty"`
	HFRepo          string `json:"hf_repo,omitempty"`
	KVDtype         string `json:"kv_dtype,omitempty"`
	KVPool          string `json:"kv_pool,omitempty"`
	SingleSlotBoost bool   `json:"single_slot_boost,omitempty"`
	MaxRunning      int    `json:"max_running,omitempty"`
	Spec            int    `json:"spec,omitempty"`
	TunnelMode      string `json:"tunnel_mode"`
	RAGEnabled      bool   `json:"rag_enabled,omitempty"`
	RAGProfile      string `json:"rag_profile,omitempty"`
	EmbedAlias      string `json:"embed_alias,omitempty"`
	RerankAlias     string `json:"rerank_alias,omitempty"`
	ComfyUIEnabled  bool   `json:"comfyui_enabled,omitempty"`
	ComfyUIPacks    string `json:"comfyui_packs,omitempty"`
	H3Precision     string `json:"h3_precision,omitempty"`
	AudioEnabled    bool   `json:"audio_enabled,omitempty"`
	AudioPacks      string `json:"audio_packs,omitempty"`
	AudioResidency  string `json:"audio_residency,omitempty"`
	Timestamp       string `json:"ts"`
	Nonce           string `json:"nonce"`
}

// ServiceMetrics captures remote tmux, local listening port, .boot_ready, and processes.
type ServiceMetrics struct {
	TmuxSessions  []string       `json:"tmux_sessions"`
	Port18060Open bool           `json:"port_18060_open"`
	BootReady     *BootReadyInfo `json:"boot_ready,omitempty"`
	Processes     []ProcInfo     `json:"processes"`
}

// HardwareTelemetry holds full remote GPU, host, and service metrics for an active G4 session.
type HardwareTelemetry struct {
	OK          bool            `json:"ok"`
	Status      string          `json:"status"`
	Error       string          `json:"error,omitempty"`
	Account     string          `json:"account"`
	Session     string          `json:"session"`
	CollectedAt time.Time       `json:"collected_at"`
	GPU         *GPUInfo        `json:"gpu,omitempty"`
	Host        *HostMetrics    `json:"host,omitempty"`
	Services    *ServiceMetrics `json:"services,omitempty"`
}

// ModelRoute reports the model-list check for an additional instance endpoint.
type ModelRoute struct {
	URL    string
	OK     bool
	Status int
	Err    string
}

// Snapshot holds a point-in-time overview of the G4 service and accounts.
type Snapshot struct {
	CollectedAt      time.Time
	TZ               string
	PublicURL        string
	HealthOK         bool
	HealthStatus     int
	HealthLatencyMS  int64
	HealthErr        string
	HealthBody       string
	MaxContextTokens int `json:"max_context_tokens,omitempty"`
	ModelsOK         bool
	ModelsStatus     int
	ModelsErr        string
	Models           []string
	ObservedPreset   string
	SSHRoute         *ModelRoute `json:"ssh_route,omitempty"`
	Accounts         []AccountUsage
	Keepalive        *KeepaliveResult
	Task             TaskStatus
	Preset           config.ModelPreset
	ModelSource      string
	ModelHFRepo      string
	ModelName        string
	ModelAlias       string
	KVDtype          string             `json:"kv_dtype,omitempty"`
	EngineFeatures   string             `json:"engine_features,omitempty"`
	RAGEnabled       bool               `json:"rag_enabled,omitempty"`
	EmbedAlias       string             `json:"embed_alias,omitempty"`
	RerankAlias      string             `json:"rerank_alias,omitempty"`
	RAG              *RAGHealthInfo     `json:"rag,omitempty"`
	ComfyUIEnabled   bool               `json:"comfyui_enabled,omitempty"`
	ComfyUIPacks     string             `json:"comfyui_packs,omitempty"`
	H3Precision      string             `json:"h3_precision,omitempty"`
	ComfyUI          *ComfyUIHealthInfo `json:"comfyui,omitempty"`
	AudioEnabled     bool               `json:"audio_enabled,omitempty"`
	AudioPacks       string             `json:"audio_packs,omitempty"`
	AudioResidency   string             `json:"audio_residency,omitempty"`
	Audio            *AudioHealthInfo   `json:"audio,omitempty"`
	Env              EnvStatus
	Bench            *BenchSummary
	Hardware         *HardwareTelemetry
}

type activeTask struct {
	script                                  string
	deployID                                string
	done                                    chan struct{}
	name                                    string
	startedAt                               time.Time
	cancel                                  context.CancelFunc
	keepaliveAccount                        string
	logs                                    *RingLog
	logPath                                 string
	g4Allocated                             bool
	g4Reused                                bool
	g4GPUName                               string
	allocAttempts                           int
	allocPosts                              int
	allocSince                              time.Time
	allocBackend, allocResult, allocHistory string
	grab                                    *ManualGrab
	draining                                bool
}

type logCacheEntry struct {
	text string
	at   time.Time
	err  error
}

type logResult struct {
	text string
	err  error
}

// Manager coordinates colab CLI operations, background tasks, and 3-layer keepalive.
type Manager struct {
	ModelCatalog modelroute.Cache
	oauthMu      sync.Mutex
	cfg          *config.Config
	state        *config.BotState
	httpClient   *http.Client
	startedAt    time.Time

	lifeCtx    context.Context
	lifeCancel context.CancelFunc

	progressInterval time.Duration

	taskMu   sync.Mutex
	current  *activeTask
	lastTask TaskStatus

	eventMu     sync.RWMutex
	onTaskEvent func(event, account string)

	kaMu            sync.RWMutex
	lastKA          *KeepaliveResult
	prevKATime      time.Time
	kaConsecFail    int
	kaMissingStreak int

	acctCache *AccountProbeCache

	snapMu       sync.Mutex
	snapCache    Snapshot
	snapCachedAt time.Time
	snapTTL      time.Duration
	snapFlights  flightGroup[struct{}, Snapshot]
	collectFn    func(context.Context) Snapshot

	hwMu       sync.Mutex
	hwCache    *HardwareTelemetry
	hwCachedAt time.Time
	hwTTL      time.Duration
	hwFlights  flightGroup[struct{}, *HardwareTelemetry]

	sysCapMu            sync.Mutex
	sysUnsupportedUntil map[string]time.Time

	logMu      sync.Mutex
	logCache   map[string]logCacheEntry
	logFlights flightGroup[string, logResult]
}

// NewManager creates a colab Manager.
func NewManager(cfg *config.Config, state *config.BotState) *Manager {
	lifeCtx, lifeCancel := context.WithCancel(context.Background())
	return &Manager{
		cfg:        cfg,
		state:      state,
		startedAt:  time.Now(),
		lifeCtx:    lifeCtx,
		lifeCancel: lifeCancel,
		snapTTL:    45 * time.Second,
		hwTTL:      60 * time.Second,
		logCache:   make(map[string]logCacheEntry),
		httpClient: &http.Client{
			Timeout: 10 * time.Second,
			Transport: &http.Transport{
				Proxy:                 http.ProxyFromEnvironment,
				MaxIdleConns:          16,
				MaxIdleConnsPerHost:   8,
				IdleConnTimeout:       90 * time.Second,
				TLSHandshakeTimeout:   8 * time.Second,
				ExpectContinueTimeout: 1 * time.Second,
			},
		},
	}
}

// Close cancels background probe flights tied to this Manager's lifecycle.
func (m *Manager) Close() {
	if m != nil && m.lifeCancel != nil {
		m.lifeCancel()
	}
}

func (m *Manager) baseContext() context.Context {
	if m != nil && m.lifeCtx != nil {
		return m.lifeCtx
	}
	return context.Background()
}

// SetProgressIntervalForTest overrides task onProgress tick cadence in unit tests.
func (m *Manager) SetProgressIntervalForTest(d time.Duration) {
	if m != nil {
		m.progressInterval = d
	}
}

// SetAccountProbeCache attaches a shared cross-instance account probe cache.
func (m *Manager) SetAccountProbeCache(cache *AccountProbeCache) {
	m.acctCache = cache
}

// SetTaskEventHook registers a listener for the bound instance’s keepalive events.
func (m *Manager) SetTaskEventHook(fn func(event, account string)) {
	m.eventMu.Lock()
	m.onTaskEvent = fn
	m.eventMu.Unlock()
}

func (m *Manager) emitTaskEvent(event, account string) {
	m.eventMu.RLock()
	fn := m.onTaskEvent
	m.eventMu.RUnlock()
	if fn != nil {
		fn(event, account)
	}
}

// InvalidateSnapshotCache forces the next CollectSnapshotCached call to run a fresh probe.
func (m *Manager) InvalidateSnapshotCache() {
	m.ModelCatalog.Invalidate()
	m.snapMu.Lock()
	m.snapCachedAt = time.Time{}
	m.snapMu.Unlock()
}

// InvalidateHardwareCache clears cached hardware telemetry.
func (m *Manager) InvalidateHardwareCache() {
	m.hwMu.Lock()
	m.hwCache = nil
	m.hwCachedAt = time.Time{}
	m.hwMu.Unlock()
}

// InvalidateAllCaches clears snapshot, hardware, logs, and shared account pool caches.
func (m *Manager) InvalidateAllCaches() {
	m.InvalidateSnapshotCache()
	m.InvalidateHardwareCache()
	m.logMu.Lock()
	clear(m.logCache)
	m.logMu.Unlock()
	m.sysCapMu.Lock()
	m.sysUnsupportedUntil = nil
	m.sysCapMu.Unlock()
	if m.acctCache != nil {
		m.acctCache.Invalidate()
	}
}

// RemoveManualStop deletes WORKDIR/logs/manual_stop and clears the snapshot cache.
func (m *Manager) RemoveManualStop() error {
	p := filepath.Join(m.cfg.WorkDir, "logs", "manual_stop")
	err := os.Remove(p)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	m.InvalidateSnapshotCache()
	return nil
}

// LoadBenchSummary parses the latest bench_agent.py JSON report if present.
func LoadBenchSummary(workDir string) *BenchSummary {
	if workDir == "" {
		return nil
	}
	return loadBenchFile(filepath.Join(workDir, "logs", "bench_quick.json"))
}

func loadBenchFile(path string) *BenchSummary {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var doc struct {
		Metadata struct {
			Tag          string `json:"tag"`
			Model        string `json:"model"`
			TimestampUTC string `json:"timestamp_utc"`
		} `json:"metadata"`
		Scenarios struct {
			Quality *struct {
				Checks []struct {
					Name   string `json:"name"`
					Passed bool   `json:"passed"`
				} `json:"checks"`
				GatePassed bool `json:"gate_passed"`
				Passed     int  `json:"passed"`
				Total      int  `json:"total"`
			} `json:"quality"`
			Prefix *struct {
				Entries []struct {
					Target  int `json:"target_tokens"`
					Summary struct {
						ColdTTFTMS      float64  `json:"cold_ttft_ms"`
						WarmTTFTP50MS   float64  `json:"warm_ttft_p50_ms"`
						WarmCachedRatio *float64 `json:"warm_cached_ratio"`
						WarmDecodeTPS50 float64  `json:"warm_decode_tps_p50"`
					} `json:"summary"`
				} `json:"entries"`
			} `json:"prefix"`
			Trajectory *struct {
				Summary struct {
					AvgTTFTMS        float64 `json:"avg_ttft_ms"`
					OverallDecodeTPS float64 `json:"overall_decode_tps"`
				} `json:"summary"`
			} `json:"trajectory"`
			Burst *struct {
				Levels []struct {
					Concurrency int `json:"concurrency"`
					Summary     struct {
						AggregateOutputTPS float64 `json:"aggregate_output_tps"`
						DecodeTPS          struct {
							P50 float64 `json:"p50"`
						} `json:"decode_tps"`
						Total  int `json:"total_requests"`
						Errors int `json:"error_requests"`
						Leaks  int `json:"cross_slot_leaks"`
					} `json:"summary"`
					EngineMetrics *struct {
						MTPMeanTokens *float64 `json:"mtp_mean_tokens_per_step"`
					} `json:"engine_metrics"`
				} `json:"levels"`
			} `json:"burst"`
		} `json:"scenarios"`
	}
	if err := json.Unmarshal(data, &doc); err != nil || doc.Metadata.Model == "" || (doc.Scenarios.Quality == nil && doc.Scenarios.Prefix == nil && doc.Scenarios.Burst == nil && doc.Scenarios.Trajectory == nil) {
		return nil
	}
	out := &BenchSummary{
		Tag:          doc.Metadata.Tag,
		Model:        doc.Metadata.Model,
		TimestampUTC: doc.Metadata.TimestampUTC,
	}
	if doc.Scenarios.Quality != nil {
		for _, chk := range doc.Scenarios.Quality.Checks {
			if !chk.Passed {
				out.FailedChecks = append(out.FailedChecks, chk.Name)
			}
		}
		out.HasQuality = true
		out.GatePassed = doc.Scenarios.Quality.GatePassed
		out.QualityPassed = doc.Scenarios.Quality.Passed
		out.QualityTotal = doc.Scenarios.Quality.Total
	}
	if doc.Scenarios.Prefix != nil && len(doc.Scenarios.Prefix.Entries) > 0 {
		last := doc.Scenarios.Prefix.Entries[len(doc.Scenarios.Prefix.Entries)-1]
		out.ContextTokens = last.Target
		out.HasPrefix = true
		out.ColdTTFTMS = last.Summary.ColdTTFTMS
		out.WarmTTFTMS = last.Summary.WarmTTFTP50MS
		if last.Summary.WarmCachedRatio != nil {
			out.WarmCachedRatio = *last.Summary.WarmCachedRatio
			out.HasWarmCachedRatio = true
		}
		out.WarmDecodeTPS = last.Summary.WarmDecodeTPS50
	}
	if doc.Scenarios.Trajectory != nil {
		out.HasTrajectory = true
		out.TrajectoryAvgTTFT = doc.Scenarios.Trajectory.Summary.AvgTTFTMS
		out.TrajectoryDecodeTPS = doc.Scenarios.Trajectory.Summary.OverallDecodeTPS
	}
	if doc.Scenarios.Burst != nil && len(doc.Scenarios.Burst.Levels) > 0 {
		out.HasBurst = true
		for _, lvl := range doc.Scenarios.Burst.Levels {
			if lvl.Concurrency > 0 {
				out.Levels = append(out.Levels, BenchLevel{
					Concurrency:  lvl.Concurrency,
					OK:           lvl.Summary.Total - lvl.Summary.Errors,
					Total:        lvl.Summary.Total,
					TPS:          lvl.Summary.AggregateOutputTPS,
					DecodeTPSP50: lvl.Summary.DecodeTPS.P50,
				})
			}
			out.BurstTotal += lvl.Summary.Total
			out.BurstErrors += lvl.Summary.Errors
			out.IsolationLeaks += lvl.Summary.Leaks
			if lvl.Summary.AggregateOutputTPS > out.BurstPeakTPS {
				out.BurstPeakTPS = lvl.Summary.AggregateOutputTPS
			}
			if lvl.EngineMetrics != nil && lvl.EngineMetrics.MTPMeanTokens != nil && *lvl.EngineMetrics.MTPMeanTokens > 0 {
				out.HasMTP = true
				out.MTPMeanTokens = *lvl.EngineMetrics.MTPMeanTokens
			}
		}
	}
	return out
}
