package colab

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"colab-g4-tgbot/internal/config"
)

var (
	reToken       = regexp.MustCompile(`[A-Za-z0-9_=-]{36,}`)
	reBearer      = regexp.MustCompile(`(?i)(bearer\s+)[^\s"']+`)
	reURL         = regexp.MustCompile(`https://[^\s<>"']+`)
	reCCUBalance  = regexp.MustCompile(`(?i)(?:available\s+compute\s+units|balance|ccu|remaining)\D{0,20}([0-9]+(?:\.[0-9]+)?)`)
	reCCURate     = regexp.MustCompile(`(?i)(?:consumption\s+rate|burn\s+rate|rate)\D{0,20}([0-9]+(?:\.[0-9]+)?)\s*/\s*h`)
	rePlainNumber = regexp.MustCompile(`([0-9]+(?:\.[0-9]+)?)\s*(?:CCU|units)\b`)
)

// RedactSecrets masks bearer tokens and long credential-like strings while preserving .basalt model stems.
func RedactSecrets(s string, extraSecrets ...string) string {
	out := s
	for _, sec := range extraSecrets {
		if len(sec) >= 6 {
			out = strings.ReplaceAll(out, sec, "<redacted>")
		}
	}
	out = reBearer.ReplaceAllString(out, "${1}<redacted>")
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
		if strings.HasPrefix(strings.ToLower(out[end:]), ".basalt") {
			continue
		}
		b.WriteString(out[last:start])
		b.WriteString("<redacted>")
		last = end
	}
	b.WriteString(out[last:])
	return b.String()
}

func (r *Manager) redact(s string) string {
	eff := r.cfg.EffectiveDeployment()
	return RedactSecrets(s, eff.BasaltKey, os.Getenv("TG_BOT_TOKEN"), os.Getenv("HF_TOKEN"))
}

// RingLog stores the latest N lines safely across goroutines.
type RingLog struct {
	mu    sync.Mutex
	max   int
	lines []string
}

// NewRingLog creates a ring buffer retaining up to maxLines lines.
func NewRingLog(maxLines int) *RingLog {
	if maxLines <= 0 {
		maxLines = 200
	}
	return &RingLog{max: maxLines}
}

// Append adds a line, pruning old entries beyond max.
func (r *RingLog) Append(line string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.lines = append(r.lines, line)
	if len(r.lines) > r.max {
		r.lines = append([]string(nil), r.lines[len(r.lines)-r.max:]...)
	}
}

// Tail returns up to n most recent lines.
func (r *RingLog) Tail(n int) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	if n <= 0 || n >= len(r.lines) {
		return append([]string(nil), r.lines...)
	}
	return append([]string(nil), r.lines[len(r.lines)-n:]...)
}

// TaskStatus describes the current or last heavy operation.
type TaskStatus struct {
	Running     bool
	Name        string
	StartedAt   time.Time
	FinishedAt  time.Time
	LastErr     string
	RecentLines []string
}

// BenchSummary holds condensed metrics extracted from WORKDIR/logs/bench_quick.json.
type BenchLevel struct {
	Concurrency int
	OK, Total   int
	TPS         float64
}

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
	WarmDecodeTPS                           float64
	HasPrefix                               bool
	TrajectoryAvgTTFT                       float64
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
	InDocker            bool
	RuntimeLabel        string
	BotMode             string
	BotUptime           time.Duration
	ColabCLIPath        string
	HasColabExt         bool
	ColabExtCheckFailed bool `json:",omitempty"`
	TunnelMode          string
	HasTunnelToken      bool
	HasBasaltKey        bool
	HasHFToken          bool
	ManualStopLocked    bool
	WorkEnvExists       bool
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

// HostMetrics captures remote Colab VM CPU, load, RAM, and disk usage.
type HostMetrics struct {
	CPUCores       int     `json:"cpu_cores"`
	Load1m         float64 `json:"load_1m"`
	Load5m         float64 `json:"load_5m"`
	Load15m        float64 `json:"load_15m"`
	UptimeSec      float64 `json:"uptime_sec"`
	MemTotalBytes  int64   `json:"mem_total_bytes"`
	MemUsedBytes   int64   `json:"mem_used_bytes"`
	MemCacheBytes  int64   `json:"mem_cache_bytes"`
	MemAvailBytes  int64   `json:"mem_avail_bytes"`
	DiskMount      string  `json:"disk_mount"`
	DiskTotalBytes int64   `json:"disk_total_bytes"`
	DiskUsedBytes  int64   `json:"disk_used_bytes"`
	DiskFreeBytes  int64   `json:"disk_free_bytes"`
	DiskUsedPct    float64 `json:"disk_used_pct"`
	ModelBytes     int64   `json:"model_bytes"`
}

// ProcInfo describes one active remote inference or tunnel process.
type ProcInfo struct {
	PID     int     `json:"pid"`
	Name    string  `json:"name"`
	RSSMiB  float64 `json:"rss_mib"`
	CPUPct  float64 `json:"cpu_pct"`
	Elapsed string  `json:"etime"`
}

// BootReadyInfo mirrors remote /content/work/.boot_ready summary fields.
type BootReadyInfo struct {
	Alias      string `json:"alias"`
	Model      string `json:"model"`
	TunnelMode string `json:"tunnel_mode"`
	Timestamp  string `json:"ts"`
	Nonce      string `json:"nonce"`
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
	SSHRoute         *ModelRoute `json:"ssh_route,omitempty"`
	Accounts         []AccountUsage
	Keepalive        *KeepaliveResult
	Task             TaskStatus
	Preset           config.ModelPreset
	ModelSource      string
	ModelHFRepo      string
	ModelName        string
	ModelAlias       string
	Env              EnvStatus
	Bench            *BenchSummary
	Hardware         *HardwareTelemetry
}

type activeTask struct {
	script           string
	done             chan struct{}
	name             string
	startedAt        time.Time
	cancel           context.CancelFunc
	keepaliveAccount string
	logs             *RingLog
}

type snapCall struct {
	done chan struct{}
	snap Snapshot
}

// Manager coordinates colab CLI operations, background tasks, and 3-layer keepalive.
type Manager struct {
	oauthMu    sync.Mutex
	cfg        *config.Config
	state      *config.BotState
	httpClient *http.Client
	startedAt  time.Time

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

	snapMu       sync.Mutex
	snapCache    Snapshot
	snapCachedAt time.Time
	snapTTL      time.Duration
	snapFlight   *snapCall
	collectFn    func(context.Context) Snapshot
}

// NewManager creates a colab Manager.
func NewManager(cfg *config.Config, state *config.BotState) *Manager {
	return &Manager{
		cfg:       cfg,
		state:     state,
		startedAt: time.Now(),
		snapTTL:   20 * time.Second,
		httpClient: &http.Client{
			Timeout: 10 * time.Second,
		},
	}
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
	m.snapMu.Lock()
	m.snapCachedAt = time.Time{}
	m.snapMu.Unlock()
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
						ColdTTFTMS      float64 `json:"cold_ttft_ms"`
						WarmTTFTP50MS   float64 `json:"warm_ttft_p50_ms"`
						WarmDecodeTPS50 float64 `json:"warm_decode_tps_p50"`
					} `json:"summary"`
				} `json:"entries"`
			} `json:"prefix"`
			Trajectory *struct {
				Summary struct {
					AvgTTFTMS float64 `json:"avg_ttft_ms"`
				} `json:"summary"`
			} `json:"trajectory"`
			Burst *struct {
				Levels []struct {
					Concurrency int `json:"concurrency"`
					Summary     struct {
						AggregateOutputTPS float64 `json:"aggregate_output_tps"`
						Total              int     `json:"total_requests"`
						Errors             int     `json:"error_requests"`
						Leaks              int     `json:"cross_slot_leaks"`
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
		out.WarmDecodeTPS = last.Summary.WarmDecodeTPS50
	}
	if doc.Scenarios.Trajectory != nil {
		out.HasTrajectory = true
		out.TrajectoryAvgTTFT = doc.Scenarios.Trajectory.Summary.AvgTTFTMS
	}
	if doc.Scenarios.Burst != nil && len(doc.Scenarios.Burst.Levels) > 0 {
		out.HasBurst = true
		for _, lvl := range doc.Scenarios.Burst.Levels {
			if lvl.Concurrency > 0 {
				out.Levels = append(out.Levels, BenchLevel{Concurrency: lvl.Concurrency, OK: lvl.Summary.Total - lvl.Summary.Errors, Total: lvl.Summary.Total, TPS: lvl.Summary.AggregateOutputTPS})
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

// ErrTaskRunning is returned when starting a second mutually-exclusive heavy task.
var ErrTaskRunning = errors.New("another heavy task is already running")

// TaskState returns the current or most recent task summary.
func (m *Manager) TaskState() TaskStatus {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	if m.current != nil {
		return TaskStatus{
			Running:     true,
			Name:        m.current.name,
			StartedAt:   m.current.startedAt,
			RecentLines: m.current.logs.Tail(40),
		}
	}
	return m.lastTask
}

func defaultTaskTimeout(scriptRel string, args []string) time.Duration {
	switch scriptRel {
	case "stop_g4.sh":
		return 3 * time.Minute
	case "bench_agent.py":
		return 20 * time.Minute
	case "ctl_g4.sh":
		if len(args) > 0 {
			switch args[0] {
			case "smoke":
				return 3 * time.Minute
			case "restart-basalt":
				return 15 * time.Minute
			case "rebuild-basalt":
				return 20 * time.Minute
			}
		}
		return 10 * time.Minute
	default:
		return 0
	}
}

// CancelTask terminates any active heavy task process group.
func (m *Manager) CancelTask() (string, bool) {
	m.taskMu.Lock()
	cur := m.current
	m.taskMu.Unlock()
	if cur == nil {
		return "", false
	}
	cur.cancel()
	return cur.name, true
}

// CancelTaskStartedAt ignores buttons from an earlier task.
func (m *Manager) CancelTaskStartedAt(started int64) bool {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	if m.current == nil || m.current.startedAt.UnixNano() != started {
		return false
	}
	m.current.cancel()
	return true
}

// DrainTask waits for the active script to finish its shutdown handlers.
func (m *Manager) DrainTask(ctx context.Context) error {
	m.taskMu.Lock()
	cur := m.current
	m.taskMu.Unlock()
	if cur == nil {
		return nil
	}
	cur.cancel()
	select {
	case <-cur.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// CancelGrab lets scheduled shutdown drain a potentially unbounded capacity race.
func (m *Manager) CancelGrab() {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	if m.current != nil && m.current.script == "start_g4.sh" {
		m.current.cancel()
	}
}

// StartTask launches a mutually-exclusive skill script in its own process group.
func (m *Manager) StartTask(
	parentCtx context.Context,
	name string,
	scriptRel string,
	args []string,
	extraEnv map[string]string,
	onProgress func(lines []string),
	onDone func(err error, lines []string),
) error {
	if scriptRel == "start_g4.sh" || (scriptRel == "ctl_g4.sh" && len(args) > 0 && args[0] == "attach-ssh") {
		if err := m.cfg.CheckReceiverPort(); err != nil {
			return err
		}
	}
	if scriptRel == "start_g4.sh" {
		args = nil
		extraEnv = map[string]string{"COLAB_MANAGED_INSTANCE": "1", "COLAB_HANDOVER_FROM": "", "COLAB_REUSE_SESSION": "0"}
	}
	m.taskMu.Lock()
	if m.current != nil {
		curName := m.current.name
		m.taskMu.Unlock()
		return fmt.Errorf("%w: %s", ErrTaskRunning, curName)
	}

	var (
		taskCtx context.Context
		cancel  context.CancelFunc
	)
	if tout := defaultTaskTimeout(scriptRel, args); tout > 0 {
		taskCtx, cancel = context.WithTimeout(parentCtx, tout)
	} else {
		taskCtx, cancel = context.WithCancel(parentCtx)
	}
	ring := NewRingLog(250)
	cur := &activeTask{
		done:      make(chan struct{}),
		script:    scriptRel,
		name:      name,
		startedAt: time.Now(),
		cancel:    cancel,
		logs:      ring,
	}
	m.current = cur
	m.taskMu.Unlock()

	var pendingReport, finalReport string
	if scriptRel == "bench_agent.py" {
		args = append([]string(nil), args...)
		for i, arg := range args {
			if arg == "-o" && i+1 < len(args) {
				finalReport = args[i+1]
				pendingReport = fmt.Sprintf("%s.%d.tmp", finalReport, cur.startedAt.UnixNano())
				args[i+1] = pendingReport
				break
			}
		}
	}
	scriptPath := filepath.Join(m.cfg.SkillDir, "scripts", scriptRel)
	var cmd *exec.Cmd
	if strings.HasSuffix(scriptRel, ".py") {
		pyArgs := append([]string{"-B", scriptPath}, args...)
		cmd = exec.CommandContext(taskCtx, m.cfg.ColabPython, pyArgs...)
	} else {
		cmd = exec.CommandContext(taskCtx, scriptPath, args...)
	}
	cmd.Dir = m.cfg.WorkDir
	cmd.Env = m.buildSubprocessEnv(false, extraEnv)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	processDone := make(chan struct{})
	cmd.Cancel = func() error {
		pgid := cmd.Process.Pid
		err := syscall.Kill(-pgid, syscall.SIGTERM)
		if errors.Is(err, syscall.ESRCH) {
			return os.ErrProcessDone
		}
		grace := 3 * time.Second
		if scriptRel == "start_g4.sh" {
			grace = 4 * time.Minute
		} // allow named-session release verification to finish
		go func() {
			select {
			case <-processDone:
			case <-time.After(grace):
				_ = syscall.Kill(-pgid, syscall.SIGKILL)
			}
		}()
		return err
	}

	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		m.finishTask(cur, err)
		cancel()
		return err
	}
	cmd.Stderr = cmd.Stdout

	if err := cmd.Start(); err != nil {
		m.finishTask(cur, err)
		cancel()
		return err
	}

	go func() {
		defer cancel()
		stopWatch := make(chan struct{})
		if onProgress != nil {
			go func() {
				ticker := time.NewTicker(900 * time.Millisecond)
				defer ticker.Stop()
				for {
					select {
					case <-stopWatch:
						return
					case <-ticker.C:
						onProgress(ring.Tail(30))
					}
				}
			}()
		}

		scanner := bufio.NewScanner(stdoutPipe)
		scanner.Buffer(make([]byte, 0, 64*1024), 512*1024)
		for scanner.Scan() {
			line := m.redact(scanner.Text())
			ring.Append(line)
		}

		waitErr := cmd.Wait()
		if pendingReport != "" {
			defer os.Remove(pendingReport)
			if waitErr == nil {
				if loadBenchFile(pendingReport) == nil {
					waitErr = errors.New("本次基准报告缺失或格式无效")
				} else {
					waitErr = os.Rename(pendingReport, finalReport)
				}
			}
		}
		close(processDone)
		close(stopWatch)
		var exitErr *exec.ExitError
		if scriptRel == "start_g4.sh" && errors.As(waitErr, &exitErr) && exitErr.ExitCode() == 24 {
			waitErr = fmt.Errorf("GPU 释放未确认，请检查此实例账号：%w", waitErr)
		} else if errors.Is(taskCtx.Err(), context.Canceled) && waitErr != nil {
			waitErr = context.Canceled
		} else if errors.Is(taskCtx.Err(), context.DeadlineExceeded) && waitErr != nil {
			waitErr = fmt.Errorf("任务执行超时: %w", context.DeadlineExceeded)
		}
		if scriptRel == "start_g4.sh" && waitErr == nil {
			m.activateGrabKeepalive(cur, m.state.Snapshot().ActiveAccount)
		}
		m.finishTask(cur, waitErr)
		m.InvalidateSnapshotCache()
		if onDone != nil {
			onDone(waitErr, ring.Tail(40))
		}
	}()

	return nil
}

func (m *Manager) finishTask(cur *activeTask, err error) {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	errText := ""
	if err != nil {
		errText = err.Error()
	}
	m.lastTask = TaskStatus{
		Running:     false,
		Name:        cur.name,
		StartedAt:   cur.startedAt,
		FinishedAt:  time.Now(),
		LastErr:     errText,
		RecentLines: cur.logs.Tail(40),
	}
	if m.current == cur {
		m.current = nil
	}
	close(cur.done)
}

// Start heartbeats as soon as a confirmed allocation enters deployment. The serving
// account stays independent until the new endpoint passes its readiness checks.
func (m *Manager) activateGrabKeepalive(cur *activeTask, account string) {
	m.taskMu.Lock()
	if cur.keepaliveAccount == account {
		m.taskMu.Unlock()
		return
	}
	cur.keepaliveAccount = account
	m.taskMu.Unlock()
	if err := m.RemoveManualStop(); err != nil {
		cur.logs.Append("恢复保活失败: " + err.Error())
		return
	}
	if !m.state.Snapshot().KeepaliveEnabled {
		if err := m.state.Update(func(d *config.BotStateData) { d.KeepaliveEnabled = true }); err != nil {
			cur.logs.Append("保存保活设置失败: " + err.Error())
		}
	}
	m.emitTaskEvent("KEEPALIVE_DUE", account)
}

// RunKeepaliveOnce executes keepalive_3layer.py once and updates keepalive metrics.
func (m *Manager) RunKeepaliveOnce(ctx context.Context) (*KeepaliveResult, int, int) {
	st := m.state.Snapshot()
	m.taskMu.Lock()
	if m.current != nil && m.current.keepaliveAccount != "" {
		st.ActiveAccount = m.current.keepaliveAccount
	}
	m.taskMu.Unlock()
	eff := m.cfg.EffectiveDeployment()

	kaPy := filepath.Join(m.cfg.SkillDir, "scripts", "keepalive_3layer.py")
	args := []string{
		"-B", kaPy,
		"--account", st.ActiveAccount,
		"--session", st.SessionName,
		"--health-url", eff.PublicURL + "/health",
	}

	tStart := time.Now()
	runCtx, cancel := context.WithTimeout(ctx, 75*time.Second)
	defer cancel()

	cmd := exec.CommandContext(runCtx, m.cfg.ColabPython, args...)
	cmd.Env = m.buildSubprocessEnv(true, nil)
	outBytes, err := cmd.Output()
	runMS := time.Since(tStart).Milliseconds()

	exitCode := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			exitCode = 1
		}
	}

	res := &KeepaliveResult{
		Account:   st.ActiveAccount,
		Session:   st.SessionName,
		ExitCode:  exitCode,
		RunMS:     runMS,
		Timestamp: time.Now(),
	}

	trimmed := bytes.TrimSpace(outBytes)
	lastLine := trimmed[bytes.LastIndexByte(trimmed, '\n')+1:]
	if parseErr := json.Unmarshal(lastLine, res); parseErr != nil {
		res.OK = false
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && len(exitErr.Stderr) > 0 {
			trimmed = bytes.TrimSpace(exitErr.Stderr)
		}
		res.Error = "保活脚本返回无效结果：" + string(trimmed)
		if exitCode == 0 {
			exitCode = 1
			res.ExitCode = exitCode
		}
	}
	if res.Error != "" {
		res.Error = m.redact(res.Error)
	} else if !res.OK && res.Status == "" && len(trimmed) > 0 {
		res.Error = m.redact(string(trimmed))
	}

	m.kaMu.Lock()
	if !m.prevKATime.IsZero() {
		res.WallGapSec = int64(tStart.Sub(m.prevKATime).Seconds())
	}
	m.prevKATime = tStart
	switch exitCode {
	case 0, 3, 4:
		m.kaConsecFail = 0
		m.kaMissingStreak = 0
	case 2:
		m.kaMissingStreak++
	default:
		m.kaConsecFail++
	}
	m.lastKA = res
	failStreak := m.kaConsecFail
	missStreak := m.kaMissingStreak
	m.kaMu.Unlock()

	return res, failStreak, missStreak
}

// LastKeepalive returns the latest recorded keepalive outcome.
func (m *Manager) LastKeepalive() *KeepaliveResult {
	m.kaMu.RLock()
	defer m.kaMu.RUnlock()
	if m.lastKA == nil {
		return nil
	}
	cp := *m.lastKA
	return &cp
}

// ParseUsageOutput extracts compute unit balance and burn rate from `colab usage` output.
func ParseUsageOutput(raw string) (balance float64, hasBalance bool, rate float64, hasRate bool) {
	if m := reCCUBalance.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			balance, hasBalance = v, true
		}
	} else if m := rePlainNumber.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			balance, hasBalance = v, true
		}
	}
	if m := reCCURate.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			rate, hasRate = v, true
		}
	}
	return
}

// ClassifyAccountOutput infers authentication and plugin readiness from `colab usage` and `colab sessions`.
func ClassifyAccountOutput(usageOut, sessOut string, usageErr, sessErr error) (string, string) {
	lower := strings.ToLower(usageOut + "\n" + sessOut)
	for _, pat := range []string{
		"to authorize colab-cli",
		"enter the authorization code",
		"not authenticated",
		"eof when reading a line",
		"login required",
		"no credentials",
		"account not found",
		"aborted.",
		"not found (configured:",
		"colab account add",
	} {
		if strings.Contains(lower, pat) {
			return "unauthenticated", "未登录"
		}
	}
	if strings.Contains(lower, "account '") && strings.Contains(lower, "not found") {
		return "unauthenticated", "未登录"
	}
	if strings.Contains(lower, "no such option: -a") || strings.Contains(lower, "no such command 'account'") {
		return "no_colab_ext", "缺少 colab-ext"
	}
	if usageErr == nil && sessErr == nil {
		return "ok", ""
	}
	msg := ""
	if sessErr != nil {
		msg = "会话查询失败：" + sessErr.Error()
	} else if usageErr != nil {
		msg = "余额查询失败：" + usageErr.Error()
	}
	if len([]rune(msg)) > 36 {
		msg = string([]rune(msg)[:33]) + "..."
	}
	return "error", msg
}

func nonEmptyFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir() && info.Size() > 0
}

func shortNetErr(err error) string {
	if err == nil {
		return ""
	}
	low := strings.ToLower(err.Error())
	switch {
	case errors.Is(err, context.DeadlineExceeded) || strings.Contains(low, "timeout") || strings.Contains(low, "deadline exceeded"):
		return "超时"
	case strings.Contains(low, "connection refused"):
		return "连接拒绝"
	case strings.Contains(low, "no such host"):
		return "DNS 解析失败"
	case errors.Is(err, context.Canceled) || strings.Contains(low, "context canceled"):
		return "已取消"
	default:
		msg := strings.TrimSpace(err.Error())
		if len([]rune(msg)) > 40 {
			msg = string([]rune(msg)[:37]) + "..."
		}
		return msg
	}
}

func applyUsageAndSessions(au *AccountUsage, sessionName, uOut, sOut string, redactFn func(string) string) {
	au.UsageRaw = redactFn(strings.TrimSpace(uOut))
	au.Balance, au.HasBalance, au.RatePerHr, au.HasRate = ParseUsageOutput(uOut)
	au.SessionsRaw = redactFn(strings.TrimSpace(sOut))
	for _, line := range strings.Split(sOut, "\n") {
		fields := strings.Fields(line)
		_, hw, ok := strings.Cut(line, "Hardware:")
		if !ok || len(fields) == 0 {
			continue
		}
		if au.ActiveHW == "" {
			au.ActiveHW = strings.TrimSpace(line)
		}
		hardware := strings.Fields(hw)
		hwName := strings.TrimSpace(hw)
		if len(hardware) > 0 {
			hwName = hardware[0]
		}
		sessName := strings.Trim(fields[0], "[]")
		if sessName != "" {
			au.Sessions = append(au.Sessions, fmt.Sprintf("%s (%s)", sessName, hwName))
		}
		if strings.EqualFold(hwName, "G4") {
			au.AnyActiveG4 = true
		}
		if fields[0] == "["+sessionName+"]" && strings.EqualFold(hwName, "G4") {
			au.ActiveG4 = true
			au.ActiveHW = strings.TrimSpace(line)
		}
	}
}

func enrichAccountsMetadata(accounts []AccountUsage, rootDir string) {
	cliMeta := config.ReadColabAccountMeta()
	notes := config.LoadAccountNotes(rootDir)
	for i := range accounts {
		acc := accounts[i].Account
		if meta, ok := cliMeta[acc]; ok {
			if !accounts[i].Registered {
				accounts[i].Registered = meta.Registered
			}
			if accounts[i].Email == "" && meta.Email != "" {
				accounts[i].Email = meta.Email
			}
			if accounts[i].AuthProvider == "" && meta.AuthProvider != "" {
				accounts[i].AuthProvider = meta.AuthProvider
			}
			if accounts[i].DriveLabel == "" && meta.DriveAccount != "" {
				accounts[i].DriveLabel = "->" + meta.DriveAccount
			}
		}
		if note := notes[strings.ToLower(strings.TrimSpace(acc))]; note != "" {
			accounts[i].Note = note
		}
	}
}

func (m *Manager) probeAccountsSingleProc(ctx context.Context, peers []string, session, active string) (bool, []AccountUsage, bool) {
	probePy := filepath.Join(m.cfg.SkillDir, "scripts", "colab_probe.py")
	if !nonEmptyFile(probePy) || m.cfg.ColabPython == "" {
		return false, nil, false
	}
	runCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, m.cfg.ColabPython, "-B", probePy, "--accounts", strings.Join(peers, ","), "--session", session, "--default-account", active)
	cmd.Stdin = nil
	cmd.Env = m.buildSubprocessEnv(true, nil)
	outBytes, err := cmd.Output()
	if err != nil {
		return false, nil, false
	}
	var parsed struct {
		HasExt   bool `json:"has_ext"`
		Accounts []struct {
			Account      string   `json:"account"`
			Email        string   `json:"email"`
			Registered   bool     `json:"registered"`
			AuthProvider string   `json:"auth_provider"`
			AuthStorage  string   `json:"auth_storage"`
			DriveLabel   string   `json:"drive_label"`
			Sessions     []string `json:"sessions"`
			AuthState    string   `json:"auth_state"`
			AuthNote     string   `json:"auth_note"`
			Balance      float64  `json:"balance"`
			HasBalance   bool     `json:"has_balance"`
			RatePerHr    float64  `json:"rate_per_hr"`
			HasRate      bool     `json:"has_rate"`
			ActiveG4     bool     `json:"active_g4"`
			AnyActiveG4  bool     `json:"any_active_g4"`
			ActiveHW     string   `json:"active_hw"`
			UsageRaw     string   `json:"usage_raw"`
			SessionsRaw  string   `json:"sessions_raw"`
		} `json:"accounts"`
	}
	if err := json.Unmarshal(outBytes, &parsed); err != nil || len(parsed.Accounts) != len(peers) || len(peers) == 0 {
		return false, nil, false
	}
	res := make([]AccountUsage, len(parsed.Accounts))
	for i, a := range parsed.Accounts {
		if a.Account != peers[i] || a.AuthState == "" {
			return false, nil, false
		}
		res[i] = AccountUsage{
			Account:      a.Account,
			Email:        strings.TrimSpace(a.Email),
			Registered:   a.Registered,
			AuthProvider: strings.TrimSpace(a.AuthProvider),
			AuthStorage:  strings.TrimSpace(a.AuthStorage),
			DriveLabel:   strings.TrimSpace(a.DriveLabel),
			Sessions:     a.Sessions,
			AuthState:    a.AuthState,
			AuthNote:     a.AuthNote,
			Balance:      a.Balance,
			HasBalance:   a.HasBalance,
			RatePerHr:    a.RatePerHr,
			HasRate:      a.HasRate,
			ActiveG4:     a.ActiveG4,
			AnyActiveG4:  a.AnyActiveG4 || a.ActiveG4,
			ActiveHW:     a.ActiveHW,
			UsageRaw:     m.redact(a.UsageRaw),
			SessionsRaw:  m.redact(a.SessionsRaw),
		}
	}
	return parsed.HasExt, res, true
}

// CollectSnapshotCached returns a cached Snapshot within 20s TTL unless forceRefresh is true,
// coalescing concurrent callers via singleflight.
func (m *Manager) CollectSnapshotCached(ctx context.Context, forceRefresh bool) Snapshot {
	ttl := m.snapTTL
	if ttl <= 0 {
		ttl = 20 * time.Second
	}

	m.snapMu.Lock()
	if !forceRefresh && !m.snapCachedAt.IsZero() && time.Since(m.snapCachedAt) < ttl {
		snap := m.snapCache
		snap.Task = m.TaskState()
		snap.Keepalive = m.LastKeepalive()
		m.snapMu.Unlock()
		return snap
	}
	if fl := m.snapFlight; fl != nil {
		m.snapMu.Unlock()
		select {
		case <-fl.done:
			return fl.snap
		case <-ctx.Done():
			return Snapshot{CollectedAt: time.Now()}
		}
	}
	fl := &snapCall{done: make(chan struct{})}
	m.snapFlight = fl
	m.snapMu.Unlock()

	bgCtx, bgCancel := context.WithTimeout(context.Background(), 45*time.Second)
	go func() {
		defer bgCancel()
		snap := m.collectLive(bgCtx)

		m.snapMu.Lock()
		if bgCtx.Err() == nil {
			m.snapCache = snap
			m.snapCachedAt = time.Now()
		}
		fl.snap = snap
		if m.snapFlight == fl {
			m.snapFlight = nil
		}
		close(fl.done)
		m.snapMu.Unlock()
	}()

	select {
	case <-fl.done:
		return fl.snap
	case <-ctx.Done():
		m.snapMu.Lock()
		cached := m.snapCache
		hasCache := !m.snapCachedAt.IsZero()
		m.snapMu.Unlock()
		if hasCache {
			cached.Task = m.TaskState()
			cached.Keepalive = m.LastKeepalive()
			return cached
		}
		return Snapshot{CollectedAt: time.Now()}
	}
}

// CollectSnapshot always gathers fresh public endpoint health, environment readiness, and Colab account info.
func (m *Manager) CollectSnapshot(ctx context.Context) Snapshot {
	return m.CollectSnapshotCached(ctx, true)
}

func (m *Manager) collectLive(ctx context.Context) Snapshot {
	if m.collectFn != nil {
		return m.collectFn(ctx)
	}
	return m.collectSnapshotLive(ctx)
}

func (m *Manager) probeEndpoint(ctx context.Context, base, path, key string) ([]byte, int, string) {
	ctx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(base, "/")+path, nil)
	if err != nil {
		return nil, 0, "入口地址无效"
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, 0, shortNetErr(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 65536))
	if resp.StatusCode != http.StatusOK {
		return nil, resp.StatusCode, modelHTTPFailure(resp, body, key)
	}
	if err != nil {
		return nil, resp.StatusCode, "HTTP 200，响应读取失败"
	}
	return body, resp.StatusCode, ""
}

func (m *Manager) probeModels(ctx context.Context, base, key, expected string) ([]string, int, string) {
	if key == "" {
		return nil, 0, "未配置 BASALT_KEY"
	}
	body, status, detail := m.probeEndpoint(ctx, base, "/v1/models", key)
	if detail != "" {
		return nil, status, detail
	}
	var parsed struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.Unmarshal(body, &parsed) != nil || parsed.Data == nil {
		return nil, status, "HTTP 200，模型列表格式异常"
	}
	var models []string
	for _, item := range parsed.Data {
		if item.ID != "" {
			models = append(models, item.ID)
		}
	}
	if len(models) == 0 {
		return nil, status, "HTTP 200，模型列表为空"
	}
	if expected != "" && !slices.Contains(models, expected) {
		return models, status, "HTTP 200，未找到此实例的模型 " + expected
	}
	return models, status, ""
}

func (m *Manager) collectSnapshotLive(ctx context.Context) Snapshot {
	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	preset, modelSource, modelHFRepo, modelName, modelAlias := m.resolveModelDeployment(st, eff)

	_, dockerErr := os.Stat("/.dockerenv")
	inDocker := dockerErr == nil
	rtLabel := fmt.Sprintf("本机 (%s/%s)", runtime.GOOS, runtime.GOARCH)
	if inDocker {
		rtLabel = fmt.Sprintf("Docker (%s/%s)", runtime.GOOS, runtime.GOARCH)
	}
	cliPath, _ := exec.LookPath("colab")
	cfTokenPath := m.cfg.RootValue("CF_TUNNEL_TOKEN_FILE", filepath.Join(m.cfg.WorkDir, "cf-tunnel.token"))
	hasCFToken := nonEmptyFile(cfTokenPath)
	hasTunnelToken := hasCFToken
	if eff.TunnelMode == "ssh" || eff.TunnelMode == "both" {
		sshKey := m.cfg.RootValue("SSH_TUNNEL_KEY_FILE", filepath.Join(m.cfg.WorkDir, "ssh-tunnel.key"))
		targetUser, targetHost, hasTarget := strings.Cut(m.cfg.RootValue("SSH_TUNNEL_TARGET", ""), "@")
		if !hasTarget {
			targetUser = ""
		}
		hasDestination := (eff.SSHTunnelHost != "" || targetHost != "") && m.cfg.RootValue("SSH_TUNNEL_USER", targetUser) != ""
		hasTunnelToken = hasDestination && nonEmptyFile(sshKey) && (eff.TunnelMode == "ssh" || hasCFToken)
		if m.cfg.RootValue("SSH_TUNNEL_STRICT_HOST_KEY", "") == "yes" {
			knownHosts := m.cfg.RootValue("SSH_TUNNEL_KNOWN_HOSTS_FILE", filepath.Join(m.cfg.WorkDir, "ssh-tunnel.known_hosts"))
			hasTunnelToken = hasTunnelToken && nonEmptyFile(knownHosts)
		}
	}

	_, manualStopErr := os.Stat(filepath.Join(m.cfg.WorkDir, "logs", "manual_stop"))

	botMode := m.cfg.TGMode
	if botMode == "" {
		botMode = "polling"
	}

	snap := Snapshot{
		CollectedAt: time.Now().In(m.cfg.Location),
		TZ:          m.cfg.TZ,
		PublicURL:   eff.PublicURL,
		Keepalive:   m.LastKeepalive(),
		Task:        m.TaskState(),
		Preset:      preset,
		ModelSource: modelSource,
		ModelHFRepo: modelHFRepo,
		ModelName:   modelName,
		ModelAlias:  modelAlias,
		Env: EnvStatus{
			InDocker:         inDocker,
			RuntimeLabel:     rtLabel,
			BotMode:          botMode,
			BotUptime:        time.Since(m.startedAt),
			ColabCLIPath:     cliPath,
			TunnelMode:       eff.TunnelMode,
			HasTunnelToken:   hasTunnelToken,
			HasBasaltKey:     eff.BasaltKey != "",
			HasHFToken:       eff.HasHFToken,
			ManualStopLocked: manualStopErr == nil,
			WorkEnvExists:    nonEmptyFile(filepath.Join(m.cfg.WorkDir, ".env")),
		},
	}

	var wg sync.WaitGroup

	// These probes verify metadata only. Inference is requested explicitly by an admin.
	wg.Add(2)
	go func() {
		defer wg.Done()
		t0 := time.Now()
		body, status, detail := m.probeEndpoint(ctx, eff.PublicURL, "/health", "")
		snap.HealthLatencyMS = time.Since(t0).Milliseconds()
		snap.HealthStatus, snap.HealthErr = status, detail
		if detail != "" {
			return
		}
		snap.HealthBody = strings.TrimSpace(string(body))
		var health struct {
			Status     string `json:"status"`
			MaxContext int    `json:"max_context"`
		}
		if json.Unmarshal(body, &health) != nil || health.Status == "" {
			snap.HealthErr = "HTTP 200，健康响应格式异常"
			return
		}
		snap.HealthOK = health.Status == "ok"
		if snap.HealthOK && health.MaxContext > 0 {
			snap.MaxContextTokens = health.MaxContext
		}
		if !snap.HealthOK {
			snap.HealthErr = "HTTP 200，健康状态异常"
		}
	}()
	var expected string
	if eff.TunnelMode == "both" {
		expected = modelAlias
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, status, detail := m.probeModels(ctx, eff.SSHTunnelURL, eff.BasaltKey, expected)
			snap.SSHRoute = &ModelRoute{URL: eff.SSHTunnelURL, Status: status, OK: detail == "", Err: detail}
		}()
	}
	go func() {
		defer wg.Done()
		snap.Models, snap.ModelsStatus, snap.ModelsErr = m.probeModels(ctx, eff.PublicURL, eff.BasaltKey, expected)
		snap.ModelsOK = snap.ModelsErr == ""
	}()

	// 3. Colab CLI plugin check + accounts usage/sessions
	accounts := make([]AccountUsage, len(eff.KeepalivePeers))
	wg.Add(1)
	go func() {
		defer wg.Done()
		if cliPath == "" {
			for i, acc := range eff.KeepalivePeers {
				accounts[i] = AccountUsage{
					Account:   acc,
					AuthState: "cli_missing",
					AuthNote:  "未安装 colab CLI",
					UsageRaw:  "(未找到 colab 可执行文件)",
				}
			}
			return
		}

		if hasExt, probedAccounts, ok := m.probeAccountsSingleProc(ctx, eff.KeepalivePeers, st.SessionName, st.ActiveAccount); ok {
			snap.Env.HasColabExt = hasExt
			copy(accounts, probedAccounts)
			return
		}

		extOutput, extErr := m.runColabNoAccount(ctx, 5*time.Second, "account", "--help")
		if extErr != nil {
			status, _ := ClassifyAccountOutput("", extOutput, nil, extErr)
			if status != "no_colab_ext" {
				snap.Env.ColabExtCheckFailed = true
				for i, acc := range eff.KeepalivePeers {
					accounts[i] = AccountUsage{Account: acc, AuthState: "error", AuthNote: "多账号支持检测失败"}
				}
				return
			}
		}
		hasExt := extErr == nil
		snap.Env.HasColabExt = hasExt

		if !hasExt {
			uOut, uErr := m.runColabRaw(ctx, 15*time.Second, "usage")
			sOut, sErr := m.runColabRaw(ctx, 15*time.Second, "sessions")
			defState, defNote := ClassifyAccountOutput(uOut, sOut, uErr, sErr)
			primaryIdx := 0
			for i, acc := range eff.KeepalivePeers {
				if acc == st.ActiveAccount {
					primaryIdx = i
					break
				}
			}
			for i, acc := range eff.KeepalivePeers {
				au := AccountUsage{Account: acc}
				if i == primaryIdx {
					applyUsageAndSessions(&au, st.SessionName, uOut, sOut, m.redact)
					au.AuthState = defState
					au.AuthNote = defNote
				} else {
					au.AuthState = "no_colab_ext"
					au.AuthNote = "需安装 colab-ext"
					au.UsageRaw = "(缺少 colab-ext，无法查询独立账号)"
				}
				accounts[i] = au
			}
			return
		}

		var accWG sync.WaitGroup
		for i, acc := range eff.KeepalivePeers {
			accWG.Add(1)
			go func(idx int, account string) {
				defer accWG.Done()
				au := AccountUsage{Account: account}
				uOut, uErr := m.runColabRaw(ctx, 18*time.Second, "-a", account, "usage")
				sOut, sErr := m.runColabRaw(ctx, 18*time.Second, "-a", account, "sessions")
				applyUsageAndSessions(&au, st.SessionName, uOut, sOut, m.redact)
				au.AuthState, au.AuthNote = ClassifyAccountOutput(uOut, sOut, uErr, sErr)
				accounts[idx] = au
			}(i, acc)
		}
		accWG.Wait()
	}()

	wg.Wait()
	enrichAccountsMetadata(accounts, m.cfg.RootDir())
	snap.Accounts = accounts
	snap.Bench = LoadBenchSummary(m.cfg.WorkDir)

	// A pool probe can observe another account's session. It must never rebind the instance.
	var liveG4 []string
	for _, acc := range snap.Accounts {
		if acc.ActiveG4 {
			liveG4 = append(liveG4, acc.Account)
		}
	}
	hwAccount := ""
	for _, acc := range liveG4 {
		if acc == st.ActiveAccount {
			hwAccount = acc
			break
		}
	}
	if m.cfg.BoundAccount == "" && hwAccount == "" && len(liveG4) > 0 {
		hwAccount = liveG4[0]
	}
	if hwAccount != "" {
		snap.Hardware = m.FetchHardware(ctx, hwAccount, st.SessionName)
	}
	return snap
}

// ParseHardwareTelemetry extracts and decodes the JSON object produced by `ctl_g4.sh hw --json`.
func ParseHardwareTelemetry(raw string) *HardwareTelemetry {
	lines := strings.Split(strings.TrimSpace(raw), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		s := strings.TrimSpace(lines[i])
		if strings.HasPrefix(s, "{") && strings.HasSuffix(s, "}") {
			var ht HardwareTelemetry
			if err := json.Unmarshal([]byte(s), &ht); err == nil && (ht.Status != "" || ht.GPU != nil || ht.Host != nil) {
				ht.CollectedAt = time.Now()
				return &ht
			}
		}
	}
	if start, end := strings.Index(raw, "{"), strings.LastIndex(raw, "}"); start >= 0 && end > start {
		var ht HardwareTelemetry
		if err := json.Unmarshal([]byte(raw[start:end+1]), &ht); err == nil && (ht.Status != "" || ht.GPU != nil || ht.Host != nil) {
			ht.CollectedAt = time.Now()
			return &ht
		}
	}
	return nil
}

// FetchHardware queries remote GPU, RAM, disk, and service processes via `ctl_g4.sh hw --json`.
func (m *Manager) FetchHardware(ctx context.Context, account, session string) *HardwareTelemetry {
	ctlPath := filepath.Join(m.cfg.SkillDir, "scripts", "ctl_g4.sh")
	runCtx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, ctlPath, "hw", "--json", account, session)
	cmd.Stdin = nil
	cmd.Dir = m.cfg.WorkDir
	cmd.Env = m.buildSubprocessEnv(true, nil)
	out, err := cmd.CombinedOutput()
	redacted := m.redact(string(out))
	if parsed := ParseHardwareTelemetry(redacted); parsed != nil {
		if parsed.Account == "" {
			parsed.Account = account
		}
		if parsed.Session == "" {
			parsed.Session = session
		}
		return parsed
	}
	errMsg := strings.TrimSpace(redacted)
	if errMsg == "" && err != nil {
		errMsg = err.Error()
	}
	if len([]rune(errMsg)) > 160 {
		errMsg = string([]rune(errMsg)[:157]) + "..."
	}
	return &HardwareTelemetry{
		OK:          false,
		Status:      "error",
		Error:       errMsg,
		Account:     account,
		Session:     session,
		CollectedAt: time.Now(),
	}
}

// FetchLogs retrieves remote/local logs via ctl_g4.sh.
func (m *Manager) FetchLogs(ctx context.Context, target string, lines int) (string, error) {
	st := m.state.Snapshot()
	ctlPath := filepath.Join(m.cfg.SkillDir, "scripts", "ctl_g4.sh")
	runCtx, cancel := context.WithTimeout(ctx, 35*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, ctlPath, "logs", target, strconv.Itoa(lines), st.ActiveAccount, st.SessionName)
	cmd.Dir = m.cfg.WorkDir
	cmd.Env = m.buildSubprocessEnv(true, nil)
	out, err := cmd.CombinedOutput()
	return m.redact(string(out)), err
}

// StartOAuthLogin initiates headless OAuth2 login and returns the authorization URL.
func (m *Manager) StartOAuthLogin(ctx context.Context, account string) (string, string, error) {
	m.oauthMu.Lock()
	defer m.oauthMu.Unlock()
	if _, extErr := m.runColabNoAccount(ctx, 5*time.Second, "account", "--help"); extErr != nil {
		msg := "当前环境缺少 colab-ext 多账号扩展，无法执行无头账号登录；请通过 docker compose up -d 在容器内运行或先安装 colab-ext。"
		return "", msg, fmt.Errorf("%s", msg)
	}
	exists := false
	if jsonOut, jErr := m.runColabNoAccount(ctx, 12*time.Second, "account", "list", "--json"); jErr == nil {
		if idx := strings.Index(jsonOut, "{"); idx >= 0 {
			var parsed struct {
				Accounts []struct {
					Account string `json:"account"`
				} `json:"accounts"`
			}
			if json.Unmarshal([]byte(jsonOut[idx:]), &parsed) == nil && len(parsed.Accounts) > 0 {
				for _, row := range parsed.Accounts {
					if row.Account == account {
						exists = true
						break
					}
				}
			}
		}
	}
	if !exists {
		listOut, _ := m.runColabNoAccount(ctx, 12*time.Second, "account", "list")
		for _, line := range strings.Split(listOut, "\n") {
			if strings.Contains(line, " "+account+" ") || strings.HasPrefix(strings.TrimSpace(line), "* "+account) || strings.HasPrefix(strings.TrimSpace(line), account+" ") {
				exists = true
				break
			}
		}
	}

	var out string
	var err error
	if exists {
		out, err = m.runColabNoAccount(ctx, 20*time.Second, "account", "login", account, "--no-drive", "--url-only", "--no-browser")
	} else {
		out, err = m.runColabNoAccount(ctx, 20*time.Second, "account", "add", account, "--no-drive", "--url-only", "--no-browser")
	}
	u := reURL.FindString(out)
	return u, m.redact(out), err
}

// CompleteOAuthLogin finishes headless OAuth2 login with the user-pasted code.
func (m *Manager) CompleteOAuthLogin(ctx context.Context, account, code string) (string, error) {
	m.oauthMu.Lock()
	defer m.oauthMu.Unlock()
	out, err := m.runColabNoAccount(ctx, 25*time.Second, "account", "login", account, "--code", strings.TrimSpace(code), "--no-drive")
	return m.redact(out), err
}

func stripEnvKeys(env []string, drop ...string) []string {
	if len(drop) == 0 {
		return env
	}
	dropSet := make(map[string]bool, len(drop))
	for _, k := range drop {
		dropSet[k] = true
	}
	out := make([]string, 0, len(env))
	for _, kv := range env {
		if k, _, ok := strings.Cut(kv, "="); ok && dropSet[k] {
			continue
		}
		out = append(out, kv)
	}
	return out
}

func (m *Manager) runColabNoAccount(ctx context.Context, timeout time.Duration, args ...string) (string, error) {
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "colab", args...)
	cmd.Stdin = nil
	cmd.Env = stripEnvKeys(m.buildSubprocessEnv(true, nil), "COLAB_ACCOUNT")
	b, err := cmd.CombinedOutput()
	return string(b), err
}

func (m *Manager) runColabRaw(ctx context.Context, timeout time.Duration, args ...string) (string, error) {
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "colab", args...)
	// Keep Stdin nil (/dev/null) so colab CLI never hangs on interactive OAuth prompts.
	cmd.Stdin = nil
	cmd.Env = m.buildSubprocessEnv(true, nil)
	b, err := cmd.CombinedOutput()
	return string(b), err
}

func (m *Manager) runColabCmd(ctx context.Context, timeout time.Duration, args ...string) (string, error) {
	out, err := m.runColabRaw(ctx, timeout, args...)
	if err != nil && len(args) >= 2 && args[0] == "-a" && strings.Contains(out, "No such option: -a") {
		return m.runColabRaw(ctx, timeout, args[2:]...)
	}
	return out, err
}

func (m *Manager) buildSubprocessEnv(stripProxy bool, extra map[string]string) []string {
	envMap := make(map[string]string)
	for _, kv := range os.Environ() {
		idx := strings.IndexByte(kv, '=')
		if idx <= 0 {
			continue
		}
		k, v := kv[:idx], kv[idx+1:]
		if stripProxy {
			low := strings.ToLower(k)
			if low == "all_proxy" || low == "http_proxy" || low == "https_proxy" {
				continue
			}
		}
		envMap[k] = v
	}

	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	envMap["COLAB_WORKDIR"] = m.cfg.WorkDir
	envMap["COLAB_ACCOUNT"] = st.ActiveAccount
	envMap["COLAB_SESSION"] = st.SessionName
	envMap["COLAB_TOKEN_STORAGE"] = "file"
	envMap["COLAB_CLI_PYTHON"] = m.cfg.ColabPython
	envMap["COLAB_SKIP_DAEMON_KEEPALIVE"] = "1"
	if stripProxy {
		envMap["COLAB_US_PROXY"] = "0"
	}
	if eff.PublicHost != "" {
		envMap["PUBLIC_HOST"] = eff.PublicHost
	}
	if eff.PublicURL != "" {
		envMap["PUBLIC_URL"] = eff.PublicURL
	}
	if eff.TunnelMode != "" {
		envMap["TUNNEL_MODE"] = eff.TunnelMode
	}
	if eff.BasaltKey != "" {
		envMap["BASALT_KEY"] = eff.BasaltKey
	}

	// Overlay optional WORKDIR/.env values for legacy standalone CLI compatibility.
	for k, v := range m.cfg.DeploymentVars() {
		if v != "" {
			envMap[k] = v
		}
	}
	for k, v := range m.cfg.Overrides {
		envMap[k] = v
	}
	if m.cfg.BoundAccount != "" {
		envMap["COLAB_ACCOUNT"] = m.cfg.BoundAccount
		envMap["COLAB_SESSION"] = st.SessionName
	}
	envMap["COLAB_KEEPALIVE_PEERS"] = strings.Join(eff.KeepalivePeers, " ")
	_, mSource, mRepo, mName, mAlias := m.resolveModelDeployment(st, eff)
	envMap["MODEL_SOURCE"] = mSource
	envMap["MODEL_HF_REPO"] = mRepo
	envMap["MODEL_NAME"] = mName
	envMap["MODEL_ALIAS"] = mAlias
	if st.ModelPresetSelected {
		envMap["COLAB_BOT_PRESET_HF_REPO"] = mRepo
		envMap["COLAB_BOT_PRESET_FILE"] = mName
		envMap["COLAB_BOT_PRESET_ALIAS"] = mAlias
	}
	for k, v := range extra {
		envMap[k] = v
	}

	out := make([]string, 0, len(envMap))
	for k, v := range envMap {
		out = append(out, k+"="+v)
	}
	return out
}

func (m *Manager) resolveModelDeployment(st config.BotStateData, eff config.EffectiveEnv) (preset config.ModelPreset, source, repo, fileName, alias string) {
	var ok bool
	preset, ok = config.LookupPreset(st.ModelPreset)
	if !ok {
		preset = config.BuiltinModelPresets[0]
	}
	workEnv := m.cfg.DeploymentVars()
	hasCustom := func(k string) bool {
		return strings.TrimSpace(workEnv[k]) != "" || strings.TrimSpace(os.Getenv(k)) != ""
	}
	if st.ModelPresetSelected || (!hasCustom("MODEL_HF_REPO") && !hasCustom("MODEL_NAME")) {
		return preset, "hf", preset.HFRepo, preset.FileName, preset.Alias
	}
	return preset, eff.ModelSource, eff.ModelHFRepo, eff.ModelName, eff.ModelAlias
}

// Avoid a heartbeat during release or an allocation that has not handed off its session.
func (m *Manager) IsBusyStopTask() bool {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	return m.current != nil && (m.current.script == "stop_g4.sh" || (m.current.script == "start_g4.sh" && m.current.keepaliveAccount == ""))
}

func (m *Manager) ModelDeployment() (config.ModelPreset, string, string, string, string) {
	return m.resolveModelDeployment(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}
