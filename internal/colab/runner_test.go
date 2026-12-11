package colab

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"colab-g4-tgbot/internal/config"
)

func TestParseUsageOutputAndClassifyAccountOutput(t *testing.T) {
	raw := "Available compute units: 2479.99\nConsumption rate: 12.50/hr\n"
	bal, hasBal, rate, hasRate := ParseUsageOutput(raw)
	if !hasBal || bal != 2479.99 || !hasRate || rate != 12.50 {
		t.Fatalf("ParseUsageOutput unexpected: bal=%v(%v) rate=%v(%v)", bal, hasBal, rate, hasRate)
	}

	cases := []struct {
		name     string
		usageOut string
		sessOut  string
		usageErr error
		sessErr  error
		want     string
	}{
		{
			name:     "authenticated",
			usageOut: raw,
			sessOut:  "No active sessions",
			want:     "ok",
		},
		{
			name:     "unauthenticated_oauth_prompt",
			usageOut: "Enter the authorization code: [colab] Warning: failed: EOF when reading a line",
			sessOut:  "To authorize colab-cli, visit this URL... Enter the authorization code:\nAborted.",
			sessErr:  errors.New("exit status 1"),
			want:     "unauthenticated",
		},
		{
			name:     "missing_colab_ext",
			usageOut: "No such option: -a",
			sessOut:  "No such option: -a",
			usageErr: errors.New("exit status 2"),
			sessErr:  errors.New("exit status 2"),
			want:     "no_colab_ext",
		},
		{
			name:     "unregistered_colab_ext_account",
			usageOut: "[colab] Account 'acc1' not found (configured: default). Run `colab account add acc1` first.",
			sessOut:  "[colab] Account 'acc1' not found (configured: default).",
			usageErr: errors.New("exit status 1"),
			sessErr:  errors.New("exit status 1"),
			want:     "unauthenticated",
		},
		{
			name:     "generic_error",
			usageOut: "network unreachable",
			sessOut:  "500 internal error",
			usageErr: errors.New("exit status 1"),
			sessErr:  errors.New("exit status 1"),
			want:     "error",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, _ := ClassifyAccountOutput(tc.usageOut, tc.sessOut, tc.usageErr, tc.sessErr)
			if got != tc.want {
				t.Fatalf("ClassifyAccountOutput got %q, want %q", got, tc.want)
			}
		})
	}

	stripped := stripEnvKeys([]string{
		"COLAB_ACCOUNT=acc1",
		"COLAB_TOKEN_STORAGE=file",
		"BASALT_KEY=k1",
	}, "COLAB_ACCOUNT")
	joined := strings.Join(stripped, "\n")
	if strings.Contains(joined, "COLAB_ACCOUNT=") || !strings.Contains(joined, "COLAB_TOKEN_STORAGE=file") || !strings.Contains(joined, "BASALT_KEY=k1") {
		t.Fatalf("unexpected stripEnvKeys output: %v", stripped)
	}
}

func TestParseGrabEventLoadBenchSummaryAndSnapshotCache(t *testing.T) {
	tmp := t.TempDir()
	_ = os.MkdirAll(filepath.Join(tmp, "logs"), 0o755)
	benchJSON := `{
  "metadata": {"tag": "tg-quick", "model": "qwen4", "timestamp_utc": "2026-12-09T07:00:00Z"},
  "scenarios": {
    "quality": {"gate_passed": true, "passed": 5, "total": 5},
    "prefix": {"entries": [{"summary": {"cold_ttft_ms": 420.5, "warm_ttft_p50_ms": 68.2, "warm_decode_tps_p50": 82.4}}]},
    "trajectory": {"summary": {"avg_ttft_ms": 95.0}},
    "burst": {"levels": [{"summary": {"aggregate_output_tps": 312.6}, "engine_metrics": {"mtp_mean_tokens_per_step": 3.42}}]}
  }
}`
	if err := os.WriteFile(filepath.Join(tmp, "logs", "bench_quick.json"), []byte(benchJSON), 0o600); err != nil {
		t.Fatalf("write bench_quick.json: %v", err)
	}
	bs := LoadBenchSummary(tmp)
	if bs == nil || !bs.GatePassed || bs.QualityPassed != 5 || bs.BurstPeakTPS != 312.6 || bs.MTPMeanTokens != 3.42 {
		t.Fatalf("unexpected BenchSummary: %+v", bs)
	}

	// Verify CollectSnapshotCached caches within TTL, coalesces concurrent calls, and bypasses on forceRefresh.
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC}
	st, _ := config.LoadState(tmp)
	mgr := NewManager(cfg, st)
	var calls atomic.Int32
	mgr.collectFn = func(context.Context) Snapshot {
		calls.Add(1)
		time.Sleep(20 * time.Millisecond)
		return Snapshot{CollectedAt: time.Now(), HealthOK: true}
	}

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = mgr.CollectSnapshotCached(context.Background(), false)
		}()
	}
	wg.Wait()
	if calls.Load() != 1 {
		t.Fatalf("expected singleflight to coalesce 4 concurrent misses into 1 call, got %d", calls.Load())
	}
	_ = mgr.CollectSnapshotCached(context.Background(), false)
	if calls.Load() != 1 {
		t.Fatalf("expected TTL cache hit, got calls=%d", calls.Load())
	}
	_ = mgr.CollectSnapshotCached(context.Background(), true)
	if calls.Load() != 2 {
		t.Fatalf("expected forceRefresh=true to run second call, got calls=%d", calls.Load())
	}

	// Verify RemoveManualStop removes lock file without error when missing.
	lockPath := filepath.Join(tmp, "logs", "manual_stop")
	_ = os.WriteFile(lockPath, []byte("1\n"), 0o600)
	if err := mgr.RemoveManualStop(); err != nil {
		t.Fatalf("RemoveManualStop: %v", err)
	}
	if _, err := os.Stat(lockPath); !os.IsNotExist(err) {
		t.Fatalf("expected manual_stop removed")
	}
}

func TestParseHardwareTelemetry(t *testing.T) {
	raw := `noise prefix line
{"ok": true, "status": "online", "account": "acc1", "session": "g4_unbound", "gpu": {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "driver_version": "570.124", "cuda_version": "12.8", "mem_used_mib": 23761, "mem_total_mib": 97887, "mem_free_mib": 73490, "temp_c": 29, "pstate": "P0", "util_gpu_pct": 0, "util_mem_pct": 1, "power_w": 84.23, "power_limit_w": 600.0, "clock_sm_mhz": 240, "clock_mem_mhz": 14001}, "host": {"cpu_cores": 32, "load_1m": 1.25, "load_5m": 1.1, "load_15m": 0.9, "uptime_sec": 3720, "mem_total_bytes": 188978561024, "mem_used_bytes": 42949672960, "mem_cache_bytes": 61203283968, "mem_avail_bytes": 146028888064, "disk_mount": "/content", "disk_total_bytes": 253403070464, "disk_used_bytes": 36507222016, "disk_free_bytes": 217969590272, "disk_used_pct": 14.4, "model_bytes": 22548578304}, "services": {"tmux_sessions": ["basalt-server", "cf-tunnel"], "port_18060_open": true, "boot_ready": {"alias": "qwen4", "model": "Qwen4-35B-A3B-Unbound-NVFP4.basalt", "tunnel_mode": "cf", "ts": "2026-12-09T07:00:00Z", "nonce": "n1"}, "processes": [{"pid": 1234, "name": "basalt", "rss_mib": 2150.5, "cpu_pct": 4.2, "etime": "01:02:03"}]}}`
	ht := ParseHardwareTelemetry(raw)
	if ht == nil || !ht.OK || ht.GPU == nil || ht.Host == nil || ht.Services == nil {
		t.Fatalf("expected non-nil full HardwareTelemetry, got %+v", ht)
	}
	if ht.GPU.Name != "NVIDIA RTX PRO 6000 Blackwell Server Edition" || ht.GPU.MemUsedMiB != 23761 || ht.GPU.PowerLimitW != 600.0 {
		t.Fatalf("unexpected GPU struct: %+v", ht.GPU)
	}
	if ht.Host.CPUCores != 32 || ht.Host.DiskMount != "/content" || len(ht.Services.Processes) != 1 {
		t.Fatalf("unexpected Host/Services: host=%+v svc=%+v", ht.Host, ht.Services)
	}
	if ParseHardwareTelemetry("no json here") != nil {
		t.Fatalf("expected nil on non-json hardware output")
	}
}

func TestBuildSubprocessEnvWithoutWorkdirDotEnv(t *testing.T) {
	tmp := t.TempDir()
	for _, k := range []string{"BASALT_KEY", "PUBLIC_HOST", "PUBLIC_URL", "TUNNEL_MODE", "MODEL_SOURCE", "MODEL_HF_REPO", "MODEL_NAME", "MODEL_ALIAS"} {
		t.Setenv(k, "")
		_ = os.Unsetenv(k)
	}
	t.Setenv("BASALT_KEY", "single-root-key")
	t.Setenv("PUBLIC_HOST", "solo.example.com")

	cfg := &config.Config{WorkDir: tmp, ColabPython: "python3", Location: time.UTC}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	mgr := NewManager(cfg, st)

	toMap := func(kvs []string) map[string]string {
		m := make(map[string]string, len(kvs))
		for _, kv := range kvs {
			if k, v, ok := strings.Cut(kv, "="); ok {
				m[k] = v
			}
		}
		return m
	}

	env1 := toMap(mgr.buildSubprocessEnv(true, nil))
	if env1["BASALT_KEY"] != "single-root-key" || env1["PUBLIC_HOST"] != "solo.example.com" || env1["PUBLIC_URL"] != "https://solo.example.com" {
		t.Fatalf("expected process env propagation without workdir/.env, got BASALT_KEY=%q PUBLIC_HOST=%q PUBLIC_URL=%q", env1["BASALT_KEY"], env1["PUBLIC_HOST"], env1["PUBLIC_URL"])
	}
	if env1["MODEL_HF_REPO"] != config.BuiltinModelPresets[0].HFRepo || env1["MODEL_ALIAS"] != config.BuiltinModelPresets[0].Alias {
		t.Fatalf("expected default preset in env1, got repo=%q alias=%q", env1["MODEL_HF_REPO"], env1["MODEL_ALIAS"])
	}
	if env1["COLAB_SKIP_DAEMON_KEEPALIVE"] != "1" {
		t.Fatalf("expected COLAB_SKIP_DAEMON_KEEPALIVE=1 in env1, got %q", env1["COLAB_SKIP_DAEMON_KEEPALIVE"])
	}

	// Switching preset via BotState must propagate immediately without creating WORKDIR/.env.
	if err := st.Update(func(s *config.BotStateData) {
		s.ModelPreset = config.BuiltinModelPresets[1].ID
		s.ModelPresetSelected = true
	}); err != nil {
		t.Fatalf("state update: %v", err)
	}
	env2 := toMap(mgr.buildSubprocessEnv(true, nil))
	if env2["MODEL_HF_REPO"] != config.BuiltinModelPresets[1].HFRepo || env2["MODEL_NAME"] != config.BuiltinModelPresets[1].FileName {
		t.Fatalf("expected switched preset in env2, got repo=%q name=%q", env2["MODEL_HF_REPO"], env2["MODEL_NAME"])
	}
	if _, err := os.Stat(filepath.Join(tmp, ".env")); !os.IsNotExist(err) {
		t.Fatalf("expected no %s/.env created, stat err=%v", tmp, err)
	}
	for _, preset := range config.BuiltinModelPresets {
		if err := st.Update(func(s *config.BotStateData) { s.ModelPreset = preset.ID }); err != nil {
			t.Fatal(err)
		}
		env := toMap(mgr.buildSubprocessEnv(false, nil))
		if env["COLAB_BOT_PRESET_HF_REPO"] != preset.HFRepo || env["COLAB_BOT_PRESET_FILE"] != preset.FileName || env["COLAB_BOT_PRESET_ALIAS"] != preset.Alias {
			t.Fatalf("incorrect %s deployment preset: %+v", preset.ID, env)
		}
	}
}

func TestDeploymentStartsKeepaliveForBoundAccount(t *testing.T) {
	work := t.TempDir()
	scripts := filepath.Join(work, "scripts")
	if err := os.MkdirAll(scripts, 0755); err != nil {
		t.Fatal(err)
	}
	write := func(path, text string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(text), 0700); err != nil {
			t.Fatal(err)
		}
	}
	write(filepath.Join(scripts, "start_g4.sh"), "#!/bin/sh\necho deployed\n")
	probe := filepath.Join(work, "probe")
	write(probe, `#!/bin/sh
while [ "$1" != --account ]; do shift; done
printf '{"ok":true,"status":"ok","account":"%s","diagnostic":{"detail":"{test}"}}\n' "$2"
`)
	if err := os.Mkdir(filepath.Join(work, "logs"), 0755); err != nil {
		t.Fatal(err)
	}
	write(filepath.Join(work, "logs", "manual_stop"), "stopped")
	state, _ := config.LoadState(work)
	if err := state.Update(func(st *config.BotStateData) { st.ActiveAccount = "acc1"; st.KeepaliveEnabled = false }); err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(&config.Config{WorkDir: work, SkillDir: work, ColabPython: probe}, state)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	var targets []string
	mgr.SetTaskEventHook(func(event, account string) {
		if event != "KEEPALIVE_DUE" {
			return
		}
		if mgr.IsBusyStopTask() {
			t.Error("heartbeat blocked during race")
		}
		if !state.Snapshot().KeepaliveEnabled {
			t.Error("heartbeat disabled")
		}
		if _, err := os.Stat(filepath.Join(work, "logs", "manual_stop")); !os.IsNotExist(err) {
			t.Error("previous stop still active")
		}
		res, _, _ := mgr.RunKeepaliveOnce(ctx)
		if !res.OK || res.Account != account {
			t.Errorf("probe result %+v", res)
		}
		targets = append(targets, res.Account)
	})
	done := make(chan error, 1)
	if err := mgr.StartTask(ctx, "start_g4.sh", "start_g4.sh", nil, nil, nil, func(err error, _ []string) { done <- err }); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if strings.Join(targets, ",") != "acc1" {
		t.Fatalf("heartbeat targets: %v", targets)
	}
}

func TestSessionLookupStaysWithinTargetRow(t *testing.T) {
	var account AccountUsage
	applyUsageAndSessions(&account, "target", "", "[target] ep | Hardware: CPU\n[other] ep2 | Hardware: G4", func(s string) string { return s })
	if account.ActiveG4 {
		t.Fatal("another session's G4 was attributed to the target")
	}
	if state, _ := ClassifyAccountOutput("Balance: 42", "", nil, errors.New("timeout")); state != "error" {
		t.Fatalf("failed session query classified as %s", state)
	}
}

func TestStaleCancelAndTaskDrain(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	cur := &activeTask{cancel: cancel, startedAt: time.Now(), done: make(chan struct{}), logs: NewRingLog(1)}
	mgr := &Manager{current: cur}
	if mgr.CancelTaskStartedAt(cur.startedAt.UnixNano()-1) || ctx.Err() != nil {
		t.Fatal("stale cancel reached the current task")
	}
	go func() {
		<-ctx.Done()
		mgr.finishTask(cur, ctx.Err())
	}()
	deadline, stop := context.WithTimeout(context.Background(), time.Second)
	defer stop()
	if err := mgr.DrainTask(deadline); err != nil || mgr.TaskState().Running {
		t.Fatalf("shutdown did not drain task: %v", err)
	}
}

// Exercise the Go subprocess boundary with the JSON envelope produced by the probe.
func TestProbeAccountsReadsNestedJSON(t *testing.T) {
	work := t.TempDir()
	scripts := filepath.Join(work, "scripts")
	if err := os.Mkdir(scripts, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(scripts, "colab_probe.py"), []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	probe := filepath.Join(work, "probe")
	fixture := `#!/bin/sh
[ "$7" = "--default-account" ] && [ "$8" = "acc2" ] || exit 1
echo 'SDK diagnostic {message}' >&2
cat "$PROBE_REPLY"
`
	if err := os.WriteFile(probe, []byte(fixture), 0700); err != nil {
		t.Fatal(err)
	}
	reply := filepath.Join(work, "fixture.json")
	t.Setenv("PROBE_REPLY", reply)
	state, err := config.LoadState(work)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(&config.Config{WorkDir: work, SkillDir: work, ColabPython: probe}, state)
	probeRows := func(rows string) ([]AccountUsage, bool) {
		t.Helper()
		if err := os.WriteFile(reply, []byte(`{"has_ext":true,"accounts":`+rows+`}`), 0600); err != nil {
			t.Fatal(err)
		}
		_, result, ok := mgr.probeAccountsSingleProc(context.Background(), []string{"acc1", "acc2"}, "test", "acc2")
		return result, ok
	}
	first := `{"account":"acc1","auth_state":"error","usage_raw":"quota {unavailable}"}`
	second := `{"account":"acc2","auth_state":"ok","active_g4":true}`
	if rows, ok := probeRows("[" + first + "," + second + "]"); !ok || !rows[1].ActiveG4 || rows[0].UsageRaw != "quota {unavailable}" {
		t.Fatalf("unexpected probe result: %+v", rows)
	}
	for _, invalid := range []string{"[" + first + "]", "[" + second + "," + first + "]"} {
		if _, ok := probeRows(invalid); ok {
			t.Fatalf("accepted incorrect account list: %s", invalid)
		}
	}
}

func TestSnapshotChecksModelListWithoutGenerating(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	t.Setenv("TUNNEL_MODE", "cf")
	for _, tc := range []struct {
		body string
		ok   bool
	}{
		{`{"data":[{"id":"qwen4"}]}`, true}, {`{"data":[]}`, false}, {`{"error":"missing"}`, false}, {`<html>access denied</html>`, false},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/health":
				_, _ = w.Write([]byte(`{"status":"ok","loaded":true,"max_context":65536}`))
			case "/v1/models":
				if r.Header.Get("Authorization") != "Bearer instance-key" {
					t.Error("missing instance credentials")
				}
				_, _ = w.Write([]byte(tc.body))
			default:
				t.Error("unexpected inference or other request", r.URL.Path)
			}
		}))
		t.Setenv("PUBLIC_URL", srv.URL+"/")
		t.Setenv("BASALT_KEY", "instance-key")
		cfg := &config.Config{WorkDir: t.TempDir(), Location: time.UTC}
		mgr := NewManager(cfg, config.DefaultState(cfg.WorkDir))
		snap := mgr.CollectSnapshot(context.Background())
		srv.Close()
		if !snap.HealthOK || snap.MaxContextTokens != 65536 || snap.ModelsOK != tc.ok || (snap.ModelsErr == "") != tc.ok {
			t.Fatalf("body=%s models=%v detail=%s", tc.body, snap.Models, snap.ModelsErr)
		}
	}
}

func TestBothSnapshotChecksEachInstanceRoute(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	t.Setenv("TUNNEL_MODE", "both")
	t.Setenv("BASALT_KEY", "instance-key")
	serve := func(status int, alias string) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/health":
				w.WriteHeader(status)
				fmt.Fprint(w, `{"status":"ok"}`)
			case "/v1/models":
				if r.Header.Get("Authorization") != "Bearer instance-key" {
					t.Error("missing instance key")
				}
				w.WriteHeader(status)
				fmt.Fprintf(w, `{"data":[{"id":%q}]}`, alias)
			default:
				t.Errorf("unexpected request %s", r.URL.Path)
				w.WriteHeader(404)
			}
		}))
	}
	for _, tc := range []struct {
		name        string
		cf, ssh     int
		alias       string
		cfOK, sshOK bool
	}{
		{"both online", 200, 200, "qwen4", true, true},
		{"SSH unavailable", 200, 502, "qwen4", true, false},
		{"CF unavailable", 502, 200, "qwen4", false, true},
		{"SSH wrong model", 200, 200, "other", true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cf := serve(tc.cf, "qwen4")
			defer cf.Close()
			ssh := serve(tc.ssh, tc.alias)
			defer ssh.Close()
			t.Setenv("PUBLIC_URL", cf.URL)
			t.Setenv("SSH_TUNNEL_URL", ssh.URL)
			cfg := &config.Config{WorkDir: t.TempDir(), Location: time.UTC}
			snap := NewManager(cfg, config.DefaultState(cfg.WorkDir)).CollectSnapshot(context.Background())
			if snap.PublicURL != cf.URL || snap.ModelsOK != tc.cfOK || snap.HealthOK != tc.cfOK {
				t.Fatal("unexpected CF result", snap.ModelsErr, snap.HealthErr)
			}
			route := snap.SSHRoute
			if route == nil || route.URL != ssh.URL || route.Status != tc.ssh || route.OK != tc.sshOK || (route.Err == "") != tc.sshOK {
				t.Fatalf("unexpected SSH result: %+v", route)
			}
		})
	}
}

func TestSnapshotCacheSurvivesShortCallerCancelAndBasaltRedaction(t *testing.T) {
	// 1. Long .basalt filename stems must not be redacted, while long secrets must be.
	modelStr := "model=Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt secret=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ABCDEF"
	redacted := RedactSecrets(modelStr)
	if !strings.Contains(redacted, "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt") {
		t.Fatalf("model filename was wrongly redacted: %q", redacted)
	}
	if strings.Contains(redacted, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ABCDEF") {
		t.Fatalf("secret token was not redacted: %q", redacted)
	}

	// 2. Short-timeout caller cancelling early must not pollute cache for later callers.
	tmp := t.TempDir()
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC}
	st, _ := config.LoadState(tmp)
	mgr := NewManager(cfg, st)
	var calls atomic.Int32
	mgr.collectFn = func(ctx context.Context) Snapshot {
		calls.Add(1)
		select {
		case <-time.After(60 * time.Millisecond):
			return Snapshot{CollectedAt: time.Now(), HealthOK: true, ModelAlias: "qwen4"}
		case <-ctx.Done():
			return Snapshot{CollectedAt: time.Now(), HealthErr: "canceled"}
		}
	}

	shortCtx, shortCancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer shortCancel()
	early := mgr.CollectSnapshotCached(shortCtx, false)
	if early.HealthOK {
		t.Fatalf("expected short-timeout caller to return early without finished health")
	}

	time.Sleep(100 * time.Millisecond)
	cached := mgr.CollectSnapshotCached(context.Background(), false)
	if !cached.HealthOK || cached.ModelAlias != "qwen4" || calls.Load() != 1 {
		t.Fatalf("expected background flight to populate valid cache once, got cached=%+v calls=%d", cached, calls.Load())
	}
}

func TestForegroundTasksAllowKeepaliveExceptDuringReleaseAndAllocation(t *testing.T) {
	for _, tc := range []struct {
		script, account string
		paused          bool
	}{
		{"stop_g4.sh", "", true}, {"start_g4.sh", "", true}, {"start_g4.sh", "acc1", false},
		{"bench_agent.py", "", false}, {"ctl_g4.sh", "", false},
	} {
		mgr := Manager{current: &activeTask{script: tc.script, keepaliveAccount: tc.account}}
		if mgr.IsBusyStopTask() != tc.paused {
			t.Errorf("unexpected heartbeat state for %v", tc)
		}
	}
}
