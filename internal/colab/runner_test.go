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
    "prefix": {"entries": [{"target_tokens": 8192, "summary": {"cold_ttft_ms": 420.5, "warm_ttft_p50_ms": 68.2, "warm_cached_ratio": 0.96, "warm_decode_tps_p50": 82.4}}]},
    "trajectory": {"summary": {"avg_ttft_ms": 95.0, "overall_decode_tps": 480.5}},
    "burst": {"levels": [{"concurrency": 4, "summary": {"total_requests": 8, "error_requests": 0, "aggregate_output_tps": 312.6, "decode_tps": {"p50": 198.4}}, "engine_metrics": {"mtp_mean_tokens_per_step": 3.42}}]}
  }
}`
	if err := os.WriteFile(filepath.Join(tmp, "logs", "bench_quick.json"), []byte(benchJSON), 0o600); err != nil {
		t.Fatalf("write bench_quick.json: %v", err)
	}
	bs := LoadBenchSummary(tmp)
	if bs == nil || !bs.GatePassed || bs.QualityPassed != 5 || bs.BurstPeakTPS != 312.6 || bs.MTPMeanTokens != 3.42 || !bs.HasWarmCachedRatio || bs.WarmCachedRatio != 0.96 || bs.TrajectoryDecodeTPS != 480.5 || len(bs.Levels) != 1 || bs.Levels[0].DecodeTPSP50 != 198.4 {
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

func TestRedactSecretsRingLogAndSharedAccountCache(t *testing.T) {
	// 1. RedactSecrets keeps -basalt HF repo names while redacting BOT_API_KEY and TG_WEBHOOK_SECRET.
	cfg := &config.Config{
		WorkDir:         t.TempDir(),
		APIKey:          "bot-api-secret-xyz",
		TGWebhookSecret: "wh-secret-token-xyz",
		Location:        time.UTC,
	}
	mgr := NewManager(cfg, config.DefaultState(cfg.WorkDir))
	raw := "repo=geoffsym/nokeepai_Qwen4-35B-A3B-Unbound-MXFP8-basalt api=bot-api-secret-xyz wh=wh-secret-token-xyz tok=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ABCDEF"
	redacted := mgr.redact(raw)
	if !strings.Contains(redacted, "geoffsym/nokeepai_Qwen4-35B-A3B-Unbound-MXFP8-basalt") {
		t.Fatalf("HF repo with -basalt suffix was wrongly redacted: %q", redacted)
	}
	for _, secret := range []string{"bot-api-secret-xyz", "wh-secret-token-xyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ABCDEF"} {
		if strings.Contains(redacted, secret) {
			t.Fatalf("secret %q leaked after redact: %q", secret, redacted)
		}
	}

	// 2. Circular RingLog retains only max latest lines in chronological order.
	rl := NewRingLog(3)
	for _, line := range []string{"L1", "L2", "L3", "L4", "L5"} {
		rl.Append(line)
	}
	if got := strings.Join(rl.Tail(10), ","); got != "L3,L4,L5" {
		t.Fatalf("RingLog.Tail(10) = %q, want L3,L4,L5", got)
	}
	if got := strings.Join(rl.Tail(2), ","); got != "L4,L5" {
		t.Fatalf("RingLog.Tail(2) = %q, want L4,L5", got)
	}

	// 3. Shared AccountProbeCache coalesces superset flights and derives per-session ActiveG4.
	cache := NewAccountProbeCache(30 * time.Second)
	var runs atomic.Int32
	execPool := func() (bool, []AccountUsage, bool) {
		runs.Add(1)
		time.Sleep(30 * time.Millisecond)
		return true, []AccountUsage{
			{
				Account:     "acc1",
				AuthState:   "ok",
				AnyActiveG4: true,
				SessionsRaw: "[g4_main] ep1 | Hardware: G4\n[g4_beta] ep2 | Hardware: CPU",
				Sessions:    []string{"g4_main (G4)", "g4_beta (CPU)"},
			},
			{
				Account:     "acc2",
				AuthState:   "ok",
				SessionsRaw: "No active sessions",
			},
		}, true
	}

	var wg sync.WaitGroup
	wPool := cache.StartFlight([]string{"acc1", "acc2"}, "g4_main", true, execPool)
	wBeta := cache.StartFlight([]string{"acc1"}, "g4_beta", true, execPool)
	wMain := cache.StartFlight([]string{"acc1"}, "g4_main", false, execPool)

	var poolRes, betaRes, mainRes []AccountUsage
	wg.Add(3)
	go func() {
		defer wg.Done()
		_, poolRes, _ = wPool(context.Background())
	}()
	go func() {
		defer wg.Done()
		_, betaRes, _ = wBeta(context.Background())
	}()
	go func() {
		defer wg.Done()
		_, mainRes, _ = wMain(context.Background())
	}()
	wg.Wait()

	if runs.Load() != 1 {
		t.Fatalf("expected superset flight coalescing into 1 probe run, got %d", runs.Load())
	}
	if len(poolRes) != 2 || len(betaRes) != 1 || len(mainRes) != 1 {
		t.Fatalf("unexpected account counts: pool=%d beta=%d main=%d", len(poolRes), len(betaRes), len(mainRes))
	}
	if !mainRes[0].ActiveG4 || betaRes[0].ActiveG4 {
		t.Fatalf("per-session ActiveG4 isolation failed: main=%v beta=%v", mainRes[0].ActiveG4, betaRes[0].ActiveG4)
	}
}

func TestQuickSnapshotAndSWRDecoupledFromHardware(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("PATH", tmp)
	t.Setenv("BASALT_DRAFTER", "mtp")
	t.Setenv("BASALT_MAX_RUNNING", "4")
	t.Setenv("BASALT_CONV_CACHE_MIB", "16384")
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)
	mgr.snapTTL = 20 * time.Millisecond

	var calls atomic.Int32
	mgr.collectFn = func(context.Context) Snapshot {
		calls.Add(1)
		return Snapshot{CollectedAt: time.Now(), HealthOK: true, ModelsOK: true}
	}

	// QuickSnapshot works with zero network probes and overlays dynamic engine features.
	q0 := mgr.QuickSnapshot()
	if !strings.Contains(q0.EngineFeatures, "mtp") || !strings.Contains(q0.EngineFeatures, "max-running 4") || !strings.Contains(q0.EngineFeatures, "16G 会话缓存") {
		t.Fatalf("QuickSnapshot missing live EngineFeatures: %q", q0.EngineFeatures)
	}

	// Cold cache reports hasCache=false, then CollectSnapshotCached populates synchronously.
	_, hasCache0, stale0 := mgr.CachedSnapshotStatus()
	if hasCache0 || !stale0 {
		t.Fatalf("expected empty cold cache, got hasCache=%v stale=%v", hasCache0, stale0)
	}
	s1 := mgr.CollectSnapshotCached(context.Background(), false)
	if !s1.HealthOK || calls.Load() != 1 {
		t.Fatalf("cold CollectSnapshotCached unexpected: ok=%v calls=%d", s1.HealthOK, calls.Load())
	}

	// Wait past TTL: CachedSnapshotStatus returns stale=true immediately without calling collectFn.
	time.Sleep(35 * time.Millisecond)
	s2, hasCache2, stale2 := mgr.CachedSnapshotStatus()
	if !hasCache2 || !stale2 || !s2.HealthOK || calls.Load() != 1 {
		t.Fatalf("stale CachedSnapshotStatus unexpected: hasCache=%v stale=%v ok=%v calls=%d", hasCache2, stale2, s2.HealthOK, calls.Load())
	}
}

func TestRedactSecretsComprehensive(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	envContent := "PANEL_ADMIN_KEY=panel_admin_key_secret_99\nCOMFYUI_KEY=comfy_key_secret_88\n"
	if err := os.WriteFile(filepath.Join(dir, ".env"), []byte(envContent), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{
		WorkDir:       dir,
		PanelAdminKey: "panel_cfg_secret_77",
		Location:      time.UTC,
	}
	mgr := NewManager(cfg, config.DefaultState(filepath.Join(dir, "bot_state.json")))

	oauthCode := "4/0AeaYSHB_xYz+123.abc-DEF456"
	jwt := "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123DEF_456"
	shortHF := "hf_AbCdEfGh123456"
	shortG4 := "sk-g4-short9988"
	basicTok := "dXNlcjpwYXNzMTIz"
	apiKey := "my-secret-x-key"
	tgSecret := "tg_wh_sec_42"

	input := strings.Join([]string{
		"oauth=" + oauthCode,
		"jwt=" + jwt,
		"short_hf=" + shortHF,
		"short_g4=" + shortG4,
		"Authorization: Basic " + basicTok,
		"x-api-key: " + apiKey,
		"X-Telegram-Bot-Api-Secret-Token: " + tgSecret,
		"https://oauth.example.com/cb?code=abcXYZ123&access_token=tok_a1&client_secret=cs_99&token=qt_77",
		"panel=panel_admin_key_secret_99 panel2=panel_cfg_secret_77 comfy=comfy_key_secret_88",
		"model=Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt",
		"repo=CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt",
		"error_code=429 exit_code=1 status_code=200",
	}, "\n")

	out := mgr.redact(input)
	for _, secret := range []string{
		oauthCode, jwt, shortHF, shortG4, basicTok, apiKey, tgSecret,
		"abcXYZ123", "tok_a1", "cs_99", "qt_77",
		"panel_admin_key_secret_99", "panel_cfg_secret_77", "comfy_key_secret_88",
	} {
		if strings.Contains(out, secret) {
			t.Fatalf("secret %q leaked after redact:\n%s", secret, out)
		}
	}
	for _, keep := range []string{
		"Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt",
		"CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt",
		"error_code=429 exit_code=1 status_code=200",
	} {
		if !strings.Contains(out, keep) {
			t.Fatalf("non-secret %q was wrongly redacted:\n%s", keep, out)
		}
	}
}

func TestKVDtypeOverridesDotEnvAndQuickSnapshot(t *testing.T) {
	tmp := t.TempDir()
	for _, k := range []string{
		"BASALT_KV_DTYPE", "BASALT_KV_CACHE", "BASALT_MAX_RUNNING",
		"BASALT_CONVERSATION_CACHE_MIB", "BASALT_CONV_CACHE_MIB", "BASALT_CHECKPOINT_POOL_MIB",
	} {
		t.Setenv(k, "")
		_ = os.Unsetenv(k)
	}
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte("BASALT_KEY=k\nBASALT_KV_DTYPE=int8\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)
	q0 := mgr.QuickSnapshot()
	if q0.KVDtype != "int8" {
		t.Fatalf("expected initial KVDtype=int8, got %q", q0.KVDtype)
	}
	for _, want := range []string{"int8 KV", "max-running 16", "64G 会话缓存", "32G 检查点池"} {
		if !strings.Contains(q0.EngineFeatures, want) {
			t.Fatalf("expected %q in EngineFeatures, got %q", want, q0.EngineFeatures)
		}
	}

	if err := st.Update(func(s *config.BotStateData) { s.KVDtype = "fp16" }); err != nil {
		t.Fatal(err)
	}
	envMap := make(map[string]string)
	for _, kv := range mgr.buildSubprocessEnv(true, nil) {
		if k, v, ok := strings.Cut(kv, "="); ok {
			envMap[k] = v
		}
	}
	if envMap["BASALT_KV_DTYPE"] != "fp16" || envMap["COLAB_BOT_KV_DTYPE"] != "fp16" {
		t.Fatalf("expected fp16 env override, got BASALT_KV_DTYPE=%q COLAB_BOT_KV_DTYPE=%q", envMap["BASALT_KV_DTYPE"], envMap["COLAB_BOT_KV_DTYPE"])
	}
	q1 := mgr.QuickSnapshot()
	if q1.KVDtype != "fp16" || !strings.Contains(q1.EngineFeatures, "fp16 KV") {
		t.Fatalf("expected fp16 reflected in QuickSnapshot, got KVDtype=%q features=%q", q1.KVDtype, q1.EngineFeatures)
	}
}

func TestRAGEnabledOverridesDotEnvAndQuickSnapshot(t *testing.T) {
	tmp := t.TempDir()
	for _, k := range []string{"LLAMA_RAG_ENABLED", "LLAMA_EMBED_ALIAS", "LLAMA_RERANK_ALIAS"} {
		t.Setenv(k, "")
		_ = os.Unsetenv(k)
	}
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte("BASALT_KEY=k\nLLAMA_RAG_ENABLED=1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)
	q0 := mgr.QuickSnapshot()
	if !q0.RAGEnabled || !strings.Contains(q0.EngineFeatures, "RAG (qwen3-embed+qwen3-rerank)") {
		t.Fatalf("expected initial RAGEnabled=true, got %+v features=%q", q0.RAGEnabled, q0.EngineFeatures)
	}

	if err := st.Update(func(s *config.BotStateData) { s.RAGEnabled = "0" }); err != nil {
		t.Fatal(err)
	}
	envMap := make(map[string]string)
	for _, kv := range mgr.buildSubprocessEnv(true, nil) {
		if k, v, ok := strings.Cut(kv, "="); ok {
			envMap[k] = v
		}
	}
	if envMap["LLAMA_RAG_ENABLED"] != "0" || envMap["COLAB_BOT_RAG_ENABLED"] != "0" {
		t.Fatalf("expected RAG=0 env override, got LLAMA_RAG_ENABLED=%q COLAB_BOT_RAG_ENABLED=%q", envMap["LLAMA_RAG_ENABLED"], envMap["COLAB_BOT_RAG_ENABLED"])
	}
	q1 := mgr.QuickSnapshot()
	if q1.RAGEnabled || !strings.Contains(q1.EngineFeatures, "RAG 关") {
		t.Fatalf("expected RAG=false in QuickSnapshot, got RAGEnabled=%v features=%q", q1.RAGEnabled, q1.EngineFeatures)
	}
}

func TestPlanAComfyUIComboEnvAndQuickSnapshot(t *testing.T) {
	tmp := t.TempDir()
	for _, k := range []string{"COMFYUI_ENABLED", "COMFYUI_PACKS", "LLAMA_RAG_ENABLED", "BASALT_KV_DTYPE", "MODEL_HF_REPO", "MODEL_NAME"} {
		t.Setenv(k, "")
		_ = os.Unsetenv(k)
	}
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte("BASALT_KEY=k\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)
	if mgr.ComfyUIEnabled() {
		t.Fatalf("expected ComfyUIEnabled=false by default")
	}

	if err := st.Update(func(s *config.BotStateData) {
		s.ModelPreset = "unbound-nvfp4-q8ple"
		s.ModelPresetSelected = true
		s.KVDtype = "nvfp4"
		s.RAGEnabled = "1"
		s.ComfyUIEnabled = "1"
		s.ComfyUIPacks = "qwen_image"
		s.H3Precision = "bf16:fp8:int8:fp16"
	}); err != nil {
		t.Fatal(err)
	}

	envMap := make(map[string]string)
	for _, kv := range mgr.buildSubprocessEnv(true, nil) {
		if k, v, ok := strings.Cut(kv, "="); ok {
			envMap[k] = v
		}
	}
	if envMap["COMFYUI_ENABLED"] != "1" || envMap["COLAB_BOT_COMFYUI_ENABLED"] != "1" {
		t.Fatalf("expected ComfyUI enabled env override, got %q / %q", envMap["COMFYUI_ENABLED"], envMap["COLAB_BOT_COMFYUI_ENABLED"])
	}
	if envMap["COMFYUI_PACKS"] != "qwen_image" || envMap["COLAB_BOT_COMFYUI_PACKS"] != "qwen_image" {
		t.Fatalf("expected COMFYUI_PACKS=qwen_image, got %q / %q", envMap["COMFYUI_PACKS"], envMap["COLAB_BOT_COMFYUI_PACKS"])
	}
	if envMap["BASALT_KV_DTYPE"] != "nvfp4" || envMap["MODEL_NAME"] != "Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt" {
		t.Fatalf("unexpected model/kv env: kv=%q model=%q", envMap["BASALT_KV_DTYPE"], envMap["MODEL_NAME"])
	}

	q := mgr.QuickSnapshot()
	if q.H3Precision != "bf16:fp8:int8:fp16" || envMap["COMFYUI_H3_PRECISION"] != q.H3Precision || envMap["COLAB_BOT_COMFYUI_H3_PRECISION"] != q.H3Precision {
		t.Fatal("precision did not reach snapshot and remote env")
	}
	if !q.ComfyUIEnabled || q.ComfyUIPacks != "qwen_image" {
		t.Fatalf("expected QuickSnapshot ComfyUI(qwen_image), got enabled=%v packs=%q", q.ComfyUIEnabled, q.ComfyUIPacks)
	}
	for _, want := range []string{"nvfp4 KV", "max-running 4", "--vision dynamic", "28G VRAM预留", "RAG 精简Q6", "ComfyUI(qwen_image)"} {
		if !strings.Contains(q.EngineFeatures, want) {
			t.Fatalf("expected %q in Plan A EngineFeatures, got %q", want, q.EngineFeatures)
		}
	}
}

func TestStartTaskMergesKeepG4EnvWhilePinningManagedVars(t *testing.T) {
	tmp := t.TempDir()
	scripts := filepath.Join(tmp, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nprintf 'MANAGED=%s KEEP=%s REUSE=%s\\n' \"$COLAB_MANAGED_INSTANCE\" \"$COLAB_KEEP_G4_ON_BOOT_FAIL\" \"$COLAB_REUSE_SESSION\"\n"
	if err := os.WriteFile(filepath.Join(scripts, "start_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	mgr := NewManager(cfg, config.DefaultState(tmp))
	done := make(chan []string, 1)
	if err := mgr.StartTask(
		context.Background(),
		"deploy",
		"start_g4.sh",
		nil,
		map[string]string{
			"COLAB_KEEP_G4_ON_BOOT_FAIL": "1",
			"COLAB_MANAGED_INSTANCE":     "0", // must be overridden back to 1
		},
		nil,
		func(_ error, lines []string) { done <- lines },
	); err != nil {
		t.Fatal(err)
	}
	lines := <-done
	joined := strings.Join(lines, "\n")
	if !strings.Contains(joined, "MANAGED=1 KEEP=1 REUSE=0") {
		t.Fatalf("expected managed vars pinned and KEEP=1 preserved, got %q", joined)
	}
}

func TestTaskLogPersistedAndTailReadable(t *testing.T) {
	tmp := t.TempDir()
	scripts := filepath.Join(tmp, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
echo "FIRST-LINE-MARKER"
i=1
while [ "$i" -le 120 ]; do
  echo "grab filler line $i"
  i=$((i + 1))
done
`
	if err := os.WriteFile(filepath.Join(scripts, "start_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	mgr := NewManager(cfg, config.DefaultState(tmp))
	done := make(chan error, 1)
	if err := mgr.StartTask(context.Background(), "部署模型", "start_g4.sh", nil, nil, nil, func(err error, _ []string) {
		done <- err
	}); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil {
		t.Fatalf("task failed: %v", err)
	}
	ts := mgr.TaskState()
	if ts.LogPath == "" {
		t.Fatal("expected persisted task log path")
	}
	data, err := os.ReadFile(ts.LogPath)
	if err != nil {
		t.Fatalf("read task log: %v", err)
	}
	text := string(data)
	if !strings.Contains(text, "FIRST-LINE-MARKER") || !strings.Contains(text, "grab filler line 120") {
		t.Fatalf("persisted task log missing lines: %q", text)
	}
	lines, path := mgr.TaskLogLines(100)
	if path != ts.LogPath || len(lines) != 100 || !strings.Contains(lines[len(lines)-1], "grab filler line 120") {
		t.Fatalf("TaskLogLines(100) unexpected: path=%q len=%d", path, len(lines))
	}
	lines200, _ := mgr.TaskLogLines(200)
	if joined := strings.Join(lines200, "\n"); !strings.Contains(joined, "FIRST-LINE-MARKER") {
		t.Fatalf("TaskLogLines(200) should retain earliest lines, got %q", joined)
	}
	if mgr.LatestTaskLogPath() != ts.LogPath {
		t.Fatalf("LatestTaskLogPath=%q want %q", mgr.LatestTaskLogPath(), ts.LogPath)
	}
}

func TestStartTaskDoesNotImposeAllocWallByDefault(t *testing.T) {
	tmp := t.TempDir()
	scripts := filepath.Join(tmp, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nprintf 'WALL=%s\\n' \"${COLAB_ALLOC_MAX_WALL_SEC:-unset}\"\n"
	if err := os.WriteFile(filepath.Join(scripts, "start_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	state, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	run := func(mgr *Manager, extra map[string]string) string {
		t.Helper()
		done := make(chan []string, 1)
		if err := mgr.StartTask(context.Background(), "deploy", "start_g4.sh", nil, extra, nil, func(_ error, lines []string) { done <- lines }); err != nil {
			t.Fatal(err)
		}
		return strings.Join(<-done, "\n")
	}
	mgr := NewManager(&config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC}, state)
	if out := run(mgr, nil); !strings.Contains(out, "WALL=unset") {
		t.Fatalf("expected no default allocation wall limit for Bot tasks, got %q", out)
	}
	if out := run(mgr, map[string]string{"COLAB_ALLOC_MAX_WALL_SEC": "90"}); !strings.Contains(out, "WALL=90") {
		t.Fatalf("explicit extra env should win, got %q", out)
	}
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte("COLAB_ALLOC_MAX_WALL_SEC=0\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if out := run(mgr, nil); !strings.Contains(out, "WALL=0") {
		t.Fatalf("explicit .env value (0=unlimited) should win, got %q", out)
	}
	if err := os.Remove(filepath.Join(tmp, ".env")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte("DUAL_MAX_WALL_SEC=600\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if out := run(mgr, nil); !strings.Contains(out, "WALL=unset") {
		// Bot must not inject when DUAL_MAX_WALL_SEC is configured; start_g4.sh reads it.
		t.Fatalf("configured DUAL_MAX_WALL_SEC should suppress injected default, got %q", out)
	}
}

func TestAllocationAlertOnlyWhileWaiting(t *testing.T) {
	m := NewManager(&config.Config{WorkDir: t.TempDir()}, config.DefaultState(t.TempDir()))
	events := make(chan string, 4)
	m.SetTaskEventHook(func(event, _ string) { events <- event })
	cur := &activeTask{allocAttempts: 2}
	m.current = cur
	m.scheduleAllocationAlert(context.Background(), cur, time.Millisecond)
	select {
	case got := <-events:
		if got != "G4_WAIT_HOUR" {
			t.Fatal(got)
		}
	case <-time.After(time.Second):
		t.Fatal("no allocation reminder")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	m.scheduleAllocationAlert(ctx, cur, time.Millisecond)
	m.scheduleAllocationAlert(context.Background(), &activeTask{allocAttempts: 1}, time.Millisecond)
	m.taskMu.Lock()
	cur.g4Allocated = true
	m.taskMu.Unlock()
	m.scheduleAllocationAlert(context.Background(), cur, time.Millisecond)
	select {
	case got := <-events:
		t.Fatal("stale reminder", got)
	case <-time.After(50 * time.Millisecond):
	}
}

func TestObserveDeployLineStickyG4AllocationAcrossLogScroll(t *testing.T) {
	tmp := t.TempDir()
	scripts := filepath.Join(tmp, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
echo "[start_g4] G4 allocate attempt 1"
echo "[start_g4] G4 allocate attempt 2"
echo "[start_g4] G4 allocated on attempt 2"
echo "[boot_g4] GPU: name='NVIDIA RTX PRO 6000 Blackwell Server Edition' compute_cap='12.0'"
i=1
while [ "$i" -le 50 ]; do
  echo "[boot_g4] downloading filler line $i"
  i=$((i + 1))
done
`
	if err := os.WriteFile(filepath.Join(scripts, "start_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	mgr := NewManager(cfg, config.DefaultState(tmp))
	done := make(chan struct{})
	if err := mgr.StartTask(context.Background(), "部署模型", "start_g4.sh", nil, nil, nil, func(_ error, _ []string) {
		close(done)
	}); err != nil {
		t.Fatal(err)
	}
	<-done
	ts := mgr.TaskState()
	if !ts.G4Allocated {
		t.Fatalf("expected sticky G4Allocated=true even after 50+ lines scrolled past ring tail")
	}
	if ts.AllocAttempts != 2 {
		t.Fatalf("expected AllocAttempts=2, got %d", ts.AllocAttempts)
	}
	if ts.G4GPUName != "NVIDIA RTX PRO 6000 Blackwell Server Edition" {
		t.Fatalf("unexpected G4GPUName: %q", ts.G4GPUName)
	}
}

func TestNoActiveSessionLogClassificationAndFetchLogs(t *testing.T) {
	for _, tc := range []struct {
		text string
		want bool
	}{
		{"[colab] Session 'g4_unbound' not found.", true},
		{"[colab] NO_ACTIVE_SESSION: 当前没有活动的 Colab 会话（acc1/g4_unbound）", true},
		{"[colab] No active sessions found on server.", true},
		{"[colab] Session 'g4_unbound' appears to be lost (404/401).", false},
		{"2026-12-15 INFO Basalt ready", false},
	} {
		if got := IsNoActiveSessionLog(tc.text); got != tc.want {
			t.Fatalf("IsNoActiveSessionLog(%q)=%v, want %v", tc.text, got, tc.want)
		}
	}

	tmp := t.TempDir()
	scripts := filepath.Join(tmp, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\necho \"[colab] Session 'g4_unbound' not found.\" >&2\nexit 1\n"
	if err := os.WriteFile(filepath.Join(scripts, "ctl_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, ColabPython: "python3", Location: time.UTC}
	st, _ := config.LoadState(tmp)
	mgr := NewManager(cfg, st)
	out, err := mgr.FetchLogs(context.Background(), "boot", 10)
	if !errors.Is(err, ErrNoActiveSession) {
		t.Fatalf("expected ErrNoActiveSession, got err=%v out=%q", err, out)
	}
	if !strings.Contains(out, "not found") {
		t.Fatalf("expected raw output preserved, got %q", out)
	}

	// Non-session failures must not be misclassified as ErrNoActiveSession.
	if err := os.WriteFile(filepath.Join(scripts, "ctl_g4.sh"), []byte("#!/bin/sh\necho 'some other failure' >&2\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.FetchLogs(context.Background(), "boot", 10); err == nil || errors.Is(err, ErrNoActiveSession) {
		t.Fatalf("unexpected classification for generic failure: %v", err)
	}
}

func TestFetchLogsKillsOrphanedPipelineOnTimeout(t *testing.T) {
	work := t.TempDir()
	scripts := filepath.Join(work, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	pidFile := filepath.Join(work, "child.pid")
	// Simulate ctl_g4.sh logs running a pipeline whose child ignores parent death unless -pgid is killed.
	ctlScript := fmt.Sprintf("#!/bin/sh\n{\n  sleep 30\n} | {\n  echo $$ > %q\n  sleep 30\n}\n", pidFile)
	if err := os.WriteFile(filepath.Join(scripts, "ctl_g4.sh"), []byte(ctlScript), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: work, SkillDir: work, Location: time.UTC}
	mgr := NewManager(cfg, config.DefaultState(work))

	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err := mgr.FetchLogs(ctx, "basalt", 10)
	elapsed := time.Since(start)
	if err == nil {
		t.Fatal("expected FetchLogs to fail on timeout")
	}
	if elapsed > 2*time.Second {
		t.Fatalf("FetchLogs blocked too long after timeout (%v); pipeline pipe likely leaked", elapsed)
	}
}

func TestCancelTaskWithModeReleaseVsKeepAndReusedFlag(t *testing.T) {
	work := t.TempDir()
	scripts := filepath.Join(work, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	startScript := "#!/bin/sh\necho \"reusing already-allocated G4 session acc1/g4_unbound\"\nsleep 10\n"
	if err := os.WriteFile(filepath.Join(scripts, "start_g4.sh"), []byte(startScript), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: work, SkillDir: work, Location: time.UTC}
	mgr := NewManager(cfg, config.DefaultState(work))

	doneCh := make(chan struct{})
	if err := mgr.StartTask(context.Background(), "deploy", "start_g4.sh", nil, nil, nil, func(error, []string) {
		close(doneCh)
	}); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if ts := mgr.TaskState(); ts.G4Allocated && ts.G4Reused {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	ts := mgr.TaskState()
	if !ts.G4Allocated || !ts.G4Reused {
		t.Fatalf("expected G4Allocated=true and G4Reused=true, got %+v", ts)
	}
	// Cancel with release=false (keep mode): must NOT write cancel_release_* marker.
	if !mgr.CancelTaskStartedAtWithMode(ts.StartedAt.UnixNano(), false) {
		t.Fatal("expected CancelTaskStartedAtWithMode(false) to return true")
	}
	<-doneCh
	matches, _ := filepath.Glob(filepath.Join(work, "logs", "cancel_release_*"))
	if len(matches) != 0 {
		t.Fatalf("expected no cancel_release marker in keep mode, got %v", matches)
	}

	// Second run: cancel with release=true must write cancel_release_<deployID>.
	doneCh2 := make(chan struct{})
	if err := mgr.StartTask(context.Background(), "deploy", "start_g4.sh", nil, nil, nil, func(error, []string) {
		close(doneCh2)
	}); err != nil {
		t.Fatal(err)
	}
	time.Sleep(100 * time.Millisecond)
	ts2 := mgr.TaskState()
	if !mgr.CancelTaskStartedAtWithMode(ts2.StartedAt.UnixNano(), true) {
		t.Fatal("expected CancelTaskStartedAtWithMode(true) to return true")
	}
	<-doneCh2
	matches2, _ := filepath.Glob(filepath.Join(work, "logs", "cancel_release_*"))
	if len(matches2) != 1 {
		t.Fatalf("expected 1 cancel_release marker in release mode, got %v", matches2)
	}
}
