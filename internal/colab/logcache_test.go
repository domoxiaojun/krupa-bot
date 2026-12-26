package colab

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"colab-g4-tgbot/internal/config"
)

func TestFetchLogsSWRAndForceCacheAndSingleflight(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	scripts := filepath.Join(tmp, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	counter := filepath.Join(tmp, "calls.txt")
	script := "#!/bin/sh\n" +
		"echo x >> " + counter + "\n" +
		"echo \"log-line target=$2 lines=$3\"\n"
	if err := os.WriteFile(filepath.Join(scripts, "ctl_g4.sh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	calls := func() int {
		b, _ := os.ReadFile(counter)
		return strings.Count(string(b), "x")
	}

	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, ColabPython: "python3", Location: time.UTC}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)

	text, _, stale, err := mgr.FetchLogsSWR(context.Background(), "video", 20)
	if err != nil || stale || !strings.Contains(text, "target=video lines=20") {
		t.Fatalf("cold SWR unexpected: text=%q stale=%v err=%v", text, stale, err)
	}
	if calls() != 1 {
		t.Fatalf("expected 1 fetch, got %d", calls())
	}

	// Warm cache hit returns immediately without spawning ctl_g4.sh again.
	text2, _, stale2, err2 := mgr.FetchLogsSWR(context.Background(), "video", 20)
	if err2 != nil || stale2 || text2 != text || calls() != 1 {
		t.Fatalf("warm SWR unexpected: stale=%v calls=%d err=%v", stale2, calls(), err2)
	}

	// Simulate an expired entry: SWR returns cached text marked stale, FetchLogsForce refreshes.
	key := "video|20"
	mgr.logMu.Lock()
	e := mgr.logCache[key]
	e.at = time.Now().Add(-fetchLogsCacheTTL - time.Second)
	mgr.logCache[key] = e
	mgr.logMu.Unlock()
	text3, _, stale3, err3 := mgr.FetchLogsSWR(context.Background(), "all", 20)
	if err3 != nil || stale3 || !strings.Contains(text3, "target=all") {
		t.Fatalf("all target SWR unexpected: %q stale=%v err=%v", text3, stale3, err3)
	}
	text4, _, stale4, _ := mgr.FetchLogsSWR(context.Background(), "video", 20)
	if !stale4 || text4 != text || calls() != 2 {
		t.Fatalf("stale SWR should reuse cache without remote fetch: stale=%v calls=%d text=%q", stale4, calls(), text4)
	}
	if _, err := mgr.FetchLogsForce(context.Background(), "video", 20); err != nil {
		t.Fatalf("FetchLogsForce failed: %v", err)
	}
	if calls() != 3 {
		t.Fatalf("FetchLogsForce should bypass cache, calls=%d", calls())
	}

	// InvalidateAllCaches must also clear logCache.
	if !mgr.HasCachedLogs("video", 20) {
		t.Fatal("expected video|20 cached before InvalidateAllCaches")
	}
	mgr.InvalidateAllCaches()
	if mgr.HasCachedLogs("video", 20) {
		t.Fatal("expected InvalidateAllCaches to clear logCache")
	}
}

func TestGatewaySysFastPathAnd404FallbackCaching(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	scripts := filepath.Join(tmp, "scripts")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	ctlCalls := filepath.Join(tmp, "ctl_calls.txt")
	ctlScript := "#!/bin/sh\n" +
		"echo x >> " + ctlCalls + "\n" +
		"if [ \"$1\" = \"hw\" ]; then echo '{\"ok\":true,\"status\":\"online\",\"gpu\":{\"name\":\"CLI-GPU\",\"mem_used_mib\":1,\"mem_total_mib\":2}}'; else echo \"cli-log $2\"; fi\n"
	if err := os.WriteFile(filepath.Join(scripts, "ctl_g4.sh"), []byte(ctlScript), 0o755); err != nil {
		t.Fatal(err)
	}

	var hwHits, logHits atomic.Int32
	var return404 atomic.Bool
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-secret-key" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		if return404.Load() {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		switch r.URL.Path {
		case "/v1/sys/hw":
			hwHits.Add(1)
			_, _ = w.Write([]byte(`{"ok":true,"status":"online","gpu":{"name":"GW-RTX-6000","mem_used_mib":100,"mem_total_mib":97887}}`))
		case "/v1/sys/logs":
			logHits.Add(1)
			_, _ = w.Write([]byte("gw-log target=" + r.URL.Query().Get("target") + " lines=" + r.URL.Query().Get("lines")))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer gw.Close()

	cfg := &config.Config{
		WorkDir:     tmp,
		SkillDir:    tmp,
		ColabPython: "python3",
		Location:    time.UTC,
		Overrides: map[string]string{
			"TUNNEL_MODE":    "ssh",
			"SSH_TUNNEL_URL": gw.URL,
			"BASALT_KEY":     "test-secret-key",
		},
	}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)

	// 1. Gateway fast-path returns HW & logs directly without spawning ctl_g4.sh.
	hw := mgr.FetchHardwareFast(context.Background(), "acc1", "g4_test", true)
	if hw == nil || !hw.OK || hw.GPU == nil || hw.GPU.Name != "GW-RTX-6000" {
		t.Fatalf("expected gateway fast-path HW, got %+v", hw)
	}
	logTxt, err := mgr.FetchLogs(context.Background(), "basalt", 30)
	if err != nil || !strings.Contains(logTxt, "gw-log target=basalt lines=30") {
		t.Fatalf("expected gateway fast-path logs, got text=%q err=%v", logTxt, err)
	}
	if _, statErr := os.Stat(ctlCalls); !os.IsNotExist(statErr) {
		t.Fatalf("expected ctl_g4.sh not called when gateway fast-path succeeds")
	}

	// 2. Old gateway returning 404 falls back to ctl_g4.sh and caches capability suppression.
	return404.Store(true)
	hw2 := mgr.FetchHardwareFast(context.Background(), "acc1", "g4_test", true)
	if hw2 == nil || !hw2.OK || hw2.GPU == nil || hw2.GPU.Name != "CLI-GPU" {
		t.Fatalf("expected CLI fallback on 404, got %+v", hw2)
	}
	hwHitsBefore := hwHits.Load()
	// Second call while suppressed should NOT hit /v1/sys/hw again.
	hw3 := mgr.FetchHardwareFast(context.Background(), "acc1", "g4_test", true)
	if hw3 == nil || hw3.GPU == nil || hw3.GPU.Name != "CLI-GPU" {
		t.Fatalf("expected cached fallback to CLI, got %+v", hw3)
	}
	if hwHits.Load() != hwHitsBefore {
		t.Fatalf("expected /v1/sys/hw suppression to avoid redundant 404 probe")
	}
}

func TestLimitedBufferCapsOutputAndManagerCloseCancelsFlights(t *testing.T) {
	t.Parallel()
	lb := newLimitedBuffer(16)
	_, _ = lb.Write([]byte("0123456789"))
	_, _ = lb.Write([]byte("abcdefghij"))
	got := lb.String()
	if !strings.HasPrefix(got, "0123456789abcdef") || !strings.Contains(got, "truncated") {
		t.Fatalf("unexpected limitedBuffer output: %q", got)
	}

	tmp := t.TempDir()
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC}
	st := config.DefaultState(filepath.Join(tmp, "bot_state.json"))
	mgr := NewManager(cfg, st)
	flightStarted := make(chan struct{})
	flightCanceled := make(chan struct{})
	mgr.collectFn = func(ctx context.Context) Snapshot {
		close(flightStarted)
		<-ctx.Done()
		close(flightCanceled)
		return Snapshot{}
	}

	callerDone := make(chan struct{})
	go func() {
		defer close(callerDone)
		_ = mgr.CollectSnapshotCached(context.Background(), true)
	}()
	<-flightStarted
	mgr.Close()
	select {
	case <-flightCanceled:
	case <-time.After(time.Second):
		t.Fatal("Manager.Close did not cancel in-flight snapshot probe")
	}
	select {
	case <-callerDone:
	case <-time.After(time.Second):
		t.Fatal("CollectSnapshotCached did not return after Manager.Close")
	}
}
