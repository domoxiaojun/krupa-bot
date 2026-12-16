package colab

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"colab-g4-tgbot/internal/config"
)

func TestFetchLogsSWRAndForceCacheAndSingleflight(t *testing.T) {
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
}
