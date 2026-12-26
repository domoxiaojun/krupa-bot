package colab

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"colab-g4-tgbot/internal/config"
)

func TestCancelTaskAutoPreservesAllocatedG4(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cfg := &config.Config{WorkDir: dir, SkillDir: dir, Location: time.UTC, TZ: "UTC"}
	st := config.DefaultState(filepath.Join(dir, "bot_state.json"))
	mgr := NewManager(cfg, st)

	started := time.Now()
	canceled := false
	cur := &activeTask{
		script:      "start_g4.sh",
		deployID:    "deploy-allocated-1",
		done:        make(chan struct{}),
		name:        "部署模型",
		startedAt:   started,
		cancel:      func() { canceled = true },
		logs:        NewRingLog(32),
		g4Allocated: true,
	}
	mgr.taskMu.Lock()
	mgr.current = cur
	mgr.taskMu.Unlock()

	stopped, kept := mgr.CancelTaskStartedAtAuto(started.UnixNano())
	if !stopped || !kept || !canceled {
		t.Fatalf("expected stopped=true kept=true canceled=true, got %v %v %v", stopped, kept, canceled)
	}
	marker := filepath.Join(dir, "logs", "cancel_release_deploy-allocated-1")
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("expected no release marker when G4 already allocated, got err=%v", err)
	}

	// Unallocated queue cancel must write release marker.
	canceled = false
	cur2 := &activeTask{
		script:      "start_g4.sh",
		deployID:    "deploy-queuing-2",
		done:        make(chan struct{}),
		name:        "部署模型",
		startedAt:   started.Add(time.Second),
		cancel:      func() { canceled = true },
		logs:        NewRingLog(32),
		g4Allocated: false,
	}
	mgr.taskMu.Lock()
	mgr.current = cur2
	mgr.taskMu.Unlock()

	stopped, kept = mgr.CancelTaskStartedAtAuto(cur2.startedAt.UnixNano())
	if !stopped || kept || !canceled {
		t.Fatalf("expected stopped=true kept=false canceled=true for queuing cancel, got %v %v %v", stopped, kept, canceled)
	}
	marker2 := filepath.Join(dir, "logs", "cancel_release_deploy-queuing-2")
	if _, err := os.Stat(marker2); err != nil {
		t.Fatalf("expected release marker when cancelling unallocated queue, got err=%v", err)
	}
}

func TestAudioResidentDoesNotSilentlyBypassSafetyGates(t *testing.T) {
	dir := t.TempDir()
	for _, k := range []string{"AUDIO_ALLOW_COMFY_CO_RESIDENT", "AUDIO_ALLOW_MXFP8"} {
		t.Setenv(k, "")
		_ = os.Unsetenv(k)
	}
	cfg := &config.Config{WorkDir: dir, SkillDir: dir, Location: time.UTC, TZ: "UTC"}
	st := config.DefaultState(filepath.Join(dir, "bot_state.json"))
	if err := st.Update(func(d *config.BotStateData) {
		d.AudioEnabled = "1"
		d.AudioResidency = "resident"
	}); err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)
	envMap := make(map[string]string)
	for _, kv := range mgr.buildSubprocessEnv(true, nil) {
		if k, v, ok := strings.Cut(kv, "="); ok {
			envMap[k] = v
		}
	}
	if envMap["AUDIO_ALLOW_COMFY_CO_RESIDENT"] != "" || envMap["AUDIO_ALLOW_MXFP8"] != "" {
		t.Fatalf("resident audio must not silently inject safety bypasses, got comfy=%q mxfp8=%q",
			envMap["AUDIO_ALLOW_COMFY_CO_RESIDENT"], envMap["AUDIO_ALLOW_MXFP8"])
	}
	// Explicit env opt-in must still be respected.
	t.Setenv("AUDIO_ALLOW_COMFY_CO_RESIDENT", "1")
	envMap2 := make(map[string]string)
	for _, kv := range mgr.buildSubprocessEnv(true, nil) {
		if k, v, ok := strings.Cut(kv, "="); ok {
			envMap2[k] = v
		}
	}
	if envMap2["AUDIO_ALLOW_COMFY_CO_RESIDENT"] != "1" {
		t.Fatalf("expected explicit AUDIO_ALLOW_COMFY_CO_RESIDENT=1 to pass through, got %q", envMap2["AUDIO_ALLOW_COMFY_CO_RESIDENT"])
	}
}

func TestWaitTaskDoneAndProgressStopsBeforeOnDone(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	skill := filepath.Join(dir, "skill")
	if err := os.MkdirAll(filepath.Join(skill, "scripts"), 0o700); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\necho line1\nsleep 0.08\necho line2\n"
	if err := os.WriteFile(filepath.Join(skill, "scripts", "ctl_g4.sh"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: dir, SkillDir: skill, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)
	mgr.SetProgressIntervalForTest(10 * time.Millisecond)

	var doneCalled atomic.Bool
	var progressAfterDone atomic.Bool
	doneCh := make(chan struct{})
	if err := mgr.StartTask(context.Background(), "quick", "ctl_g4.sh", []string{"noop"}, nil,
		func([]string) {
			if doneCalled.Load() {
				progressAfterDone.Store(true)
			}
		},
		func(error, []string) {
			doneCalled.Store(true)
			close(doneCh)
		},
	); err != nil {
		t.Fatal(err)
	}
	waitCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := mgr.WaitTaskDone(waitCtx); err != nil {
		t.Fatalf("WaitTaskDone failed: %v", err)
	}
	<-doneCh
	if progressAfterDone.Load() {
		t.Fatal("onProgress ran after onDone")
	}
}
