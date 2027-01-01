package colab

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"colab-g4-tgbot/internal/config"
)

func TestManualGrabRecoveryAndExplicitCancel(t *testing.T) {
	tmp := t.TempDir()
	if err := os.MkdirAll(filepath.Join(tmp, "scripts"), 0755); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
set -eu
trap 'exit 143' TERM
echo "[start_g4] G4 allocate attempt $((G4BOT_GRAB_ATTEMPTS+1)) (timeout=600s)"
echo '[g4-allocator] submit=tunnel'
echo '[g4-allocator] phase=SAME_NBH'
echo '[start_g4] G4 retry attempt=1 http=503 ms=30220 range=60-120 delay=85 next=1999999999'
while :;do sleep 0.1;done
`
	if err := os.WriteFile(filepath.Join(tmp, "scripts", "start_g4.sh"), []byte(script), 0755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, AllowedUsers: map[int64]bool{42: true}, Location: time.UTC}
	state, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg, state)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	launch := func(g ManualGrab, round int) {
		t.Helper()
		if err := m.StartTask(WithManualGrab(ctx, g), "部署模型", "start_g4.sh", nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		for ctx.Err() == nil {
			s := m.TaskState()
			if s.AllocResult == "SAME_NBH" && s.AllocBackend == "tunnel" && s.AllocPosts == round && s.AllocAttempts == round {
				if record, ok := m.PendingManualGrab(time.Now()); ok && record.RetryAt == 1999999999 {
					return
				}
			}
			time.Sleep(10 * time.Millisecond)
		}
		t.Fatalf("missing progress: %+v", m.TaskState())
	}
	launch(ManualGrab{Chat: 42}, 1)
	if err := m.DrainTask(ctx); err != nil {
		t.Fatal(err)
	}
	m = NewManager(cfg, state)
	g, ok := m.PendingManualGrab(time.Now())
	if !ok || g.Chat != 42 || g.Posts != 1 {
		t.Fatalf("missing checkpoint %+v", g)
	}
	delete(cfg.AllowedUsers, 42)
	if _, ok = m.PendingManualGrab(time.Now()); ok {
		t.Fatal("revoked user resumed")
	}
	cfg.AllowedUsers[42] = true
	launch(g, 2)
	m.CancelTaskAuto()
	if err := m.WaitTaskDone(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(m.grabPath()); !os.IsNotExist(err) {
		t.Fatalf("cancel did not clear intent: %v", err)
	}
}

func TestManualGrabStopsAtAllocationAndMissedShutdown(t *testing.T) {
	dir := t.TempDir()
	cfg := &config.Config{WorkDir: dir, Location: time.UTC, AllowedUsers: map[int64]bool{42: true}}
	st, _ := config.LoadState(dir)
	m := NewManager(cfg, st)
	now := time.Date(2027, 1, 2, 3, 0, 0, 0, time.UTC)
	cur := &activeTask{startedAt: now.Add(-2 * time.Hour)}
	if err := m.prepareGrab(WithManualGrab(context.Background(), ManualGrab{Chat: 42}), cur, map[string]string{}); err != nil {
		t.Fatal(err)
	}
	if err := st.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStopHHMM = "02:00"
		d.ScheduleSinceUnix = now.Add(-24 * time.Hour).Unix()
	}); err != nil {
		t.Fatal(err)
	}
	if _, ok := m.PendingManualGrab(now); ok {
		t.Fatal("missed stop was ignored")
	}
	m.observeDeployLine(cur, "[start_g4] G4 allocated on attempt 3")
	if _, err := os.Stat(m.grabPath()); !os.IsNotExist(err) {
		t.Fatal("intent survived allocation")
	}
}
