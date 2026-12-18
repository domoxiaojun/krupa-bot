package scheduler

import (
	"context"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

type busyBackend struct {
	startCalls atomic.Int32
}

func (b *busyBackend) RunKeepaliveOnce(context.Context) (*colab.KeepaliveResult, int, int) {
	return &colab.KeepaliveResult{ExitCode: 3}, 0, 0
}
func (b *busyBackend) IsBusyStopTask() bool { return false }
func (b *busyBackend) CancelGrab()          {}
func (b *busyBackend) CollectSnapshotCached(context.Context, bool) colab.Snapshot {
	return colab.Snapshot{}
}
func (b *busyBackend) StartTask(_ context.Context, _, _ string, _ []string, _ map[string]string, _ func([]string), _ func(error, []string)) error {
	b.startCalls.Add(1)
	return colab.ErrTaskRunning
}

func TestTickScheduleBacksOffOnSyncStartTaskError(t *testing.T) {
	dir := t.TempDir()
	loc := time.UTC
	cfg := &config.Config{WorkDir: dir, Location: loc, TZ: "UTC"}
	st := config.DefaultState(filepath.Join(dir, "bot_state.json"))
	now := time.Date(2026, 6, 1, 9, 0, 10, 0, loc)
	if err := st.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "09:00"
		d.ScheduleStopHHMM = "02:00"
		d.ScheduleSinceUnix = now.Add(-time.Hour).Unix()
	}); err != nil {
		t.Fatal(err)
	}

	var notifyCount atomic.Int32
	be := &busyBackend{}
	s := New(cfg, st, be, func(_ context.Context, _ string, _ *tgapi.InlineKeyboardMarkup) {
		notifyCount.Add(1)
	})

	// Simulate 4 consecutive 15-second ticks while another task is running.
	for i := 0; i < 4; i++ {
		s.tickSchedule(context.Background(), now.Add(time.Duration(i*15)*time.Second))
	}
	if got := be.startCalls.Load(); got != 1 {
		t.Fatalf("expected StartTask called once before backoff, got %d", got)
	}
	if got := notifyCount.Load(); got != 1 {
		t.Fatalf("expected 1 conflict notification without 15s spam, got %d", got)
	}
}
