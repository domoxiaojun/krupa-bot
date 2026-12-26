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
	t.Parallel()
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

type accountOnlyBackend struct {
	busyBackend
	snapCalls  atomic.Int32
	probeCalls atomic.Int32
	accounts   []colab.AccountUsage
	kaStarted  chan struct{}
	kaRelease  chan struct{}
}

func (b *accountOnlyBackend) CollectSnapshotCached(context.Context, bool) colab.Snapshot {
	b.snapCalls.Add(1)
	return colab.Snapshot{}
}

func (b *accountOnlyBackend) ProbeAccounts(context.Context, bool) ([]colab.AccountUsage, bool) {
	b.probeCalls.Add(1)
	return b.accounts, true
}

func (b *accountOnlyBackend) RunKeepaliveOnce(context.Context) (*colab.KeepaliveResult, int, int) {
	if b.kaStarted != nil {
		close(b.kaStarted)
	}
	if b.kaRelease != nil {
		<-b.kaRelease
	}
	return &colab.KeepaliveResult{ExitCode: 3}, 0, 0
}

func TestTickCCUPrefersProbeAccountsOverFullSnapshot(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cfg := &config.Config{WorkDir: dir, Location: time.UTC, TZ: "UTC"}
	st := config.DefaultState(filepath.Join(dir, "bot_state.json"))
	if err := st.Update(func(d *config.BotStateData) { d.CCUAlertThreshold = 100 }); err != nil {
		t.Fatal(err)
	}
	be := &accountOnlyBackend{
		accounts: []colab.AccountUsage{{Account: "acc1", HasBalance: true, Balance: 42.5}},
	}
	var alerts atomic.Int32
	s := New(cfg, st, be, func(_ context.Context, _ string, _ *tgapi.InlineKeyboardMarkup) {
		alerts.Add(1)
	})
	s.tickCCU(context.Background(), time.Now())
	if be.probeCalls.Load() != 1 {
		t.Fatalf("expected ProbeAccounts called once, got %d", be.probeCalls.Load())
	}
	if be.snapCalls.Load() != 0 {
		t.Fatalf("expected CollectSnapshotCached not called when ProbeAccounts is supported, got %d", be.snapCalls.Load())
	}
	if alerts.Load() != 1 {
		t.Fatalf("expected 1 low-CCU alert, got %d", alerts.Load())
	}
}

func TestSchedulerRunWaitsForInFlightWorkersOnCancel(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cfg := &config.Config{WorkDir: dir, Location: time.UTC, TZ: "UTC"}
	st := config.DefaultState(filepath.Join(dir, "bot_state.json"))
	be := &accountOnlyBackend{
		kaStarted: make(chan struct{}),
		kaRelease: make(chan struct{}),
	}
	s := New(cfg, st, be, nil)
	ctx, cancel := context.WithCancel(context.Background())
	runDone := make(chan struct{})
	go func() {
		defer close(runDone)
		s.Run(ctx)
	}()

	s.RequestKeepalive()
	<-be.kaStarted
	cancel()

	select {
	case <-runDone:
		t.Fatal("Scheduler.Run returned while in-flight keepalive worker was still running")
	case <-time.After(30 * time.Millisecond):
	}

	close(be.kaRelease)
	select {
	case <-runDone:
	case <-time.After(time.Second):
		t.Fatal("Scheduler.Run did not exit after in-flight worker completed")
	}
}
