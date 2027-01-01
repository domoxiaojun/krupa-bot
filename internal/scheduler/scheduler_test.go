package scheduler

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

type fakeBackend struct {
	mu            sync.Mutex
	kaResults     []*colab.KeepaliveResult
	kaIdx         int
	failStreak    int
	missStreak    int
	busy          bool
	snap          colab.Snapshot
	startedTasks  []string
	cancelledGrab bool
	onDoneMap     map[string]func(error, []string)
}

func (f *fakeBackend) RunKeepaliveOnce(context.Context) (*colab.KeepaliveResult, int, int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var res *colab.KeepaliveResult
	if f.kaIdx < len(f.kaResults) {
		res = f.kaResults[f.kaIdx]
		f.kaIdx++
	} else {
		res = &colab.KeepaliveResult{ExitCode: 3, Status: "idle_no_session"}
	}
	switch res.ExitCode {
	case 0, 3, 4:
		f.failStreak = 0
		f.missStreak = 0
	case 2:
		f.missStreak++
	default:
		f.failStreak++
	}
	return res, f.failStreak, f.missStreak
}

func (f *fakeBackend) CancelGrab() { f.cancelledGrab = true }

func (f *fakeBackend) IsBusyStopTask() bool {
	return f.busy
}

func (f *fakeBackend) StartTask(_ context.Context, name, _ string, _ []string, _ map[string]string, _ func([]string), onDone func(error, []string)) error {
	f.mu.Lock()
	f.startedTasks = append(f.startedTasks, name)
	if f.onDoneMap == nil {
		f.onDoneMap = make(map[string]func(error, []string))
	}
	f.onDoneMap[name] = onDone
	f.mu.Unlock()
	return nil
}

func (f *fakeBackend) CollectSnapshotCached(context.Context, bool) colab.Snapshot {
	return f.snap
}

func TestKeepaliveDedupAndRecoveryAlerts(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.AutoRegrab = false
		d.KeepaliveIntervalSec = 60
	})
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}

	fb := &fakeBackend{
		kaResults: []*colab.KeepaliveResult{
			{ExitCode: 3, Status: "idle_no_session", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 4, Status: "unauthenticated", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 4, Status: "unauthenticated", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 2, Status: "missing", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 2, Status: "missing", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 2, Status: "missing", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 1, Status: "error", Account: "acc1", Session: "g4_unbound", Error: "timeout"},
			{ExitCode: 1, Status: "error", Account: "acc1", Session: "g4_unbound", Error: "timeout"},
			{ExitCode: 1, Status: "error", Account: "acc1", Session: "g4_unbound", Error: "timeout"},
			{ExitCode: 0, OK: true, TFE: "200", Kernel: "ok", Account: "acc1", Session: "g4_unbound"},
		},
	}

	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})

	base := time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)
	for i := 0; i < 10; i++ {
		sched.tickKeepalive(context.Background(), base.Add(time.Duration(i*65)*time.Second))
	}

	// Expected alerts: 1 unauthenticated (deduped from 2) + 1 missing (deduped from 2 after streak>=2) + 1 failStreak=3 + 1 recovery = 4.
	if len(alerts) != 4 {
		t.Fatalf("expected 4 deduplicated alerts, got %d: %#v", len(alerts), alerts)
	}
	if !strings.Contains(alerts[0], "尚未登录") ||
		!strings.Contains(alerts[1], "会话已消失") ||
		!strings.Contains(alerts[2], "连续失败 3 次") ||
		!strings.Contains(alerts[3], "已恢复") {
		t.Fatalf("unexpected alert sequence: %#v", alerts)
	}
}

func TestSchedulePersistenceAndStopFailureAlertAndCCULimit(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
		d.CCUAlertThreshold = 150
	})
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}

	fb := &fakeBackend{
		snap: colab.Snapshot{
			Accounts: []colab.AccountUsage{
				{Account: "acc1", HasBalance: true, Balance: 80},
				{Account: "acc2", HasBalance: true, Balance: 400},
			},
		},
	}
	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})

	startAt := time.Date(2026, 12, 9, 8, 50, 10, 0, time.UTC)
	sched.tickSchedule(context.Background(), startAt)
	sched.tickSchedule(context.Background(), startAt.Add(20*time.Second))
	if got := st.Snapshot(); got.LastStartDate != "" || got.PendingScheduleUnix != time.Date(2026, 12, 9, 8, 50, 0, 0, time.UTC).Unix() {
		t.Fatalf("start should stay pending until task completion: %+v", got)
	}
	fb.onDoneMap["scheduled_grab"](nil, nil)
	if st.Snapshot().LastStartDate != "2026-12-09" || st.Snapshot().PendingScheduleUnix != 0 {
		t.Fatalf("expected persisted LastStartDate after done, got %+v", st.Snapshot())
	}

	stopAt := time.Date(2026, 12, 9, 2, 0, 5, 0, time.UTC)
	sched.tickSchedule(context.Background(), stopAt)
	if len(fb.startedTasks) != 2 || fb.startedTasks[1] != "scheduled_stop" {
		t.Fatalf("expected scheduled_start and scheduled_stop once, got %v", fb.startedTasks)
	}
	fb.onDoneMap["scheduled_stop"](errors.New("exit status 1"), []string{"No such option: -a"})

	foundStopFail := false
	for _, a := range alerts {
		if strings.Contains(a, "定时夜间停机失败") && strings.Contains(a, "colab-ext") {
			foundStopFail = true
		}
	}
	if !foundStopFail {
		t.Fatalf("expected clean scheduled_stop failure alert with diagnosis, got: %#v", alerts)
	}

	beforeCCU := len(alerts)
	sched.tickCCU(context.Background(), startAt)
	sched.tickCCU(context.Background(), startAt.Add(35*time.Minute))
	if len(alerts)-beforeCCU != 1 {
		t.Fatalf("expected 1 CCU alert within 6h cooldown, got %d", len(alerts)-beforeCCU)
	}
}

type busyOnceBackend struct {
	fakeBackend
	attempts int
}

func (f *busyOnceBackend) StartTask(ctx context.Context, name, script string, args []string, env map[string]string, progress func([]string), done func(error, []string)) error {
	f.attempts++
	if f.attempts == 1 {
		return colab.ErrTaskRunning
	}
	return f.fakeBackend.StartTask(ctx, name, script, args, env, progress, done)
}
func TestBusyScheduleSurvivesRestart(t *testing.T) {
	t.Parallel()
	for _, hhmm := range []string{"08:50", "02:00"} {
		t.Run(hhmm, func(t *testing.T) {
			d := t.TempDir()
			state, _ := config.LoadState(d)
			_ = state.Update(func(s *config.BotStateData) {
				s.ScheduleEnabled = true
				s.ScheduleStartHHMM = "08:50"
				s.ScheduleStopHHMM = "02:00"
			})
			cfg := &config.Config{WorkDir: d, Location: time.UTC}
			backend := &busyOnceBackend{}
			now, _ := time.Parse("2006-01-02 15:04", "2026-12-09 "+hhmm)
			New(cfg, state, backend, nil).tickSchedule(context.Background(), now)
			state, _ = config.LoadState(d)
			saved := state.Snapshot()
			if backend.cancelledGrab != (hhmm == "02:00") {
				t.Fatal("only a due stop should drain the race")
			}
			if saved.PendingScheduleUnix != now.Unix() || saved.LastStartDate != "" || saved.LastStopDate != "" {
				t.Fatal(saved)
			}
			sched := New(cfg, state, backend, nil)
			sched.tickSchedule(context.Background(), now.Add(2*time.Minute))
			if hhmm == "02:00" {
				if state.Snapshot().PendingScheduleUnix == 0 {
					t.Fatal("stop still awaiting release confirmation")
				}
				backend.onDoneMap["scheduled_stop"](nil, nil)
			}
			sched.tickSchedule(context.Background(), now.Add(3*time.Minute))
			if backend.attempts != 2 {
				t.Fatal("expected exactly one accepted retry")
			}
			if hhmm == "02:00" {
				if state.Snapshot().PendingScheduleUnix != 0 {
					t.Fatal("completed stop should clear pending")
				}
			} else {
				if state.Snapshot().PendingScheduleUnix != now.Unix() || state.Snapshot().LastStartDate != "" {
					t.Fatal("scheduled start should remain pending while task runs")
				}
				backend.onDoneMap["scheduled_grab"](nil, nil)
				if state.Snapshot().PendingScheduleUnix != 0 || state.Snapshot().LastStartDate != "2026-12-09" {
					t.Fatal("scheduled start completion was not persisted")
				}
			}
		})
	}
}

func TestPausedAllocationStopsScheduledRetries(t *testing.T) {
	dir := t.TempDir()
	state, _ := config.LoadState(dir)
	if err := state.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
	}); err != nil {
		t.Fatal(err)
	}
	backend := &fakeBackend{}
	var alert string
	s := New(&config.Config{WorkDir: dir, Location: time.UTC}, state, backend, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) { alert = msg })
	now := time.Date(2026, 12, 9, 8, 50, 5, 0, time.UTC)
	s.tickSchedule(context.Background(), now)
	lines := []string{"[start_g4] ERROR: G4_ALLOC_PAUSED 连续 5 次快速返回 HTTP 503"}
	backend.onDoneMap["scheduled_grab"](errors.New("exit status 2"), lines)
	s.tickSchedule(context.Background(), now.Add(2*time.Hour))
	if len(backend.startedTasks) != 1 || state.Snapshot().PendingScheduleUnix != 0 || state.Snapshot().LastStartDate != "2026-12-09" || !strings.Contains(alert, "今日不再重试") || !strings.Contains(alert, "503") {
		t.Fatalf("retry or missing pause: %v %s", backend.startedTasks, alert)
	}
	if !s.launchAutoRegrab(context.Background(), now, "acc1", "g4", "test") {
		t.Fatal("expected auto launch")
	}
	backend.onDoneMap["auto_regrab"](errors.New("exit status 2"), lines)
	if !strings.Contains(alert, "自动重抢已暂停") || strings.Contains(alert, "认证") {
		t.Fatal(alert)
	}
	if err := os.MkdirAll(filepath.Join(dir, "logs"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "logs", "allocation_paused"), []byte("acc1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	s = New(&config.Config{WorkDir: dir, Location: time.UTC}, state, backend, nil)
	if s.manualStopExists() || s.launchAutoRegrab(context.Background(), now, "acc1", "g4", "test") {
		t.Fatal("paused account must keep heartbeat without auto-regrab")
	}
	if !s.launchAutoRegrab(context.Background(), now, "acc2", "g4", "test") {
		t.Fatal("pause leaked to another account")
	}
}

func TestFailedScheduledStartClearsManualStopAndRetries(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	state, _ := config.LoadState(dir)
	if err := state.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
	}); err != nil {
		t.Fatal(err)
	}
	manualStop := filepath.Join(dir, "logs", "manual_stop")
	if err := os.MkdirAll(filepath.Dir(manualStop), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(manualStop, []byte("stop\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	backend := &fakeBackend{}
	var alerts []string
	sched := New(&config.Config{WorkDir: dir, Location: time.UTC, TZ: "UTC"}, state, backend, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})
	startAt := time.Date(2026, 12, 9, 8, 50, 5, 0, time.UTC)
	sched.tickSchedule(context.Background(), startAt)
	if len(backend.startedTasks) != 1 || backend.startedTasks[0] != "scheduled_grab" {
		t.Fatalf("expected scheduled start launch, got %v", backend.startedTasks)
	}
	backend.onDoneMap["scheduled_grab"](errors.New("exit status 6"), []string{"[start_g4] ERROR: could not allocate G4"})
	got := state.Snapshot()
	if got.LastStartDate != "" || got.PendingScheduleUnix != startAt.Add(-5*time.Second).Unix() {
		t.Fatalf("failed start must stay pending, state=%+v", got)
	}
	if _, err := os.Stat(manualStop); !os.IsNotExist(err) {
		t.Fatalf("failed scheduled start must clear manual_stop for recovery: %v", err)
	}
	foundRetryNote := false
	for _, a := range alerts {
		if strings.Contains(a, "定时值班抢卡失败") && strings.Contains(a, "2 分钟后自动重试") {
			foundRetryNote = true
		}
	}
	if !foundRetryNote {
		t.Fatalf("missing failed-start retry alert: %#v", alerts)
	}
	// Within retry cooldown: no new task.
	sched.tickSchedule(context.Background(), startAt.Add(30*time.Second))
	if len(backend.startedTasks) != 1 {
		t.Fatalf("retried during cooldown: %v", backend.startedTasks)
	}
	// Move retry deadline into the past and tick again: retry launches.
	sched.mu.Lock()
	sched.startRetryAfter = startAt.Add(-time.Second)
	sched.mu.Unlock()
	sched.tickSchedule(context.Background(), startAt.Add(3*time.Minute))
	if len(backend.startedTasks) != 2 {
		t.Fatalf("expected retry after cooldown, got %v", backend.startedTasks)
	}
}

func TestAllocationWakesKeepaliveBeforeNextTick(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	state, _ := config.LoadState(dir)
	fb := &fakeBackend{}
	fb.kaResults = []*colab.KeepaliveResult{{ExitCode: 4, Account: "acc2"}}
	got := make(chan struct{}, 1)
	sched := New(&config.Config{WorkDir: dir}, state, fb, func(context.Context, string, *tgapi.InlineKeyboardMarkup) { got <- struct{}{} })
	sched.lastKARun = time.Now()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sched.RequestKeepalive()
	sched.RequestKeepalive()
	go sched.Run(ctx)
	select {
	case <-got:
	case <-time.After(2 * time.Second):
		t.Fatal("allocation did not wake scheduler")
	}
}

func TestOverdueStopRetriesUntilReleaseConfirmed(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	state, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := state.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
	}); err != nil {
		t.Fatal(err)
	}
	due := time.Date(2026, 12, 9, 2, 0, 0, 0, time.UTC)
	now := due.Add(2 * time.Minute)
	backend := &fakeBackend{}
	sched := New(&config.Config{WorkDir: dir, Location: time.UTC}, state, backend, nil)
	tick := func(offset time.Duration) { sched.tickSchedule(context.Background(), now.Add(offset)) }
	tick(0)
	tick(15 * time.Second)
	if len(backend.startedTasks) != 1 || state.Snapshot().PendingScheduleUnix != due.Unix() {
		t.Fatal("missed or duplicated overdue stop")
	}
	backend.onDoneMap["scheduled_stop"](errors.New("release unconfirmed"), nil)
	tick(30 * time.Second)
	if len(backend.startedTasks) != 1 || state.Snapshot().LastStopDate != "" {
		t.Fatal("failed stop was marked complete or retried too soon")
	}
	tick(2 * time.Minute)
	if len(backend.startedTasks) != 2 {
		t.Fatal("failed release was not retried")
	}
	backend.onDoneMap["scheduled_stop"](nil, nil)
	tick(4 * time.Minute)
	restored, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	st := restored.Snapshot()
	if len(backend.startedTasks) != 2 || st.LastStopDate != "2026-12-09" || st.PendingScheduleUnix != 0 {
		t.Fatal("confirmed release was not persisted", st)
	}
}

func TestFractionalCCUAlertThresholdFormatting(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	if err := st.Update(func(d *config.BotStateData) { d.CCUAlertThreshold = 12.5 }); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{snap: colab.Snapshot{Accounts: []colab.AccountUsage{{Account: "acc1", Balance: 10.25, HasBalance: true}}}}
	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})
	sched.tickCCU(context.Background(), time.Now())
	if len(alerts) != 1 {
		t.Fatalf("expected one CCU alert, got %d", len(alerts))
	}
	if !strings.Contains(alerts[0], "12.5") {
		t.Fatalf("fractional threshold truncated/misformatted: %q", alerts[0])
	}
}

func TestAutoRegrabRecoversPrunedSessionViaOnlineState(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	if err := os.MkdirAll(filepath.Join(tmp, "logs"), 0o755); err != nil {
		t.Fatal(err)
	}
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.AutoRegrab = true
		d.KeepaliveEnabled = true
		d.KeepaliveIntervalSec = 60
		d.ActiveAccount = "acc1"
		d.SessionName = "g4_unbound"
	})
	onlineJSON := `{"version":1,"account":"acc1","session":"g4_unbound","deploy_id":"d1","boot_nonce":"n1","handoff_utc":"2026-12-17T08:00:00Z"}`
	if err := os.WriteFile(filepath.Join(tmp, "logs", "online_state.json"), []byte(onlineJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{
		kaResults: []*colab.KeepaliveResult{
			{ExitCode: 3, Status: "idle_no_session", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 3, Status: "idle_no_session", Account: "acc1", Session: "g4_unbound"},
		},
	}
	sched := New(cfg, st, fb, nil)
	base := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
	sched.tickKeepalive(context.Background(), base)
	if len(fb.startedTasks) != 0 {
		t.Fatalf("expected no regrab on first pruned miss, got %v", fb.startedTasks)
	}
	sched.tickKeepalive(context.Background(), base.Add(65*time.Second))
	if len(fb.startedTasks) != 1 || fb.startedTasks[0] != "auto_regrab" {
		t.Fatalf("expected auto_regrab on 2nd pruned miss with online_state.json, got %v", fb.startedTasks)
	}

	// Stale online_state.json (>36h old) must NOT trigger auto_regrab.
	staleJSON := `{"version":1,"account":"acc1","session":"g4_unbound","deploy_id":"d0","boot_nonce":"n0","handoff_utc":"2026-12-10T00:00:00Z"}`
	if err := os.WriteFile(filepath.Join(tmp, "logs", "online_state.json"), []byte(staleJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	fb2 := &fakeBackend{
		kaResults: []*colab.KeepaliveResult{
			{ExitCode: 3, Status: "idle_no_session", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 3, Status: "idle_no_session", Account: "acc1", Session: "g4_unbound"},
		},
	}
	sched2 := New(cfg, st, fb2, nil)
	sched2.tickKeepalive(context.Background(), base)
	sched2.tickKeepalive(context.Background(), base.Add(65*time.Second))
	if len(fb2.startedTasks) != 0 {
		t.Fatalf("expected stale online_state.json to be rejected, got %v", fb2.startedTasks)
	}
}

func TestScheduledGrabBackoffAndAuthCircuitBreaker(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
	})
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{}
	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})

	startAt := time.Date(2026, 12, 17, 8, 50, 10, 0, time.UTC)
	sched.tickSchedule(context.Background(), startAt)
	if len(fb.startedTasks) != 1 {
		t.Fatalf("expected initial scheduled_grab, got %v", fb.startedTasks)
	}
	// Fatal auth failure should circuit-break today's retries by marking LastStartDate.
	fb.onDoneMap["scheduled_grab"](errors.New("exit status 2"), []string{"ERROR: Colab 账号认证/配置异常（不可重试），立即停止抢占：EOF when reading a line"})
	if got := st.Snapshot(); got.LastStartDate != "2026-12-17" || got.PendingScheduleUnix != 0 {
		t.Fatalf("expected fatal auth error to circuit-break today's schedule, got %+v", got)
	}
	sched.tickSchedule(context.Background(), startAt.Add(10*time.Minute))
	if len(fb.startedTasks) != 1 {
		t.Fatalf("expected no further retries after auth circuit-breaker, got %v", fb.startedTasks)
	}
}

func TestAllocationWallLimitStopsScheduledRetries(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
	})
	fb := &fakeBackend{}
	var alert string
	s := New(&config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) { alert = msg })
	now := time.Date(2026, 12, 18, 8, 50, 5, 0, time.UTC)
	s.tickSchedule(context.Background(), now)
	fb.onDoneMap["scheduled_grab"](errors.New("exit status 6"), []string{"[start_g4] ERROR: G4_ALLOC_PAUSED 已达到申请时限 10800 秒（32 轮），未发现可用 G4，本轮停止"})
	got := st.Snapshot()
	if got.LastStartDate != "2026-12-18" || got.PendingScheduleUnix != 0 {
		t.Fatalf("wall-limit stop must close today's schedule, got %+v", got)
	}
	s.tickSchedule(context.Background(), now.Add(10*time.Minute))
	if len(fb.startedTasks) != 1 {
		t.Fatalf("wall-limit stop relaunched scheduled task: %v", fb.startedTasks)
	}
	if !strings.Contains(alert, "今日不再重试") {
		t.Fatalf("missing wall-limit pause alert: %s", alert)
	}
}

func TestKeepaliveHealthDegradedAlertAndRecovery(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.KeepaliveEnabled = true
		d.KeepaliveIntervalSec = 60
	})
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{
		kaResults: []*colab.KeepaliveResult{
			{ExitCode: 0, OK: true, Partial: true, TFE: "200", Kernel: "ok", Health: "502", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 0, OK: true, Partial: true, TFE: "200", Kernel: "ok", Health: "502", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 0, OK: true, Partial: true, TFE: "200", Kernel: "ok", Health: "502", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 0, OK: true, Partial: true, TFE: "200", Kernel: "ok", Health: "502", Account: "acc1", Session: "g4_unbound"},
			{ExitCode: 0, OK: true, Partial: false, TFE: "200", Kernel: "ok", Health: "200", Account: "acc1", Session: "g4_unbound"},
		},
	}
	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})
	base := time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC)
	for i := 0; i < 5; i++ {
		sched.tickKeepalive(context.Background(), base.Add(time.Duration(i*65)*time.Second))
	}
	if len(alerts) != 2 {
		t.Fatalf("expected 1 degraded alert + 1 recovery alert, got %d: %#v", len(alerts), alerts)
	}
	if !strings.Contains(alerts[0], "正在计费") || !strings.Contains(alerts[1], "已恢复") {
		t.Fatalf("unexpected alert texts: %#v", alerts)
	}
}

func TestScheduledGrabUserCancelDoesNotRetry(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
		d.ScheduleSinceUnix = time.Date(2026, 12, 16, 0, 0, 0, 0, time.UTC).Unix()
	})
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{}
	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})

	startAt := time.Date(2026, 12, 18, 8, 50, 10, 0, time.UTC)
	sched.tickSchedule(context.Background(), startAt)
	if len(fb.startedTasks) != 1 {
		t.Fatalf("expected initial scheduled_grab, got %v", fb.startedTasks)
	}
	fb.onDoneMap["scheduled_grab"](context.Canceled, []string{"[start_g4] G4 allocate attempt 10"})
	if got := st.Snapshot(); got.LastStartDate != "2026-12-18" || got.PendingScheduleUnix != 0 {
		t.Fatalf("expected user cancel to mark today's schedule done, got %+v", got)
	}
	sched.tickSchedule(context.Background(), startAt.Add(10*time.Minute))
	if len(fb.startedTasks) != 1 {
		t.Fatalf("expected no retry after user cancel, got %v", fb.startedTasks)
	}
	foundCancelNotice := false
	for _, a := range alerts {
		if strings.Contains(a, "已手动取消") {
			foundCancelNotice = true
			break
		}
	}
	if !foundCancelNotice {
		t.Fatalf("expected manual cancel notice in alerts, got %#v", alerts)
	}
}

func TestScheduledGrabShutdownPreservesPendingSchedule(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	_ = st.Update(func(d *config.BotStateData) {
		d.ScheduleEnabled = true
		d.ScheduleStartHHMM = "08:50"
		d.ScheduleStopHHMM = "02:00"
		d.ScheduleSinceUnix = time.Date(2026, 12, 16, 0, 0, 0, 0, time.UTC).Unix()
	})
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{}
	sched := New(cfg, st, fb, nil)

	parentCtx, parentCancel := context.WithCancel(context.Background())
	startAt := time.Date(2026, 12, 18, 8, 50, 10, 0, time.UTC)
	sched.tickSchedule(parentCtx, startAt)
	if len(fb.startedTasks) != 1 {
		t.Fatalf("expected initial scheduled_grab, got %v", fb.startedTasks)
	}
	parentCancel()
	fb.onDoneMap["scheduled_grab"](context.Canceled, nil)
	if got := st.Snapshot(); got.LastStartDate != "" || got.PendingScheduleUnix == 0 {
		t.Fatalf("expected shutdown cancel to preserve PendingScheduleUnix and not mark LastStartDate, got %+v", got)
	}
}

func TestAutoRegrabUserCancelWritesManualStopAndStopsRetry(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{}
	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})

	now := time.Date(2026, 12, 18, 10, 0, 0, 0, time.UTC)
	if !sched.launchAutoRegrab(context.Background(), now, "acc1", "g4_unbound", "会话回收") {
		t.Fatal("expected auto_regrab launch")
	}
	fb.onDoneMap["auto_regrab"](context.Canceled, []string{"[start_g4] Backend returned HTTP 503 while allocating G4"})
	if !sched.manualStopExists() {
		t.Fatal("expected user cancel of auto_regrab to write manual_stop lock")
	}
	foundNotice := false
	for _, a := range alerts {
		if strings.Contains(a, "20h 自动重抢已手动取消") {
			foundNotice = true
			break
		}
	}
	if !foundNotice {
		t.Fatalf("expected manual cancel alert for auto_regrab, got %#v", alerts)
	}
}

func TestAutoRegrabShutdownPreservesState(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st, _ := config.LoadState(tmp)
	cfg := &config.Config{WorkDir: tmp, Location: time.UTC, TZ: "UTC"}
	fb := &fakeBackend{}
	var alerts []string
	sched := New(cfg, st, fb, func(_ context.Context, msg string, _ *tgapi.InlineKeyboardMarkup) {
		alerts = append(alerts, msg)
	})

	parentCtx, parentCancel := context.WithCancel(context.Background())
	now := time.Date(2026, 12, 18, 10, 0, 0, 0, time.UTC)
	if !sched.launchAutoRegrab(parentCtx, now, "acc1", "g4_unbound", "会话回收") {
		t.Fatal("expected auto_regrab launch")
	}
	parentCancel()
	fb.onDoneMap["auto_regrab"](context.Canceled, nil)
	if sched.manualStopExists() {
		t.Fatal("expected shutdown cancel of auto_regrab NOT to write manual_stop")
	}
}
