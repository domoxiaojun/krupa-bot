package scheduler

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

// NotifyFunc broadcasts an HTML message (with optional inline keyboard) to authorized admins.
type NotifyFunc func(ctx context.Context, htmlText string, kb *tgapi.InlineKeyboardMarkup)

// Backend defines the manager operations required by Scheduler (satisfied by *colab.Manager).
type Backend interface {
	RunKeepaliveOnce(ctx context.Context) (*colab.KeepaliveResult, int, int)
	IsBusyStopTask() bool
	CancelGrab()
	StartTask(ctx context.Context, name, scriptRel string, args []string, extraEnv map[string]string, onProgress func([]string), onDone func(error, []string)) error
	CollectSnapshotCached(ctx context.Context, forceRefresh bool) colab.Snapshot
}

// Scheduler runs background 3-layer keepalive, daily duty schedule, and CCU watermark checks.
type Scheduler struct {
	cfg    *config.Config
	state  *config.BotState
	mgr    Backend
	notify NotifyFunc

	mu               sync.Mutex
	alertedFail      bool
	alertedUnauth    bool
	alertedMissing   bool
	lastKARun        time.Time
	keepaliveWake    chan struct{}
	lastScheduleTick time.Time
	stopping         atomic.Bool
	stopRetryAfter   time.Time
	startInFlight    bool
	startRetryAfter  time.Time
	lastCCUCheck     time.Time
	lastCCUAlerted   map[string]time.Time
	kaRunning        atomic.Bool
	ccuRunning       atomic.Bool
}

// New creates a Scheduler.
func New(cfg *config.Config, state *config.BotState, mgr Backend, notify NotifyFunc) *Scheduler {
	return &Scheduler{
		cfg:            cfg,
		state:          state,
		mgr:            mgr,
		notify:         notify,
		lastCCUAlerted: make(map[string]time.Time),
		keepaliveWake:  make(chan struct{}, 1),
	}
}

// RequestKeepalive makes the new target due now. The scheduler remains the sole
// owner of periodic heartbeats, including when multiple events arrive together.
func (s *Scheduler) RequestKeepalive() {
	s.mu.Lock()
	s.lastKARun = time.Time{}
	s.mu.Unlock()
	select {
	case s.keepaliveWake <- struct{}{}:
	default:
	}
}

// Run blocks until ctx is canceled, executing periodic keepalive and schedule checks.
func (s *Scheduler) Run(ctx context.Context) {
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()

	dispatchKA := func(t time.Time) {
		if !s.kaRunning.CompareAndSwap(false, true) {
			return
		}
		go func() {
			defer s.kaRunning.Store(false)
			s.tickKeepalive(ctx, t)
		}()
	}
	dispatchCCU := func(t time.Time) {
		if !s.ccuRunning.CompareAndSwap(false, true) {
			return
		}
		go func() {
			defer s.ccuRunning.Store(false)
			s.tickCCU(ctx, t)
		}()
	}

	for {
		select {
		case <-ctx.Done():
			return
		case <-s.keepaliveWake:
			dispatchKA(time.Now())
		case now := <-ticker.C:
			dispatchKA(now)
			s.tickSchedule(ctx, now)
			dispatchCCU(now)
		}
	}
}

func (s *Scheduler) notifyDetached(htmlText string, kb *tgapi.InlineKeyboardMarkup) {
	if s.notify == nil {
		return
	}
	nCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	s.notify(nCtx, htmlText, kb)
}

func (s *Scheduler) manualStopExists() bool {
	_, err := os.Stat(filepath.Join(s.cfg.WorkDir, "logs", "manual_stop"))
	return err == nil
}

func (s *Scheduler) formatTaskLogAlert(headerHTML string, lines []string, taskErr error) string {

	if taskErr != nil {
		if diag := tgapi.TaskFailure(lines, taskErr); diag != "" {
			headerHTML += "\n" + tgapi.QuoteBlock("💡 <b>原因定位</b>\n"+tgapi.Escape(diag))
		}
	}
	return headerHTML
}

func (s *Scheduler) tickKeepalive(ctx context.Context, now time.Time) {
	st := s.state.Snapshot()
	if !st.KeepaliveEnabled || s.manualStopExists() || s.mgr.IsBusyStopTask() {
		return
	}

	s.mu.Lock()
	due := s.lastKARun.IsZero() || now.Sub(s.lastKARun) >= time.Duration(st.KeepaliveIntervalSec)*time.Second
	if due {
		s.lastKARun = now
	}
	s.mu.Unlock()
	if !due {
		return
	}

	res, failStreak, missStreak := s.mgr.RunKeepaliveOnce(ctx)
	if res.Error != "" {
		log.Printf("[keepalive] rc=%d status=%s ok=%v tfe=%s kernel=%s token=%s run_ms=%d gap=%ds err=%q",
			res.ExitCode, res.Status, res.OK, res.TFE, res.Kernel, res.Token, res.RunMS, res.WallGapSec, res.Error)
	} else {
		log.Printf("[keepalive] rc=%d status=%s ok=%v tfe=%s kernel=%s token=%s run_ms=%d gap=%ds",
			res.ExitCode, res.Status, res.OK, res.TFE, res.Kernel, res.Token, res.RunMS, res.WallGapSec)
	}

	if res.ExitCode == 0 {
		s.mu.Lock()
		wasAlerted := s.alertedFail || s.alertedUnauth || s.alertedMissing
		s.alertedFail = false
		s.alertedUnauth = false
		s.alertedMissing = false
		s.mu.Unlock()
		if wasAlerted && s.notify != nil {
			s.notify(ctx, fmt.Sprintf(
				"🟢 <b>三层保活已恢复</b>\n\n<blockquote>账号: <code>%s</code> · 会话: <code>%s</code>\nTFE: <code>%s</code> · Kernel: <code>%s</code></blockquote>",
				tgapi.Escape(res.Account), tgapi.Escape(res.Session), tgapi.Escape(res.TFE), tgapi.Escape(res.Kernel),
			), nil)
		}
		return
	}

	if res.ExitCode == 3 {
		// Idle standby (no local session): normal state, clear failure flags quietly.
		s.mu.Lock()
		s.alertedFail = false
		s.alertedUnauth = false
		s.alertedMissing = false
		s.mu.Unlock()
		return
	}

	if res.ExitCode == 4 {
		s.mu.Lock()
		already := s.alertedUnauth
		s.alertedUnauth = true
		s.mu.Unlock()
		if !already && s.notify != nil {
			acct := res.Account
			if acct == "" {
				acct = st.ActiveAccount
			}
			kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
				{Text: "🔑 立即登录 " + acct, CallbackData: config.AccountCallback("acc:login:", acct), Style: "primary"},
				{Text: "⏰ 管理保活", CallbackData: "tab:schedule"},
			}}}
			s.notify(ctx, fmt.Sprintf(
				"🔑 <b>账号尚未登录，无法执行保活</b>\n\n<blockquote>账号: <code>%s</code> · 会话: <code>%s</code>\n请先完成登录授权，或在保活页暂时关闭调度。</blockquote>",
				tgapi.Escape(acct), tgapi.Escape(res.Session),
			), kb)
		}
		return
	}

	if res.ExitCode == 2 && missStreak >= 2 {
		if s.manualStopExists() {
			return
		}
		if st.AutoRegrab {
			if err := s.mgr.StartTask(ctx, "auto_regrab", "start_g4.sh", nil, nil, nil, func(taskErr error, lines []string) {
				if s.notify == nil {
					return
				}
				if taskErr == nil {
					s.notifyDetached(s.formatTaskLogAlert("🟢 <b>20h 回收自动重建完成，服务已恢复上线</b>", lines, nil), nil)
				} else {
					kept := strings.Contains(strings.Join(lines, "\n"), "KEEPING G4 session")
					header := fmt.Sprintf("🔴 <b>20h 自动重抢失败</b>: <code>%s</code>", tgapi.Escape(taskErr.Error()))
					kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
						{Text: "🏠 主控面板", CallbackData: "tab:home", Style: "primary"},
					}}}
					if kept {
						header += "\n⚠️ <b>已保留抢到的 G4 机器（未释放，正在计费）</b>，可直接重试部署复用或手动释放"
						kb = &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
							{Text: "🚀 重试部署 (复用本机)", CallbackData: "act:deploy", Style: "primary"},
							{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
						}}}
					}
					s.notifyDetached(s.formatTaskLogAlert(header, lines, taskErr), kb)
				}
			}); err == nil {
				if s.notify != nil {
					s.notify(ctx, fmt.Sprintf(
						"♻️ <b>检测到会话已被回收，已自动启动本实例重建</b>\n原账号: <code>%s</code> · 会话: <code>%s</code>",
						tgapi.Escape(res.Account), tgapi.Escape(res.Session),
					), nil)
				}
				return
			}
		}

		s.mu.Lock()
		alreadyMissing := s.alertedMissing
		s.alertedMissing = true
		s.mu.Unlock()
		if !alreadyMissing && s.notify != nil {
			kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
				{Text: "🚀 抢卡部署", CallbackData: "act:deploy", Style: "success"},
				{Text: "⏰ 管理保活", CallbackData: "tab:schedule"},
			}}}
			s.notify(ctx, fmt.Sprintf(
				"⚠️ <b>Colab 会话已消失</b> (<code>%s/%s</code>)\n<blockquote>自动重抢当前未开启或已有任务运行（后续将静默等待恢复）。</blockquote>",
				tgapi.Escape(res.Account), tgapi.Escape(res.Session),
			), kb)
		}
		return
	}

	if failStreak >= 3 {
		s.mu.Lock()
		already := s.alertedFail
		s.alertedFail = true
		s.mu.Unlock()
		if !already && s.notify != nil {
			kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
				{Text: "🏠 主控面板", CallbackData: "tab:home"},
				{Text: "⏰ 管理保活", CallbackData: "tab:schedule"},
			}}}
			errDetail := res.Error
			if errDetail == "" {
				errDetail = res.Status
			}
			diag := tgapi.DiagnoseLogError(res.Error, nil)
			hint := "可前往「账号」重新登录，或在「保活」页暂停调度。"
			if diag != "" {
				hint = diag
			}
			s.notify(ctx, fmt.Sprintf(
				"🚨 <b>三层保活连续失败 %d 次</b>\n\n<blockquote>账号: <code>%s</code> · 状态: <code>%s</code>\n原因: <code>%s</code>\n💡 %s</blockquote>",
				failStreak, tgapi.Escape(res.Account), tgapi.Escape(res.Status), tgapi.Escape(errDetail), tgapi.Escape(hint),
			), kb)
		}
	}
}

func (s *Scheduler) tickSchedule(ctx context.Context, now time.Time) {
	st := s.state.Snapshot()
	previous := s.lastScheduleTick
	s.lastScheduleTick = now
	if !st.ScheduleEnabled {
		s.lastScheduleTick = time.Time{}
		if st.PendingScheduleUnix != 0 {
			_ = s.state.Update(func(d *config.BotStateData) { d.PendingScheduleUnix = 0 })
		}
		return
	}
	loc := s.cfg.Location
	if loc == nil {
		loc = time.UTC
	}
	now = now.In(loc)
	// Only the newest due transition is relevant after a delayed tick or busy task.
	latest := func(hhmm string) time.Time {
		at, err := time.ParseInLocation("2006-01-02 15:04", now.Format("2006-01-02")+" "+hhmm, loc)
		if err != nil {
			return time.Time{}
		}
		if at.After(now) {
			at = at.AddDate(0, 0, -1)
		}
		return at
	}
	start, stop := latest(st.ScheduleStartHHMM), latest(st.ScheduleStopHHMM)
	starting := start.After(stop)
	due, last := stop, st.LastStopDate
	if starting {
		due, last = start, st.LastStartDate
	}
	if due.IsZero() || due.Unix() < st.ScheduleSinceUnix || last == due.Format("2006-01-02") {
		return
	}
	if !starting {
		// Reconcile an outstanding stop even when the container was down at its due time.
		// stop_g4 verifies the named session and succeeds idempotently if already absent.
		s.runScheduledStop(ctx, now, due)
		return
	}
	if previous.IsZero() || previous.After(now) {
		previous = now.Truncate(time.Minute).Add(-time.Nanosecond)
	}
	if !due.After(previous) && due.Unix() != st.PendingScheduleUnix {
		return
	}
	s.mu.Lock()
	inFlight, retryAfter := s.startInFlight, s.startRetryAfter
	s.mu.Unlock()
	if inFlight {
		return
	}
	if !retryAfter.IsZero() && now.Before(retryAfter) {
		return
	}
	dayKey, dayHHMM := due.Format("2006-01-02"), due.Format("15:04")
	log.Printf("[scheduler] triggering daily instance deployment at %s (%s)", dayHHMM, s.cfg.TZ)
	// Persist the pending start and mark in-flight BEFORE launching so an
	// immediately finishing task callback cannot be overwritten or lost.
	if err := s.state.Update(func(d *config.BotStateData) { d.PendingScheduleUnix = due.Unix() }); err != nil {
		log.Printf("[scheduler] save pending start: %v", err)
	}
	s.mu.Lock()
	s.startInFlight = true
	s.mu.Unlock()
	err := s.mgr.StartTask(ctx, "scheduled_grab", "start_g4.sh", nil, nil, nil, func(taskErr error, lines []string) {
		s.mu.Lock()
		s.startInFlight = false
		if taskErr != nil {
			s.startRetryAfter = time.Now().Add(2 * time.Minute)
		} else {
			s.startRetryAfter = time.Time{}
		}
		s.mu.Unlock()
		if taskErr == nil {
			if saveErr := s.state.Update(func(d *config.BotStateData) {
				if d.PendingScheduleUnix == due.Unix() {
					d.PendingScheduleUnix = 0
				}
				d.LastStartDate = dayKey
			}); saveErr != nil {
				log.Printf("[scheduler] save completed start: %v", saveErr)
			}
			if s.notify != nil {
				s.notifyDetached(s.formatTaskLogAlert("🌅 <b>定时值班抢卡部署成功</b>", lines, nil), nil)
			}
			return
		}
		if !errors.Is(taskErr, context.Canceled) {
			// Release the overnight stop lock so keepalive/auto-regrab can recover
			// if the scheduled start failed before handoff.
			_ = os.Remove(filepath.Join(s.cfg.WorkDir, "logs", "manual_stop"))
		}
		if s.notify == nil {
			return
		}
		kept := strings.Contains(strings.Join(lines, "\n"), "KEEPING G4 session")
		header := fmt.Sprintf("🔴 <b>定时值班抢卡失败</b>: <code>%s</code>\n<i>将在 2 分钟后自动重试</i>", tgapi.Escape(taskErr.Error()))
		kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
			{Text: "🏠 主控面板", CallbackData: "tab:home", Style: "primary"},
		}}}
		if kept {
			header += "\n⚠️ <b>已保留抢到的 G4 机器（未释放，正在计费）</b>，可直接重试部署复用或手动释放"
			kb = &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
				{Text: "🚀 重试部署 (复用本机)", CallbackData: "act:deploy", Style: "primary"},
				{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
			}}}
		}
		s.notifyDetached(s.formatTaskLogAlert(header, lines, taskErr), kb)
	})
	if err == nil {
		if s.notify != nil {
			s.notify(ctx, fmt.Sprintf("🌅 <b>已按定时计划 (%s) 启动本实例部署</b>", tgapi.Escape(dayHHMM)), nil)
		}
		return
	}
	s.mu.Lock()
	s.startInFlight = false
	s.mu.Unlock()
	if s.notify != nil {
		s.notify(ctx, fmt.Sprintf("⏳ 定时任务 %s 未能启动，将重试：%s", dayHHMM, tgapi.Escape(err.Error())), nil)
	}
}

func (s *Scheduler) runScheduledStop(ctx context.Context, now, due time.Time) {
	if !s.stopping.CompareAndSwap(false, true) {
		return
	}
	s.mu.Lock()
	retryAfter := s.stopRetryAfter
	s.mu.Unlock()
	st := s.state.Snapshot()
	day := due.Format("2006-01-02")
	if now.Before(retryAfter) || !st.ScheduleEnabled || st.ScheduleSinceUnix > due.Unix() || st.LastStopDate == day {
		s.stopping.Store(false)
		return
	}
	if st.PendingScheduleUnix != due.Unix() {
		if err := s.state.Update(func(d *config.BotStateData) { d.PendingScheduleUnix = due.Unix() }); err != nil {
			log.Printf("[scheduler] save pending stop: %v", err)
			s.stopping.Store(false)
			return
		}
	}
	started := time.Now()
	finish := func(err error, lines []string) {
		defer s.stopping.Store(false)
		if err == nil {
			err = s.state.Update(func(d *config.BotStateData) {
				if d.PendingScheduleUnix == due.Unix() {
					d.LastStopDate = day
					d.PendingScheduleUnix = 0
				}
			})
		}
		if err == nil {
			s.notifyDetached(s.formatTaskLogAlert("🌙 <b>定时夜间停机完成，已确认释放</b>", lines, nil), nil)
			return
		}
		s.mu.Lock()
		s.stopRetryAfter = now.Add(time.Since(started) + time.Minute)
		s.mu.Unlock()
		if ctx.Err() != nil {
			return
		}
		if errors.Is(err, colab.ErrTaskRunning) {
			s.mgr.CancelGrab()
			if st.PendingScheduleUnix == due.Unix() {
				return
			}
		}
		kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
			{Text: "🛑 手动停机释放", CallbackData: "confirm:stop", Style: "danger"},
		}}}
		s.notifyDetached(s.formatTaskLogAlert("🚨 <b>定时夜间停机失败</b>，将在停机时段内重试："+tgapi.Escape(err.Error()), lines, err), kb)
	}
	if err := s.mgr.StartTask(ctx, "scheduled_stop", "stop_g4.sh", []string{st.ActiveAccount, st.SessionName}, nil, nil, finish); err != nil {
		finish(err, nil)
	}
}

func (s *Scheduler) tickCCU(ctx context.Context, now time.Time) {
	st := s.state.Snapshot()
	if st.CCUAlertThreshold <= 0 {
		return
	}
	s.mu.Lock()
	due := s.lastCCUCheck.IsZero() || now.Sub(s.lastCCUCheck) >= 30*time.Minute
	if due {
		s.lastCCUCheck = now
	}
	s.mu.Unlock()
	if !due {
		return
	}

	snap := s.mgr.CollectSnapshotCached(ctx, false)
	for _, acc := range snap.Accounts {
		if !acc.HasBalance || acc.Balance >= st.CCUAlertThreshold {
			continue
		}
		s.mu.Lock()
		prev, ok := s.lastCCUAlerted[acc.Account]
		shouldAlert := !ok || now.Sub(prev) >= 6*time.Hour
		if shouldAlert {
			s.lastCCUAlerted[acc.Account] = now
		}
		s.mu.Unlock()
		if shouldAlert && s.notify != nil {
			s.notify(ctx, fmt.Sprintf(
				"🪫 <b>CCU 低水位预警</b>\n账号: <code>%s</code>\n当前余量: <code>%.2f CCU</code> (阈值 <code>%s</code>)\n请检查此实例绑定账号的余额。",
				tgapi.Escape(acc.Account), acc.Balance, strconv.FormatFloat(st.CCUAlertThreshold, 'f', -1, 64),
			), nil)
		}
	}
}
