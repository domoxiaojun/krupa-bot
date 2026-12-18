package scheduler

import (
	"context"
	"encoding/json"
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

	mu                   sync.Mutex
	alertedFail          bool
	alertedUnauth        bool
	alertedMissing       bool
	alertedHealthDown    bool
	healthDegradedStreak int
	prunedMissStreak     int
	regrabFailStreak     int
	regrabRetryAfter     time.Time
	lastKARun            time.Time
	keepaliveWake        chan struct{}
	lastScheduleTick     time.Time
	stopping             atomic.Bool
	stopRetryAfter       time.Time
	startInFlight        bool
	startFailStreak      int
	startRetryAfter      time.Time
	lastCCUCheck         time.Time
	lastCCUAlerted       map[string]time.Time
	kaRunning            atomic.Bool
	ccuRunning           atomic.Bool
}

type onlineStateRecord struct {
	Version    int    `json:"version"`
	Account    string `json:"account"`
	Session    string `json:"session"`
	DeployID   string `json:"deploy_id"`
	BootNonce  string `json:"boot_nonce"`
	HandoffUTC string `json:"handoff_utc"`
}

func (s *Scheduler) logTag() string {
	var sess, acc string
	if s.state != nil {
		st := s.state.Snapshot()
		sess = strings.TrimSpace(st.SessionName)
		acc = strings.TrimSpace(st.ActiveAccount)
	}
	if acc == "" && s.cfg != nil {
		acc = strings.TrimSpace(s.cfg.BoundAccount)
	}
	if sess == "" {
		sess = "main"
	}
	if acc == "" {
		return sess
	}
	return sess + "/" + acc
}

func retryBackoffDuration(failCount int) time.Duration {
	switch {
	case failCount <= 1:
		return 2 * time.Minute
	case failCount == 2:
		return 5 * time.Minute
	case failCount == 3:
		return 15 * time.Minute
	default:
		return 30 * time.Minute
	}
}

func isFatalAuthFailure(lines []string) bool {
	joined := strings.ToLower(strings.Join(lines, "\n"))
	for _, pat := range []string{
		"认证/配置异常",
		"配额/资格不足",
		"not authenticated",
		"refresherror",
		"invalid_grant",
		"eof when reading a line",
		"account not found",
		"colab account add",
		"no such option: -a",
	} {
		if strings.Contains(joined, pat) {
			return true
		}
	}
	return false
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

func (s *Scheduler) expectedOnline(account, session string, now time.Time) bool {
	raw, err := os.ReadFile(filepath.Join(s.cfg.WorkDir, "logs", "online_state.json"))
	if err != nil {
		return false
	}
	var rec onlineStateRecord
	if err := json.Unmarshal(raw, &rec); err != nil {
		return false
	}
	if rec.Account == "" || rec.Session == "" || rec.DeployID == "" || rec.HandoffUTC == "" {
		return false
	}
	if !strings.EqualFold(rec.Account, account) || rec.Session != session {
		return false
	}
	handoffAt, err := time.Parse(time.RFC3339, rec.HandoffUTC)
	if err != nil {
		return false
	}
	// Reject stale records older than 36h (beyond Colab's ~20h recycle window)
	// so migrated or abandoned workdirs never trigger surprise regrabs.
	if now.Sub(handoffAt) > 36*time.Hour {
		return false
	}
	return true
}

func (s *Scheduler) hasActiveTask() bool {
	if checker, ok := s.mgr.(interface{ HasActiveTask() bool }); ok {
		return checker.HasActiveTask()
	}
	return false
}

func (s *Scheduler) launchAutoRegrab(ctx context.Context, now time.Time, account, session, reasonLabel string) bool {
	s.mu.Lock()
	if !s.regrabRetryAfter.IsZero() && now.Before(s.regrabRetryAfter) {
		s.mu.Unlock()
		return false
	}
	s.mu.Unlock()
	if err := s.mgr.StartTask(ctx, "auto_regrab", "start_g4.sh", nil, nil, nil, func(taskErr error, lines []string) {
		userCanceled := errors.Is(taskErr, context.Canceled) && ctx.Err() == nil
		shutdownCanceled := errors.Is(taskErr, context.Canceled) && ctx.Err() != nil
		fatalAuth := taskErr != nil && !userCanceled && !shutdownCanceled && isFatalAuthFailure(lines)
		s.mu.Lock()
		if taskErr == nil || userCanceled || shutdownCanceled {
			s.regrabFailStreak = 0
			s.regrabRetryAfter = time.Time{}
			s.prunedMissStreak = 0
		} else if fatalAuth {
			s.regrabFailStreak++
			s.regrabRetryAfter = time.Now().Add(60 * time.Minute)
		} else {
			s.regrabFailStreak++
			s.regrabRetryAfter = time.Now().Add(retryBackoffDuration(s.regrabFailStreak))
		}
		nextWait := time.Until(s.regrabRetryAfter).Round(time.Minute)
		s.mu.Unlock()
		if shutdownCanceled {
			log.Printf("[scheduler][%s] auto-regrab interrupted by shutdown; preserving online_state", s.logTag())
			return
		}
		if userCanceled {
			if strings.TrimSpace(s.cfg.WorkDir) != "" {
				lockPath := filepath.Join(s.cfg.WorkDir, "logs", "manual_stop")
				_ = os.MkdirAll(filepath.Dir(lockPath), 0o755)
				_ = os.WriteFile(lockPath, []byte(time.Now().UTC().Format(time.RFC3339)+" user_canceled_auto_regrab\n"), 0o600)
			}
			log.Printf("[scheduler][%s] auto-regrab cancelled by user; wrote manual_stop to pause automatic retries", s.logTag())
			if s.notify != nil {
				kept := strings.Contains(strings.Join(lines, "\n"), "KEEPING G4 session")
				header := "⏹ <b>20h 自动重抢已手动取消</b>（已暂停自动重抢，重新部署后自动恢复）"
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
				s.notifyDetached(header, kb)
			}
			return
		}
		if s.notify == nil {
			return
		}
		if taskErr == nil {
			s.notifyDetached(s.formatTaskLogAlert("🟢 <b>20h 回收自动重建完成，服务已恢复上线</b>", lines, nil), nil)
			return
		}
		if fatalAuth {
			kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
				{Text: "🔑 立即登录 " + account, CallbackData: config.AccountCallback("acc:login:", account), Style: "primary"},
				{Text: "🏠 主控面板", CallbackData: "tab:home"},
			}}}
			header := fmt.Sprintf("🔴 <b>20h 自动重抢因认证/配额异常暂停</b>: <code>%s</code>", tgapi.Escape(taskErr.Error()))
			s.notifyDetached(s.formatTaskLogAlert(header, lines, taskErr), kb)
			return
		}
		kept := strings.Contains(strings.Join(lines, "\n"), "KEEPING G4 session")
		header := fmt.Sprintf("🔴 <b>20h 自动重抢失败</b>: <code>%s</code>", tgapi.Escape(taskErr.Error()))
		if nextWait > 0 {
			header += fmt.Sprintf("\n<i>将在 %d 分钟后自动重试</i>", int(nextWait.Minutes()))
		}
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
	}); err == nil {
		if s.notify != nil {
			s.notify(ctx, fmt.Sprintf(
				"♻️ <b>%s，已自动启动本实例重建</b>\n原账号: <code>%s</code> · 会话: <code>%s</code>",
				reasonLabel, tgapi.Escape(account), tgapi.Escape(session),
			), nil)
		}
		return true
	}
	return false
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

	tag := s.logTag()
	res, failStreak, missStreak := s.mgr.RunKeepaliveOnce(ctx)
	if res.Error != "" {
		log.Printf("[keepalive][%s] rc=%d status=%s ok=%v tfe=%s kernel=%s token=%s run_ms=%d gap=%ds err=%q",
			tag, res.ExitCode, res.Status, res.OK, res.TFE, res.Kernel, res.Token, res.RunMS, res.WallGapSec, res.Error)
	} else {
		log.Printf("[keepalive][%s] rc=%d status=%s ok=%v tfe=%s kernel=%s token=%s run_ms=%d gap=%ds",
			tag, res.ExitCode, res.Status, res.OK, res.TFE, res.Kernel, res.Token, res.RunMS, res.WallGapSec)
	}

	if res.ExitCode == 0 {
		healthDown := res.Partial && res.Health != "" && res.Health != "200" && res.Health != "skipped"
		var (
			wasAlerted        bool
			wasHealthDown     bool
			triggerHealthDown bool
			degradedCount     int
		)
		s.mu.Lock()
		wasAlerted = s.alertedFail || s.alertedUnauth || s.alertedMissing
		s.alertedFail = false
		s.alertedUnauth = false
		s.alertedMissing = false
		s.prunedMissStreak = 0
		s.regrabFailStreak = 0
		s.regrabRetryAfter = time.Time{}
		if healthDown && !s.hasActiveTask() {
			s.healthDegradedStreak++
			degradedCount = s.healthDegradedStreak
			if s.healthDegradedStreak >= 3 && !s.alertedHealthDown {
				s.alertedHealthDown = true
				triggerHealthDown = true
			}
		} else if !healthDown {
			wasHealthDown = s.alertedHealthDown
			s.healthDegradedStreak = 0
			s.alertedHealthDown = false
		}
		s.mu.Unlock()
		if (wasAlerted || wasHealthDown) && s.notify != nil {
			s.notify(ctx, fmt.Sprintf(
				"🟢 <b>三层保活已恢复</b>\n\n<blockquote>账号: <code>%s</code> · 会话: <code>%s</code>\nTFE: <code>%s</code> · Kernel: <code>%s</code></blockquote>",
				tgapi.Escape(res.Account), tgapi.Escape(res.Session), tgapi.Escape(res.TFE), tgapi.Escape(res.Kernel),
			), nil)
		} else if triggerHealthDown && s.notify != nil {
			kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
				{Text: "🔄 热重启服务", CallbackData: "act:restart_basalt", Style: "primary"},
				{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
			}}}
			s.notify(ctx, fmt.Sprintf(
				"⚠️ <b>G4 正在计费，但服务健康检查连续 %d 次异常</b>\n\n<blockquote>账号: <code>%s</code> · 会话: <code>%s</code>\nTFE: <code>%s</code> · Kernel: <code>%s</code> · Health: <code>%s</code>\n机器仍在线扣费，建议热重启服务或手动释放。</blockquote>",
				degradedCount, tgapi.Escape(res.Account), tgapi.Escape(res.Session), tgapi.Escape(res.TFE), tgapi.Escape(res.Kernel), tgapi.Escape(res.Health),
			), kb)
		}
		return
	}

	if res.ExitCode == 3 {
		// Idle standby (no local session): check whether instance was expected online
		// (e.g. local session pruned by `colab exec` after 20h recycle, or prior auto_regrab failed).
		if st.AutoRegrab && !s.manualStopExists() && s.expectedOnline(st.ActiveAccount, st.SessionName, now) {
			s.mu.Lock()
			s.prunedMissStreak++
			pStreak := s.prunedMissStreak
			s.mu.Unlock()
			if pStreak >= 2 {
				acct := res.Account
				if acct == "" {
					acct = st.ActiveAccount
				}
				sess := res.Session
				if sess == "" {
					sess = st.SessionName
				}
				s.launchAutoRegrab(ctx, now, acct, sess, "检测到在线实例会话已消失（本地记录已清理）")
			}
			return
		}
		s.mu.Lock()
		s.alertedFail = false
		s.alertedUnauth = false
		s.alertedMissing = false
		s.alertedHealthDown = false
		s.healthDegradedStreak = 0
		s.prunedMissStreak = 0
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
			if s.launchAutoRegrab(ctx, now, res.Account, res.Session, "检测到会话已被回收") {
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
	tag := s.logTag()
	log.Printf("[scheduler][%s] triggering daily instance deployment at %s (%s)", tag, dayHHMM, s.cfg.TZ)
	// Persist the pending start and mark in-flight BEFORE launching so an
	// immediately finishing task callback cannot be overwritten or lost.
	if err := s.state.Update(func(d *config.BotStateData) { d.PendingScheduleUnix = due.Unix() }); err != nil {
		log.Printf("[scheduler][%s] save pending start: %v", tag, err)
	}
	s.mu.Lock()
	s.startInFlight = true
	s.mu.Unlock()
	err := s.mgr.StartTask(ctx, "scheduled_grab", "start_g4.sh", nil, nil, nil, func(taskErr error, lines []string) {
		// Distinguish explicit user cancellation (parent scheduler ctx still alive) from
		// service shutdown / container restart (parent ctx cancelled).
		userCanceled := errors.Is(taskErr, context.Canceled) && ctx.Err() == nil
		shutdownCanceled := errors.Is(taskErr, context.Canceled) && ctx.Err() != nil
		fatalAuth := taskErr != nil && !userCanceled && !shutdownCanceled && isFatalAuthFailure(lines)
		var backoff time.Duration
		s.mu.Lock()
		s.startInFlight = false
		if taskErr == nil || userCanceled || shutdownCanceled {
			s.startFailStreak = 0
			s.startRetryAfter = time.Time{}
		} else if fatalAuth {
			s.startFailStreak++
			s.startRetryAfter = time.Time{}
		} else {
			s.startFailStreak++
			backoff = retryBackoffDuration(s.startFailStreak)
			s.startRetryAfter = time.Now().Add(backoff)
		}
		s.mu.Unlock()
		if shutdownCanceled {
			// Preserve PendingScheduleUnix so the scheduled deployment can resume after restart.
			log.Printf("[scheduler][%s] scheduled deployment interrupted by shutdown; preserving pending schedule for %s", tag, dayKey)
			return
		}
		if taskErr == nil {
			if saveErr := s.state.Update(func(d *config.BotStateData) {
				if d.PendingScheduleUnix == due.Unix() {
					d.PendingScheduleUnix = 0
				}
				d.LastStartDate = dayKey
			}); saveErr != nil {
				log.Printf("[scheduler][%s] save completed start: %v", tag, saveErr)
			}
			if s.notify != nil {
				s.notifyDetached(s.formatTaskLogAlert("🌅 <b>定时值班抢卡部署成功</b>", lines, nil), nil)
			}
			return
		}
		if userCanceled {
			// User explicitly cancelled the scheduled deployment: mark today's start done
			// so the scheduler does not re-launch it automatically a few minutes later.
			_ = s.state.Update(func(d *config.BotStateData) {
				if d.PendingScheduleUnix == due.Unix() {
					d.PendingScheduleUnix = 0
				}
				d.LastStartDate = dayKey
			})
			log.Printf("[scheduler][%s] scheduled deployment cancelled by user; skipping automatic retries for %s", tag, dayKey)
			if s.notify != nil {
				kept := strings.Contains(strings.Join(lines, "\n"), "KEEPING G4 session")
				header := "⏹ <b>定时值班抢卡已手动取消</b>（今日不再自动重试）"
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
				s.notifyDetached(header, kb)
			}
			return
		}
		if fatalAuth {
			// Circuit-break today's scheduled retries on unrecoverable auth/quota errors.
			_ = s.state.Update(func(d *config.BotStateData) {
				if d.PendingScheduleUnix == due.Unix() {
					d.PendingScheduleUnix = 0
				}
				d.LastStartDate = dayKey
			})
			if s.notify != nil {
				acct := s.state.Snapshot().ActiveAccount
				kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
					{Text: "🔑 立即登录 " + acct, CallbackData: config.AccountCallback("acc:login:", acct), Style: "primary"},
					{Text: "🏠 主控面板", CallbackData: "tab:home"},
				}}}
				header := fmt.Sprintf("🔴 <b>定时值班抢卡因认证/配额异常已暂停今日重试</b>: <code>%s</code>", tgapi.Escape(taskErr.Error()))
				s.notifyDetached(s.formatTaskLogAlert(header, lines, taskErr), kb)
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
		header := fmt.Sprintf("🔴 <b>定时值班抢卡失败</b>: <code>%s</code>\n<i>将在 %d 分钟后自动重试</i>", tgapi.Escape(taskErr.Error()), int(backoff.Minutes()))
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
	s.startFailStreak++
	backoff := retryBackoffDuration(s.startFailStreak)
	s.startRetryAfter = now.Add(backoff)
	firstNotify := s.startFailStreak == 1
	s.mu.Unlock()
	if firstNotify && s.notify != nil {
		s.notify(ctx, fmt.Sprintf("⏳ 定时任务 %s 未能启动（%s），将在 %d 分钟后自动重试",
			dayHHMM, tgapi.Escape(err.Error()), int(backoff.Minutes())), nil)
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
			log.Printf("[scheduler][%s] save pending stop: %v", s.logTag(), err)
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
