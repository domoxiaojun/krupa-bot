package bot

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/tgapi"
)

type raceMemberStatus string

const (
	raceStatusQueuing   raceMemberStatus = "queuing"
	raceStatusWinner    raceMemberStatus = "winner"
	raceStatusCancelled raceMemberStatus = "cancelled"
	raceStatusFailed    raceMemberStatus = "failed"
	raceStatusDone      raceMemberStatus = "done"
)

type raceMember struct {
	name          string
	account       string
	bot           *Bot
	startedAtNano int64
	launched      bool
	pendingCancel bool
	cancelSent    bool
	status        raceMemberStatus
	attempts      int
	lastStage     string
	lastErr       string
	g4Allocated   bool
	g4Reused      bool
	g4GPUName     string
	keptG4        bool
	releaseRisk   bool
	finished      bool
	finalLines    []string
}

// FleetRaceSummary describes an active multi-account G4 allocation race for Fleet UI rendering.
type FleetRaceSummary struct {
	ID            int64
	StartedAt     time.Time
	Participants  []string
	Winner        string
	WinnerAccount string
	TotalAttempts int
}

type fleetRace struct {
	id        int64
	chatID    int64
	threadID  int64
	isPrivate bool
	startedAt time.Time

	mu           sync.Mutex
	members      []*raceMember
	byName       map[string]*raceMember
	winner       string
	userCanceled bool
	userRelease  bool
	finished     bool

	updater   *tgapi.StreamUpdater
	stopCh    chan struct{}
	closeOnce sync.Once
}

func (r *fleetRace) stopLoop() {
	r.closeOnce.Do(func() {
		close(r.stopCh)
	})
}

// shouldReleaseOnCancelLocked reports whether cancelling member must write the GPU release marker.
// Non-winners (or any member when no winner exists) are always released; the winner follows r.userRelease.
func (r *fleetRace) shouldReleaseOnCancelLocked(memberName string) bool {
	return (r.winner == "" || r.winner != memberName) || r.userRelease
}

func (f *Fleet) activeRaceSummary() *FleetRaceSummary {
	if f == nil {
		return nil
	}
	f.raceMu.Lock()
	r := f.activeRace
	f.raceMu.Unlock()
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.finished {
		return nil
	}
	parts := make([]string, 0, len(r.members))
	totalAttempts := 0
	winnerAcc := ""
	for _, m := range r.members {
		parts = append(parts, m.name)
		totalAttempts += m.attempts
		if m.name == r.winner {
			winnerAcc = m.account
		}
	}
	return &FleetRaceSummary{
		ID:            r.id,
		StartedAt:     r.startedAt,
		Participants:  parts,
		Winner:        r.winner,
		WinnerAccount: winnerAcc,
		TotalAttempts: totalAttempts,
	}
}

// onInstanceG4Allocated handles the instant a Fleet instance allocates a G4 runtime.
// The first instance to arrive wins; every other racing member (including a millisecond-level
// simultaneous second winner) is immediately cancelled with releaseNewG4=true so no extra G4 bills.
func (f *Fleet) onInstanceG4Allocated(instName, _ string) {
	if f == nil {
		return
	}
	f.raceMu.Lock()
	r := f.activeRace
	f.raceMu.Unlock()
	if r == nil {
		return
	}

	type cancelTarget struct {
		bot           *Bot
		startedAtNano int64
		release       bool
	}
	var toCancel []cancelTarget

	r.mu.Lock()
	if r.finished {
		r.mu.Unlock()
		return
	}
	m := r.byName[instName]
	if m == nil {
		r.mu.Unlock()
		return
	}
	m.g4Allocated = true
	if r.userCanceled {
		// User already cancelled the race before this allocation landed:
		// losers are always force-released; the winner follows r.userRelease.
		release := r.shouldReleaseOnCancelLocked(m.name)
		if !m.cancelSent {
			m.pendingCancel = true
			if r.winner == "" || r.winner != m.name {
				m.status = raceStatusCancelled
			}
			if m.launched && m.startedAtNano > 0 {
				m.cancelSent = true
				toCancel = append(toCancel, cancelTarget{bot: m.bot, startedAtNano: m.startedAtNano, release: release})
			}
		}
		r.mu.Unlock()
		for _, t := range toCancel {
			t.bot.mgr.CancelTaskStartedAtWithMode(t.startedAtNano, t.release)
		}
		return
	}

	if r.winner == "" {
		r.winner = instName
		m.status = raceStatusWinner
		for _, other := range r.members {
			if other.name == instName || other.finished {
				continue
			}
			other.status = raceStatusCancelled
			other.pendingCancel = true
			if other.launched && other.startedAtNano > 0 && !other.cancelSent {
				other.cancelSent = true
				toCancel = append(toCancel, cancelTarget{
					bot:           other.bot,
					startedAtNano: other.startedAtNano,
					release:       r.shouldReleaseOnCancelLocked(other.name),
				})
			}
		}
	} else if r.winner != instName {
		// Millisecond collision: another instance already won; force-release this second G4 immediately.
		m.status = raceStatusCancelled
		m.pendingCancel = true
		if m.launched && m.startedAtNano > 0 && !m.cancelSent {
			m.cancelSent = true
			toCancel = append(toCancel, cancelTarget{
				bot:           m.bot,
				startedAtNano: m.startedAtNano,
				release:       r.shouldReleaseOnCancelLocked(m.name),
			})
		}
	}
	r.mu.Unlock()

	for _, t := range toCancel {
		t.bot.mgr.CancelTaskStartedAtWithMode(t.startedAtNano, t.release)
	}
	if len(toCancel) > 0 {
		f.pushRaceProgress(r)
	}
}

type raceCandidate struct {
	name    string
	account string
	bot     *Bot
}

// collectRaceCandidates validates and selects idle, authenticated, non-billing instances for a race.
// If requested is non-empty, only those instance names are considered; otherwise all Fleet instances.
func (f *Fleet) collectRaceCandidates(ctx context.Context, requested []string) (ready []raceCandidate, skipped []string, errMsg string) {
	names := f.list()
	if len(requested) > 0 {
		byLower := make(map[string]string, len(names))
		for _, n := range names {
			byLower[strings.ToLower(n)] = n
		}
		seen := make(map[string]bool, len(requested))
		var filtered []string
		for _, req := range requested {
			canonical, ok := byLower[strings.ToLower(strings.TrimSpace(req))]
			if !ok {
				return nil, nil, fmt.Sprintf("未找到实例 %s", req)
			}
			if !seen[canonical] {
				seen[canonical] = true
				filtered = append(filtered, canonical)
			}
		}
		names = filtered
	}
	if len(names) < 2 {
		return nil, nil, "多账号竞速至少需要 2 个独立实例；请先用 /instance add 添加第二个账号实例。"
	}

	probeCtx, cancel := context.WithTimeout(ctx, 6*time.Second)
	defer cancel()

	// Ensure shared account pool probe runs at most once when any cache is cold/stale.
	var poolAccounts []colab.AccountUsage
	if f.root != nil && f.root.mgr != nil {
		cached, hasCache, stale := f.root.mgr.CachedAccountsStatus()
		if hasCache && !stale {
			poolAccounts = cached
		} else {
			waitPool := f.root.mgr.StartAccountPoolProbe(probeCtx, false)
			poolAccounts, _ = waitPool(probeCtx)
		}
	}
	poolByAcc := make(map[string]colab.AccountUsage, len(poolAccounts))
	for _, au := range poolAccounts {
		poolByAcc[strings.ToLower(au.Account)] = au
	}

	for _, name := range names {
		inst := f.get(name)
		if inst == nil || inst.mgr == nil {
			continue
		}
		st := inst.state.Snapshot()
		acc := strings.TrimSpace(st.ActiveAccount)
		if inst.mgr.TaskState().Running {
			skipped = append(skipped, fmt.Sprintf("%s（任务进行中）", name))
			continue
		}
		snap, hasCache, _ := inst.mgr.CachedSnapshotStatus()
		if hasCache && instanceInUse(snap, acc) {
			skipped = append(skipped, fmt.Sprintf("%s（已在线或持有 G4）", name))
			continue
		}
		if au, ok := poolByAcc[strings.ToLower(acc)]; ok {
			if au.ActiveG4 || au.AnyActiveG4 || len(au.Sessions) > 0 {
				skipped = append(skipped, fmt.Sprintf("%s（账号 %s 已有活跃会话）", name, acc))
				continue
			}
			if au.AuthState == "unauthenticated" {
				skipped = append(skipped, fmt.Sprintf("%s（账号 %s 待登录）", name, acc))
				continue
			}
			if au.HasBalance && au.Balance <= 0 {
				skipped = append(skipped, fmt.Sprintf("%s（账号 %s 余额为 0）", name, acc))
				continue
			}
		}
		if err := inst.cfg.CheckReceiverPort(); err != nil {
			skipped = append(skipped, fmt.Sprintf("%s（端口冲突：%v）", name, err))
			continue
		}
		ready = append(ready, raceCandidate{name: name, account: acc, bot: inst})
	}
	if len(ready) < 2 {
		detail := ""
		if len(skipped) > 0 {
			detail = "\n已跳过：" + strings.Join(skipped, "、")
		}
		return ready, skipped, fmt.Sprintf("当前仅有 %d 个空闲可参赛实例（竞速至少需要 2 个）。%s", len(ready), detail)
	}
	return ready, skipped, ""
}

func (f *Fleet) startRace(
	parentCtx context.Context,
	chatID int64,
	threadID int64,
	isPrivate bool,
	requested []string,
) (started bool, notice string) {
	f.raceMu.Lock()
	if f.activeRace != nil {
		f.raceMu.Unlock()
		return false, "当前已有一场多账号竞速抢占正在进行，请在进度卡片中查看或取消。"
	}
	f.raceMu.Unlock()

	candidates, skipped, errMsg := f.collectRaceCandidates(parentCtx, requested)
	if errMsg != "" {
		return false, errMsg
	}

	var autoSwitched []string
	for _, c := range candidates {
		if switched, err := c.bot.mgr.EnsureValidModelComfyCombo(); err != nil {
			return false, fmt.Sprintf("实例 %s 自动修正模型/ComfyUI 组合失败：%s", c.name, err.Error())
		} else if switched != "" {
			autoSwitched = append(autoSwitched, fmt.Sprintf("%s: %s", c.name, switched))
		}
	}

	now := time.Now()
	updater := tgapi.NewStreamUpdater(f.root.tg, chatID, threadID, isPrivate)
	if f.root.streamMinGap > 0 {
		updater.SetMinGapForTest(f.root.streamMinGap)
	}

	r := &fleetRace{
		id:        now.UnixNano(),
		chatID:    chatID,
		threadID:  threadID,
		isPrivate: isPrivate,
		startedAt: now,
		members:   make([]*raceMember, 0, len(candidates)),
		byName:    make(map[string]*raceMember, len(candidates)),
		updater:   updater,
		stopCh:    make(chan struct{}),
	}
	for _, c := range candidates {
		m := &raceMember{
			name:      c.name,
			account:   c.account,
			bot:       c.bot,
			status:    raceStatusQueuing,
			lastStage: "准备进入排队",
		}
		r.members = append(r.members, m)
		r.byName[c.name] = m
	}

	f.raceMu.Lock()
	if f.activeRace != nil {
		f.raceMu.Unlock()
		return false, "当前已有一场多账号竞速抢占正在进行。"
	}
	f.activeRace = r
	f.raceMu.Unlock()

	f.root.tg.RegisterDraftCancel(chatID, updater.DraftID(), func() {
		_, _, _ = f.cancelActiveRace(r.id, "auto")
	})

	initText, initKB := renderRaceProgressCard(r, skipped, autoSwitched)
	_ = updater.Start(parentCtx, initText, initKB)
	f.root.panels.noteLatest(chatID, threadID, updater.MessageID())

	// Use background context rooted in Fleet lifecycle so request-scoped Telegram webhook ctx
	// cancellations never terminate the race prematurely.
	raceBaseCtx := f.ctx
	if raceBaseCtx == nil {
		raceBaseCtx = context.Background()
	}

	// Launch all racing instances concurrently.
	var launchedAny bool
	for _, m := range r.members {
		member := m
		r.mu.Lock()
		skipLaunch := r.winner != "" || r.userCanceled
		if skipLaunch {
			member.status = raceStatusCancelled
			member.finished = true
			member.lastStage = "未启动（竞速已结束）"
		}
		r.mu.Unlock()
		if skipLaunch {
			continue
		}

		var keepEnv map[string]string
		if member.bot.cfg.RootValue("COLAB_KEEP_G4_ON_BOOT_FAIL", "") == "" {
			keepEnv = map[string]string{"COLAB_KEEP_G4_ON_BOOT_FAIL": "1"}
		}

		err := member.bot.mgr.StartTask(
			raceBaseCtx,
			"竞速抢 G4",
			"start_g4.sh",
			nil,
			keepEnv,
			func(lines []string) {
				f.updateRaceMemberProgress(r, member, lines)
			},
			func(taskErr error, lines []string) {
				f.onRaceMemberDone(r, member, taskErr, lines, skipped, autoSwitched)
			},
		)
		if err != nil {
			r.mu.Lock()
			member.status = raceStatusFailed
			member.finished = true
			member.lastErr = err.Error()
			member.lastStage = "启动失败"
			r.mu.Unlock()
			continue
		}
		launchedAny = true
		ts := member.bot.mgr.TaskState()
		tsNano := ts.StartedAt.UnixNano()
		var (
			needImmediateCancel bool
			cancelRelease       bool
		)
		r.mu.Lock()
		member.launched = true
		member.startedAtNano = tsNano
		if !member.finished && (member.pendingCancel || (r.winner != "" && r.winner != member.name) || r.userCanceled) && !member.cancelSent && tsNano > 0 {
			member.cancelSent = true
			cancelRelease = r.shouldReleaseOnCancelLocked(member.name)
			if r.winner == "" || r.winner != member.name {
				member.status = raceStatusCancelled
			}
			needImmediateCancel = true
		}
		r.mu.Unlock()
		if needImmediateCancel {
			member.bot.mgr.CancelTaskStartedAtWithMode(tsNano, cancelRelease)
		}
	}

	allFinished := true
	r.mu.Lock()
	for _, m := range r.members {
		if !m.finished {
			allFinished = false
			break
		}
	}
	r.mu.Unlock()
	if !launchedAny || allFinished {
		f.finalizeRace(r, skipped, autoSwitched)
		return true, ""
	}

	// Periodic aggregated progress card push (single updater avoids N× Telegram edits).
	if f.root.bgWG != nil {
		f.root.bgWG.Add(1)
	}
	go func() {
		if f.root.bgWG != nil {
			defer f.root.bgWG.Done()
		}
		tickInterval := 2 * time.Second
		if f.root.streamMinGap > 0 && f.root.streamMinGap < tickInterval {
			tickInterval = f.root.streamMinGap
		}
		ticker := time.NewTicker(tickInterval)
		defer ticker.Stop()
		for {
			select {
			case <-r.stopCh:
				return
			case <-raceBaseCtx.Done():
				return
			case <-ticker.C:
				f.pushRaceProgressWithMeta(r, skipped, autoSwitched)
			}
		}
	}()

	return true, ""
}

func (f *Fleet) updateRaceMemberProgress(r *fleetRace, member *raceMember, lines []string) {
	ts := member.bot.mgr.TaskState()
	stage := tgapi.Timeline(lines)
	r.mu.Lock()
	if ts.AllocAttempts > member.attempts {
		member.attempts = ts.AllocAttempts
	}
	if ts.G4Allocated {
		member.g4Allocated = true
	}
	if ts.G4Reused {
		member.g4Reused = true
	}
	if ts.G4GPUName != "" {
		member.g4GPUName = ts.G4GPUName
	}
	if stage != "" && member.status != raceStatusCancelled {
		member.lastStage = stage
	}
	r.mu.Unlock()
}

func (f *Fleet) onRaceMemberDone(
	r *fleetRace,
	member *raceMember,
	taskErr error,
	lines []string,
	skipped []string,
	autoSwitched []string,
) {
	ts := member.bot.mgr.TaskState()
	allDone := false
	r.mu.Lock()
	member.finished = true
	member.finalLines = lines
	if ts.AllocAttempts > member.attempts {
		member.attempts = ts.AllocAttempts
	}
	if ts.G4Allocated {
		member.g4Allocated = true
	}
	if ts.G4Reused {
		member.g4Reused = true
	}
	if ts.G4GPUName != "" {
		member.g4GPUName = ts.G4GPUName
	}
	switch {
	case taskErr == nil:
		if r.winner == "" {
			r.winner = member.name
		}
		if r.winner == member.name {
			member.status = raceStatusDone
			member.lastStage = "部署完成"
		} else {
			member.status = raceStatusFailed
			member.g4Allocated = true
			member.keptG4 = true
			member.releaseRisk = true
			member.lastErr = "双活风险：落选实例已部署成功（可能仍在计费），请立即检查并停机释放"
			member.lastStage = "双活告警（未释放）"
		}
	case errors.Is(taskErr, context.Canceled):
		member.status = raceStatusCancelled
		if tgapi.HasKeptG4Session(lines) {
			member.keptG4 = true
			member.lastStage = "已取消（已保留 G4）"
		} else {
			member.lastStage = "已停止排队并清理"
		}
	default:
		member.status = raceStatusFailed
		if strings.Contains(taskErr.Error(), "GPU 释放未确认") {
			member.releaseRisk = true
			member.lastErr = taskErr.Error()
		} else {
			diag := tgapi.TaskFailure(lines, taskErr)
			if diag != "" {
				member.lastErr = diag
			} else {
				member.lastErr = taskErr.Error()
			}
		}
		if tgapi.HasKeptG4Session(lines) {
			member.keptG4 = true
		}
		member.lastStage = "已退出"
	}

	allDone = true
	for _, other := range r.members {
		if !other.finished {
			allDone = false
			break
		}
	}
	r.mu.Unlock()

	if allDone {
		f.finalizeRace(r, skipped, autoSwitched)
	} else {
		f.pushRaceProgressWithMeta(r, skipped, autoSwitched)
	}
}

func (f *Fleet) pushRaceProgress(r *fleetRace) {
	f.pushRaceProgressWithMeta(r, nil, nil)
}

func (f *Fleet) pushRaceProgressWithMeta(r *fleetRace, skipped, autoSwitched []string) {
	r.mu.Lock()
	if r.finished {
		r.mu.Unlock()
		return
	}
	r.mu.Unlock()
	txt, kb := renderRaceProgressCard(r, skipped, autoSwitched)
	r.updater.Push(context.Background(), txt, kb)
}

func (f *Fleet) finalizeRace(r *fleetRace, skipped, autoSwitched []string) {
	r.mu.Lock()
	if r.finished {
		r.mu.Unlock()
		return
	}
	r.finished = true
	r.mu.Unlock()

	r.stopLoop()
	f.root.tg.UnregisterDraftCancel(r.chatID, r.updater.DraftID())

	f.invalidateAllSnapshots()
	txt, kb := renderRaceFinalCard(r, skipped, autoSwitched)

	if cd := f.root.tg.ChatCooldownRemaining(r.chatID); cd > 0 && cd <= 15*time.Second {
		if !sleepWithContext(f.root.bgContext(f.ctx), cd+500*time.Millisecond) {
			f.raceMu.Lock()
			if f.activeRace == r {
				f.activeRace = nil
			}
			f.raceMu.Unlock()
			return
		}
	}
	finalCtx, cancel := context.WithTimeout(context.Background(), 25*time.Second)
	defer cancel()
	_ = r.updater.FinalizeAtBottom(finalCtx, txt, kb, true)
	f.root.panels.noteLatest(r.chatID, r.threadID, r.updater.MessageID())

	f.raceMu.Lock()
	if f.activeRace == r {
		f.activeRace = nil
	}
	f.raceMu.Unlock()
}

// cancelActiveRace cancels the active race matching raceID (or any active race if raceID == 0).
// mode: "auto" (release all if queuing; keep winner G4 if already allocated),
// "keep" (keep winner G4, release losers), "release" (release everyone including winner).
func (f *Fleet) cancelActiveRace(raceID int64, mode string) (stopped bool, keptWinnerG4 bool, toast string) {
	f.raceMu.Lock()
	r := f.activeRace
	f.raceMu.Unlock()
	if r == nil {
		return false, false, "当前没有进行中的多账号竞速"
	}
	if raceID != 0 && r.id != raceID {
		return false, false, "该竞速任务已结束"
	}

	type cancelOp struct {
		bot           *Bot
		startedAtNano int64
		release       bool
	}
	var ops []cancelOp

	r.mu.Lock()
	if r.finished {
		r.mu.Unlock()
		return false, false, "该竞速任务已结束"
	}
	r.userCanceled = true
	hasWinner := r.winner != ""
	releaseWinner := mode == "release" || (!hasWinner && mode == "auto")
	if hasWinner && mode == "auto" {
		releaseWinner = false
		keptWinnerG4 = true
	} else if hasWinner && mode == "keep" {
		releaseWinner = false
		keptWinnerG4 = true
	}
	r.userRelease = releaseWinner

	for _, m := range r.members {
		if m.finished {
			continue
		}
		isWin := hasWinner && m.name == r.winner
		rel := r.shouldReleaseOnCancelLocked(m.name)
		m.pendingCancel = true
		if !isWin {
			m.status = raceStatusCancelled
		}
		if m.launched && m.startedAtNano > 0 && !m.cancelSent {
			m.cancelSent = true
			ops = append(ops, cancelOp{bot: m.bot, startedAtNano: m.startedAtNano, release: rel})
		}
	}
	r.mu.Unlock()

	for _, op := range ops {
		op.bot.mgr.CancelTaskStartedAtWithMode(op.startedAtNano, op.release)
	}

	switch {
	case hasWinner && !releaseWinner:
		toast = "正在取消赢家部署（保留已分配 G4），其余排队已停止"
	case hasWinner && releaseWinner:
		toast = "正在取消竞速并释放赢家 G4，请稍候"
	default:
		toast = "正在取消全部参赛账号排队并执行安全清理"
	}
	cancelNotice := fmt.Sprintf("⏳ <b>正在取消多账号竞速...</b>\n<i>%s</i>", tgapi.Escape(toast))
	if f.root != nil {
		f.root.goBg(func() {
			mCtx, mCancel := context.WithTimeout(tgapi.WithNo429Retry(f.root.bgContext(f.ctx)), 10*time.Second)
			defer mCancel()
			r.updater.MarkCancelling(mCtx, cancelNotice)
		})
	} else {
		go func() {
			mCtx, mCancel := context.WithTimeout(tgapi.WithNo429Retry(context.Background()), 10*time.Second)
			defer mCancel()
			r.updater.MarkCancelling(mCtx, cancelNotice)
		}()
	}
	return true, keptWinnerG4, toast
}

// stopActiveRaceForDrain stops the race coordinator ticker during graceful shutdown without
// writing cancel_release markers so already-allocated G4 sessions survive container restarts.
func (f *Fleet) stopActiveRaceForDrain() {
	if f == nil {
		return
	}
	f.raceMu.Lock()
	r := f.activeRace
	f.activeRace = nil
	f.raceMu.Unlock()
	if r != nil {
		r.stopLoop()
	}
}

func renderRaceProgressCard(r *fleetRace, skipped, autoSwitched []string) (string, *tgapi.InlineKeyboardMarkup) {
	r.mu.Lock()
	elapsed := formatCoarseElapsed(time.Since(r.startedAt))
	winner := r.winner
	var (
		hasWinner  bool
		winName    string
		winAccount string
		winGPUName string
		winReused  bool
	)
	totalAttempts := 0
	var lines []string
	for _, m := range r.members {
		totalAttempts += m.attempts
		if m.name == winner && winner != "" {
			hasWinner = true
			winName = m.name
			winAccount = m.account
			winGPUName = m.g4GPUName
			winReused = m.g4Reused
		}
		icon := "🟠"
		statusText := m.lastStage
		switch m.status {
		case raceStatusQueuing:
			icon = "🟠"
			if m.attempts > 0 && !strings.HasPrefix(m.lastStage, "申请 G4 · 第 ") && !strings.HasPrefix(m.lastStage, "累计申请 ") {
				statusText = fmt.Sprintf("第 %d 轮 · %s", m.attempts, m.lastStage)
			}
		case raceStatusWinner:
			icon = "🏆"
			if m.attempts > 0 {
				statusText = fmt.Sprintf("第 %d 轮胜出 · %s", m.attempts, m.lastStage)
			} else {
				statusText = "胜出 · " + m.lastStage
			}
		case raceStatusDone:
			icon = "✅"
			statusText = "部署完成"
		case raceStatusCancelled:
			icon = "⏹"
			if statusText == "" || statusText == "准备进入排队" {
				statusText = "已自动停止排队"
			}
		case raceStatusFailed:
			icon = "❌"
			if m.lastErr != "" {
				statusText = m.lastErr
			} else {
				statusText = "已退出"
			}
		}
		lines = append(lines, fmt.Sprintf("%s <code>%s</code> (%s) · %s",
			icon, tgapi.Escape(m.name), tgapi.Escape(m.account), tgapi.Escape(statusText)))
	}
	raceID := r.id
	r.mu.Unlock()

	var b strings.Builder
	if hasWinner {
		gpuTag := "G4 (Blackwell)"
		if winGPUName != "" {
			gpuTag = shortGPUName(winGPUName)
		}
		b.WriteString(fmt.Sprintf("🏁 <b>多账号竞速已出机！</b> · 已耗时 %s\n", elapsed))
		b.WriteString(fmt.Sprintf("🏆 <b>胜出实例：</b><code>%s</code> (<code>%s</code> · <code>%s</code>)\n",
			tgapi.Escape(winName), tgapi.Escape(winAccount), tgapi.Escape(gpuTag)))
		b.WriteString("<i>其余账号已自动取消排队并触发防孤儿清理。</i>\n\n")
	} else {
		roundSummary := ""
		if totalAttempts > 0 {
			roundSummary = fmt.Sprintf(" · 累计 %d 轮", totalAttempts)
		}
		b.WriteString(fmt.Sprintf("🏁 <b>多账号竞速抢 G4 中</b> · 已耗时 %s%s\n", elapsed, roundSummary))
		b.WriteString("<i>先抢到即自动停止其余排队，杜绝双开多扣 CU。</i>\n\n")
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(lines, "\n")))
	if len(autoSwitched) > 0 {
		b.WriteString("\n<i>ℹ️ 自动校准：" + tgapi.Escape(strings.Join(autoSwitched, "；")) + "</i>")
	}
	if len(skipped) > 0 {
		b.WriteString("\n<i>已跳过：" + tgapi.Escape(strings.Join(skipped, "、")) + "</i>")
	}

	var kbRows [][]tgapi.InlineKeyboardButton
	if hasWinner {
		if winReused {
			kbRows = append(kbRows, []tgapi.InlineKeyboardButton{
				{Text: "⏹ 取消部署 (保留原机)", CallbackData: fmt.Sprintf("fleet:race:keep:%d", raceID), Style: "danger"},
			})
		} else {
			kbRows = append(kbRows, []tgapi.InlineKeyboardButton{
				{Text: "⏹ 取消部署 (保卡)", CallbackData: fmt.Sprintf("fleet:race:keep:%d", raceID)},
				{Text: "🛑 取消并释放 G4", CallbackData: fmt.Sprintf("fleet:race:release:%d", raceID), Style: "danger"},
			})
		}
	} else {
		kbRows = append(kbRows, []tgapi.InlineKeyboardButton{
			{Text: "⏹ 取消全部排队", CallbackData: fmt.Sprintf("fleet:race:cancel:%d", raceID), Style: "danger"},
		})
	}
	return b.String(), &tgapi.InlineKeyboardMarkup{InlineKeyboard: kbRows}
}

func renderRaceFinalCard(r *fleetRace, skipped, autoSwitched []string) (string, *tgapi.InlineKeyboardMarkup) {
	r.mu.Lock()
	elapsed := formatElapsed(time.Since(r.startedAt))
	winner := r.winner
	userCanceled := r.userCanceled
	var (
		hasWinner    bool
		winName      string
		winAccount   string
		winStatus    raceMemberStatus
		winKeptG4    bool
		winPublicURL string
	)
	var memberLines []string
	var riskMembers []string
	totalAttempts := 0
	for _, m := range r.members {
		totalAttempts += m.attempts
		if m.name == winner && winner != "" {
			hasWinner = true
			winName = m.name
			winAccount = m.account
			winStatus = m.status
			winKeptG4 = m.keptG4
			if m.bot != nil && m.bot.cfg != nil {
				winPublicURL = strings.TrimSpace(m.bot.cfg.EffectiveDeployment().PublicURL)
			}
		}
		if m.releaseRisk || (m.status == raceStatusFailed && (strings.Contains(m.lastErr, "GPU 释放未确认") || strings.Contains(m.lastErr, "双活"))) {
			riskMembers = append(riskMembers, m.name)
		}
		roundStr := ""
		if m.attempts > 0 {
			roundStr = fmt.Sprintf(" (%d 轮)", m.attempts)
		}
		switch m.status {
		case raceStatusDone:
			memberLines = append(memberLines, fmt.Sprintf("🏆 <code>%s</code> (%s)%s · 部署成功",
				tgapi.Escape(m.name), tgapi.Escape(m.account), roundStr))
		case raceStatusCancelled:
			note := "已自动取消并清理"
			if m.keptG4 {
				note = "已取消（保留 G4）"
			}
			memberLines = append(memberLines, fmt.Sprintf("⏹ <code>%s</code> (%s)%s · %s",
				tgapi.Escape(m.name), tgapi.Escape(m.account), roundStr, note))
		case raceStatusFailed:
			reason := m.lastErr
			if reason == "" {
				reason = "执行失败"
			}
			memberLines = append(memberLines, fmt.Sprintf("❌ <code>%s</code> (%s)%s · %s",
				tgapi.Escape(m.name), tgapi.Escape(m.account), roundStr, tgapi.Escape(reason)))
		default:
			memberLines = append(memberLines, fmt.Sprintf("⚪ <code>%s</code> (%s)%s · 已结束",
				tgapi.Escape(m.name), tgapi.Escape(m.account), roundStr))
		}
	}
	r.mu.Unlock()

	var b strings.Builder
	var rows [][]tgapi.InlineKeyboardButton

	switch {
	case hasWinner && winStatus == raceStatusDone:
		b.WriteString(fmt.Sprintf("✅ <b>多账号竞速部署已完成</b> · <code>耗时 %s</code>\n", elapsed))
		b.WriteString(fmt.Sprintf("🏆 <b>胜出实例：</b><code>%s</code> (<code>%s</code>) · 累计尝试 %d 轮\n",
			tgapi.Escape(winName), tgapi.Escape(winAccount), totalAttempts))
		if winPublicURL != "" {
			b.WriteString("入口 <code>" + tgapi.Escape(winPublicURL) + "</code>\n")
		}
		b.WriteString("\n" + tgapi.QuoteBlock(strings.Join(memberLines, "\n")))
		rows = append(rows,
			[]tgapi.InlineKeyboardButton{
				{Text: "🎛 管理 " + winName, CallbackData: "fleet:use:" + winName, Style: "primary"},
				{Text: "📊 硬件显存", CallbackData: "i:" + winName + ":tab:hw"},
			},
			[]tgapi.InlineKeyboardButton{
				{Text: "🗂 实例控制台", CallbackData: "fleet:list"},
			},
		)
	case hasWinner && winKeptG4:
		b.WriteString(fmt.Sprintf("⚠️ <b>竞速已抢到 G4，但部署未完成</b> · <code>耗时 %s</code>\n", elapsed))
		b.WriteString(fmt.Sprintf("🏆 <b>胜出实例：</b><code>%s</code> (<code>%s</code>)\n\n",
			tgapi.Escape(winName), tgapi.Escape(winAccount)))
		b.WriteString(tgapi.QuoteBlock(strings.Join(memberLines, "\n")) + "\n")
		b.WriteString(tgapi.QuoteBlock("⚠️ <b>已保留刚抢到的 G4 会话（正在计费）</b>\n其余参赛账号已停止排队。排查后点「🚀 重试部署」可原地复用本机秒续；不用请点「🛑 释放 G4」。"))
		rows = append(rows,
			[]tgapi.InlineKeyboardButton{
				{Text: "🚀 重试部署 (复用本机)", CallbackData: "i:" + winName + ":act:deploy", Style: "primary"},
				{Text: "🛑 释放 G4", CallbackData: "i:" + winName + ":confirm:stop", Style: "danger"},
			},
			[]tgapi.InlineKeyboardButton{
				{Text: "📜 任务日志", CallbackData: "i:" + winName + ":tab:logs:task:50"},
				{Text: "🗂 实例控制台", CallbackData: "fleet:list"},
			},
		)
	case userCanceled:
		if len(riskMembers) > 0 {
			b.WriteString(fmt.Sprintf("⚠️ <b>多账号竞速已取消（存在未释放风险）</b> · <code>耗时 %s</code>\n", elapsed))
			b.WriteString("<i>部分参赛账号未确认释放 GPU，请立即检查或手动停机以防持续计费。</i>\n\n")
		} else {
			b.WriteString(fmt.Sprintf("⏹ <b>多账号竞速已取消</b> · <code>耗时 %s</code>\n", elapsed))
			b.WriteString("<i>已对所有参赛账号执行安全清理与防孤儿复查。</i>\n\n")
		}
		b.WriteString(tgapi.QuoteBlock(strings.Join(memberLines, "\n")))
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: "🏁 重新竞速抢 G4", CallbackData: "fleet:race", Style: "success"},
			{Text: "🗂 实例控制台", CallbackData: "fleet:list"},
		})
	default:
		b.WriteString(fmt.Sprintf("❌ <b>多账号竞速未成功</b> · <code>耗时 %s</code>\n\n", elapsed))
		b.WriteString(tgapi.QuoteBlock(strings.Join(memberLines, "\n")))
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: "💳 全局账号池", CallbackData: "fleet:accounts", Style: "primary"},
			{Text: "🗂 实例控制台", CallbackData: "fleet:list"},
		})
	}
	if len(riskMembers) > 0 {
		b.WriteString("\n" + tgapi.QuoteBlock(fmt.Sprintf(
			"⚠️ <b>双活 / 未释放风险告警</b>\n实例 <code>%s</code> 未确认释放或已同时部署成功，可能仍在计费；请立即点下方按钮检查或停机释放。",
			tgapi.Escape(strings.Join(riskMembers, ", ")),
		)))
		for _, rn := range riskMembers {
			rows = append(rows, []tgapi.InlineKeyboardButton{
				{Text: "🛑 停机释放 " + rn, CallbackData: "i:" + rn + ":confirm:stop", Style: "danger"},
				{Text: "🎛 检查 " + rn, CallbackData: "fleet:use:" + rn},
			})
		}
	}
	if len(autoSwitched) > 0 {
		b.WriteString("\n<i>ℹ️ 自动校准：" + tgapi.Escape(strings.Join(autoSwitched, "；")) + "</i>")
	}
	if len(skipped) > 0 {
		b.WriteString("\n<i>已跳过：" + tgapi.Escape(strings.Join(skipped, "、")) + "</i>")
	}
	return b.String(), &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

func parseRaceCallbackID(prefix, data string) int64 {
	raw := strings.TrimPrefix(data, prefix)
	id, _ := strconv.ParseInt(raw, 10, 64)
	return id
}
