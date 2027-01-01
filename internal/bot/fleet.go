package bot

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/scheduler"
	"colab-g4-tgbot/internal/tgapi"
)

type Fleet struct {
	opMu       sync.Mutex // serializes add/remove/rename filesystem mutations outside mu
	mu         sync.RWMutex
	ctx        context.Context
	root       *Bot
	acctCache  *colab.AccountProbeCache
	bots       map[string]*Bot
	cancels    map[string]context.CancelFunc
	schedWG    sync.WaitGroup
	selections map[int64]string
	setupMu    sync.Mutex
	setups     map[cardActor]instanceSetup
	raceMu     sync.Mutex
	activeRace *fleetRace
}

// EnableFleet adopts the existing workdir and restores separately stored instances.
func (b *Bot) EnableFleet(ctx context.Context) error {
	cache := colab.NewAccountProbeCache(45 * time.Second)
	if b.mgr != nil {
		b.mgr.SetAccountProbeCache(cache)
	}
	f := &Fleet{ctx: ctx, root: b, acctCache: cache, bots: map[string]*Bot{}, cancels: map[string]context.CancelFunc{}, selections: map[int64]string{}, setups: make(map[cardActor]instanceSetup)}
	mainCfg, err := b.cfg.Bind(config.Instance{Name: "main", Account: b.state.Snapshot().ActiveAccount})
	if err != nil {
		return err
	}
	// A fresh installation starts empty. Existing state, deployment logs or an explicit
	// legacy binding identify an instance that should be adopted without starting a GPU.
	_, stateErr := os.Stat(filepath.Join(b.cfg.WorkDir, "bot_state.json"))
	logs, logErr := os.ReadDir(filepath.Join(b.cfg.WorkDir, "logs"))
	if stateErr != nil && !os.IsNotExist(stateErr) {
		return stateErr
	}
	if logErr != nil && !os.IsNotExist(logErr) {
		return logErr
	}
	if stateErr == nil || len(logs) > 0 || b.cfg.RootValue("COLAB_ACCOUNT", "") != "" {
		f.attach("main", mainCfg, b.state)
	}
	dir := filepath.Join(b.cfg.WorkDir, "instances")
	entries, err := os.ReadDir(dir)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	for _, entry := range entries {
		if !entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, entry.Name(), "instance.json"))
		if err != nil {
			return err
		}
		var i config.Instance
		if err = json.Unmarshal(data, &i); err != nil {
			return err
		}
		if i.Name != entry.Name() || i.Name == "main" {
			return fmt.Errorf("实例目录与名称不符：%s", entry.Name())
		}
		// Migrate legacy placeholder key "pending" safely when the instance is offline (no online_state.json).
		if i.Key == "pending" {
			onlineMarker := filepath.Join(dir, entry.Name(), "logs", "online_state.json")
			if _, statErr := os.Stat(onlineMarker); os.IsNotExist(statErr) {
				newKey := strings.TrimSpace(b.cfg.RootValue("BASALT_KEY", ""))
				if newKey == "" || newKey == "pending" {
					var buf [32]byte
					if _, rErr := rand.Read(buf[:]); rErr == nil {
						newKey = hex.EncodeToString(buf[:])
					}
				}
				if newKey != "" && newKey != "pending" {
					i.Key = newKey
					if updated, mErr := json.Marshal(i); mErr == nil {
						instPath := filepath.Join(dir, entry.Name(), "instance.json")
						tmpPath := instPath + ".tmp"
						if wErr := os.WriteFile(tmpPath, updated, 0o600); wErr == nil {
							if rErr := os.Rename(tmpPath, instPath); rErr == nil {
								log.Printf("[fleet] migrated placeholder BASALT_KEY for offline instance %s", i.Name)
							} else {
								_ = os.Remove(tmpPath)
							}
						}
					}
				}
			} else {
				log.Printf("[fleet] WARN: instance %s has placeholder BASALT_KEY=\"pending\" while online_state.json exists; skipped auto-rotation to avoid breaking live auth", i.Name)
			}
		}
		cfg, err := b.cfg.Bind(i)
		if err != nil {
			return err
		}
		if err = f.checkAvailable(i, cfg); err != nil {
			return err
		}
		st, err := config.LoadState(cfg.WorkDir)
		if err != nil {
			return err
		}
		if st.Snapshot().ActiveAccount != i.Account || st.Snapshot().SessionName != "g4_"+i.Name {
			return fmt.Errorf("实例 %s 绑定信息不一致", i.Name)
		}
		f.attach(i.Name, cfg, st)
	}
	b.fleet = f
	for name, child := range f.bots {
		f.scheduleLocked(name, child)
		if g, ok := child.mgr.PendingManualGrab(time.Now()); ok && ctx.Err() == nil {
			log.Printf("[fleet] resuming interrupted manual G4 allocation for %s", name)
			child.goBg(func() { child.launchManualGrab(ctx, g, true) })
		}
	}
	return nil
}

func (f *Fleet) attach(name string, cfg *config.Config, st *config.BotState) *Bot {
	mgr := colab.NewManager(cfg, st)
	if f.acctCache != nil {
		mgr.SetAccountProbeCache(f.acctCache)
	}
	child := New(cfg, st, f.root.tg.Scoped(name), mgr)
	child.fleet = f
	child.instanceName = name
	child.inputs = f.root.inputs
	child.hfLogins = f.root.hfLogins
	child.bgWG = f.root.bgWG
	if f.root.cards != nil {
		child.cards = f.root.cards
	}
	if f.root.panels != nil {
		child.panels = f.root.panels
	}
	child.updateSettings = func(update func(*config.BotStateData)) error {
		f.mu.RLock()
		ok := f.bots[name] == child
		f.mu.RUnlock()
		if !ok {
			return fmt.Errorf("实例已移除，请返回实例列表")
		}
		return st.Update(update)
	}
	f.bots[name] = child
	return child
}

func (f *Fleet) scheduleLocked(name string, child *Bot) {
	if oldCancel := f.cancels[name]; oldCancel != nil {
		oldCancel()
	}
	sCtx, sCancel := context.WithCancel(f.ctx)
	f.cancels[name] = sCancel
	s := scheduler.New(child.cfg, child.state, child.mgr, child.Broadcast)
	child.mgr.SetTaskEventHook(func(event, account string) {
		switch event {
		case "KEEPALIVE_DUE":
			s.RequestKeepalive()
		case "G4_ALLOCATED":
			f.onInstanceG4Allocated(name, account)
		case "G4_WAIT_HOUR":
			ts := child.mgr.TaskState()
			if !ts.Running || ts.G4Allocated || ts.AllocAttempts == 0 {
				return
			}
			child.watchAllocationWaitCard(sCtx, name)
		}
	})
	f.schedWG.Add(1)
	go func() {
		defer f.schedWG.Done()
		s.Run(sCtx)
	}()
}

func (f *Fleet) checkAvailable(i config.Instance, cfg *config.Config) error {
	return f.checkAvailableExcept(i, cfg, "")
}

func (f *Fleet) checkAvailableExcept(i config.Instance, cfg *config.Config, skip string) error {
	for name, target := range f.bots {
		if skip != "" && strings.EqualFold(name, skip) {
			continue
		}
		if strings.EqualFold(name, i.Name) || strings.EqualFold(target.cfg.BoundAccount, i.Account) {
			return fmt.Errorf("名称或账号已绑定实例 %s", name)
		}
		a, b := target.cfg.EffectiveDeployment(), cfg.EffectiveDeployment()
		if strings.EqualFold(strings.TrimSuffix(a.PublicURL, "/"), strings.TrimSuffix(b.PublicURL, "/")) || ((a.TunnelMode == "ssh" || a.TunnelMode == "both") && (b.TunnelMode == "ssh" || b.TunnelMode == "both") && target.cfg.SSHRemotePort() == cfg.SSHRemotePort()) {
			return fmt.Errorf("入口已由实例 %s 使用", name)
		}
	}
	return nil
}

func instanceInUse(snap colab.Snapshot, account string) bool {
	if snap.Task.Running || snap.HealthOK || snap.ModelsOK || (snap.SSHRoute != nil && snap.SSHRoute.OK) || (snap.Hardware != nil && snap.Hardware.OK) {
		return true
	}
	for _, a := range snap.Accounts {
		if strings.EqualFold(a.Account, account) && (a.ActiveG4 || a.AnyActiveG4) {
			return true
		}
	}
	return false
}

// verifyInstanceIdle performs a live-or-fresh snapshot check so cold/stale caches
// never allow deleting or renaming an instance that holds an active billing G4 session.
func (f *Fleet) verifyInstanceIdle(ctx context.Context, name string, child *Bot, verb string) error {
	if child == nil || child.mgr == nil {
		return nil
	}
	if child.mgr.TaskState().Running {
		return fmt.Errorf("实例 %s 有任务正在运行，请先取消或等待完成", name)
	}
	acct := child.state.Snapshot().ActiveAccount
	snap, hasCache, stale := child.mgr.CachedSnapshotStatus()
	if hasCache && instanceInUse(snap, acct) {
		return fmt.Errorf("实例 %s 仍在线或持有 G4 会话，请先停机释放后再%s", name, verb)
	}
	if !hasCache || stale {
		baseCtx := ctx
		if baseCtx == nil {
			baseCtx = f.ctx
		}
		if baseCtx == nil {
			baseCtx = context.Background()
		}
		probeCtx, cancel := context.WithTimeout(baseCtx, 6*time.Second)
		snap = child.mgr.CollectSnapshotCached(probeCtx, true)
		probeErr := probeCtx.Err()
		cancel()
		if instanceInUse(snap, acct) {
			return fmt.Errorf("实例 %s 仍在线或持有 G4 会话，请先停机释放后再%s", name, verb)
		}
		if probeErr != nil {
			return fmt.Errorf("无法确认实例 %s 是否空闲（状态探测超时），为防误操作计费中的 G4，请刷新确认后再%s", name, verb)
		}
		for _, a := range snap.Accounts {
			if strings.EqualFold(a.Account, acct) && a.AuthState == "error" {
				return fmt.Errorf("无法确认实例 %s 的远端会话状态（%s），请刷新确认后再%s", name, a.AuthNote, verb)
			}
		}
		if child.cfg != nil {
			onlinePath := filepath.Join(child.cfg.WorkDir, "logs", "online_state.json")
			if _, err := os.Stat(onlinePath); err == nil {
				for _, a := range snap.Accounts {
					if strings.EqualFold(a.Account, acct) && a.AuthState == "cli_missing" {
						return fmt.Errorf("实例 %s 存在在线记录但当前无法探测远端会话，请先确认已释放后再%s", name, verb)
					}
				}
			}
		}
	}
	return nil
}

func (f *Fleet) add(args []string) error {
	if len(args) != 4 {
		return fmt.Errorf("用法：/instance add 名称 账号 模型预设 入口")
	}
	f.opMu.Lock()
	defer f.opMu.Unlock()
	if f.ctx.Err() != nil {
		return f.ctx.Err()
	}
	i := config.Instance{Name: args[0], Account: args[1], Route: args[3], Key: "pending"}
	known, err := f.root.cfg.ResolveAccount(i.Account)
	if err != nil {
		return fmt.Errorf("请先通过 /login %s 添加账号", i.Account)
	}
	i.Account = known
	cfg, err := f.root.cfg.Bind(i)
	if err != nil {
		return err
	}
	f.mu.RLock()
	err = f.checkAvailable(i, cfg)
	f.mu.RUnlock()
	if err != nil {
		return err
	}
	// Clear placeholder key so SaveInstance inherits BASALT_KEY or generates a 32-byte random hex key.
	i.Key = ""
	cfg, st, err := f.root.cfg.SaveInstance(i, args[2])
	if err != nil {
		return err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.ctx.Err() != nil {
		_ = os.RemoveAll(cfg.WorkDir)
		return f.ctx.Err()
	}
	f.scheduleLocked(i.Name, f.attach(i.Name, cfg, st))
	return nil
}

func (f *Fleet) remove(name string) error {
	name = strings.TrimSpace(name)
	if name == "" || strings.EqualFold(name, "main") {
		return fmt.Errorf("主实例 main 不可移除")
	}
	f.opMu.Lock()
	defer f.opMu.Unlock()

	child := f.get(name)
	if child == nil {
		return fmt.Errorf("未找到实例 %s", name)
	}
	if err := f.verifyInstanceIdle(f.ctx, name, child, "删除"); err != nil {
		return err
	}

	var (
		cancelFn context.CancelFunc
		oldMgr   *colab.Manager
		rmDir    string
	)
	f.mu.Lock()
	child, ok := f.bots[name]
	if !ok || child == nil {
		f.mu.Unlock()
		return fmt.Errorf("未找到实例 %s", name)
	}
	if child.mgr != nil && child.mgr.HasActiveTask() {
		f.mu.Unlock()
		return fmt.Errorf("实例 %s 有任务正在运行，请先取消或等待完成", name)
	}
	if child.mgr != nil && instanceInUse(child.mgr.QuickSnapshot(), child.state.Snapshot().ActiveAccount) {
		f.mu.Unlock()
		return fmt.Errorf("实例 %s 仍在线或持有 G4 会话，请先停机释放后再删除", name)
	}
	if cancel := f.cancels[name]; cancel != nil {
		cancelFn = cancel
		delete(f.cancels, name)
	}
	oldMgr = child.mgr
	delete(f.bots, name)
	for uid, sel := range f.selections {
		if sel == name {
			delete(f.selections, uid)
		}
	}
	if f.root != nil && f.root.cfg != nil {
		rmDir = filepath.Join(f.root.cfg.WorkDir, "instances", name)
	}
	f.mu.Unlock()

	if cancelFn != nil {
		cancelFn()
	}
	if oldMgr != nil {
		oldMgr.Close()
	}
	if rmDir != "" {
		if err := os.RemoveAll(rmDir); err != nil {
			return err
		}
	}
	return nil
}

// rename changes an idle managed instance's name (directory, instance.json,
// state session name and in-memory routing). Active G4 sessions are refused so
// billing/session records never get detached from a renamed directory.
func (f *Fleet) rename(oldName, newName string) error {
	oldName, newName = strings.TrimSpace(oldName), strings.TrimSpace(newName)
	if oldName == "" || strings.EqualFold(oldName, "main") {
		return fmt.Errorf("主实例 main 不可重命名")
	}
	if !config.ValidInstanceName(newName) {
		return fmt.Errorf("实例名须为 1–12 位字母、数字、下划线或连字符，以字母开头；main（不区分大小写）已保留")
	}
	if oldName == newName {
		return nil
	}
	f.opMu.Lock()
	defer f.opMu.Unlock()

	child := f.get(oldName)
	if child == nil {
		return fmt.Errorf("未找到实例 %s", oldName)
	}
	if err := f.verifyInstanceIdle(f.ctx, oldName, child, "重命名"); err != nil {
		return err
	}

	// Pre-validate against in-memory state under RLock without holding mu during filesystem I/O.
	f.mu.RLock()
	child, ok := f.bots[oldName]
	if !ok || child == nil {
		f.mu.RUnlock()
		return fmt.Errorf("未找到实例 %s", oldName)
	}
	if child.mgr != nil && child.mgr.HasActiveTask() {
		f.mu.RUnlock()
		return fmt.Errorf("实例 %s 有任务正在运行，请先取消或等待完成", oldName)
	}
	if child.mgr != nil && instanceInUse(child.mgr.QuickSnapshot(), child.state.Snapshot().ActiveAccount) {
		f.mu.RUnlock()
		return fmt.Errorf("实例 %s 仍在线或持有 G4 会话，请先停机释放后再重命名", oldName)
	}
	for name := range f.bots {
		if !strings.EqualFold(name, oldName) && strings.EqualFold(name, newName) {
			f.mu.RUnlock()
			return fmt.Errorf("实例名 %s 已被使用", newName)
		}
	}
	base := f.root.cfg.WorkDir
	f.mu.RUnlock()

	oldDir := filepath.Join(base, "instances", oldName)
	newDir := filepath.Join(base, "instances", newName)
	if _, err := os.Stat(newDir); err == nil {
		return fmt.Errorf("实例目录 %s 已存在", newName)
	} else if !os.IsNotExist(err) {
		return err
	}
	raw, err := os.ReadFile(filepath.Join(oldDir, "instance.json"))
	if err != nil {
		return fmt.Errorf("读取实例配置失败: %w", err)
	}
	var inst config.Instance
	if err := json.Unmarshal(raw, &inst); err != nil {
		return fmt.Errorf("解析实例配置失败: %w", err)
	}
	if inst.Name != oldName {
		return fmt.Errorf("实例目录与配置名称不一致: %s", oldName)
	}
	inst.Name = newName
	newCfg, err := f.root.cfg.Bind(inst)
	if err != nil {
		return err
	}
	f.mu.RLock()
	availErr := f.checkAvailableExcept(inst, newCfg, oldName)
	f.mu.RUnlock()
	if availErr != nil {
		return availErr
	}
	updatedJSON, err := json.Marshal(inst)
	if err != nil {
		return err
	}
	if err := os.Rename(oldDir, newDir); err != nil {
		return fmt.Errorf("重命名实例目录失败: %w", err)
	}
	var (
		st           *config.BotState
		stateUpdated bool
	)
	rollback := func(cause error) error {
		if stateUpdated && st != nil {
			_ = st.Update(func(s *config.BotStateData) { s.SessionName = "g4_" + oldName })
		}
		_ = os.WriteFile(filepath.Join(newDir, "instance.json"), raw, 0o600)
		_ = os.Rename(newDir, oldDir)
		return cause
	}
	if err := os.WriteFile(filepath.Join(newDir, "instance.json"), updatedJSON, 0o600); err != nil {
		return rollback(fmt.Errorf("保存实例配置失败: %w", err))
	}
	st, err = config.LoadState(newDir)
	if err != nil {
		return rollback(err)
	}
	if err := st.Update(func(s *config.BotStateData) { s.SessionName = "g4_" + newName }); err != nil {
		return rollback(err)
	}
	stateUpdated = true

	// Atomically swap in-memory routing under short write lock.
	var (
		oldCancel context.CancelFunc
		oldMgr    *colab.Manager
	)
	f.mu.Lock()
	cur, exists := f.bots[oldName]
	if !exists || cur != child {
		f.mu.Unlock()
		return rollback(fmt.Errorf("实例 %s 状态已变更，请重试", oldName))
	}
	if cur.mgr != nil && cur.mgr.HasActiveTask() {
		f.mu.Unlock()
		return rollback(fmt.Errorf("实例 %s 有任务正在运行，请先取消或等待完成", oldName))
	}
	if cur.mgr != nil && instanceInUse(cur.mgr.QuickSnapshot(), cur.state.Snapshot().ActiveAccount) {
		f.mu.Unlock()
		return rollback(fmt.Errorf("实例 %s 仍在线或持有 G4 会话，请先停机释放后再重命名", oldName))
	}
	oldMgr = cur.mgr
	if cancel := f.cancels[oldName]; cancel != nil {
		oldCancel = cancel
		delete(f.cancels, oldName)
	}
	delete(f.bots, oldName)
	for uid, sel := range f.selections {
		if sel == oldName {
			f.selections[uid] = newName
		}
	}
	newBot := f.attach(newName, newCfg, st)
	f.scheduleLocked(newName, newBot)
	f.mu.Unlock()

	if oldCancel != nil {
		oldCancel()
	}
	if oldMgr != nil {
		oldMgr.Close()
	}
	return nil
}

func (f *Fleet) askInstanceRename(ctx context.Context, cq *tgapi.CallbackQuery, oldName string) {
	oldName = strings.TrimSpace(oldName)
	if oldName == "" || strings.EqualFold(oldName, "main") || f.get(oldName) == nil {
		_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "主实例不可重命名，或该实例不存在", true)
		return
	}
	inst := f.get(oldName)
	if err := f.verifyInstanceIdle(ctx, oldName, inst, "重命名"); err != nil {
		_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, err.Error(), true)
		return
	}
	actor := actorOf(cq.Message, cq.From.ID)
	originMsgID := 0
	if cq.Message != nil {
		originMsgID = cq.Message.MessageID
	}
	_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "请回复输入卡片", false)
	prompt := fmt.Sprintf("输入实例 <code>%s</code> 的新名称：1–12 位字母、数字、下划线或连字符，以字母开头；main（不区分大小写）保留。", tgapi.Escape(oldName))
	err := f.root.askCardInput(ctx, actor, prompt, func(ctx context.Context, input string) {
		if err := f.rename(oldName, input); err != nil {
			body, kb, _ := f.panelInstant(oldName)
			f.root.sendSettingsCard(ctx, actor, "⚠️ 重命名失败："+tgapi.Escape(err.Error())+"\n\n"+body, kb)
			return
		}
		f.selectInstance(actor.user, input)
		body, kb, _ := f.panelInstant(input)
		notice := fmt.Sprintf("✅ 已将实例 <code>%s</code> 重命名为 <code>%s</code>。\n\n", tgapi.Escape(oldName), tgapi.Escape(input)) + body
		if originMsgID > 0 {
			_ = f.root.tg.EditMessageText(ctx, tgapi.EditMessageTextReq{
				ChatID:      actor.chat,
				MessageID:   originMsgID,
				Text:        body,
				ReplyMarkup: kb,
			})
		}
		f.root.sendSettingsCard(ctx, actor, notice, kb)
	})
	if err != nil {
		f.root.sendSettingsCard(ctx, actor, "输入提示发送失败，请从实例管理重试。", nil)
	}
}

func (f *Fleet) list() []string {
	f.mu.RLock()
	defer f.mu.RUnlock()
	names := make([]string, 0, len(f.bots))
	for n := range f.bots {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

func (f *Fleet) hasInstanceName(name string) bool {
	f.mu.RLock()
	defer f.mu.RUnlock()
	for existing := range f.bots {
		if strings.EqualFold(existing, name) {
			return true
		}
	}
	return false
}

func (f *Fleet) get(name string) *Bot {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.bots[name]
}

func (f *Fleet) invalidateAllSnapshots() {
	if f.acctCache != nil {
		f.acctCache.Invalidate()
	}
	if f.root != nil && f.root.mgr != nil {
		f.root.mgr.InvalidateSnapshotCache()
	}
	for _, n := range f.list() {
		if b := f.get(n); b != nil && b.mgr != nil {
			b.mgr.InvalidateSnapshotCache()
		}
	}
}

func (b *Bot) InstanceNames() []string { return b.fleet.list() }

func (b *Bot) InstanceBackend(n string) (*config.BotState, *colab.Manager, bool) {
	v := b.fleet.get(n)
	if v == nil {
		return nil, nil, false
	}
	return v.state, v.mgr, true
}

// InstanceConfig returns the full bound Config, BotState, and Manager for an instance.
func (b *Bot) InstanceConfig(n string) (*config.Config, *config.BotState, *colab.Manager, bool) {
	if b == nil || b.fleet == nil {
		return nil, nil, nil, false
	}
	v := b.fleet.get(n)
	if v == nil {
		return nil, nil, nil, false
	}
	return v.cfg, v.state, v.mgr, true
}

func (b *Bot) DrainInstances(ctx context.Context) error {
	var all []error
	if b.fleet == nil {
		if b.mgr != nil {
			b.mgr.Close()
			if err := b.mgr.DrainTask(ctx); err != nil {
				all = append(all, err)
			}
		}
		if err := b.WaitBackground(ctx); err != nil {
			all = append(all, err)
		}
		return errors.Join(all...)
	}

	b.fleet.stopActiveRaceForDrain()

	b.fleet.mu.Lock()
	cancels := make([]context.CancelFunc, 0, len(b.fleet.cancels))
	for k, cancel := range b.fleet.cancels {
		cancels = append(cancels, cancel)
		delete(b.fleet.cancels, k)
	}
	b.fleet.mu.Unlock()
	for _, cancel := range cancels {
		if cancel != nil {
			cancel()
		}
	}
	if b.mgr != nil {
		b.mgr.Close()
	}

	var wg sync.WaitGroup
	names := b.InstanceNames()
	errs := make(chan error, len(names))
	for _, n := range names {
		inst := b.fleet.get(n)
		if inst == nil || inst.mgr == nil {
			continue
		}
		inst.mgr.Close()
		wg.Add(1)
		go func(m *colab.Manager) {
			defer wg.Done()
			if err := m.DrainTask(ctx); err != nil {
				errs <- err
			}
		}(inst.mgr)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			all = append(all, err)
		}
	}

	schedDone := make(chan struct{})
	go func() {
		b.fleet.schedWG.Wait()
		close(schedDone)
	}()
	select {
	case <-schedDone:
	case <-ctx.Done():
		all = append(all, ctx.Err())
	}

	if err := b.WaitBackground(ctx); err != nil {
		all = append(all, err)
	}
	return errors.Join(all...)
}

func (f *Fleet) selectInstance(uid int64, name string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.bots[name] == nil {
		return false
	}
	f.selections[uid] = name
	return true
}

func (f *Fleet) selected(uid int64) *Bot {
	f.mu.RLock()
	defer f.mu.RUnlock()
	if name := f.selections[uid]; name != "" {
		return f.bots[name]
	}
	if len(f.bots) == 1 {
		for _, only := range f.bots {
			return only
		}
	}
	return nil
}

func (f *Fleet) buildAccountEntries(probed []colab.AccountUsage) []GlobalAccountEntry {
	boundByAcc := make(map[string]FleetInstanceSummary)
	for _, n := range f.list() {
		if b := f.get(n); b != nil {
			st := b.state.Snapshot()
			boundByAcc[strings.ToLower(st.ActiveAccount)] = FleetInstanceSummary{
				Name:   n,
				Config: b.cfg,
				State:  st,
			}
		}
	}

	entries := make([]GlobalAccountEntry, 0, len(probed))
	seen := make(map[string]bool, len(probed))
	for _, au := range probed {
		key := strings.ToLower(au.Account)
		seen[key] = true
		entry := GlobalAccountEntry{Usage: au}
		if bInfo, ok := boundByAcc[key]; ok {
			entry.BoundInstance = bInfo.Name
			entry.SessionName = bInfo.State.SessionName
		}
		entries = append(entries, entry)
	}
	for _, bInfo := range boundByAcc {
		key := strings.ToLower(bInfo.State.ActiveAccount)
		if key != "" && !seen[key] {
			entries = append(entries, GlobalAccountEntry{
				Usage:         colab.AccountUsage{Account: bInfo.State.ActiveAccount},
				BoundInstance: bInfo.Name,
				SessionName:   bInfo.State.SessionName,
			})
		}
	}
	sort.Slice(entries, func(i, j int) bool {
		return strings.ToLower(entries[i].Usage.Account) < strings.ToLower(entries[j].Usage.Account)
	})
	return entries
}

func (f *Fleet) gatherAccountEntries(ctx context.Context, forceRefresh bool) []GlobalAccountEntry {
	probeTimeout := 8 * time.Second
	if forceRefresh {
		probeTimeout = 15 * time.Second
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	var probed []colab.AccountUsage
	if f.root != nil && f.root.mgr != nil {
		probed, _ = f.root.mgr.ProbeAccounts(probeCtx, forceRefresh)
	}
	return f.buildAccountEntries(probed)
}

func (f *Fleet) now() time.Time {
	if f != nil && f.root != nil && f.root.cfg != nil && f.root.cfg.Location != nil {
		return time.Now().In(f.root.cfg.Location)
	}
	return time.Now().UTC()
}

func (f *Fleet) attachGatewayPanelButton(kb *tgapi.InlineKeyboardMarkup) *tgapi.InlineKeyboardMarkup {
	if kb == nil || f == nil || f.root == nil || f.root.cfg == nil {
		return kb
	}
	panelURL := f.root.cfg.ResolvedPanelURL()
	if panelURL == "" {
		return kb
	}
	kb.InlineKeyboard = append(kb.InlineKeyboard, []tgapi.InlineKeyboardButton{
		{Text: "📊 网关用量与密钥面板", WebApp: &tgapi.WebAppInfo{URL: panelURL}, Style: "primary"},
	})
	return kb
}

func (f *Fleet) card(ctx context.Context, page int, forceRefresh bool) (string, *tgapi.InlineKeyboardMarkup) {
	names := f.list()
	probeTimeout := 8 * time.Second
	if forceRefresh {
		probeTimeout = 15 * time.Second
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	items := make([]FleetInstanceSummary, 0, len(names))
	var poolAccounts []colab.AccountUsage
	var wg sync.WaitGroup

	// Register pool singleflight before launching instance probes so colab_probe.py executes at most once.
	if f.root != nil && f.root.mgr != nil {
		waitPool := f.root.mgr.StartAccountPoolProbe(probeCtx, forceRefresh)
		wg.Add(1)
		go func() {
			defer wg.Done()
			poolAccounts, _ = waitPool(probeCtx)
		}()
	}

	type pendingInstanceProbe struct {
		idx int
		mgr *colab.Manager
	}
	var probes []pendingInstanceProbe
	for _, name := range names {
		inst := f.get(name)
		if inst == nil {
			continue
		}
		idx := len(items)
		items = append(items, FleetInstanceSummary{
			Name:   name,
			Config: inst.cfg,
			State:  inst.state.Snapshot(),
		})
		if inst.mgr != nil {
			probes = append(probes, pendingInstanceProbe{idx: idx, mgr: inst.mgr})
		}
	}
	for _, p := range probes {
		wg.Add(1)
		go func(pos int, mgr *colab.Manager) {
			defer wg.Done()
			items[pos].Snap = mgr.CollectSnapshotCached(probeCtx, forceRefresh)
			items[pos].HasSnap = true
		}(p.idx, p.mgr)
	}
	wg.Wait()

	botMode := "polling"
	if f.root != nil && f.root.cfg != nil && f.root.cfg.TGMode != "" {
		botMode = f.root.cfg.TGMode
	}
	body, kb := RenderFleetCardWithRace(items, poolAccounts, page, botMode, f.now(), f.activeRaceSummary())
	return body, f.attachGatewayPanelButton(kb)
}

func (f *Fleet) cardInstant(page int) (string, *tgapi.InlineKeyboardMarkup, bool) {
	names := f.list()
	if len(names) == 0 {
		botMode := "polling"
		if f.root != nil && f.root.cfg != nil && f.root.cfg.TGMode != "" {
			botMode = f.root.cfg.TGMode
		}
		body, kb := RenderFleetCardWithRace(nil, nil, page, botMode, f.now(), f.activeRaceSummary())
		return body, f.attachGatewayPanelButton(kb), false
	}

	var poolAccounts []colab.AccountUsage
	poolHasCache, poolStale := false, true
	if f.root != nil && f.root.mgr != nil {
		poolAccounts, poolHasCache, poolStale = f.root.mgr.CachedAccountsStatus()
	}

	items := make([]FleetInstanceSummary, 0, len(names))
	anyInstCache := false
	anyStale := poolStale || !poolHasCache
	for _, name := range names {
		inst := f.get(name)
		if inst == nil {
			continue
		}
		item := FleetInstanceSummary{
			Name:   name,
			Config: inst.cfg,
			State:  inst.state.Snapshot(),
		}
		if inst.mgr != nil {
			snap, hasCache, st := inst.mgr.CachedSnapshotStatus()
			item.Snap = snap
			item.HasSnap = hasCache
			if hasCache {
				anyInstCache = true
			}
			if !hasCache || st {
				anyStale = true
			}
		}
		items = append(items, item)
	}

	if !anyInstCache && !poolHasCache {
		if f.root != nil && f.root.mgr != nil {
			poolAccounts = f.root.mgr.LocalAccountsSnapshot()
		}
		botMode := "polling"
		if f.root != nil && f.root.cfg != nil && f.root.cfg.TGMode != "" {
			botMode = f.root.cfg.TGMode
		}
		body, kb := RenderFleetCardWithRace(items, poolAccounts, page, botMode, f.now(), f.activeRaceSummary())
		return body + "\n<i>⏳ 正在同步在线状态与算力余额…</i>", f.attachGatewayPanelButton(kb), true
	}

	botMode := "polling"
	if f.root != nil && f.root.cfg != nil && f.root.cfg.TGMode != "" {
		botMode = f.root.cfg.TGMode
	}
	body, kb := RenderFleetCardWithRace(items, poolAccounts, page, botMode, f.now(), f.activeRaceSummary())
	return body, f.attachGatewayPanelButton(kb), anyStale
}

func (f *Fleet) accountsCardInstant(page int, filter string) (string, *tgapi.InlineKeyboardMarkup, bool) {
	if f.root != nil && f.root.mgr != nil {
		probed, hasCache, stale := f.root.mgr.CachedAccountsStatus()
		if hasCache {
			entries := f.buildAccountEntries(probed)
			body, kb := renderAccountPool(entries, page, filter, f.now())
			return body, kb, stale
		}
		local := f.root.mgr.LocalAccountsSnapshot()
		entries := f.buildAccountEntries(local)
		body, kb := renderAccountPool(entries, page, filter, f.now())
		return body + "\n<i>⏳ 正在同步算力余额与登录状态…</i>", kb, true
	}
	body, kb := RenderLoadingCard("💳 全局账号池", "正在查询账号登录状态与算力余额…", "fleet:accounts:refresh", "fleet:list", "‹ 实例控制台")
	return body, kb, true
}

func (f *Fleet) panelInstant(name string) (string, *tgapi.InlineKeyboardMarkup, bool) {
	b := f.get(name)
	if b == nil {
		return f.cardInstant(0)
	}
	snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
	if hasCache && snap.Hardware == nil {
		b.mgr.PrefetchHardwareAsync(f.ctx)
	}
	body, kb := RenderHomeCardForInstance(snap, b.state.Snapshot(), name)
	if !hasCache {
		body += "\n<i>⏳ 正在同步在线状态…</i>"
	}
	return b.tg.ScopeText(body), b.tg.ScopeMarkup(kb), !hasCache || stale
}

func (f *Fleet) accountsCard(ctx context.Context, page int, forceRefresh bool) (string, *tgapi.InlineKeyboardMarkup) {
	entries := f.gatherAccountEntries(ctx, forceRefresh)
	return RenderGlobalAccountsCard(entries, page, f.now())
}

func (f *Fleet) searchAccounts(ctx context.Context, query string) (string, *tgapi.InlineKeyboardMarkup) {
	entries := f.gatherAccountEntries(ctx, false)
	query = strings.ToLower(strings.TrimSpace(query))
	var matches []GlobalAccountEntry
	for _, e := range entries {
		a := e.Usage
		if strings.EqualFold(a.Account, query) {
			return RenderAccountDetailCard(e, f.now())
		}
		if strings.Contains(strings.ToLower(a.Account), query) || strings.Contains(strings.ToLower(a.Email), query) || strings.Contains(strings.ToLower(a.Note), query) {
			matches = append(matches, e)
		}
	}
	if len(matches) == 1 {
		return RenderAccountDetailCard(matches[0], f.now())
	}
	text := fmt.Sprintf("匹配到 %d 个账号。", len(matches))
	const limit = 12
	if len(matches) > limit {
		text += fmt.Sprintf("列出前 %d 个，请输入更具体的关键词。", limit)
	}
	var rows [][]tgapi.InlineKeyboardButton
	for _, e := range matches[:min(limit, len(matches))] {
		rows = append(rows, []tgapi.InlineKeyboardButton{{Text: e.Usage.Account, CallbackData: config.AccountCallback("fleet:acc:", e.Usage.Account)}})
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{{Text: "返回账号池", CallbackData: "fleet:accounts"}})
	return text, &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

func (f *Fleet) accountDetailCard(ctx context.Context, acc string, forceRefresh bool) (string, *tgapi.InlineKeyboardMarkup) {
	entries := f.gatherAccountEntries(ctx, forceRefresh)
	for _, e := range entries {
		if strings.EqualFold(e.Usage.Account, acc) {
			return RenderAccountDetailCard(e, f.now())
		}
	}
	return "当前账号池中未找到该账号，请刷新列表。", &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{{Text: "返回账号池", CallbackData: "fleet:accounts"}}}}
}

func nextAutoAccountAlias(entries []GlobalAccountEntry) string {
	used := make(map[string]bool, len(entries))
	for _, e := range entries {
		if k := strings.ToLower(strings.TrimSpace(e.Usage.Account)); k != "" {
			used[k] = true
		}
	}
	for n := 1; ; n++ {
		cand := fmt.Sprintf("acc%d", n)
		if !used[cand] {
			return cand
		}
	}
}

func (f *Fleet) addAccountCard(ctx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
	entries := f.gatherAccountEntries(ctx, false)
	var unlogged []string
	for _, e := range entries {
		if e.Usage.AuthState == "unauthenticated" {
			unlogged = append(unlogged, e.Usage.Account)
		}
	}
	nextSlot := nextAutoAccountAlias(entries)
	return RenderAddAccountGuideCard(unlogged, nextSlot)
}

func accountCanDeploy(e GlobalAccountEntry) bool {
	a := e.Usage
	return e.BoundInstance == "" && a.AuthState == "ok" && !a.AnyActiveG4 && !a.ActiveG4 && a.ActiveHW == "" && len(a.Sessions) == 0 && (!a.HasRate || a.RatePerHr == 0)
}

func (f *Fleet) addGuideCard(ctx context.Context, page int) (string, *tgapi.InlineKeyboardMarkup) {
	entries := f.gatherAccountEntries(ctx, false)
	var ready []GlobalAccountEntry
	hasAnyLogged := false
	for _, entry := range entries {
		hasAnyLogged = hasAnyLogged || entry.Usage.AuthState == "ok"
		if accountCanDeploy(entry) {
			ready = append(ready, entry)
		}
	}
	return RenderAddInstanceGuideCard(ready, hasAnyLogged, f.exampleSSHPort(), page)
}

func (f *Fleet) exampleSSHPort() string {
	ports, _ := f.availableSSHPorts()
	if len(ports) == 0 {
		return ""
	}
	return ports[0]
}

func (f *Fleet) availableSSHPorts() ([]string, bool) {
	ports, err := config.ReceiverPorts()
	if err != nil {
		return nil, true
	}
	bundled := ports != nil
	if !bundled {
		ports = []string{"18061"}
	}
	f.mu.RLock()
	defer f.mu.RUnlock()
	used := make(map[string]bool)
	for _, b := range f.bots {
		mode := b.cfg.EffectiveDeployment().TunnelMode
		if mode == "ssh" || mode == "both" {
			used[b.cfg.SSHRemotePort()] = true
		}
	}
	var available []string
	for _, port := range ports {
		if !used[port] {
			available = append(available, port)
		}
	}
	return available, bundled
}

// Dispatch global account login and fleet management separately from instance-scoped actions.
func (f *Fleet) route(ctx context.Context, u tgapi.Update) bool {
	if cq := u.CallbackQuery; cq != nil {
		if !f.root.IsAllowed(cq.From.ID) || cq.Message == nil {
			return false
		}
		data, matched, ok := resolveAccountCallback(
			cq.Data,
			f.root.callbackPeers(),
			"fleet:acc:", "fleet:check:", "fleet:bind:", "fleet:note:", "fleet:clear_note:",
		)
		if matched && !ok {
			_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "账号已变更，请刷新列表", false)
			return true
		}

		if strings.HasPrefix(data, "i:") {
			name, action, ok := strings.Cut(data[2:], ":")
			if ok && (strings.HasPrefix(action, "acc:login:") || strings.HasPrefix(action, "hf:")) {
				// Global flows (Google OAuth & shared HF token) always execute on root
				// without mutating selected instance or prepending an instance scope header.
				copy := *cq
				copy.Data = action
				f.root.handleCallback(ctx, &copy)
				return true
			}
			target := f.get(name)
			if ok && target != nil {
				if f.selected(cq.From.ID) == nil {
					f.selectInstance(cq.From.ID, name)
				}
				copy := *cq
				copy.Data = action
				target.handleCallback(ctx, &copy)
				return true
			}
			if ok {
				body, kb, stale := f.cardInstant(0)
				seq := f.root.nextCardSeq(cq.Message.Chat.ID, cq.Message.MessageID)
				f.root.ackAndEditCard(ctx, cq, false, "实例 "+name+" 不存在或已重命名，已返回控制台", body, kb)
				if stale {
					f.root.scheduleSWRUpdate(ctx, cq.Message.Chat.ID, cq.Message.MessageID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
						return f.card(bgCtx, 0, true)
					})
				}
				return true
			}
		}

		chatID := cq.Message.Chat.ID
		msgID := cq.Message.MessageID
		seq := f.root.nextCardSeq(chatID, msgID)
		answered := false
		ackEarly := func(toast string) {
			if !answered {
				answered = true
				_ = f.root.tg.AnswerCallbackQuery(tgapi.WithNo429Retry(ctx), cq.ID, toast, false)
			}
		}

		var body string
		var kb *tgapi.InlineKeyboardMarkup
		var stale bool
		var swrFetch func(context.Context) (string, *tgapi.InlineKeyboardMarkup)
		toast := ""
		switch {
		case data == "fleet:race":
			started, notice := f.startRace(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), nil)
			if !started {
				runes := []rune(notice)
				if len(runes) > 180 {
					notice = string(runes[:177]) + "..."
				}
				_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, notice, true)
				return true
			}
			_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "🏁 已启动多账号竞速抢 G4", false)
			return true
		case strings.HasPrefix(data, "fleet:race:cancel:"):
			raceID := parseRaceCallbackID("fleet:race:cancel:", data)
			_, _, cToast := f.cancelActiveRace(raceID, "auto")
			_ = f.root.tg.AnswerCallbackQuery(tgapi.WithNo429Retry(ctx), cq.ID, cToast, false)
			return true
		case strings.HasPrefix(data, "fleet:race:keep:"):
			raceID := parseRaceCallbackID("fleet:race:keep:", data)
			_, _, cToast := f.cancelActiveRace(raceID, "keep")
			_ = f.root.tg.AnswerCallbackQuery(tgapi.WithNo429Retry(ctx), cq.ID, cToast, false)
			return true
		case strings.HasPrefix(data, "fleet:race:release:"):
			raceID := parseRaceCallbackID("fleet:race:release:", data)
			_, _, cToast := f.cancelActiveRace(raceID, "release")
			_ = f.root.tg.AnswerCallbackQuery(tgapi.WithNo429Retry(ctx), cq.ID, cToast, false)
			return true
		case strings.HasPrefix(data, "fleet:rename:"):
			f.askInstanceRename(ctx, cq, strings.TrimPrefix(data, "fleet:rename:"))
			return true
		case strings.HasPrefix(data, "fleet:delete_confirm:"):
			name := strings.TrimPrefix(data, "fleet:delete_confirm:")
			ackEarly("正在删除实例...")
			if err := f.remove(name); err != nil {
				body = "❌ " + tgapi.Escape(err.Error())
				kb = settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("返回实例管理", "fleet:list")})
				break
			}
			body, kb, stale = f.cardInstant(0)
			body = fmt.Sprintf("🗑 已删除实例 <code>%s</code>。\n\n", tgapi.Escape(name)) + body
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					b, k := f.card(bgCtx, 0, true)
					return fmt.Sprintf("🗑 已删除实例 <code>%s</code>。\n\n", tgapi.Escape(name)) + b, k
				}
			}
		case strings.HasPrefix(data, "fleet:delete:"):
			name := strings.TrimPrefix(data, "fleet:delete:")
			inst := f.get(name)
			if strings.EqualFold(name, "main") || inst == nil {
				body = "❌ 主实例不可删除，或该实例不存在。"
				kb = settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("返回实例管理", "fleet:list")})
				break
			}
			if err := f.verifyInstanceIdle(ctx, name, inst, "删除"); err != nil {
				_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, err.Error(), true)
				return true
			}
			body = fmt.Sprintf("确认删除实例 <code>%s</code> ？\n\n<blockquote>仅删除本地实例目录、配置与绑定，不可恢复。\n若实例仍在线或持有 G4 会话，请先到该实例执行停机释放，否则会继续计费。</blockquote>", tgapi.Escape(name))
			kb = settingsMarkup(
				[]tgapi.InlineKeyboardButton{settingsButton("❌ 取消", "fleet:use:"+name), {Text: "🗑 确认删除", CallbackData: "fleet:delete_confirm:" + name, Style: "danger"}},
			)
		case strings.HasPrefix(data, "fleet:use:"):
			name := strings.TrimPrefix(data, "fleet:use:")
			if f.selectInstance(cq.From.ID, name) {
				body, kb, stale = f.panelInstant(name)
				toast = "已切换至 " + name
				if stale {
					swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
						return f.panel(bgCtx, name)
					}
				}
			} else {
				body, kb, stale = f.cardInstant(0)
				if stale {
					swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
						return f.card(bgCtx, 0, true)
					}
				}
			}
		case data == "fleet:refresh":
			ackEarly("正在刷新实例状态...")
			body, kb, _ = f.cardInstant(0)
			if !strings.Contains(body, "正在同步") {
				body += "\n<i>🔄 正在刷新最新状态…</i>"
			}
			swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.card(bgCtx, 0, true)
			}
		case data == "fleet:accounts":
			body, kb, stale = f.accountsCardInstant(0, "all")
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.accountsCard(bgCtx, 0, true)
				}
			}
		case data == "fleet:accounts:refresh":
			ackEarly("正在刷新账号余额...")
			body, kb, _ = f.accountsCardInstant(0, "all")
			if !strings.Contains(body, "正在查询") {
				body += "\n<i>🔄 正在刷新账号配额…</i>"
			}
			swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.accountsCard(bgCtx, 0, true)
			}
		case strings.HasPrefix(data, "page:pool:") || strings.HasPrefix(data, "refresh:pool:"):
			parts := strings.Split(data, ":")
			if len(parts) != 4 {
				return true
			}
			page, _ := strconv.Atoi(parts[3])
			filter := parts[2]
			if parts[0] == "refresh" {
				ackEarly("正在刷新账号池...")
				body, kb, _ = f.accountsCardInstant(page, filter)
				if !strings.Contains(body, "正在查询") {
					body += "\n<i>🔄 正在刷新账号配额…</i>"
				}
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return renderAccountPool(f.gatherAccountEntries(bgCtx, true), page, filter, f.now())
				}
			} else {
				body, kb, stale = f.accountsCardInstant(page, filter)
				if stale {
					swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
						return renderAccountPool(f.gatherAccountEntries(bgCtx, true), page, filter, f.now())
					}
				}
			}
		case strings.HasPrefix(data, "fleet:check:"):
			acc := strings.TrimPrefix(data, "fleet:check:")
			ackEarly("正在刷新账号状态...")
			if f.root != nil && f.root.mgr != nil {
				if probed, hasCache, _ := f.root.mgr.CachedAccountsStatus(); hasCache {
					for _, e := range f.buildAccountEntries(probed) {
						if strings.EqualFold(e.Usage.Account, acc) {
							body, kb = RenderAccountDetailCard(e, f.now())
							body += "\n<i>🔄 正在刷新此账号…</i>"
							break
						}
					}
				}
			}
			if body == "" {
				body, kb = RenderLoadingCard("💳 账号详情 · "+acc, "正在查询账号最新状态与算力余额…", config.AccountCallback("fleet:check:", acc), "fleet:accounts", "‹ 返回账号池")
			}
			swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.accountDetailCard(bgCtx, acc, true)
			}
		case strings.HasPrefix(data, "fleet:bind:"):
			f.startInstanceSetup(ctx, cq, strings.TrimPrefix(data, "fleet:bind:"))
			return true
		case strings.HasPrefix(data, "fleet:setup:"):
			f.handleInstanceSetup(ctx, cq, strings.TrimPrefix(data, "fleet:setup:"))
			return true
		case data == "fleet:search":
			f.openAccountInput(ctx, cq, "search", "")
			return true
		case data == "fleet:alias":
			f.openAccountInput(ctx, cq, "alias", "")
			return true
		case strings.HasPrefix(data, "fleet:note:"):
			f.openAccountInput(ctx, cq, "note", strings.TrimPrefix(data, "fleet:note:"))
			return true
		case strings.HasPrefix(data, "fleet:clear_note:"):
			body, kb = f.saveAccountNote(strings.TrimPrefix(data, "fleet:clear_note:"), "-")
		case strings.HasPrefix(data, "page:fleet_accounts:"):
			page, _ := strconv.Atoi(strings.TrimPrefix(data, "page:fleet_accounts:"))
			body, kb, stale = f.accountsCardInstant(page, "all")
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.accountsCard(bgCtx, page, true)
				}
			}
		case strings.HasPrefix(data, "fleet:acc:"):
			acc := strings.TrimPrefix(data, "fleet:acc:")
			if f.root != nil && f.root.mgr != nil {
				if probed, hasCache, st := f.root.mgr.CachedAccountsStatus(); hasCache {
					stale = st
					for _, e := range f.buildAccountEntries(probed) {
						if strings.EqualFold(e.Usage.Account, acc) {
							body, kb = RenderAccountDetailCard(e, f.now())
							break
						}
					}
				}
			}
			if body == "" {
				body, kb = RenderLoadingCard("💳 账号详情 · "+acc, "正在查询账号最新状态与算力余额…", config.AccountCallback("fleet:check:", acc), "fleet:accounts", "‹ 返回账号池")
				stale = true
			}
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.accountDetailCard(bgCtx, acc, true)
				}
			}
		case data == "fleet:add_account":
			if f.root != nil && f.root.mgr != nil {
				if probed, hasCache, st := f.root.mgr.CachedAccountsStatus(); hasCache {
					entries := f.buildAccountEntries(probed)
					var unlogged []string
					for _, e := range entries {
						if e.Usage.AuthState == "unauthenticated" {
							unlogged = append(unlogged, e.Usage.Account)
						}
					}
					body, kb = RenderAddAccountGuideCard(unlogged, nextAutoAccountAlias(entries))
					stale = st
				}
			}
			if body == "" {
				ackEarly("正在查询账号池...")
				body, kb = f.addAccountCard(ctx)
			} else if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.addAccountCard(bgCtx)
				}
			}
		case data == "fleet:add" || strings.HasPrefix(data, "page:add_instance:"):
			page, _ := strconv.Atoi(strings.TrimPrefix(data, "page:add_instance:"))
			if f.root != nil && f.root.mgr != nil {
				if probed, hasCache, st := f.root.mgr.CachedAccountsStatus(); hasCache {
					entries := f.buildAccountEntries(probed)
					var ready []GlobalAccountEntry
					hasAnyLogged := false
					for _, entry := range entries {
						hasAnyLogged = hasAnyLogged || entry.Usage.AuthState == "ok"
						if accountCanDeploy(entry) {
							ready = append(ready, entry)
						}
					}
					body, kb = RenderAddInstanceGuideCard(ready, hasAnyLogged, f.exampleSSHPort(), page)
					stale = st
				}
			}
			if body == "" {
				ackEarly("正在查询可用账号...")
				body, kb = f.addGuideCard(ctx, page)
			} else if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.addGuideCard(bgCtx, page)
				}
			}
		case strings.HasPrefix(data, "page:instances:"):
			page, _ := strconv.Atoi(strings.TrimPrefix(data, "page:instances:"))
			body, kb, stale = f.cardInstant(page)
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.card(bgCtx, page, true)
				}
			}
		case data == "tab:models" || strings.HasPrefix(data, "tab:models:") || data == "tab:home":
			target := f.selected(cq.From.ID)
			if target == nil {
				target = f.get("main")
			}
			if target != nil {
				target.handleCallback(ctx, cq)
				return true
			}
			body, kb, stale = f.cardInstant(0)
			toast = "请先选择要管理的实例"
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.card(bgCtx, 0, true)
				}
			}
		case data == "tab:accounts":
			body, kb, stale = f.accountsCardInstant(0, "all")
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.accountsCard(bgCtx, 0, true)
				}
			}
		case data == "act:cancel_login" || strings.HasPrefix(data, "cancel:login:") || strings.HasPrefix(data, "acc:login:") || strings.HasPrefix(data, "hf:"):
			return false
		default:
			body, kb, stale = f.cardInstant(0)
			if stale {
				swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.card(bgCtx, 0, true)
				}
			}
		}
		f.root.ackAndEditCard(ctx, cq, answered, toast, body, kb)
		if swrFetch != nil {
			f.root.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, swrFetch)
		}
		return true
	}

	m := u.Message
	if m == nil || m.From == nil || !f.root.IsAllowed(m.From.ID) {
		return false
	}
	uid := m.From.ID
	text := strings.TrimSpace(m.Text)
	if text == "" {
		return true
	}
	cmd, arg := parseCommand(text)
	if cmd == "login" || cmd == "hf" {
		return false
	}
	if cmd == "cancel" && !f.root.hasActiveLogin(uid) {
		if f.activeRaceSummary() != nil {
			_, _, cToast := f.cancelActiveRace(0, "auto")
			_, _ = f.root.tg.SendMessage(ctx, tgapi.SendMessageReq{
				ChatID:          m.Chat.ID,
				MessageThreadID: m.MessageThreadID,
				Text:            "⏳ " + tgapi.Escape(cToast),
			})
			return true
		}
		if target := f.selected(uid); target == nil || target.mgr == nil || !target.mgr.TaskState().Running {
			var runningNames []string
			var runningBots []*Bot
			for _, name := range f.list() {
				if inst := f.get(name); inst != nil && inst.mgr != nil && inst.mgr.TaskState().Running {
					runningNames = append(runningNames, name)
					runningBots = append(runningBots, inst)
				}
			}
			if len(runningBots) == 1 {
				runningBots[0].handleMessage(ctx, m)
				return true
			}
			if len(runningBots) > 1 {
				var rows [][]tgapi.InlineKeyboardButton
				for idx, inst := range runningBots {
					name := runningNames[idx]
					ts := inst.mgr.TaskState()
					rows = append(rows, []tgapi.InlineKeyboardButton{
						{Text: "⏹ 取消 " + name + " (" + ts.Name + ")", CallbackData: fmt.Sprintf("i:%s:cancel:task:%d", name, ts.StartedAt.UnixNano()), Style: "danger"},
					})
				}
				rows = append(rows, []tgapi.InlineKeyboardButton{{Text: "🗂 实例控制台", CallbackData: "fleet:list"}})
				if msg, err := f.root.tg.SendMessage(ctx, tgapi.SendMessageReq{
					ChatID:          m.Chat.ID,
					MessageThreadID: m.MessageThreadID,
					Text:            "⚠️ <b>当前有多个实例正在执行任务</b>，请选择要取消的实例：",
					ReplyMarkup:     &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows},
				}); err == nil && msg != nil {
					f.root.panels.noteLatest(m.Chat.ID, m.MessageThreadID, msg.MessageID)
				}
				return true
			}
		}
	}
	pending := f.root.hasActiveLogin(uid)
	isMenuShortcut := text == menuHome || text == "🏠 主控面板" ||
		text == menuGrab || text == "🗂 实例列表" || text == "🚀 双号抢卡" || text == "🚀 多账号抢卡" ||
		text == menuAccounts || text == "💳 账号配额" ||
		text == menuHardware || text == "📊 硬件状态"
	if pending && !isMenuShortcut && (cmd == "cancel" || (cmd == "" && m.Text != "" && m.Chat.ID == uid)) {
		return false
	}

	var body string
	var kb *tgapi.InlineKeyboardMarkup
	var msgSWR func(context.Context) (string, *tgapi.InlineKeyboardMarkup)
	isSingletonPanel := false
	switch {
	case cmd == "race":
		var requested []string
		if strings.TrimSpace(arg) != "" {
			requested = strings.Fields(arg)
		}
		started, notice := f.startRace(ctx, m.Chat.ID, m.MessageThreadID, m.Chat.IsPrivate(), requested)
		if !started {
			body = "⚠️ " + tgapi.Escape(notice)
			kb = &tgapi.InlineKeyboardMarkup{
				InlineKeyboard: [][]tgapi.InlineKeyboardButton{
					{{Text: "🗂 实例控制台", CallbackData: "fleet:list", Style: "primary"}},
				},
			}
			break
		}
		return true
	case cmd == "note":
		body, kb = f.handleNoteCommand(arg)
	case cmd == "prefer":
		body = "每个实例固定绑定一个账号。发送 /instances 管理实例，或用 /use 实例名 切换。"
	case cmd == "instance" && strings.HasPrefix(arg, "add "):
		args := strings.Fields(strings.TrimPrefix(arg, "add "))
		if err := f.add(args); err != nil {
			body, kb = tgapi.Escape(err.Error()), &tgapi.InlineKeyboardMarkup{
				InlineKeyboard: [][]tgapi.InlineKeyboardButton{
					{{Text: "💳 全局账号池", CallbackData: "fleet:accounts"}, {Text: "🗂 实例管理", CallbackData: "fleet:list"}},
				},
			}
		} else {
			f.selectInstance(uid, args[0])
			body, kb = f.panel(ctx, args[0])
			body = "✅ 已创建实例。\n<i>ℹ️ 新实例默认关闭「定时值班」与「自动重抢」，请按需在保活/值班设置中开启。</i>\n\n" + body
			isSingletonPanel = true
		}
	case cmd == "instance" && arg == "add":
		body, kb = f.addGuideCard(ctx, 0)
		isSingletonPanel = true
	case cmd == "instance" && strings.HasPrefix(arg, "rename "):
		fields := strings.Fields(strings.TrimPrefix(arg, "rename "))
		if len(fields) != 2 {
			body, kb = "用法：<code>/instance rename 旧实例名 新实例名</code>", settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("🗂 实例管理", "fleet:list")})
		} else if err := f.rename(fields[0], fields[1]); err != nil {
			body, kb = "❌ "+tgapi.Escape(err.Error()), settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("🗂 实例管理", "fleet:list")})
		} else {
			f.selectInstance(uid, fields[1])
			body, kb = fmt.Sprintf("✅ 已将实例 <code>%s</code> 重命名为 <code>%s</code>。", tgapi.Escape(fields[0]), tgapi.Escape(fields[1])), settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("🗂 实例管理", "fleet:list")})
		}
	case cmd == "instance" && arg == "rename":
		body, kb = "用法：<code>/instance rename 旧实例名 新实例名</code>", settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("🗂 实例管理", "fleet:list")})
	case cmd == "instance" && strings.HasPrefix(arg, "rm "):
		targetName := strings.TrimSpace(strings.TrimPrefix(arg, "rm "))
		if err := f.remove(targetName); err != nil {
			body, kb = "❌ "+tgapi.Escape(err.Error()), &tgapi.InlineKeyboardMarkup{
				InlineKeyboard: [][]tgapi.InlineKeyboardButton{
					{{Text: "🗂 实例管理", CallbackData: "fleet:list"}},
				},
			}
		} else {
			body, kb = fmt.Sprintf("🗑 已移除实例 <code>%s</code>。", tgapi.Escape(targetName)), &tgapi.InlineKeyboardMarkup{
				InlineKeyboard: [][]tgapi.InlineKeyboardButton{
					{{Text: "🗂 实例管理", CallbackData: "fleet:list", Style: "primary"}},
				},
			}
		}
	case cmd == "instance" && arg == "rm":
		body = "用法：<code>/instance rm 实例名</code>"
	case cmd == "use":
		if f.selectInstance(uid, arg) {
			var stale bool
			body, kb, stale = f.panelInstant(arg)
			if stale {
				targetName := arg
				msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					return f.panel(bgCtx, targetName)
				}
			}
		} else {
			var stale bool
			body, kb, stale = f.cardInstant(0)
			if strings.TrimSpace(arg) != "" {
				body = fmt.Sprintf("⚠️ 未找到实例 <code>%s</code>，请从下方选择。\n\n", tgapi.Escape(arg)) + body
			}
			if stale {
				badArg := strings.TrimSpace(arg)
				msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					b, k := f.card(bgCtx, 0, true)
					if badArg != "" {
						b = fmt.Sprintf("⚠️ 未找到实例 <code>%s</code>，请从下方选择。\n\n", tgapi.Escape(badArg)) + b
					}
					return b, k
				}
			}
		}
		isSingletonPanel = true
	case (cmd == "start" || cmd == "menu") && m.Chat.IsPrivate():
		_ = f.root.tg.SendPersistentKeyboard(ctx, m.Chat.ID, m.MessageThreadID,
			"已载入快捷菜单：下方可直达实例总览、实例管理、全局账号与硬件监控。",
			[][]string{{menuHome, menuGrab}, {menuAccounts, menuHardware}})
		if cmd == "menu" {
			return true
		}
		var stale bool
		body, kb, stale = f.cardInstant(0)
		if stale {
			msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.card(bgCtx, 0, true)
			}
		}
		isSingletonPanel = true
	case cmd == "accounts" && strings.TrimSpace(arg) != "":
		body, kb = f.searchAccounts(ctx, arg)
		isSingletonPanel = true
	case cmd == "accounts" || text == menuAccounts || text == "💳 账号配额":
		var stale bool
		body, kb, stale = f.accountsCardInstant(0, "all")
		if stale {
			msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.accountsCard(bgCtx, 0, true)
			}
		}
		isSingletonPanel = true
	case text == menuHome || text == "🏠 主控面板":
		if target := f.selected(uid); target != nil {
			target.handleMessage(ctx, m)
			return true
		}
		var stale bool
		body, kb, stale = f.cardInstant(0)
		if stale {
			msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.card(bgCtx, 0, true)
			}
		}
		isSingletonPanel = true
	case text == menuHardware || text == "📊 硬件状态":
		if target := f.selected(uid); target != nil {
			target.handleMessage(ctx, m)
			return true
		}
		var stale bool
		body, kb, stale = f.cardInstant(0)
		if stale {
			msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.card(bgCtx, 0, true)
			}
		}
		isSingletonPanel = true
	case cmd == "instances" || cmd == "instance" || cmd == "start" || cmd == "menu" ||
		text == menuGrab || text == "🗂 实例列表" || text == "🚀 双号抢卡" || text == "🚀 多账号抢卡":
		var stale bool
		body, kb, stale = f.cardInstant(0)
		if stale {
			msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.card(bgCtx, 0, true)
			}
		}
		isSingletonPanel = true
	default:
		if target := f.selected(uid); target != nil {
			target.handleMessage(ctx, m)
			return true
		}
		var stale bool
		body, kb, stale = f.cardInstant(0)
		if stale {
			msgSWR = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return f.card(bgCtx, 0, true)
			}
		}
		isSingletonPanel = true
	}
	if isSingletonPanel {
		sent, _ := f.root.sendSingletonPanel(ctx, m.Chat.ID, m.MessageThreadID, body, kb)
		if sent != nil && msgSWR != nil {
			seq := f.root.nextCardSeq(m.Chat.ID, sent.MessageID)
			f.root.scheduleSWRUpdate(ctx, m.Chat.ID, sent.MessageID, seq, body, kb, msgSWR)
		}
	} else {
		if msg, err := f.root.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          m.Chat.ID,
			MessageThreadID: m.MessageThreadID,
			Text:            body,
			ReplyMarkup:     kb,
		}); err == nil && msg != nil {
			f.root.panels.noteLatest(m.Chat.ID, m.MessageThreadID, msg.MessageID)
		}
	}
	return true
}

func (f *Fleet) handleNoteCommand(arg string) (string, *tgapi.InlineKeyboardMarkup) {
	fields := strings.Fields(strings.TrimSpace(arg))
	if len(fields) < 2 {
		return "用法: <code>/note 账号别名 备注内容</code>\n例如: <code>/note acc1 主力美区Pro</code>\n清空备注: <code>/note acc1 -</code>",
			&tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{
				{{Text: "💳 全局账号池", CallbackData: "fleet:accounts", Style: "primary"}},
			}}
	}
	return f.saveAccountNote(fields[0], strings.Join(fields[1:], " "))
}

func (f *Fleet) saveAccountNote(account, note string) (string, *tgapi.InlineKeyboardMarkup) {
	acc, err := f.root.cfg.ResolveAccount(account)
	if err != nil {
		return "未找到这个账号，请先查看账号池或登录。", nil
	}
	if err := config.SetAccountNote(f.root.cfg.RootDir(), acc, note); err != nil {
		return "❌ 保存备注失败: <code>" + tgapi.Escape(err.Error()) + "</code>", nil
	}
	f.invalidateAllSnapshots()
	msg := fmt.Sprintf("✅ 已更新账号 <code>%s</code> 的备注为 <b>%s</b>。", tgapi.Escape(acc), tgapi.Escape(note))
	if strings.TrimSpace(note) == "" || strings.TrimSpace(note) == "-" {
		msg = fmt.Sprintf("✅ 已清除账号 <code>%s</code> 的自定义备注。", tgapi.Escape(acc))
	}
	return msg, &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{
		{
			{Text: "🔍 查看账号详情", CallbackData: config.AccountCallback("fleet:acc:", acc), Style: "primary"},
			{Text: "💳 全局账号池", CallbackData: "fleet:accounts"},
		},
	}}
}

func (f *Fleet) panel(ctx context.Context, name string) (string, *tgapi.InlineKeyboardMarkup) {
	b := f.get(name)
	if b == nil {
		return f.card(ctx, 0, false)
	}
	probeCtx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()
	snap := b.mgr.CollectSnapshotCached(probeCtx, false)
	if snap.Hardware == nil {
		b.mgr.PrefetchHardwareAsync(ctx)
	}
	body, kb := RenderHomeCardForInstance(snap, b.state.Snapshot(), name)
	return b.tg.ScopeText(body), b.tg.ScopeMarkup(kb)
}

func (b *Bot) HasFleet() bool { return b.fleet != nil }

func (b *Bot) BroadcastDirectory(ctx context.Context) {
	body, kb := b.fleet.card(ctx, 0, false)
	b.Broadcast(ctx, body, kb)
}

// WarmupCaches primes the shared account pool, per-instance snapshots, and active hardware cache asynchronously.
func (b *Bot) WarmupCaches(ctx context.Context) {
	if b == nil || b.fleet == nil {
		return
	}
	warmCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	f := b.fleet
	var wg sync.WaitGroup
	if f.root != nil && f.root.mgr != nil {
		waitPool := f.root.mgr.StartAccountPoolProbe(warmCtx, false)
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = waitPool(warmCtx)
		}()
	}
	for _, name := range f.list() {
		inst := f.get(name)
		if inst == nil || inst.mgr == nil {
			continue
		}
		wg.Add(1)
		go func(m *colab.Manager) {
			defer wg.Done()
			snap := m.CollectSnapshotCached(warmCtx, false)
			if snap.HealthOK || snap.ModelsOK {
				m.PrefetchHardwareAsync(ctx)
			}
		}(inst.mgr)
	}
	wg.Wait()
}
