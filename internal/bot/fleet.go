package bot

import (
	"context"
	"encoding/json"
	"fmt"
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
	mu         sync.RWMutex
	ctx        context.Context
	root       *Bot
	bots       map[string]*Bot
	cancels    map[string]context.CancelFunc
	selections map[int64]string
	setupMu    sync.Mutex
	setups     map[cardActor]instanceSetup
}

// EnableFleet adopts the existing workdir and restores separately stored instances.
func (b *Bot) EnableFleet(ctx context.Context) error {
	f := &Fleet{ctx: ctx, root: b, bots: map[string]*Bot{}, cancels: map[string]context.CancelFunc{}, selections: map[int64]string{}, setups: make(map[cardActor]instanceSetup)}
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
	}
	return nil
}

func (f *Fleet) attach(name string, cfg *config.Config, st *config.BotState) *Bot {
	child := New(cfg, st, f.root.tg.Scoped(name), colab.NewManager(cfg, st))
	child.inputs = f.root.inputs
	child.updateSettings = func(update func(*config.BotStateData)) error {
		f.mu.RLock()
		defer f.mu.RUnlock()
		if f.bots[name] != child {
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
	child.mgr.SetTaskEventHook(func(event, _ string) {
		if event == "KEEPALIVE_DUE" {
			s.RequestKeepalive()
		}
	})
	go s.Run(sCtx)
}

func (f *Fleet) checkAvailable(i config.Instance, cfg *config.Config) error {
	for name, target := range f.bots {
		if name == i.Name || strings.EqualFold(target.cfg.BoundAccount, i.Account) {
			return fmt.Errorf("名称或账号已绑定实例 %s", name)
		}
		a, b := target.cfg.EffectiveDeployment(), cfg.EffectiveDeployment()
		if strings.EqualFold(strings.TrimSuffix(a.PublicURL, "/"), strings.TrimSuffix(b.PublicURL, "/")) || ((a.TunnelMode == "ssh" || a.TunnelMode == "both") && (b.TunnelMode == "ssh" || b.TunnelMode == "both") && target.cfg.SSHRemotePort() == cfg.SSHRemotePort()) {
			return fmt.Errorf("入口已由实例 %s 使用", name)
		}
	}
	return nil
}

func (f *Fleet) add(args []string) error {
	if len(args) != 4 {
		return fmt.Errorf("用法：/instance add 名称 账号 模型预设 入口")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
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
	if err = f.checkAvailable(i, cfg); err != nil {
		return err
	}
	cfg, st, err := f.root.cfg.SaveInstance(i, args[2])
	if err != nil {
		return err
	}
	f.scheduleLocked(i.Name, f.attach(i.Name, cfg, st))
	return nil
}

func (f *Fleet) remove(name string) error {
	name = strings.TrimSpace(name)
	if name == "" || name == "main" {
		return fmt.Errorf("主实例 main 不可移除")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	child, ok := f.bots[name]
	if !ok || child == nil {
		return fmt.Errorf("未找到实例 %s", name)
	}
	if child.mgr != nil && child.mgr.TaskState().Running {
		return fmt.Errorf("实例 %s 有任务正在运行，请先取消或等待完成", name)
	}
	if cancel := f.cancels[name]; cancel != nil {
		cancel()
		delete(f.cancels, name)
	}
	delete(f.bots, name)
	for uid, sel := range f.selections {
		if sel == name {
			delete(f.selections, uid)
		}
	}
	if f.root != nil && f.root.cfg != nil {
		if err := os.RemoveAll(filepath.Join(f.root.cfg.WorkDir, "instances", name)); err != nil {
			return err
		}
	}
	return nil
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

func (f *Fleet) get(name string) *Bot {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.bots[name]
}

func (f *Fleet) invalidateAllSnapshots() {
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

func (b *Bot) DrainInstances(ctx context.Context) error {
	var wg sync.WaitGroup
	names := b.InstanceNames()
	errs := make(chan error, len(names))
	for _, n := range names {
		inst := b.fleet.get(n)
		if inst == nil || inst.mgr == nil {
			continue
		}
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
	return <-errs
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

func (f *Fleet) gatherAccountEntries(ctx context.Context, forceRefresh bool) []GlobalAccountEntry {
	probeTimeout := 8 * time.Second
	if forceRefresh {
		probeTimeout = 15 * time.Second
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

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

	var probed []colab.AccountUsage
	if f.root != nil && f.root.mgr != nil {
		snap := f.root.mgr.CollectSnapshotCached(probeCtx, forceRefresh)
		probed = snap.Accounts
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

func (f *Fleet) now() time.Time {
	if f != nil && f.root != nil && f.root.cfg != nil && f.root.cfg.Location != nil {
		return time.Now().In(f.root.cfg.Location)
	}
	return time.Now().UTC()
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

	if f.root != nil && f.root.mgr != nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			poolAccounts = f.root.mgr.CollectSnapshotCached(probeCtx, forceRefresh).Accounts
		}()
	}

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
			wg.Add(1)
			go func(pos int, mgr *colab.Manager) {
				defer wg.Done()
				items[pos].Snap = mgr.CollectSnapshotCached(probeCtx, forceRefresh)
				items[pos].HasSnap = true
			}(idx, inst.mgr)
		}
	}
	wg.Wait()

	botMode := "polling"
	if f.root != nil && f.root.cfg != nil && f.root.cfg.TGMode != "" {
		botMode = f.root.cfg.TGMode
	}
	return RenderFleetCard(items, poolAccounts, page, botMode, f.now())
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
		data := cq.Data
		if strings.HasPrefix(data, "i:") {
			name, action, ok := strings.Cut(data[2:], ":")
			target := f.get(name)
			if ok && target != nil {
				copy := *cq
				copy.Data = action
				if strings.HasPrefix(action, "acc:login:") {
					f.root.handleCallback(ctx, &copy)
				} else {
					target.handleCallback(ctx, &copy)
				}
				return true
			}
		}

		for _, prefix := range []string{"fleet:acc:", "fleet:check:", "fleet:bind:", "fleet:note:", "fleet:clear_note:"} {
			if !strings.HasPrefix(data, prefix+"~") {
				continue
			}
			resolved := false
			for _, acc := range f.root.cfg.EffectiveDeployment().KeepalivePeers {
				if config.AccountCallback(prefix, acc) == data {
					data = prefix + acc
					resolved = true
					break
				}
			}
			if !resolved {
				_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "账号已变更，请刷新列表", false)
				return true
			}
		}

		var body string
		var kb *tgapi.InlineKeyboardMarkup
		toast := ""
		switch {
		case strings.HasPrefix(data, "fleet:use:"):
			name := strings.TrimPrefix(data, "fleet:use:")
			if f.selectInstance(cq.From.ID, name) {
				body, kb = f.panel(ctx, name)
				toast = "已切换至实例 " + name
			} else {
				body, kb = f.card(ctx, 0, false)
			}
		case data == "fleet:refresh":
			body, kb = f.card(ctx, 0, true)
			toast = "已刷新实例状态"
		case data == "fleet:accounts":
			body, kb = f.accountsCard(ctx, 0, false)
		case data == "fleet:accounts:refresh":
			body, kb = f.accountsCard(ctx, 0, true)
			toast = "已刷新账号配额"
		case strings.HasPrefix(data, "page:pool:") || strings.HasPrefix(data, "refresh:pool:"):
			parts := strings.Split(data, ":")
			if len(parts) != 4 {
				return true
			}
			page, _ := strconv.Atoi(parts[3])
			body, kb = renderAccountPool(f.gatherAccountEntries(ctx, parts[0] == "refresh"), page, parts[2], f.now())
		case strings.HasPrefix(data, "fleet:check:"):
			body, kb = f.accountDetailCard(ctx, strings.TrimPrefix(data, "fleet:check:"), true)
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
			body, kb = f.accountsCard(ctx, page, false)
		case strings.HasPrefix(data, "fleet:acc:"):
			acc := strings.TrimPrefix(data, "fleet:acc:")
			body, kb = f.accountDetailCard(ctx, acc, false)
		case data == "fleet:add_account":
			body, kb = f.addAccountCard(ctx)
		case data == "fleet:add" || strings.HasPrefix(data, "page:add_instance:"):
			page, _ := strconv.Atoi(strings.TrimPrefix(data, "page:add_instance:"))
			body, kb = f.addGuideCard(ctx, page)
		case strings.HasPrefix(data, "page:instances:"):
			page, _ := strconv.Atoi(strings.TrimPrefix(data, "page:instances:"))
			body, kb = f.card(ctx, page, false)
		case data == "act:cancel_login" || strings.HasPrefix(data, "cancel:login:") || strings.HasPrefix(data, "acc:login:"):
			return false
		default:
			body, kb = f.card(ctx, 0, false)
		}
		_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, toast, false)
		_ = f.root.tg.EditMessageText(ctx, tgapi.EditMessageTextReq{
			ChatID:      cq.Message.Chat.ID,
			MessageID:   cq.Message.MessageID,
			Text:        body,
			ReplyMarkup: kb,
		})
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
	if cmd == "login" {
		return false
	}
	f.root.loginMu.Lock()
	_, pending := f.root.pendingLogin[uid]
	f.root.loginMu.Unlock()
	isMenuShortcut := text == menuHome || text == "🏠 主控面板" ||
		text == menuGrab || text == "🗂 实例列表" || text == "🚀 双号抢卡" || text == "🚀 多账号抢卡" ||
		text == menuAccounts || text == "💳 账号配额" ||
		text == menuHardware || text == "📊 硬件状态"
	if pending && !isMenuShortcut && (cmd == "cancel" || (cmd == "" && m.Text != "" && m.Chat.ID == uid)) {
		return false
	}

	var body string
	var kb *tgapi.InlineKeyboardMarkup
	switch {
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
			body = "✅ 已创建实例。\n\n" + body
		}
	case cmd == "instance" && arg == "add":
		body, kb = f.addGuideCard(ctx, 0)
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
			body, kb = f.panel(ctx, arg)
		} else {
			body, kb = f.card(ctx, 0, false)
		}
	case (cmd == "start" || cmd == "menu") && m.Chat.IsPrivate():
		_ = f.root.tg.SendPersistentKeyboard(ctx, m.Chat.ID, m.MessageThreadID,
			"已载入快捷菜单：下方可直达实例总览、实例管理、全局账号与硬件监控。",
			[][]string{{menuHome, menuGrab}, {menuAccounts, menuHardware}})
		body, kb = f.card(ctx, 0, false)
	case cmd == "accounts" && strings.TrimSpace(arg) != "":
		body, kb = f.searchAccounts(ctx, arg)
	case cmd == "accounts" || text == menuAccounts || text == "💳 账号配额":
		body, kb = f.accountsCard(ctx, 0, false)
	case text == menuHome || text == "🏠 主控面板":
		if target := f.selected(uid); target != nil {
			target.handleMessage(ctx, m)
			return true
		}
		body, kb = f.card(ctx, 0, false)
	case text == menuHardware || text == "📊 硬件状态":
		if target := f.selected(uid); target != nil {
			target.handleMessage(ctx, m)
			return true
		}
		body, kb = f.card(ctx, 0, false)
	case cmd == "instances" || cmd == "instance" || cmd == "start" || cmd == "menu" ||
		text == menuGrab || text == "🗂 实例列表" || text == "🚀 双号抢卡" || text == "🚀 多账号抢卡":
		body, kb = f.card(ctx, 0, false)
	default:
		if target := f.selected(uid); target != nil {
			target.handleMessage(ctx, m)
			return true
		}
		body, kb = f.card(ctx, 0, false)
	}
	_, _ = f.root.tg.SendMessage(ctx, tgapi.SendMessageReq{
		ChatID:          m.Chat.ID,
		MessageThreadID: m.MessageThreadID,
		Text:            body,
		ReplyMarkup:     kb,
	})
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
	probeCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	snap := b.mgr.CollectSnapshotCached(probeCtx, false)
	body, kb := RenderHomeCard(snap, b.state.Snapshot())
	return b.tg.ScopeText(body), b.tg.ScopeMarkup(kb)
}

func (b *Bot) HasFleet() bool { return b.fleet != nil }

func (b *Bot) BroadcastDirectory(ctx context.Context) {
	body, kb := b.fleet.card(ctx, 0, false)
	b.Broadcast(ctx, body, kb)
}
