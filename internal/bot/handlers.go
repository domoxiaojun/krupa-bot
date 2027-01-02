package bot

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

var (
	reHHMM       = regexp.MustCompile(`^([01][0-9]|2[0-3]):([0-5][0-9])$`)
	reParenEmail = regexp.MustCompile(`\(([^\s()]+@[^\s()]+)\)`)
)

type pendingLogin struct {
	busy      bool
	account   string
	expiresAt time.Time
}

type cardMsgKey struct {
	chat int64
	msg  int
}

const maxTrackedCards = 4096

type cardTracker struct {
	mu      sync.Mutex
	nextSeq uint64
	seq     map[cardMsgKey]uint64
	order   []cardMsgKey
}

type panelSlot struct {
	chatID   int64
	threadID int64
}

type panelRegistry struct {
	mu     sync.Mutex
	active map[panelSlot]int
	latest map[panelSlot]int
}

func newPanelRegistry() *panelRegistry {
	return &panelRegistry{
		active: make(map[panelSlot]int),
		latest: make(map[panelSlot]int),
	}
}

func (p *panelRegistry) noteLatest(chatID, threadID int64, msgID int) {
	if p == nil || msgID <= 0 {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	slot := panelSlot{chatID: chatID, threadID: threadID}
	if msgID > p.latest[slot] {
		p.latest[slot] = msgID
	}
}

func (p *panelRegistry) isBuried(chatID, threadID int64, msgID int) bool {
	if p == nil || msgID <= 0 {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.latest[panelSlot{chatID: chatID, threadID: threadID}] > msgID
}

// replaceActive registers newMsgID as the sole active navigation panel for (chatID, threadID)
// using monotonic MessageID ordering, returning the older message ID to delete (or 0 if none).
func (p *panelRegistry) replaceActive(chatID, threadID int64, newMsgID int) int {
	if p == nil || newMsgID <= 0 {
		return 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	slot := panelSlot{chatID: chatID, threadID: threadID}
	if newMsgID > p.latest[slot] {
		p.latest[slot] = newMsgID
	}
	oldID := p.active[slot]
	if oldID == 0 {
		p.active[slot] = newMsgID
		return 0
	}
	if newMsgID > oldID {
		p.active[slot] = newMsgID
		return oldID
	}
	if newMsgID < oldID {
		return newMsgID
	}
	return 0
}

// Bot handles Telegram long-polling updates, command routing, and card callbacks.
type Bot struct {
	fleet          *Fleet
	instanceName   string
	cfg            *config.Config
	state          *config.BotState
	tg             *tgapi.Client
	mgr            *colab.Manager
	inputs         *cardInputs
	cards          *cardTracker
	panels         *panelRegistry
	updateSem      chan struct{}
	updateRecover  func(any)
	updateFn       func(context.Context, tgapi.Update)
	updateSettings func(func(*config.BotStateData)) error
	bgWG           *sync.WaitGroup
	streamMinGap   time.Duration

	allocationWatchMu sync.Mutex
	allocationWatches map[string]struct{}

	loginMu      sync.Mutex
	pendingLogin map[int64]pendingLogin
	loginAliases map[string]struct{}
	hfLogins     *hfLoginStore

	cancelUIMu  sync.Mutex
	cancelUIFns map[int64]func()

	seenMu    sync.Mutex
	seenOrder []int64
	seenMap   map[int64]struct{}

	broadcastMu        sync.Mutex
	unreachedBroadcast map[int64]string

	keepaliveInFlight atomic.Bool
}

// New creates a Bot handler instance.
func New(cfg *config.Config, state *config.BotState, tg *tgapi.Client, mgr *colab.Manager) *Bot {
	b := &Bot{
		cfg:            cfg,
		state:          state,
		tg:             tg,
		mgr:            mgr,
		pendingLogin:   make(map[int64]pendingLogin),
		loginAliases:   make(map[string]struct{}),
		hfLogins:       newHFLoginStore(),
		cancelUIFns:    make(map[int64]func()),
		seenMap:        make(map[int64]struct{}),
		inputs:         &cardInputs{pending: make(map[cardInputKey]cardInput)},
		cards:          &cardTracker{seq: make(map[cardMsgKey]uint64)},
		panels:         newPanelRegistry(),
		updateSem:      make(chan struct{}, 32),
		updateSettings: state.Update,
		bgWG:           new(sync.WaitGroup),

		allocationWatches: make(map[string]struct{}),
	}
	return b
}

func (b *Bot) goBg(fn func()) {
	if b == nil || fn == nil {
		return
	}
	wg := b.bgWG
	if wg != nil {
		wg.Add(1)
	}
	go func() {
		if wg != nil {
			defer wg.Done()
		}
		fn()
	}()
}

// WaitBackground waits for all tracked asynchronous Bot goroutines to exit or ctx to expire.
func (b *Bot) WaitBackground(ctx context.Context) error {
	if b == nil || b.bgWG == nil {
		return nil
	}
	done := make(chan struct{})
	go func() {
		b.bgWG.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// callbackPeers returns configured keepalive peers plus recently used login aliases
// so hashed >38-char account callbacks resolve before login-accounts.txt is updated.
func (b *Bot) callbackPeers() []string {
	if b == nil || b.cfg == nil {
		return nil
	}
	base := b.cfg.EffectiveDeployment().KeepalivePeers
	b.loginMu.Lock()
	aliases := make([]string, 0, len(b.loginAliases))
	for a := range b.loginAliases {
		aliases = append(aliases, a)
	}
	b.loginMu.Unlock()
	seen := make(map[string]struct{}, len(base)+len(aliases))
	out := make([]string, 0, len(base)+len(aliases))
	for _, a := range append(append([]string(nil), base...), aliases...) {
		key := strings.ToLower(strings.TrimSpace(a))
		if key == "" {
			continue
		}
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, a)
	}
	return out
}

// hasActiveLogin reports whether uid has an unexpired pending OAuth login, purging stale entries.
func (b *Bot) hasActiveLogin(uid int64) bool {
	if b == nil {
		return false
	}
	now := time.Now()
	b.loginMu.Lock()
	for owner, pend := range b.pendingLogin {
		if !pend.busy && !now.Before(pend.expiresAt) {
			delete(b.pendingLogin, owner)
		}
	}
	pend, ok := b.pendingLogin[uid]
	active := ok && (pend.busy || now.Before(pend.expiresAt))
	b.loginMu.Unlock()
	return active || (b.hfLogins != nil && b.hfLogins.hasActive(uid))
}

func (b *Bot) renderHomeCard(snap colab.Snapshot) (string, *tgapi.InlineKeyboardMarkup) {
	return RenderHomeCardForInstance(snap, b.state.Snapshot(), b.instanceName)
}

func (b *Bot) reactAsync(ctx context.Context, chatID int64, msgID int, emoji string) {
	if b == nil || b.tg == nil || msgID <= 0 || emoji == "" {
		return
	}
	baseCtx := b.bgContext(ctx)
	if baseCtx.Err() != nil {
		return
	}
	b.goBg(func() {
		rCtx, cancel := context.WithTimeout(baseCtx, 3*time.Second)
		defer cancel()
		b.tg.SetReaction(rCtx, chatID, msgID, emoji)
	})
}

func (b *Bot) sendSingletonPanel(ctx context.Context, chatID, threadID int64, body string, kb *tgapi.InlineKeyboardMarkup) (*tgapi.Message, error) {
	msg, err := b.tg.SendMessage(ctx, tgapi.SendMessageReq{
		ChatID:          chatID,
		MessageThreadID: threadID,
		Text:            body,
		ReplyMarkup:     kb,
	})
	if err != nil || msg == nil {
		return msg, err
	}
	if delID := b.panels.replaceActive(chatID, threadID, msg.MessageID); delID != 0 {
		b.nextCardSeq(chatID, delID)
		baseCtx := b.bgContext(ctx)
		if baseCtx.Err() == nil {
			cid, mid := chatID, delID
			b.goBg(func() {
				dCtx, cancel := context.WithTimeout(baseCtx, 5*time.Second)
				defer cancel()
				_ = b.tg.DeleteMessage(dCtx, cid, mid)
			})
		}
	}
	return msg, nil
}

func (b *Bot) registerCancelUI(startedAtNano int64, fn func()) {
	if startedAtNano == 0 || fn == nil {
		return
	}
	b.cancelUIMu.Lock()
	defer b.cancelUIMu.Unlock()
	if b.cancelUIFns == nil {
		b.cancelUIFns = make(map[int64]func())
	}
	b.cancelUIFns[startedAtNano] = fn
}

func (b *Bot) unregisterCancelUI(startedAtNano int64) {
	if startedAtNano == 0 {
		return
	}
	b.cancelUIMu.Lock()
	defer b.cancelUIMu.Unlock()
	delete(b.cancelUIFns, startedAtNano)
}

func (b *Bot) triggerCancelUI(startedAtNano int64) {
	if startedAtNano == 0 {
		return
	}
	b.cancelUIMu.Lock()
	fn := b.cancelUIFns[startedAtNano]
	b.cancelUIMu.Unlock()
	if fn != nil {
		fn()
	}
}

// RegisterCommands sets Telegram's slash command menu (best-effort).
func (b *Bot) RegisterCommands(ctx context.Context) {
	cmds := []tgapi.BotCommand{
		{Command: "start", Description: "打开实例控制台"},
		{Command: "menu", Description: "恢复底部快捷按钮"},
		{Command: "panel", Description: "查看当前实例总览"},
		{Command: "gateway", Description: "打开网关用量与密钥控制台"},
		{Command: "hw", Description: "查看 GPU 显存与主机负载"},
		{Command: "status", Description: "查看服务与账号状态"},
		{Command: "instances", Description: "管理所有实例"},
		{Command: "instance", Description: "新建或管理独立实例"},
		{Command: "use", Description: "切换当前控制的实例"},
		{Command: "deploy", Description: "一键抢卡并部署启动"},
		{Command: "race", Description: "多账号竞速抢 G4（先抢到自动停其余）"},
		{Command: "restart", Description: "应用新配置（不断显卡热重启）"},
		{Command: "stop", Description: "停机并释放 G4 停止计费"},
		{Command: "logs", Description: "查看运行与部署日志"},
		{Command: "smoke", Description: "一键接口体检（鉴权与连通）"},
		{Command: "bench", Description: "运行响应速度与工具调用测试"},
		{Command: "accounts", Description: "查看或搜索账号与算力余额"},
		{Command: "login", Description: "登录或续签 Google 账号 (/login acc1)"},
		{Command: "hf", Description: "配置 HuggingFace 授权 (LTX-2.5)"},
		{Command: "note", Description: "给账号加备注 (/note acc1 主力)"},
		{Command: "settings", Description: "打开当前实例设置"},
		{Command: "schedule", Description: "配置防断连保活与定时开关机"},
		{Command: "cancel", Description: "取消进行中的部署或登录"},
	}
	if err := b.tg.SetMyCommands(ctx, cmds); err != nil {
		log.Printf("[bot] setMyCommands note: %v", err)
	}
	if err := b.tg.SetCommandsMenu(ctx); err != nil {
		log.Printf("[bot] setChatMenuButton: %v", err)
	}
}

func isPermanentTelegramDeliveryErr(err error) bool {
	if err == nil {
		return false
	}
	low := strings.ToLower(err.Error())
	for _, pat := range []string{
		"chat not found",
		"bot was blocked by the user",
		"user is deactivated",
		"bot can't initiate conversation",
	} {
		if strings.Contains(low, pat) {
			return true
		}
	}
	return false
}

func (b *Bot) clearBroadcastUnreached(uid int64) {
	if b == nil {
		return
	}
	b.broadcastMu.Lock()
	delete(b.unreachedBroadcast, uid)
	b.broadcastMu.Unlock()
}

// Broadcast sends an HTML notification to all whitelisted users.
func (b *Bot) Broadcast(ctx context.Context, htmlText string, kb *tgapi.InlineKeyboardMarkup) {
	for _, uid := range b.cfg.AllowedUsersSlice {
		_, err := b.tg.SendMessage(tgapi.WithNo429Retry(ctx), tgapi.SendMessageReq{
			ChatID:      uid,
			Text:        htmlText,
			ReplyMarkup: kb,
		})
		if err == nil {
			b.clearBroadcastUnreached(uid)
			continue
		}
		if isPermanentTelegramDeliveryErr(err) {
			b.broadcastMu.Lock()
			if b.unreachedBroadcast == nil {
				b.unreachedBroadcast = make(map[int64]string)
			}
			errStr := err.Error()
			firstTime := b.unreachedBroadcast[uid] != errStr
			b.unreachedBroadcast[uid] = errStr
			b.broadcastMu.Unlock()
			if firstTime {
				log.Printf("[bot] broadcast to %d skipped (suppressed until user interacts): %v", uid, err)
			}
			continue
		}
		log.Printf("[bot] broadcast to %d failed: %v", uid, err)
	}
}

// RunPolling runs the getUpdates long-polling loop until ctx is canceled.
func (b *Bot) RunPolling(ctx context.Context) {
	var offset int64
	for {
		if ctx.Err() != nil {
			return
		}
		updates, err := b.tg.GetUpdates(ctx, offset, 30)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			log.Printf("[bot] getUpdates error: %v", err)
			select {
			case <-ctx.Done():
				return
			case <-time.After(3 * time.Second):
			}
			continue
		}
		for _, upd := range updates {
			if upd.UpdateID >= offset {
				offset = upd.UpdateID + 1
			}
			b.dispatchUpdate(ctx, upd)
		}
	}
}

func (b *Bot) dispatchUpdate(ctx context.Context, upd tgapi.Update) {
	if b.updateSem != nil {
		select {
		case b.updateSem <- struct{}{}:
		case <-ctx.Done():
			return
		}
	}
	u := upd
	b.goBg(func() {
		if b.updateSem != nil {
			defer func() { <-b.updateSem }()
		}
		defer func() {
			if r := recover(); r != nil {
				log.Printf("[bot] recovered panic in handleUpdate: %v\n%s", r, debug.Stack())
				if b.updateRecover != nil {
					b.updateRecover(r)
				}
			}
		}()
		if b.updateFn != nil {
			b.updateFn(ctx, u)
			return
		}
		b.handleUpdate(ctx, u)
	})
}

func (b *Bot) IsAllowed(userID int64) bool {
	if len(b.cfg.AllowedUsers) == 0 {
		return false
	}
	return b.cfg.AllowedUsers[userID]
}

func (b *Bot) markUpdateSeen(id int64) bool {
	if id == 0 {
		return false
	}
	b.seenMu.Lock()
	defer b.seenMu.Unlock()
	if b.seenMap == nil {
		b.seenMap = make(map[int64]struct{})
	}
	if _, ok := b.seenMap[id]; ok {
		return true
	}
	const maxSeen = 256
	if len(b.seenOrder) >= maxSeen {
		oldest := b.seenOrder[0]
		b.seenOrder = b.seenOrder[1:]
		delete(b.seenMap, oldest)
	}
	b.seenOrder = append(b.seenOrder, id)
	b.seenMap[id] = struct{}{}
	return false
}

// WebhookHandler receives Telegram Bot API webhook pushes on the shared HTTP port,
// enforcing POST method, constant-time secret header verification, body cap, and update_id dedup.
func (b *Bot) WebhookHandler(parentCtx context.Context, secretToken string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method != http.MethodPost {
			w.WriteHeader(http.StatusMethodNotAllowed)
			_, _ = w.Write([]byte(`{"ok":false,"error":"method not allowed"}`))
			return
		}
		if strings.TrimSpace(secretToken) == "" {
			log.Printf("[audit] webhook secret token not configured; rejecting request (fail-closed)")
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"ok":false,"error":"webhook secret not configured"}`))
			return
		}
		got := r.Header.Get("X-Telegram-Bot-Api-Secret-Token")
		if subtle.ConstantTimeCompare([]byte(got), []byte(secretToken)) != 1 {
			log.Printf("[audit] rejected webhook request: invalid secret token")
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"ok":false,"error":"unauthorized"}`))
			return
		}

		r.Body = http.MaxBytesReader(w, r.Body, 2<<20)
		var upd tgapi.Update
		if err := json.NewDecoder(r.Body).Decode(&upd); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"ok":false,"error":"invalid update json"}`))
			return
		}
		if b.markUpdateSeen(upd.UpdateID) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true,"duplicate":true}`))
			return
		}
		b.dispatchUpdate(parentCtx, upd)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})
}

func (b *Bot) handleUpdate(ctx context.Context, upd tgapi.Update) {
	if upd.Message != nil && b.handleCardReply(ctx, upd.Message) {
		return
	}
	if b.fleet != nil && b.fleet.route(ctx, upd) {
		return
	}
	if upd.StoppedMessageGeneration != nil {
		chatID := upd.StoppedMessageGeneration.ResolvedChatID()
		sender := chatID
		if upd.StoppedMessageGeneration.From != nil {
			sender = upd.StoppedMessageGeneration.From.ID
		}
		if b.IsAllowed(sender) {
			if b.tg.StopDraft(chatID, upd.StoppedMessageGeneration.DraftID) {
				log.Printf("[bot] stopped draft %d in chat %d via stopped_message_generation",
					upd.StoppedMessageGeneration.DraftID, chatID)
			}
		}
		return
	}

	if upd.CallbackQuery != nil {
		b.handleCallback(ctx, upd.CallbackQuery)
		return
	}

	if upd.Message != nil && upd.Message.From != nil {
		b.handleMessage(ctx, upd.Message)
	}
}

func (b *Bot) handleMessage(ctx context.Context, msg *tgapi.Message) {
	uid := msg.From.ID
	if !b.IsAllowed(uid) {
		log.Printf("[audit] rejected unauthorized message from user=%d chat=%d", uid, msg.Chat.ID)
		return
	}
	b.clearBroadcastUnreached(uid)

	text := strings.TrimSpace(msg.Text)
	if text == "" {
		return
	}

	if msg.Chat.IsPrivate() {
		switch text {
		case menuHome, "🏠 主控面板":
			text = "/panel"
		case menuHardware, "📊 硬件状态":
			text = "/hw"
		case menuAccounts, "💳 账号配额":
			text = "/accounts"
		case menuGrab, "🚀 双号抢卡":
			text = "/instances"
		}
	}

	// Check pending HF token reply in private chat unless user invokes another slash command.
	if !strings.HasPrefix(text, "/") && msg.Chat.ID == uid && b.hfLogins.acquire(uid) {
		b.submitHFToken(ctx, msg, text)
		return
	}

	// Check pending OAuth code reply unless user invokes another slash command.
	if !strings.HasPrefix(text, "/") && msg.Chat.ID == uid {
		b.loginMu.Lock()
		pend, ok := b.pendingLogin[uid]
		if ok && !pend.busy && time.Now().After(pend.expiresAt) {
			delete(b.pendingLogin, uid)
			ok = false
		}
		if ok && !pend.busy {
			pend.busy = true
			b.pendingLogin[uid] = pend
		} else {
			ok = false
		}
		b.loginMu.Unlock()
		if ok {
			// Immediately remove the user's plaintext Google OAuth code from private chat history.
			_ = b.tg.DeleteMessage(ctx, msg.Chat.ID, msg.MessageID)
			defer b.releaseLogin(uid, pend)
			out, err := b.mgr.CompleteOAuthLogin(ctx, pend.account, text)
			if err == nil {
				if saveErr := b.cfg.RegisterAccount(pend.account); saveErr != nil {
					_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: uid, Text: "账号授权成功，但保存账号池失败。请检查工作目录写入权限后重新登录。"})
					return
				}
				if b.fleet != nil {
					b.fleet.invalidateAllSnapshots()
				} else if b.mgr != nil {
					b.mgr.InvalidateSnapshotCache()
				}
				email := lookupMetaEmail(config.ReadColabAccountMeta(), pend.account, out)
				okMsg := fmt.Sprintf("✅ 账号 <b>%s</b> 已完成登录授权（点击下方账号池刷新后将自动同步 Google 邮箱）。", tgapi.Escape(pend.account))
				if email != "" {
					okMsg = fmt.Sprintf("✅ 账号 <b>%s</b>（已自动识别邮箱 <code>%s</code>）已完成登录授权，可在新增或管理实例时使用。",
						tgapi.Escape(pend.account), tgapi.Escape(email))
				}
				kbRows := [][]tgapi.InlineKeyboardButton{
					{
						{Text: "💳 全局账号池", CallbackData: "fleet:accounts", Style: "primary"},
						{Text: "➕ 新建实例", CallbackData: "fleet:add", Style: "success"},
					},
					{
						{Text: "🗂 实例管理", CallbackData: "fleet:list"},
					},
				}
				_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
					ChatID:      msg.Chat.ID,
					Text:        okMsg,
					ReplyMarkup: &tgapi.InlineKeyboardMarkup{InlineKeyboard: kbRows},
				})
			} else {
				_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
					ChatID: msg.Chat.ID,
					Text: fmt.Sprintf("❌ <b>账号 <code>%s</code> 授权失败</b>\n<blockquote expandable>%s</blockquote>",
						tgapi.Escape(pend.account), tgapi.Escape(tgapi.TaskFailure(strings.Split(out, "\n"), err))),
					ReplyMarkup: &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
						{Text: "🔄 重试登录 " + pend.account, CallbackData: config.AccountCallback("acc:login:", pend.account), Style: "primary"},
						{Text: "💳 全局账号池", CallbackData: "fleet:accounts"},
					}}},
				})
			}
			return
		}
	}

	cmd, arg := parseCommand(text)
	b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "⚡")

	switch cmd {
	case "cancel":
		b.loginMu.Lock()
		pending, hasLogin := b.pendingLogin[uid]
		if hasLogin && !pending.busy {
			delete(b.pendingLogin, uid)
		}
		b.loginMu.Unlock()
		if hasLogin && pending.busy {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "正在处理本次授权，请稍候。"})
			return
		}
		if hasLogin && time.Now().Before(pending.expiresAt) {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, MessageThreadID: msg.MessageThreadID, Text: "已取消本次账号登录。"})
			return
		}
		if hfCancelled, hfBusy := b.hfLogins.cancel(uid); hfBusy {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "正在校验 HuggingFace Token，请稍候。"})
			return
		} else if hfCancelled {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, MessageThreadID: msg.MessageThreadID, Text: "已取消本次 HuggingFace 登录。"})
			return
		}
		tsBefore := b.mgr.TaskState()
		if name, ok, keptG4 := b.mgr.CancelTaskAuto(); ok {
			if !tsBefore.StartedAt.IsZero() {
				b.triggerCancelUI(tsBefore.StartedAt.UnixNano())
			}
			b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")
			if keptG4 {
				_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
					ChatID: msg.Chat.ID,
					Text: fmt.Sprintf("⏹ 已向任务 <code>%s</code> 发送终止信号。\n⚠️ <b>已保留已抢占的 G4 会话（未释放，正在计费）</b>，如需停机释放请点击下方按钮。",
						tgapi.Escape(name)),
					ReplyMarkup: &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
						{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
						{Text: "🏠 主控面板", CallbackData: "tab:home"},
					}}},
				})
			} else {
				_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
					ChatID: msg.Chat.ID,
					Text:   fmt.Sprintf("🛑 已向任务 <code>%s</code> 发送终止信号。", tgapi.Escape(name)),
				})
			}
		} else {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
				ChatID: msg.Chat.ID,
				Text:   "当前没有待取消的登录或后台任务。",
			})
		}

	case "start", "menu":
		if msg.Chat.IsPrivate() {
			err := b.tg.SendPersistentKeyboard(ctx, msg.Chat.ID, msg.MessageThreadID,
				"已载入快捷菜单：下方可直达实例总览、实例管理、全局账号与硬件监控。",
				[][]string{{menuHome, menuGrab}, {menuAccounts, menuHardware}})
			if err != nil {
				log.Printf("[bot] send persistent menu: %v", err)
			} else if cmd == "menu" {
				return
			}
		}
		fallthrough
	case "panel", "status", "instances":
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		body, kb := b.renderHomeCard(snap)
		if !hasCache {
			body += "\n<i>⏳ 正在同步在线状态…</i>"
		}
		sent, _ := b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)
		b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")
		if sent != nil && (!hasCache || stale) {
			seq := b.nextCardSeq(msg.Chat.ID, sent.MessageID)
			b.scheduleSWRUpdate(ctx, msg.Chat.ID, sent.MessageID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				fresh := b.mgr.CollectSnapshot(bgCtx)
				if fresh.Hardware == nil {
					b.mgr.PrefetchHardwareAsync(bgCtx)
				}
				return b.renderHomeCard(fresh)
			})
		}

	case "gateway":
		panelURL := ""
		if b.cfg != nil {
			panelURL = b.cfg.ResolvedPanelURL()
		}
		if panelURL == "" {
			_, _ = b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID,
				"<b>📊 网关用量与密钥控制台</b>\n\n未检测到公网 HTTPS 地址，无法以 Telegram Mini App 打开。\n请在 <code>.env</code> 中配置 <code>PANEL_URL=https://你的域名/panel/</code> 或启用 HTTPS <code>TG_WEBHOOK_URL</code>。", nil)
			return
		}
		kb := &tgapi.InlineKeyboardMarkup{
			InlineKeyboard: [][]tgapi.InlineKeyboardButton{
				{{Text: "📊 打开网关控制台 (Mini App)", WebApp: &tgapi.WebAppInfo{URL: panelURL}, Style: "primary"}},
				{{Text: "🌐 浏览器打开", URL: panelURL}},
			},
		}
		_, _ = b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID,
			"<b>📊 网关用量与密钥控制台</b>\n\n点击下方按钮在 Telegram 内免密打开（支持查看全部实例模型调用统计、创建/管理虚拟 API Key 及查看单 Key 用量明细）。\n也可直接在浏览器访问：<code>"+tgapi.Escape(panelURL)+"</code>", kb)
		b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")

	case "hw":
		_, missing, hwStale := b.mgr.HardwareCacheStatus()
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		if !missing {
			snap := b.mgr.QuickSnapshot()
			body, kb = RenderHardwareCard(snap, b.state.Snapshot())
		} else {
			body, kb = RenderHardwareLoadingCard(b.state.Snapshot())
		}
		sent, _ := b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)
		b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")
		if sent != nil && (missing || hwStale) {
			seq := b.nextCardSeq(msg.Chat.ID, sent.MessageID)
			b.scheduleSWRUpdate(ctx, msg.Chat.ID, sent.MessageID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				fresh := b.mgr.CollectHardwareSnapshot(bgCtx, true)
				return RenderHardwareCard(fresh, b.state.Snapshot())
			})
		}

	case "choosegrab", "accounts":
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		if !hasCache && len(snap.Accounts) == 0 {
			snap.Accounts = b.mgr.LocalAccountsSnapshot()
		}
		body, kb := RenderAccountsCard(snap, b.state.Snapshot())
		if !hasCache {
			body += "\n<i>⏳ 正在同步算力余额与登录状态…</i>"
		}
		sent, _ := b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)
		if sent != nil && (!hasCache || stale) {
			seq := b.nextCardSeq(msg.Chat.ID, sent.MessageID)
			b.scheduleSWRUpdate(ctx, msg.Chat.ID, sent.MessageID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return RenderAccountsCard(b.mgr.CollectSnapshot(bgCtx), b.state.Snapshot())
			})
		}
	case "race":
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          msg.Chat.ID,
			MessageThreadID: msg.MessageThreadID,
			Text:            "⚠️ 多账号竞速需要在多实例（Fleet）模式下且至少配置 2 个空闲实例；发送 /instances 查看实例。",
		})
	case "grab", "deploy":
		if arg != "" && !strings.EqualFold(arg, b.state.Snapshot().ActiveAccount) {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "请用 /use 实例名 选择目标，再发送 /deploy。"})
			return
		}
		if switched, err := b.mgr.EnsureValidModelComfyCombo(); err != nil {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "❌ 自动修正模型/ComfyUI 组合失败: " + tgapi.Escape(err.Error())})
			return
		} else if switched != "" {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "ℹ️ " + tgapi.Escape(switched) + "，开始部署。"})
		}
		b.launchManualGrab(ctx, colab.ManualGrab{Chat: msg.Chat.ID, Thread: msg.MessageThreadID}, msg.Chat.IsPrivate())
	case "restart":
		if switched, err := b.mgr.EnsureValidModelComfyCombo(); err != nil {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "❌ 自动修正模型/ComfyUI 组合失败: " + tgapi.Escape(err.Error())})
			return
		} else if switched != "" {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "ℹ️ " + tgapi.Escape(switched) + "，开始热重启。"})
		}
		b.launchStreamTask(ctx, msg.Chat.ID, msg.MessageThreadID, msg.Chat.IsPrivate(), "热重启 Basalt", "ctl_g4.sh", []string{"restart-basalt", b.state.Snapshot().ActiveAccount, b.state.Snapshot().SessionName})

	case "stop":
		body, kb := RenderStopConfirmCard(b.state.Snapshot())
		_, _ = b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)

	case "logs":
		target := strings.TrimSpace(arg)
		if target == "" {
			target = "basalt"
		}
		if isKnownLogTarget(target) && target != "task" && !b.mgr.HasCachedLogs(target, 50) {
			pbody, pkb := b.logsLoadingCard(target, 50, false)
			sent, _ := b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, pbody, pkb)
			b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")
			if sent != nil {
				seq := b.nextCardSeq(msg.Chat.ID, sent.MessageID)
				b.scheduleSWRUpdate(ctx, msg.Chat.ID, sent.MessageID, seq, pbody, pkb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					nb, nkb, _, _ := b.logsCardInfo(bgCtx, target, 50, false, true)
					return nb, nkb
				})
			}
			return
		}
		body, kb, stale, remote := b.logsCardInfo(ctx, target, 50, false, false)
		sent, _ := b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)
		b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")
		if sent != nil {
			seq := b.nextCardSeq(msg.Chat.ID, sent.MessageID)
			if target == "task" && b.mgr.HasActiveTask() {
				b.watchTaskCard(ctx, msg.Chat.ID, sent.MessageID, seq, 50, false)
			}
			if stale && remote {
				b.scheduleSWRUpdate(ctx, msg.Chat.ID, sent.MessageID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					nb, nkb, _, _ := b.logsCardInfo(bgCtx, target, 50, false, true)
					return nb, nkb
				})
			}
		}

	case "smoke":
		b.launchStreamTask(ctx, msg.Chat.ID, msg.MessageThreadID, msg.Chat.IsPrivate(), "端到端安全冒烟", "ctl_g4.sh", []string{"smoke"})

	case "bench":
		benchArgs, err := b.buildQuickBenchArgs()
		if err != nil {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "❌ " + tgapi.Escape(err.Error()) + "，无法执行压测。"})
			return
		}
		b.launchStreamTask(ctx, msg.Chat.ID, msg.MessageThreadID, msg.Chat.IsPrivate(), "Agent 快速基准测试", "bench_agent.py", benchArgs)

	case "login":
		acc := strings.TrimSpace(arg)
		if acc == "" {
			acc = b.state.Snapshot().ActiveAccount
		}
		b.startLoginFlow(ctx, msg.Chat.ID, msg.MessageThreadID, uid, acc)

	case "note":
		fields := strings.Fields(strings.TrimSpace(arg))
		if len(fields) == 0 {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
				ChatID: msg.Chat.ID,
				Text:   "用法: <code>/note 账号别名 备注内容</code>（清空写 <code>/note 账号别名 -</code>）",
			})
			return
		}
		acc := fields[0]
		note := ""
		if len(fields) > 1 {
			note = strings.Join(fields[1:], " ")
		}
		if err := config.SetAccountNote(b.cfg.RootDir(), acc, note); err != nil {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: msg.Chat.ID, Text: "❌ 保存备注失败: " + tgapi.Escape(err.Error())})
			return
		}
		if b.mgr != nil {
			b.mgr.InvalidateSnapshotCache()
		}
		b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID: msg.Chat.ID,
			Text:   fmt.Sprintf("✅ 已更新 <code>%s</code> 的备注。", tgapi.Escape(acc)),
			ReplyMarkup: &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{
				{{Text: "💳 查看账号", CallbackData: "tab:accounts", Style: "primary"}},
			}},
		})

	case "hf":
		b.handleHFCommand(ctx, msg, arg)

	case "settings":
		body, kb := renderSettingsCard(b.state.Snapshot())
		_, _ = b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)

	case "schedule":
		fields := strings.Fields(arg)
		if len(fields) == 0 {
			snap := b.mgr.QuickSnapshot()
			body, kb := RenderScheduleCard(snap, b.state.Snapshot(), b.cfg.TZ)
			_, _ = b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)
			return
		}
		if len(fields) != 2 || !reHHMM.MatchString(fields[0]) || !reHHMM.MatchString(fields[1]) || fields[0] == fields[1] {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
				ChatID: msg.Chat.ID,
				Text:   "用法: <code>/schedule 08:50 02:00</code> (24小时制 HH:MM，启动与关机时间不能相同)",
			})
			return
		}
		if err := b.saveDuty(dutyHours{fields[0], fields[1]}, nil, true); err != nil {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
				ChatID: msg.Chat.ID,
				Text:   "❌ 保存定时值班配置失败: " + tgapi.Escape(err.Error()),
			})
			return
		}
		b.reactAsync(ctx, msg.Chat.ID, msg.MessageID, "✅")
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          msg.Chat.ID,
			MessageThreadID: msg.MessageThreadID,
			Text: fmt.Sprintf("⏰ 已开启定时值班 (%s) · 抢卡账号 %s\n<code>%s</code> 启动 → <code>%s</code> 关机",
				tgapi.Escape(b.cfg.TZ), tgapi.Code(b.state.Snapshot().ActiveAccount), tgapi.Escape(fields[0]), tgapi.Escape(fields[1])),
		})

	default:
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID: msg.Chat.ID,
			Text:   "未识别命令，发送 /panel 打开交互控制台卡片。",
		})
	}
}

func (b *Bot) logsCard(ctx context.Context, target string, lines int, expanded bool) (string, *tgapi.InlineKeyboardMarkup) {
	body, kb, _, _ := b.logsCardInfo(ctx, target, lines, expanded, false)
	return body, kb
}

func (b *Bot) logsCardInfo(ctx context.Context, target string, lines int, expanded bool, force bool) (string, *tgapi.InlineKeyboardMarkup, bool, bool) {
	loc := b.cfg.Location
	if loc == nil {
		loc = time.UTC
	}
	if target == "task" {
		task := b.mgr.TaskState()
		taskLines, logPath := b.mgr.TaskLogLines(lines)
		var rawLines []string
		if task.Name == "" && len(taskLines) == 0 {
			rawLines = append(rawLines, "当前暂无运行中或最近完成的抢占/部署任务。")
		} else {
			statusLine := "状态: "
			if task.Running {
				statusLine += fmt.Sprintf("运行中 (%s) · 当前阶段: %s", formatElapsed(time.Since(task.StartedAt)), allocationStage(task))
			} else if task.LastErr != "" {
				if task.LastErr == context.Canceled.Error() {
					statusLine += "已取消"
				} else {
					reason := task.LastErr
					if d := tgapi.TaskFailure(taskLines, errors.New(task.LastErr)); d != "" {
						reason = d
					}
					statusLine += fmt.Sprintf("已失败 (%s)", reason)
				}
			} else if task.Name == "" {
				statusLine += "已归档（最近一次任务日志）"
			} else {
				statusLine += fmt.Sprintf("已完成 (%s)", task.FinishedAt.In(loc).Format("15:04:05"))
			}
			nameLine := "任务: " + task.Name
			if task.Name == "" {
				nameLine = "任务: 最近一次任务日志（已归档）"
			}
			rawLines = append(rawLines, nameLine, statusLine, "----------------------------------------")
			if len(taskLines) == 0 {
				rawLines = append(rawLines, "(尚无标准输出)")
			} else {
				start := 0
				if len(taskLines) > lines {
					start = len(taskLines) - lines
				}
				rawLines = append(rawLines, taskLines[start:]...)
			}
			if logPath != "" {
				rawLines = append(rawLines, "----------------------------------------", "任务日志文件: "+logPath)
			}
		}
		logText := strings.Join(rawLines, "\n")
		if b.cfg.WorkDir != "" {
			logText = strings.ReplaceAll(logText, b.cfg.WorkDir, "$WORKDIR")
		}
		body, kb := renderLogsView("task", lines, logText, expanded, nil, time.Now().In(loc))
		if task.Running && kb != nil {
			var cancelRow []tgapi.InlineKeyboardButton
			nano := task.StartedAt.UnixNano()
			if isDeployTaskName(task.Name) && task.G4Allocated {
				if task.G4Reused {
					cancelRow = []tgapi.InlineKeyboardButton{{
						Text:         "⏹ 取消部署 (保留原机)",
						CallbackData: fmt.Sprintf("cancel:keep:%d", nano),
						Style:        "danger",
					}}
				} else {
					cancelRow = []tgapi.InlineKeyboardButton{
						{Text: "⏹ 取消部署 (保卡)", CallbackData: fmt.Sprintf("cancel:keep:%d", nano)},
						{Text: "🛑 取消并释放 G4", CallbackData: fmt.Sprintf("cancel:release:%d", nano), Style: "danger"},
					}
				}
			} else {
				cancelText := "⏹ 取消当前任务 (" + task.Name + ")"
				if isDeployTaskName(task.Name) {
					cancelText = "⏹ 取消排队"
				}
				cancelRow = []tgapi.InlineKeyboardButton{{
					Text:         cancelText,
					CallbackData: fmt.Sprintf("cancel:task:%d", nano),
					Style:        "danger",
				}}
			}
			kb.InlineKeyboard = append([][]tgapi.InlineKeyboardButton{cancelRow}, kb.InlineKeyboard...)
		}
		return body, kb, false, false
	}
	for _, src := range logSources {
		if src.id == target {
			var (
				logText string
				err     error
				stale   bool
			)
			if force {
				logText, err = b.mgr.FetchLogsForce(ctx, target, lines)
			} else {
				logText, _, stale, err = b.mgr.FetchLogsSWR(ctx, target, lines)
			}
			if errors.Is(err, colab.ErrNoActiveSession) {
				body, kb := renderNoSessionLogsView(target, lines, expanded, b.state.Snapshot(), time.Now().In(loc))
				return body, kb, false, true
			}
			if b.cfg.WorkDir != "" {
				logText = strings.ReplaceAll(logText, b.cfg.WorkDir, "$WORKDIR")
			}
			body, kb := renderLogsView(target, lines, logText, expanded, err, time.Now().In(loc))
			return body, kb, stale, true
		}
	}
	return "请选择日志来源。", appendNav([][]tgapi.InlineKeyboardButton{{{Text: "查看日志", CallbackData: "tab:logs:basalt:50"}}}), false, false
}

func isKnownLogTarget(target string) bool {
	if target == "task" {
		return true
	}
	for _, src := range logSources {
		if src.id == target {
			return true
		}
	}
	return false
}

func (b *Bot) logsLoadingCard(target string, lines int, expanded bool) (string, *tgapi.InlineKeyboardMarkup) {
	loc := b.cfg.Location
	if loc == nil {
		loc = time.UTC
	}
	return renderLogsView(target, lines, "正在读取远端日志，请稍候…", expanded, nil, time.Now().In(loc))
}

func parseLogsRefreshCallback(data string) (string, int, bool, bool) {
	parts := strings.Split(strings.TrimPrefix(data, "logs:refresh:"), ":")
	if len(parts) < 2 || parts[0] == "" {
		return "", 0, false, false
	}
	n, err := strconv.Atoi(parts[1])
	if err != nil || n <= 0 {
		return "", 0, false, false
	}
	expanded := len(parts) > 2 && parts[2] == "raw"
	return parts[0], min(n, 300), expanded, true
}

func (b *Bot) buildQuickBenchArgs() ([]string, error) {
	eff := b.cfg.EffectiveDeployment()
	_, _, _, _, alias := b.mgr.ModelDeployment()
	if eff.BasaltKey == "" {
		return nil, errors.New("BASALT_KEY 未配置")
	}
	baseURL := eff.PublicURL
	if (eff.TunnelMode == "both" || eff.TunnelMode == "ssh") && eff.SSHTunnelURL != "" {
		baseURL = eff.SSHTunnelURL
	}
	baseURL = strings.TrimRight(baseURL, "/") + "/v1"
	return []string{
		"--base-url", baseURL,
		"--model", alias,
		"--tag", "tg-quick",
		"--quick",
		"--temperature", "1.0",
		"--top-p", "0.95",
		"--seed", "42",
		"--extra-body", `{"top_k":20,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":true}}`,
		"-o", filepath.Join(b.cfg.WorkDir, "logs", "bench_quick.json"),
	}, nil
}

func resolveAccountCallback(data string, peers []string, prefixes ...string) (resolved string, matched, ok bool) {
	for _, prefix := range prefixes {
		if !strings.HasPrefix(data, prefix+"~") {
			continue
		}
		for _, acc := range peers {
			if config.AccountCallback(prefix, acc) == data {
				return prefix + acc, true, true
			}
		}
		return data, true, false
	}
	return data, false, true
}

func (b *Bot) nextCardSeq(chatID int64, msgID int) uint64 {
	if b == nil || b.cards == nil || msgID <= 0 {
		return 0
	}
	b.cards.mu.Lock()
	defer b.cards.mu.Unlock()
	if b.cards.seq == nil {
		b.cards.seq = make(map[cardMsgKey]uint64)
	}
	k := cardMsgKey{chat: chatID, msg: msgID}
	if _, exists := b.cards.seq[k]; !exists {
		if len(b.cards.order) >= maxTrackedCards {
			oldest := b.cards.order[0]
			b.cards.order = b.cards.order[1:]
			delete(b.cards.seq, oldest)
		}
		b.cards.order = append(b.cards.order, k)
	}
	b.cards.nextSeq++
	b.cards.seq[k] = b.cards.nextSeq
	return b.cards.nextSeq
}

func (b *Bot) isCardSeqCurrent(chatID int64, msgID int, seq uint64) bool {
	if seq == 0 || b == nil || b.cards == nil {
		return false
	}
	b.cards.mu.Lock()
	defer b.cards.mu.Unlock()
	return b.cards.seq[cardMsgKey{chat: chatID, msg: msgID}] == seq
}

func cardFingerprint(body string, kb *tgapi.InlineKeyboardMarkup) string {
	if kb == nil {
		return body
	}
	raw, _ := json.Marshal(kb)
	return body + "\x00" + string(raw)
}

func (b *Bot) bgContext(parent context.Context) context.Context {
	if b != nil && b.fleet != nil && b.fleet.ctx != nil {
		return b.fleet.ctx
	}
	return parent
}

func sleepWithContext(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func isTG429(err error) bool {
	var apiErr *tgapi.APIError
	return errors.As(err, &apiErr) && apiErr.Code == 429
}

func (b *Bot) ackAndEditCard(ctx context.Context, cq *tgapi.CallbackQuery, alreadyAnswered bool, toast, body string, kb *tgapi.InlineKeyboardMarkup) {
	chatID := cq.Message.Chat.ID
	msgID := cq.Message.MessageID
	threadID := cq.Message.MessageThreadID
	editCtx, editCancel := context.WithTimeout(tgapi.WithNo429Retry(ctx), 10*time.Second)
	defer editCancel()
	if alreadyAnswered {
		if editErr := b.tg.EditMessageText(editCtx, tgapi.EditMessageTextReq{
			ChatID:      chatID,
			MessageID:   msgID,
			Text:        body,
			ReplyMarkup: kb,
		}); editErr != nil {
			if isTG429(editErr) {
				_, _ = b.sendSingletonPanel(editCtx, chatID, threadID, body, kb)
			} else if !strings.Contains(editErr.Error(), "message is not modified") {
				log.Printf("[bot] editCard failed chat=%d msg=%d: %v", chatID, msgID, editErr)
			}
		}
		return
	}
	var wg sync.WaitGroup
	var editErr error
	wg.Add(2)
	go func() {
		defer wg.Done()
		_ = b.tg.AnswerCallbackQuery(tgapi.WithNo429Retry(ctx), cq.ID, toast, false)
	}()
	go func() {
		defer wg.Done()
		editErr = b.tg.EditMessageText(editCtx, tgapi.EditMessageTextReq{
			ChatID:      chatID,
			MessageID:   msgID,
			Text:        body,
			ReplyMarkup: kb,
		})
	}()
	wg.Wait()
	if editErr != nil {
		if isTG429(editErr) {
			_, _ = b.sendSingletonPanel(editCtx, chatID, threadID, body, kb)
		} else if !strings.Contains(editErr.Error(), "message is not modified") {
			log.Printf("[bot] editCard failed chat=%d msg=%d: %v", chatID, msgID, editErr)
		}
	}
}

func allocationStage(task colab.TaskStatus) string {
	stage := tgapi.Timeline(task.RecentLines)
	if task.AllocBackend == "" || task.G4Allocated {
		return stage
	}
	label := map[string]string{"public": "公开 API", "tunnel": "兼容接口"}[task.AllocBackend]
	status := map[string]string{
		"SAME_NBH": "核对原请求和会话列表", "OPERATION_WAIT": "正在等待 Google 分配结果",
		"OPERATION_PENDING": "原操作尚未完成", "SUBMITTED": "正在提交申请",
		"RUNTIME_LOOKUP": "核对原运行时", "NO_ASSIGNMENT_OBSERVED": "未发现实例，原因未确认",
		"NO_RUNTIMES": "Google 暂无 G4 容量", "REGISTRATION_PENDING": "等待绑定已分配的实例",
		"RATE_LIMIT_EXCEEDED": "请求限流", "PROBE_FAILED": "查询未成功",
	}[task.AllocResult]
	if status == "" {
		status = task.AllocResult
	}
	if strings.Contains(stage, "累计申请") {
		stage = strings.Replace(stage, "累计申请", "累计轮次", 1)
	}
	history := ""
	if task.AllocHistory != "" {
		history = " · 24h 成功/提交 " + task.AllocHistory
	}
	return fmt.Sprintf("%s · 创建请求 %d 次%s\n%s\n%s", label, task.AllocPosts, history, status, stage)
}

func allocationWaitCardText(instance string, task colab.TaskStatus) string {
	start := task.AllocSince
	if start.IsZero() {
		start = task.StartedAt
	}
	end := task.FinishedAt
	if end.IsZero() {
		end = time.Now()
	}
	elapsed := formatCoarseElapsed(end.Sub(start))
	title := "🟠 抢占仍在进行 · G4 暂未分配"
	stage := allocationStage(task)
	switch {
	case !task.Running:
		title = "✅ 部署已完成"
		stage = ""
		if task.LastErr == context.Canceled.Error() {
			title = "⏹ 任务已取消"
		} else if task.LastErr != "" {
			title = "⚪ 任务已结束"
			stage = tgapi.TaskFailure(task.RecentLines, errors.New(task.LastErr))
		}
	case task.G4Allocated:
		title = "🟢 已获得 G4 · 正在部署"
	}
	return fmt.Sprintf("<b>%s · %s</b>\n⏱ 耗时 %s\n%s", tgapi.Escape(instance), title, elapsed, tgapi.Escape(stage))
}

// watchAllocationWaitCard turns the one-hour reminder into a live, single-message card.
// It starts only once per instance and exits when the allocation task finishes.
func (b *Bot) watchAllocationWaitCard(ctx context.Context, instance string) {
	if b == nil || b.mgr == nil || b.tg == nil {
		return
	}
	b.allocationWatchMu.Lock()
	if _, exists := b.allocationWatches[instance]; exists {
		b.allocationWatchMu.Unlock()
		return
	}
	initial := b.mgr.TaskState()
	b.allocationWatches[instance] = struct{}{}
	b.allocationWatchMu.Unlock()

	baseCtx := b.bgContext(ctx)
	b.goBg(func() {
		defer func() {
			b.allocationWatchMu.Lock()
			delete(b.allocationWatches, instance)
			b.allocationWatchMu.Unlock()
		}()
		keyboard := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
			{Text: "📜 查看实时任务日志", CallbackData: "act:live_task_logs"},
		}}}
		updaters := make([]*tgapi.StreamUpdater, 0, len(b.cfg.AllowedUsersSlice))
		for _, uid := range b.cfg.AllowedUsersSlice {
			updater := tgapi.NewStreamUpdater(b.tg, uid, 0, false)
			if err := updater.Start(baseCtx, allocationWaitCardText(instance, initial), keyboard); err == nil {
				updaters = append(updaters, updater)
			}
		}
		if len(updaters) == 0 {
			return
		}
		ticker := time.NewTicker(5 * time.Second)
		defer ticker.Stop()
		for {
			task := b.mgr.TaskState()
			if !task.StartedAt.Equal(initial.StartedAt) {
				task = initial
				task.Running = false
				task.LastErr = "原任务已结束，已有其他任务"
			}
			text := allocationWaitCardText(instance, task)
			for _, updater := range updaters {
				updater.Push(baseCtx, text, keyboard)
			}
			if !task.Running {
				for _, updater := range updaters {
					_ = updater.Finalize(baseCtx, text, keyboard)
				}
				return
			}
			select {
			case <-baseCtx.Done():
				return
			case <-ticker.C:
			}
		}
	})
}

// watchTaskCard keeps an opened task-log card live until the heavy task exits.
// The persisted task log and ring tail are the same source used by the manual refresh.
func (b *Bot) watchTaskCard(ctx context.Context, chatID int64, msgID int, seq uint64, lines int, expanded bool) {
	if b == nil || b.mgr == nil || msgID <= 0 || seq == 0 {
		return
	}
	base := b.bgContext(ctx)
	initial := b.mgr.TaskState()
	// Use the existing navigation sequence as the watch generation. Reopening
	// a different window or switching summary/raw replaces the old generation.
	b.goBg(func() {
		last := ""
		for sleepWithContext(base, 3*time.Second) && b.isCardSeqCurrent(chatID, msgID, seq) {
			ts := b.mgr.TaskState()
			if !ts.StartedAt.Equal(initial.StartedAt) {
				return
			}
			fp := fmt.Sprintf("%t/%d/%s/%s", ts.Running, int(time.Since(ts.StartedAt)/time.Minute), ts.LastErr, strings.Join(ts.RecentLines, "\n"))
			if last == fp || b.tg.ChatCooldownRemaining(chatID) > 0 {
				continue
			}
			body, kb := b.logsCard(base, "task", lines, expanded)
			if !b.isCardSeqCurrent(chatID, msgID, seq) || !b.mgr.TaskState().StartedAt.Equal(ts.StartedAt) {
				return
			}
			editCtx, cancel := context.WithTimeout(tgapi.WithNo429Retry(base), 8*time.Second)
			err := b.tg.EditMessageText(editCtx, tgapi.EditMessageTextReq{ChatID: chatID, MessageID: msgID, Text: body, ReplyMarkup: kb})
			cancel()
			if isPermanentTelegramDeliveryErr(err) || (err != nil && strings.Contains(err.Error(), "message to edit not found")) {
				return
			}
			if err == nil {
				last = fp
			}
			if !ts.Running && !isTG429(err) {
				return
			}
		}
	})
}
func (b *Bot) scheduleSWRUpdate(
	ctx context.Context,
	chatID int64,
	msgID int,
	seq uint64,
	oldBody string,
	oldKB *tgapi.InlineKeyboardMarkup,
	fetchFn func(context.Context) (string, *tgapi.InlineKeyboardMarkup),
) {
	if seq == 0 {
		return
	}
	baseCtx := b.bgContext(ctx)
	if baseCtx.Err() != nil {
		return
	}
	oldFP := cardFingerprint(oldBody, oldKB)
	b.goBg(func() {
		bgCtx, cancel := context.WithTimeout(baseCtx, 40*time.Second)
		defer cancel()
		newBody, newKB := fetchFn(bgCtx)
		if bgCtx.Err() != nil || newBody == "" || !b.isCardSeqCurrent(chatID, msgID, seq) {
			return
		}
		if cardFingerprint(newBody, newKB) == oldFP {
			return
		}
		editCtx, editCancel := context.WithTimeout(tgapi.WithNo429Retry(bgCtx), 10*time.Second)
		defer editCancel()
		_ = b.tg.EditMessageText(editCtx, tgapi.EditMessageTextReq{
			ChatID:      chatID,
			MessageID:   msgID,
			Text:        newBody,
			ReplyMarkup: newKB,
		})
	})
}

func (b *Bot) handleCallback(ctx context.Context, cq *tgapi.CallbackQuery) {
	if !b.IsAllowed(cq.From.ID) {
		log.Printf("[audit] rejected unauthorized callback from user=%d", cq.From.ID)
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "未授权用户", true)
		return
	}
	b.clearBroadcastUnreached(cq.From.ID)
	if cq.Message == nil {
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "", false)
		return
	}

	chatID := cq.Message.Chat.ID
	msgID := cq.Message.MessageID
	seq := b.nextCardSeq(chatID, msgID)
	data, matched, ok := resolveAccountCallback(cq.Data, b.callbackPeers(), "acc:login:", "fleet:acc:")
	if matched && !ok {
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "账号已变更，请刷新面板", false)
		return
	}

	answered := false
	ackEarly := func(toast string) {
		if !answered {
			answered = true
			_ = b.tg.AnswerCallbackQuery(tgapi.WithNo429Retry(ctx), cq.ID, toast, false)
		}
	}
	editCard := func(toast, body string, kb *tgapi.InlineKeyboardMarkup) {
		b.ackAndEditCard(ctx, cq, answered, toast, body, kb)
	}

	switch {
	case data == "noop":
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "", false)

	case strings.HasPrefix(data, "hf:"):
		b.handleHFCallback(ctx, cq, data)

	case data == "tab:home":
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		body, kb := b.renderHomeCard(snap)
		if !hasCache {
			body += "\n<i>⏳ 正在同步在线状态…</i>"
		}
		if hasCache && snap.Hardware == nil {
			b.mgr.PrefetchHardwareAsync(b.bgContext(ctx))
		}
		var swrFetch func(context.Context) (string, *tgapi.InlineKeyboardMarkup)
		if !hasCache || stale {
			swrFetch = func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				fresh := b.mgr.CollectSnapshot(bgCtx)
				if fresh.Hardware == nil {
					b.mgr.PrefetchHardwareAsync(bgCtx)
				}
				return b.renderHomeCard(fresh)
			}
		}
		editCard("", body, kb)
		if swrFetch != nil {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, swrFetch)
		}

	case data == "refresh:home":
		ackEarly("正在刷新状态...")
		snap, hasCache, _ := b.mgr.CachedSnapshotStatus()
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		if hasCache {
			body, kb = b.renderHomeCard(snap)
			body += "\n<i>🔄 正在同步最新状态…</i>"
		} else {
			body, kb = RenderLoadingCard("🖥 实例总览", "正在同步实例与账号状态…", "refresh:home", "fleet:list", "‹ 实例控制台")
		}
		editCard("", body, kb)
		b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
			fresh := b.mgr.CollectSnapshot(bgCtx)
			if fresh.Hardware == nil {
				b.mgr.PrefetchHardwareAsync(bgCtx)
			}
			return b.renderHomeCard(fresh)
		})

	case strings.HasPrefix(data, "gcp:"):
		b.handleProject(ctx, cq)
	case data == "tab:settings":
		body, kb := renderSettingsCard(b.state.Snapshot())
		editCard("", body, kb)

	case data == "tab:manage":
		snap := b.mgr.QuickSnapshot()
		_, _, _, _, alias := b.mgr.ModelDeployment()
		body, kb := renderManageCard(snap, alias, b.state.Snapshot())
		editCard("", body, kb)

	case data == "tab:hw":
		_, missing, hwStale := b.mgr.HardwareCacheStatus()
		if !missing {
			snap := b.mgr.QuickSnapshot()
			body, kb := RenderHardwareCard(snap, b.state.Snapshot())
			editCard("", body, kb)
			if hwStale {
				b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
					fresh := b.mgr.CollectHardwareSnapshot(bgCtx, true)
					return RenderHardwareCard(fresh, b.state.Snapshot())
				})
			}
		} else {
			body, kb := RenderHardwareLoadingCard(b.state.Snapshot())
			editCard("正在采集硬件数据...", body, kb)
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				fresh := b.mgr.CollectHardwareSnapshot(bgCtx, true)
				return RenderHardwareCard(fresh, b.state.Snapshot())
			})
		}

	case data == "refresh:hw":
		ackEarly("正在采集最新硬件数据...")
		_, missing, _ := b.mgr.HardwareCacheStatus()
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		if !missing {
			snap := b.mgr.QuickSnapshot()
			body, kb = RenderHardwareCard(snap, b.state.Snapshot())
			body += "\n<i>🔄 正在采集最新数据…</i>"
			editCard("", body, kb)
		} else {
			body, kb = RenderHardwareLoadingCard(b.state.Snapshot())
			editCard("", body, kb)
		}
		b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
			fresh := b.mgr.CollectHardwareSnapshot(bgCtx, true)
			return RenderHardwareCard(fresh, b.state.Snapshot())
		})

	case strings.HasPrefix(data, "page:accounts:"):
		page, _ := strconv.Atoi(strings.TrimPrefix(data, "page:accounts:"))
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		if hasCache {
			body, kb = renderAccountsPage(snap, b.state.Snapshot(), page)
		} else {
			body, kb = RenderLoadingCard("💳 本实例账号", "正在读取账号状态与算力余额…", "refresh:accounts", "tab:home", "‹ 实例总览")
		}
		editCard("", body, kb)
		if !hasCache || stale {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return renderAccountsPage(b.mgr.CollectSnapshot(bgCtx), b.state.Snapshot(), page)
			})
		}

	case data == "tab:accounts":
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		if !hasCache && len(snap.Accounts) == 0 {
			snap.Accounts = b.mgr.LocalAccountsSnapshot()
		}
		body, kb := RenderAccountsCard(snap, b.state.Snapshot())
		if !hasCache {
			body += "\n<i>⏳ 正在同步算力余额与登录状态…</i>"
		}
		editCard("", body, kb)
		if !hasCache || stale {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return RenderAccountsCard(b.mgr.CollectSnapshot(bgCtx), b.state.Snapshot())
			})
		}

	case data == "refresh:accounts":
		ackEarly("正在刷新账号余额...")
		snap, hasCache, _ := b.mgr.CachedSnapshotStatus()
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		if hasCache {
			body, kb = RenderAccountsCard(snap, b.state.Snapshot())
			body += "\n<i>🔄 正在刷新配额…</i>"
			editCard("", body, kb)
		} else {
			body, kb = RenderLoadingCard("💳 本实例账号", "正在读取账号状态与算力余额…", "refresh:accounts", "tab:home", "‹ 实例总览")
			editCard("", body, kb)
		}
		b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
			return RenderAccountsCard(b.mgr.CollectSnapshot(bgCtx), b.state.Snapshot())
		})

	case data == "tab:models":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsCard(snap, b.state.Snapshot())
		editCard("已加载模型与方案", body, kb)

	case data == "tab:models:h3" || strings.HasPrefix(data, "h3:"):
		snap := b.mgr.QuickSnapshot()
		toast := "H3 模型精度"
		if data != "tab:models:h3" {
			if _, ok := nextH3Precision(activeH3Precision(snap, b.state.Snapshot()), data); !ok {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "无效的 H3 精度", true)
				return
			}
			if err := b.updateSettings(func(st *config.BotStateData) {
				st.H3Precision, _ = nextH3Precision(activeH3Precision(snap, *st), data)
			}); err != nil {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存精度失败: "+err.Error(), true)
				return
			}
			toast = "H3 精度已保存；仅已选模型在热重启时生效"
		}
		body, kb := RenderH3Card(snap, b.state.Snapshot())
		editCard(toast, body, kb)

	case data == "pin:manage":
		body, kb := RenderModelsCard(b.mgr.QuickSnapshot(), b.state.Snapshot())
		kb.InlineKeyboard[0] = []tgapi.InlineKeyboardButton{{Text: "用当前组合替换", CallbackData: "pin:save"}, {Text: "取消置顶", CallbackData: "pin:clear"}}
		editCard("管理本实例置顶", body, kb)

	case data == "pin:save" || data == "pin:load" || data == "pin:clear":
		snap := b.mgr.QuickSnapshot()
		toast := "已置顶当前组合（仅本实例）"
		var problem string
		if err := b.updateSettings(func(st *config.BotStateData) {
			switch data {
			case "pin:save":
				if hasCustomModelOverride(snap, *st) {
					problem = "请先选一个内置对话模型再置顶"
					return
				}
				st.Pinned = capturePin(snap, *st)
			case "pin:load":
				if !restorePin(st) {
					problem = "没有有效的置顶配置，请重新置顶"
					return
				}
				toast = "置顶配置已恢复，点应用配置后生效"
			case "pin:clear":
				st.Pinned = config.PinnedCombo{}
				toast = "已取消置顶，当前配置不变"
			}
		}); err != nil {
			problem = "保存置顶失败: " + err.Error()
		}
		if problem != "" {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, problem, true)
			return
		}
		body, kb := RenderModelsCard(b.mgr.QuickSnapshot(), b.state.Snapshot())
		editCard(toast, body, kb)

	case data == "tab:models:llm":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsLLMCard(snap, b.state.Snapshot())
		editCard("已加载对话模型与 KV", body, kb)

	case data == "tab:models:comfy":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsComfyCard(snap, b.state.Snapshot())
		editCard("已加载媒体预设与自定义", body, kb)

	case data == "tab:models:image":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsImageCard(snap, b.state.Snapshot())
		editCard("已加载生图模型", body, kb)

	case data == "tab:models:video":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsVideoCard(snap, b.state.Snapshot())
		editCard("已加载视频模型", body, kb)

	case data == "tab:models:rag":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsRAGCard(snap, b.state.Snapshot())
		editCard("已加载 RAG 检索组件", body, kb)

	case data == "tab:models:audio":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsAudioCard(snap, b.state.Snapshot())
		editCard("已加载语音组件 (TTS/STT)", body, kb)

	case data == "act:live_task_logs":
		ackEarly("正在读取任务日志...")
		body, kb := b.logsCard(ctx, "task", 50, false)
		if sent, _ := b.sendSingletonPanel(ctx, chatID, cq.Message.MessageThreadID, body, kb); sent != nil && b.mgr.HasActiveTask() {
			b.watchTaskCard(ctx, chatID, sent.MessageID, b.nextCardSeq(chatID, sent.MessageID), 50, false)
		}
	case strings.HasPrefix(data, "tab:logs:"):
		ackEarly("正在读取日志...")
		parts := strings.Split(data, ":")
		target := "basalt"
		lines := 50
		if len(parts) >= 3 && parts[2] != "" {
			target = parts[2]
		}
		if len(parts) >= 4 {
			if n, err := strconv.Atoi(parts[3]); err == nil && n > 0 {
				lines = n
			}
		}
		expanded := len(parts) > 4 && parts[4] == "raw"
		lines = min(lines, 300)
		if isKnownLogTarget(target) && target != "task" && !b.mgr.HasCachedLogs(target, lines) {
			pbody, pkb := b.logsLoadingCard(target, lines, expanded)
			editCard("", pbody, pkb)
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, pbody, pkb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				nb, nkb, _, _ := b.logsCardInfo(bgCtx, target, lines, expanded, true)
				return nb, nkb
			})
			break
		}
		body, kb, stale, remote := b.logsCardInfo(ctx, target, lines, expanded, false)
		editCard("", body, kb)
		if target == "task" && b.mgr.HasActiveTask() {
			b.watchTaskCard(ctx, chatID, msgID, seq, lines, expanded)
		}
		if stale && remote {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				nb, nkb, _, _ := b.logsCardInfo(bgCtx, target, lines, expanded, true)
				return nb, nkb
			})
		}

	case strings.HasPrefix(data, "logs:refresh:"):
		target, lines, expanded, ok := parseLogsRefreshCallback(data)
		if !ok {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "日志参数无效", true)
			return
		}
		ackEarly("正在刷新日志...")
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		if isKnownLogTarget(target) && target != "task" && !b.mgr.HasCachedLogs(target, lines) {
			body, kb = b.logsLoadingCard(target, lines, expanded)
		} else {
			body, kb, _, _ = b.logsCardInfo(ctx, target, lines, expanded, false)
		}
		editCard("", body, kb)
		if target == "task" && b.mgr.HasActiveTask() {
			b.watchTaskCard(ctx, chatID, msgID, seq, lines, expanded)
		}
		if isKnownLogTarget(target) && target != "task" {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				nb, nkb, _, _ := b.logsCardInfo(bgCtx, target, lines, expanded, true)
				return nb, nkb
			})
		}

	case data == "tab:schedule":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderScheduleCard(snap, b.state.Snapshot(), b.cfg.TZ)
		editCard("已加载值班与保活设置", body, kb)

	case data == "refresh:schedule":
		ackEarly("正在刷新值班与保活...")
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderScheduleCard(snap, b.state.Snapshot(), b.cfg.TZ)
		body += "\n<i>🔄 正在同步最新状态…</i>"
		editCard("", body, kb)
		b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
			return RenderScheduleCard(b.mgr.CollectSnapshot(bgCtx), b.state.Snapshot(), b.cfg.TZ)
		})

	case data == "tab:bench":
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderBenchCard(snap)
		editCard("", body, kb)

	case data == "refresh:bench":
		ackEarly("正在刷新基准状态...")
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderBenchCard(snap)
		body += "\n<i>🔄 正在同步最新状态…</i>"
		editCard("", body, kb)
		b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
			return RenderBenchCard(b.mgr.CollectSnapshot(bgCtx))
		})

	case data == "confirm:stop":
		body, kb := RenderStopConfirmCard(b.state.Snapshot())
		editCard("请确认停机", body, kb)

	case strings.HasPrefix(data, "acc:login:"):
		acc := strings.TrimPrefix(data, "acc:login:")
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "正在生成 OAuth2 链接...", false)
		loginCtx := b.bgContext(ctx)
		if loginCtx.Err() == nil {
			threadID := cq.Message.MessageThreadID
			fromID := cq.From.ID
			b.goBg(func() {
				b.startLoginFlow(loginCtx, chatID, threadID, fromID, acc)
			})
		}

	case strings.HasPrefix(data, "combo:"):
		comboID := strings.TrimPrefix(data, "combo:")
		spec, ok := lookupComboSpec(comboID)
		if !ok {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "未知组合模式", true)
			return
		}
		if err := b.updateSettings(func(st *config.BotStateData) {
			spec.Apply(st)
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存方案失败: "+err.Error(), true)
			return
		}
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsCard(snap, b.state.Snapshot())
		editCard(spec.Toast, body, kb)

	case strings.HasPrefix(data, "model:set:"):
		presetID := strings.TrimPrefix(data, "model:set:")
		if migrated, ok := config.MigrateLegacyPresetID(presetID); ok {
			presetID = migrated
		}
		preset, ok := config.LookupPreset(presetID)
		if !ok {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "未知模型预设", true)
			return
		}
		autoDisabledComfy := false
		if err := b.updateSettings(func(st *config.BotStateData) {
			st.ModelPreset = preset.ID
			st.ModelPresetSelected = true
			if !config.IsMuseGlimmerModel(preset.FileName, preset.HFRepo) && config.IsMXFP8Model(preset.FileName, preset.HFRepo) && (st.ComfyUIEnabled == "1" || (st.ComfyUIEnabled == "" && b.mgr.ComfyUIEnabled())) {
				st.ComfyUIEnabled = "0"
				autoDisabledComfy = true
			}
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存预设失败: "+err.Error(), true)
			return
		}
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsLLMCard(snap, b.state.Snapshot())
		msg := "已切换至 " + preset.Label + "，热重启后生效"
		if autoDisabledComfy {
			msg = "MXFP8 需独享显存，已自动关闭 ComfyUI，热重启后生效"
		}
		editCard(msg, body, kb)

	case strings.HasPrefix(data, "kv:set:"):
		kv, ok := config.NormalizeKVDtype(strings.TrimPrefix(data, "kv:set:"))
		if !ok {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "不支持的 KV 精度（仅支持 int8 / fp16 / nvfp4）", true)
			return
		}
		if err := b.updateSettings(func(st *config.BotStateData) {
			st.KVDtype = kv
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存 KV 精度失败: "+err.Error(), true)
			return
		}
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsLLMCard(snap, b.state.Snapshot())
		editCard("已切换 KV 精度为 "+kv+"，热重启 Basalt 后生效", body, kb)

	case strings.HasPrefix(data, "single_slot:set:"):
		val, ok := config.NormalizeSingleSlotBoost(strings.TrimPrefix(data, "single_slot:set:"))
		if !ok {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "不支持的单槽提速开关值", true)
			return
		}
		if err := b.updateSettings(func(st *config.BotStateData) {
			st.SingleSlotBoost = val
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存单槽提速设置失败: "+err.Error(), true)
			return
		}
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsLLMCard(snap, b.state.Snapshot())
		msg := "已开启单槽极速模式（max-running=1 + 宽验证），热重启 Basalt 后生效"
		if val == "0" {
			msg = "已关闭单槽极速模式（恢复默认多槽并发），热重启 Basalt 后生效"
		}
		editCard(msg, body, kb)

	case strings.HasPrefix(data, "rag:set:"):
		rag, ok := config.NormalizeRAGEnabled(strings.TrimPrefix(data, "rag:set:"))
		if !ok {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "不支持的 RAG 开关值", true)
			return
		}
		if err := b.updateSettings(func(st *config.BotStateData) {
			st.RAGEnabled = rag
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存 RAG 开关失败: "+err.Error(), true)
			return
		}
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsRAGCard(snap, b.state.Snapshot())
		label := "开启"
		if rag == "0" {
			label = "关闭"
		}
		editCard("已切换 RAG 为"+label+"，热重启后生效", body, kb)

	case strings.HasPrefix(data, "audio:set:"):
		val := strings.TrimPrefix(data, "audio:set:")
		var toast string
		if val == "off" || val == "0" {
			if err := b.updateSettings(func(st *config.BotStateData) {
				st.AudioEnabled = "0"
			}); err != nil {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存语音开关失败: "+err.Error(), true)
				return
			}
			toast = "已关闭语音组件 (Qwen3-ASR/TTS)，热重启后生效"
		} else if val == "on" || val == "1" {
			var chosenPacks string
			if err := b.updateSettings(func(st *config.BotStateData) {
				st.AudioEnabled = "1"
				if p, ok := config.NormalizeAudioPacks(st.AudioPacks); ok {
					chosenPacks = p
				} else {
					st.AudioPacks = "standard"
					chosenPacks = "standard"
				}
			}); err != nil {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存语音开关失败: "+err.Error(), true)
				return
			}
			toast = "已开启语音组件 (" + audioPackShortLabel(chosenPacks) + ")，热重启后生效"
		} else {
			packs, ok := config.NormalizeAudioPacks(val)
			if !ok {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "不支持的语音包配置: "+val, true)
				return
			}
			if err := b.updateSettings(func(st *config.BotStateData) {
				st.AudioEnabled = "1"
				st.AudioPacks = packs
			}); err != nil {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存语音包失败: "+err.Error(), true)
				return
			}
			toast = "已开启语音组件 (" + audioPackShortLabel(packs) + ")，热重启后生效"
		}
		snap := b.mgr.QuickSnapshot()
		stAfter := b.state.Snapshot()
		body, kb := RenderModelsAudioCard(snap, stAfter)
		editCard(toast, body, kb)

	case strings.HasPrefix(data, "audio:residency:"):
		val := strings.TrimPrefix(data, "audio:residency:")
		res, ok := config.NormalizeAudioResidency(val)
		if !ok {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "不支持的语音显存策略: "+val, true)
			return
		}
		if err := b.updateSettings(func(st *config.BotStateData) {
			st.AudioResidency = res
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存语音显存策略失败: "+err.Error(), true)
			return
		}
		snap := b.mgr.QuickSnapshot()
		stAfter := b.state.Snapshot()
		toast := "已切换语音显存策略为 " + audioResidencyShortLabel(res) + "，热重启后生效"
		if res == "resident" && activeAudioEnabled(snap, stAfter) {
			if reason := audioResidentBudgetConflict(snap, stAfter, activeAudioPacks(snap, stAfter)); reason != "" {
				toast = "已切换为常驻显存（⚠️ " + reason + "），热重启后生效"
			}
		}
		body, kb := RenderModelsAudioCard(snap, stAfter)
		editCard(toast, body, kb)

	case strings.HasPrefix(data, "comfy:toggle:"),
		strings.HasPrefix(data, "comfy:toggle_img:"),
		strings.HasPrefix(data, "comfy:toggle_vid:"):
		renderView := "comfy"
		pack := ""
		switch {
		case strings.HasPrefix(data, "comfy:toggle_img:"):
			renderView = "image"
			pack = strings.TrimSpace(strings.ToLower(strings.TrimPrefix(data, "comfy:toggle_img:")))
		case strings.HasPrefix(data, "comfy:toggle_vid:"):
			renderView = "video"
			pack = strings.TrimSpace(strings.ToLower(strings.TrimPrefix(data, "comfy:toggle_vid:")))
		default:
			pack = strings.TrimSpace(strings.ToLower(strings.TrimPrefix(data, "comfy:toggle:")))
		}
		if !isComfyPackToken(pack) {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "不支持的 ComfyUI 模型: "+pack, true)
			return
		}
		curPacks := activeComfyUIPacks(b.mgr.QuickSnapshot(), b.state.Snapshot())
		newPacks := toggleComfyPack(curPacks, pack)
		autoSwitchedTarget := ""
		_, _, curRepo, curName, _ := b.mgr.ModelDeployment()
		if err := b.updateSettings(func(st *config.BotStateData) {
			st.ComfyUIEnabled = "1"
			st.ComfyUIPacks = newPacks
			if targetID, targetLabel, needed := config.ResolveComfyModelCorrection(st.ModelPreset, curName, curRepo, newPacks, st.ModelPresetSelected); needed {
				st.ModelPreset = targetID
				st.ModelPresetSelected = true
				autoSwitchedTarget = targetLabel
			}
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存 ComfyUI 自定义组合失败: "+err.Error(), true)
			return
		}
		label := comfyPackShortLabel(newPacks)
		var toast string
		switch {
		case newPacks == "none":
			toast = "已清空全部生图/视频模型（仅空壳，不拉权重），热重启后生效"
		case autoSwitchedTarget != "":
			toast = "已更新自定义组合 (" + label + ") 并自动切至" + autoSwitchedTarget + "，热重启生效"
		default:
			toast = "已更新自定义组合 (" + label + ")，热重启后生效"
		}
		snapNow := b.mgr.QuickSnapshot()
		stNow := b.state.Snapshot()
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		switch renderView {
		case "image":
			body, kb = RenderModelsImageCard(snapNow, stNow)
		case "video":
			body, kb = RenderModelsVideoCard(snapNow, stNow)
		default:
			body, kb = RenderModelsComfyCard(snapNow, stNow)
		}
		editCard(toast, body, kb)

	case data == "comfy:clear:image", data == "comfy:clear:video":
		clearKind := strings.TrimPrefix(data, "comfy:clear:")
		snapBefore := b.mgr.QuickSnapshot()
		stBefore := b.state.Snapshot()
		curTokens := comfyPackTokens(activeComfyUIPacks(snapBefore, stBefore))
		dropSet := map[string]bool{}
		if clearKind == "image" {
			for _, id := range comfyImagePackOrder {
				dropSet[id] = true
			}
		} else {
			for _, id := range comfyVideoPackOrder {
				dropSet[id] = true
			}
		}
		kept := map[string]bool{}
		for _, t := range curTokens {
			if !dropSet[t] {
				kept[t] = true
			}
		}
		newPacks := canonicalComfySelection(kept)
		newEnabled := "1"
		if newPacks == "none" {
			newEnabled = "0"
		}
		if err := b.updateSettings(func(st *config.BotStateData) {
			st.ComfyUIEnabled = newEnabled
			st.ComfyUIPacks = newPacks
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "更新媒体配置失败: "+err.Error(), true)
			return
		}
		snapNow := b.mgr.QuickSnapshot()
		stNow := b.state.Snapshot()
		if clearKind == "image" {
			body, kb := RenderModelsImageCard(snapNow, stNow)
			toast := "已关闭全部生图模型，热重启生效"
			if newEnabled == "0" {
				toast = "已关闭生图并停用 ComfyUI，热重启生效"
			}
			editCard(toast, body, kb)
		} else {
			body, kb := RenderModelsVideoCard(snapNow, stNow)
			toast := "已关闭全部视频模型，热重启生效"
			if newEnabled == "0" {
				toast = "已关闭视频并停用 ComfyUI，热重启生效"
			}
			editCard(toast, body, kb)
		}

	case strings.HasPrefix(data, "comfy:set:"):
		val := strings.TrimPrefix(data, "comfy:set:")
		var toast string
		if val == "off" || val == "0" {
			if err := b.updateSettings(func(st *config.BotStateData) {
				st.ComfyUIEnabled = "0"
			}); err != nil {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存 ComfyUI 开关失败: "+err.Error(), true)
				return
			}
			toast = "已关闭 ComfyUI，热重启后生效"
		} else {
			packs, ok := config.NormalizeComfyUIPacks(val)
			if !ok {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "不支持的 ComfyUI 套餐", true)
				return
			}
			autoSwitchedTarget := ""
			_, _, curRepo, curName, _ := b.mgr.ModelDeployment()
			if err := b.updateSettings(func(st *config.BotStateData) {
				st.ComfyUIEnabled = "1"
				st.ComfyUIPacks = packs
				if targetID, targetLabel, needed := config.ResolveComfyModelCorrection(st.ModelPreset, curName, curRepo, packs, st.ModelPresetSelected); needed {
					st.ModelPreset = targetID
					st.ModelPresetSelected = true
					autoSwitchedTarget = targetLabel
				}
			}); err != nil {
				_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存 ComfyUI 设置失败: "+err.Error(), true)
				return
			}
			if autoSwitchedTarget != "" {
				toast = "已启用 ComfyUI(" + packs + ") 并自动切至" + autoSwitchedTarget + "，热重启生效"
			} else {
				toast = "已启用 ComfyUI(" + packs + ")，热重启后生效"
			}
		}
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderModelsComfyCard(snap, b.state.Snapshot())
		editCard(toast, body, kb)

	case strings.HasPrefix(data, "duty:"), strings.HasPrefix(data, "setting:"):
		b.handleSchedulerSetting(ctx, cq, data, editCard)

	case strings.HasPrefix(data, "sched:toggle:"), strings.HasPrefix(data, "sched:set:"):
		parts := strings.Split(data, ":")
		if len(parts) < 3 || len(parts) > 4 || (parts[2] != "ka" && parts[2] != "regrab" && parts[2] != "duty") ||
			(parts[1] == "set" && (len(parts) != 4 || (parts[3] != "0" && parts[3] != "1"))) || (parts[1] == "toggle" && len(parts) != 3) {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "无效的设置", true)
			return
		}
		if err := b.updateSettings(func(st *config.BotStateData) {
			setting := &st.ScheduleEnabled
			switch parts[2] {
			case "ka":
				setting = &st.KeepaliveEnabled
			case "regrab":
				setting = &st.AutoRegrab
			}
			next := !*setting
			if len(parts) == 4 {
				next = parts[3] == "1"
			}
			if parts[2] == "duty" && *setting != next {
				resetDuty(st)
			}
			*setting = next
		}); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保存设置失败: "+err.Error(), true)
			return
		}
		body, kb := b.schedulerCard(ctx)
		editCard("设置已更新", body, kb)

	case data == "act:unlock_stop":
		if err := b.mgr.RemoveManualStop(); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "解除失败: "+err.Error(), true)
			return
		}
		snap := b.mgr.QuickSnapshot()
		body, kb := RenderScheduleCard(snap, b.state.Snapshot(), b.cfg.TZ)
		editCard("已解除 manual_stop 锁", body, kb)

	case data == "act:keepalive_now":
		if !b.keepaliveInFlight.CompareAndSwap(false, true) {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "保活心跳正在检测中，请稍候", false)
			return
		}
		ackEarly("正在检测防断连保活...")
		baseCtx := b.bgContext(ctx)
		if baseCtx.Err() != nil {
			b.keepaliveInFlight.Store(false)
			return
		}
		snapPre := b.mgr.QuickSnapshot()
		bodyPre, kbPre := RenderScheduleCard(snapPre, b.state.Snapshot(), b.cfg.TZ)
		editCard("", bodyPre+"\n<i>⏳ 正在发送心跳检测…</i>", kbPre)
		b.goBg(func() {
			defer b.keepaliveInFlight.Store(false)
			kaCtx, cancel := context.WithTimeout(baseCtx, 35*time.Second)
			defer cancel()
			res, _, _ := b.mgr.RunKeepaliveOnce(kaCtx)
			if b.isCardSeqCurrent(chatID, msgID, seq) {
				snap := b.mgr.QuickSnapshot()
				body, kb := RenderScheduleCard(snap, b.state.Snapshot(), b.cfg.TZ)
				_ = b.tg.EditMessageText(tgapi.WithNo429Retry(kaCtx), tgapi.EditMessageTextReq{
					ChatID:      chatID,
					MessageID:   msgID,
					Text:        body,
					ReplyMarkup: kb,
				})
			}
			if res.ExitCode == 4 {
				_, _ = b.tg.SendMessage(tgapi.WithNo429Retry(kaCtx), tgapi.SendMessageReq{
					ChatID: chatID,
					Text:   fmt.Sprintf("🔑 <b>账号尚未登录</b> (<code>%s</code>)\n请先完成登录授权，再执行保活心跳。", tgapi.Escape(res.Account)),
					ReplyMarkup: &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
						{Text: "🔑 立即登录 " + res.Account, CallbackData: config.AccountCallback("acc:login:", res.Account), Style: "primary"},
					}}},
				})
			} else if !res.OK && res.ExitCode != 3 {
				diag := tgapi.DiagnoseLogError(res.Error, nil)
				if diag == "" {
					diag = fmt.Sprintf("rc=%d status=%s %s", res.ExitCode, res.Status, res.Error)
				}
				_, _ = b.tg.SendMessage(tgapi.WithNo429Retry(kaCtx), tgapi.SendMessageReq{
					ChatID: chatID,
					Text:   fmt.Sprintf("⚠️ <b>心跳检测未通过</b>\n<blockquote>%s</blockquote>", tgapi.Escape(diag)),
				})
			}
		})

	case data == "act:cancel_login" || strings.HasPrefix(data, "cancel:login:"):
		b.loginMu.Lock()
		pend, ok := b.pendingLogin[cq.From.ID]
		matches := ok && !pend.busy && (pend.expiresAt.UnixNano() == parseLoginID(data) || (data == "act:cancel_login" && cq.Message.Chat.ID == cq.From.ID))
		if matches {
			delete(b.pendingLogin, cq.From.ID)
		}
		b.loginMu.Unlock()
		if !matches {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "授权已结束或正在处理", false)
			return
		}
		accountsCb, homeCb := "tab:accounts", "tab:home"
		if b.fleet != nil {
			accountsCb, homeCb = "fleet:accounts", "fleet:list"
		}
		editCard("已取消登录", "⏹ 已取消本次账号登录。", &tgapi.InlineKeyboardMarkup{
			InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
				{Text: "💳 返回账号管理", CallbackData: accountsCb, Style: "primary"},
				{Text: "🏠 主控面板", CallbackData: homeCb},
			}},
		})

	case strings.HasPrefix(data, "cancel:draft:"),
		strings.HasPrefix(data, "cancel:task:"),
		strings.HasPrefix(data, "cancel:keep:"),
		strings.HasPrefix(data, "cancel:release:"),
		data == "act:cancel":
		var (
			stopped bool
			keptG4  bool
			kind    string
		)
		if k, id, ok := strings.Cut(strings.TrimPrefix(data, "cancel:"), ":"); ok {
			kind = k
			if n, err := strconv.ParseInt(id, 10, 64); err == nil {
				switch kind {
				case "draft":
					stopped = b.tg.StopDraft(chatID, n)
				case "task":
					stopped, keptG4 = b.mgr.CancelTaskStartedAtAuto(n)
					if stopped {
						b.triggerCancelUI(n)
					}
				case "release":
					stopped = b.mgr.CancelTaskStartedAtWithMode(n, true)
					if stopped {
						b.triggerCancelUI(n)
					}
				case "keep":
					stopped = b.mgr.CancelTaskStartedAtWithMode(n, false)
					keptG4 = stopped
					if stopped {
						b.triggerCancelUI(n)
					}
				}
			}
		}
		if kind == "task" {
			originText := ""
			if cq.Message != nil {
				originText = cq.Message.Text
			}
			isHWCard := strings.Contains(originText, "硬件监控")
			isLogCard := strings.Contains(originText, "运行日志")
			isFleetCard := b.fleet != nil && strings.Contains(originText, "实例控制台")
			if stopped {
				cleanNote := "已发送终止信号，正在执行安全清理，完成后将自动更新结果。"
				if keptG4 {
					cleanNote = "已发送终止信号，将保留已抢占的 G4 会话（未释放），完成后将自动更新结果。"
				}
				cancellingBody := "<b>⏳ 正在取消当前任务...</b>\n\n" + tgapi.QuoteBlock(cleanNote)
				cancellingKB := &tgapi.InlineKeyboardMarkup{
					InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
						{Text: "🔄 刷新", CallbackData: "refresh:home"},
						{Text: "📊 硬件", CallbackData: "tab:hw"},
						{Text: "🗂 实例管理", CallbackData: "fleet:list"},
					}},
				}
				editCard("正在停止本次任务...", cancellingBody, cancellingKB)
				baseCtx := b.bgContext(ctx)
				if baseCtx.Err() == nil {
					b.goBg(func() {
						waitCtx, cancel := context.WithTimeout(baseCtx, 4*time.Minute+30*time.Second)
						defer cancel()
						if err := b.mgr.WaitTaskDone(waitCtx); err != nil {
							return
						}
						if !b.isCardSeqCurrent(chatID, msgID, seq) {
							return
						}
						var newBody string
						var newKB *tgapi.InlineKeyboardMarkup
						switch {
						case isFleetCard && b.fleet != nil:
							newBody, newKB = b.fleet.card(waitCtx, 0, false)
						case isHWCard:
							newBody, newKB = RenderHardwareCard(b.mgr.CollectHardwareSnapshot(waitCtx, false), b.state.Snapshot())
						case isLogCard:
							newBody, newKB = b.logsCard(waitCtx, "task", 50, true)
						default:
							newBody, newKB = b.renderHomeCard(b.mgr.CollectSnapshotCached(waitCtx, false))
						}
						if !b.isCardSeqCurrent(chatID, msgID, seq) || newBody == "" {
							return
						}
						editClient := b.tg
						if isFleetCard && b.fleet != nil && b.fleet.root != nil && b.fleet.root.tg != nil {
							editClient = b.fleet.root.tg
						}
						_ = editClient.EditMessageText(waitCtx, tgapi.EditMessageTextReq{
							ChatID:      chatID,
							MessageID:   msgID,
							Text:        newBody,
							ReplyMarkup: newKB,
						})
					})
				}
				return
			}
			// Stale cancel button on an old panel card: refresh that card in place so the stale button disappears.
			var body string
			var kb *tgapi.InlineKeyboardMarkup
			switch {
			case isFleetCard && b.fleet != nil:
				body, kb = b.fleet.card(ctx, 0, false)
			case isHWCard:
				body, kb = RenderHardwareCard(b.mgr.CollectHardwareSnapshot(ctx, false), b.state.Snapshot())
			case isLogCard:
				body, kb = b.logsCard(ctx, "task", 50, true)
			default:
				body, kb = b.renderHomeCard(b.mgr.CollectSnapshotCached(ctx, false))
			}
			if isFleetCard && b.fleet != nil && b.fleet.root != nil && b.fleet.root.tg != nil {
				b.fleet.root.ackAndEditCard(ctx, cq, answered, "该任务已结束，已刷新当前面板", body, kb)
			} else {
				editCard("该任务已结束，已刷新当前面板", body, kb)
			}
			return
		}
		toast := "此按钮已失效，请刷新面板"
		if stopped {
			switch kind {
			case "keep":
				toast = "正在取消部署（保留已分配的 G4），请稍候"
			case "release":
				toast = "正在取消部署并释放新分配的 G4，请稍候"
			default:
				toast = "正在停止本次任务，请稍候"
			}
		}
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, toast, false)

	case data == "act:deploy":
		toast := "正在启动实例部署"
		if switched, err := b.mgr.EnsureValidModelComfyCombo(); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "自动修正模型/ComfyUI 组合失败: "+err.Error(), true)
			return
		} else if switched != "" {
			toast = switched + "，正在启动实例部署"
		}
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, toast, false)
		b.launchManualGrab(ctx, colab.ManualGrab{Chat: chatID, Thread: cq.Message.MessageThreadID}, cq.Message.Chat.IsPrivate())
	case data == "act:attach_ssh":
		if b.cfg.EffectiveDeployment().TunnelMode != "both" {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "该实例未配置双入口", true)
			return
		}
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "正在为运行中的实例接入 SSH", false)
		st := b.state.Snapshot()
		b.launchStreamTask(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), "接入 SSH 副入口", "ctl_g4.sh", []string{"attach-ssh", st.ActiveAccount, st.SessionName})
	case data == "act:restart_basalt":
		toast := "开始热重启服务..."
		if switched, err := b.mgr.EnsureValidModelComfyCombo(); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "自动修正模型/ComfyUI 组合失败: "+err.Error(), true)
			return
		} else if switched != "" {
			toast = switched + "，开始热重启服务..."
		}
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, toast, false)
		st := b.state.Snapshot()
		b.launchStreamTask(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), "热重启服务", "ctl_g4.sh", []string{"restart-basalt", st.ActiveAccount, st.SessionName})

	case data == "act:rebuild_basalt":
		toast := "开始重编 Basalt main..."
		if switched, err := b.mgr.EnsureValidModelComfyCombo(); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "自动修正模型/ComfyUI 组合失败: "+err.Error(), true)
			return
		} else if switched != "" {
			toast = switched + "，开始重编 Basalt main..."
		}
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, toast, false)
		st := b.state.Snapshot()
		b.launchStreamTask(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), "重编 Basalt main", "ctl_g4.sh", []string{"rebuild-basalt", st.ActiveAccount, st.SessionName})

	case data == "act:prune_models":
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "正在扫描并清理闲置权重...", false)
		st := b.state.Snapshot()
		b.launchStreamTask(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), "清理旧权重", "ctl_g4.sh", []string{"prune-models", st.ActiveAccount, st.SessionName})

	case data == "act:stop_confirmed" || strings.HasPrefix(data, "stop:confirm:"):
		st := b.state.Snapshot()
		if data != stopTarget(st) {
			body, kb := RenderStopConfirmCard(st)
			editCard("请重新确认当前账号和会话", body, kb)
			return
		}
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "开始停机释放...", false)
		b.launchStreamTask(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), "停机释放 G4", "stop_g4.sh", []string{st.ActiveAccount, st.SessionName})

	case data == "act:smoke":
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "运行端到端安全冒烟...", false)
		b.launchStreamTask(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), "端到端安全冒烟", "ctl_g4.sh", []string{"smoke"})

	case data == "act:bench_quick":
		benchArgs, err := b.buildQuickBenchArgs()
		if err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, err.Error(), true)
			return
		}
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "启动 Agent 快速基准...", false)
		b.launchStreamTask(ctx, chatID, cq.Message.MessageThreadID, cq.Message.Chat.IsPrivate(), "Agent 快速基准测试", "bench_agent.py", benchArgs)

	case data == "fleet:accounts":
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		if !hasCache && len(snap.Accounts) == 0 {
			snap.Accounts = b.mgr.LocalAccountsSnapshot()
		}
		entries := make([]GlobalAccountEntry, 0, len(snap.Accounts))
		st := b.state.Snapshot()
		for _, a := range snap.Accounts {
			e := GlobalAccountEntry{Usage: a}
			if strings.EqualFold(a.Account, st.ActiveAccount) {
				e.BoundInstance = "main"
				e.SessionName = st.SessionName
			}
			entries = append(entries, e)
		}
		loc := b.cfg.Location
		if loc == nil {
			loc = time.UTC
		}
		body, kb := RenderGlobalAccountsCard(entries, 0, time.Now().In(loc))
		if !hasCache {
			body += "\n<i>⏳ 正在同步算力余额与登录状态…</i>"
		}
		editCard("", body, kb)
		if !hasCache || stale {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				fresh := b.mgr.CollectSnapshot(bgCtx)
				stNow := b.state.Snapshot()
				freshEntries := make([]GlobalAccountEntry, 0, len(fresh.Accounts))
				for _, a := range fresh.Accounts {
					e := GlobalAccountEntry{Usage: a}
					if strings.EqualFold(a.Account, stNow.ActiveAccount) {
						e.BoundInstance = "main"
						e.SessionName = stNow.SessionName
					}
					freshEntries = append(freshEntries, e)
				}
				return RenderGlobalAccountsCard(freshEntries, 0, time.Now().In(loc))
			})
		}

	case strings.HasPrefix(data, "fleet:acc:"):
		acc := strings.TrimPrefix(data, "fleet:acc:")
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		if !hasCache && len(snap.Accounts) == 0 {
			snap.Accounts = b.mgr.LocalAccountsSnapshot()
		}
		st := b.state.Snapshot()
		entry := GlobalAccountEntry{Usage: colab.AccountUsage{Account: acc, AuthState: "unauthenticated", AuthNote: "未登录"}}
		if au, ok := findAccountInSnapshot(snap, acc); ok {
			entry.Usage = au
		}
		if strings.EqualFold(acc, st.ActiveAccount) {
			entry.BoundInstance = "main"
			entry.SessionName = st.SessionName
		}
		loc := b.cfg.Location
		if loc == nil {
			loc = time.UTC
		}
		body, kb := RenderAccountDetailCard(entry, time.Now().In(loc))
		if !hasCache {
			body += "\n<i>⏳ 正在同步算力余额与登录状态…</i>"
		}
		editCard("", body, kb)
		if !hasCache || stale {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				fresh := b.mgr.CollectSnapshot(bgCtx)
				stNow := b.state.Snapshot()
				fe := GlobalAccountEntry{Usage: colab.AccountUsage{Account: acc, AuthState: "unauthenticated", AuthNote: "未登录"}}
				if au, ok := findAccountInSnapshot(fresh, acc); ok {
					fe.Usage = au
				}
				if strings.EqualFold(acc, stNow.ActiveAccount) {
					fe.BoundInstance = "main"
					fe.SessionName = stNow.SessionName
				}
				return RenderAccountDetailCard(fe, time.Now().In(loc))
			})
		}

	case data == "fleet:list":
		snap, hasCache, stale := b.mgr.CachedSnapshotStatus()
		body, kb := RenderHomeCard(snap, b.state.Snapshot())
		if !hasCache {
			body += "\n<i>⏳ 正在同步在线状态…</i>"
		}
		editCard("", body, kb)
		if !hasCache || stale {
			b.scheduleSWRUpdate(ctx, chatID, msgID, seq, body, kb, func(bgCtx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
				return RenderHomeCard(b.mgr.CollectSnapshot(bgCtx), b.state.Snapshot())
			})
		}

	default:
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "未知操作", false)
	}
}

func formatElapsed(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	sec := int(d.Seconds())
	m := sec / 60
	s := sec % 60
	if m >= 60 {
		return fmt.Sprintf("%02d:%02d:%02d", m/60, m%60, s)
	}
	return fmt.Sprintf("%02d:%02d", m, s)
}

// formatCoarseElapsed formats duration to whole-minute precision once past 1 minute
// so long-running live task cards do not defeat text deduplication every second.
func formatCoarseElapsed(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	mins := int(d.Minutes())
	if mins < 1 {
		return "&lt;1 分钟"
	}
	if mins >= 60 {
		return fmt.Sprintf("%d 小时 %d 分钟", mins/60, mins%60)
	}
	return fmt.Sprintf("%d 分钟", mins)
}

func (b *Bot) launchManualGrab(ctx context.Context, g colab.ManualGrab, private bool) {
	var env map[string]string
	if b.cfg.RootValue("COLAB_KEEP_G4_ON_BOOT_FAIL", "") == "" {
		env = map[string]string{"COLAB_KEEP_G4_ON_BOOT_FAIL": "1"}
	}
	title := "部署模型"
	if private && b.cfg.AllowedUsers[g.Chat] {
		ctx = colab.WithManualGrab(ctx, g)
		if !g.Since.IsZero() {
			title = "恢复抢占并部署模型"
		}
	}
	b.launchStreamTaskWithEnv(ctx, g.Chat, g.Thread, private, title, "start_g4.sh", nil, env)
}

func (b *Bot) launchStreamTask(
	parentCtx context.Context,
	chatID int64,
	threadID int64,
	isPrivate bool,
	title string,
	scriptRel string,
	args []string,
) {
	b.launchStreamTaskWithEnv(parentCtx, chatID, threadID, isPrivate, title, scriptRel, args, nil)
}

func (b *Bot) launchStreamTaskWithEnv(
	parentCtx context.Context,
	chatID int64,
	threadID int64,
	isPrivate bool,
	title string,
	scriptRel string,
	args []string,
	extraEnv map[string]string,
) {
	updater := tgapi.NewStreamUpdater(b.tg, chatID, threadID, isPrivate)
	if b.streamMinGap > 0 {
		updater.SetMinGapForTest(b.streamMinGap)
	}
	cancelLabel := "⏹ 取消任务"
	if scriptRel == "start_g4.sh" {
		cancelLabel = "⏹ 取消排队"
	}
	cancelMarkup := &tgapi.InlineKeyboardMarkup{
		InlineKeyboard: [][]tgapi.InlineKeyboardButton{
			{{Text: cancelLabel, CallbackData: fmt.Sprintf("cancel:draft:%d", updater.DraftID()), Style: "danger"}},
		},
	}

	var (
		taskStartedMu   sync.Mutex
		taskStartedNano int64
	)
	taskCtx, cancelTask := context.WithCancel(parentCtx)
	markCancelling := func() {
		note := "正在终止任务，请稍候"
		if scriptRel == "start_g4.sh" {
			note = "正在终止部署并执行安全清理，请稍候"
		}
		updater.MarkCancelling(context.Background(), fmt.Sprintf("⏳ <b>正在取消：%s...</b>\n<i>%s</i>", tgapi.Escape(title), note))
	}
	b.tg.RegisterDraftCancel(chatID, updater.DraftID(), func() {
		taskStartedMu.Lock()
		tsNano := taskStartedNano
		taskStartedMu.Unlock()
		if scriptRel == "start_g4.sh" {
			// Check g4Allocated atomically under taskMu so a cancel click arriving right after
			// G4 allocation never silently destroys a freshly grabbed GPU; fall back to
			// CancelTaskAuto when tsNano == 0 (startup window before taskStartedNano is stored).
			if tsNano > 0 {
				_, _ = b.mgr.CancelTaskStartedAtAuto(tsNano)
			} else {
				_, _, _ = b.mgr.CancelTaskAuto()
			}
		}
		cancelTask()
		markCancelling()
	})
	startedAt := time.Now()
	_ = updater.Start(parentCtx, fmt.Sprintf("⏳ <b>正在启动：%s...</b>", tgapi.Escape(title)), cancelMarkup)
	b.panels.noteLatest(chatID, threadID, updater.MessageID())

	err := b.mgr.StartTask(
		taskCtx,
		title,
		scriptRel,
		args,
		extraEnv,
		func(lines []string) {
			stage := tgapi.Timeline(lines)
			if scriptRel == "ctl_g4.sh" && len(args) > 0 && args[0] == "smoke" {
				if checks := tgapi.SmokeResult(lines); checks != "" {
					stage = checks
				}
			}
			var txt string
			curMarkup := cancelMarkup
			if scriptRel == "start_g4.sh" {
				ts := b.mgr.TaskState()
				elapsed := formatCoarseElapsed(time.Since(startedAt))
				if !ts.AllocSince.IsZero() {
					elapsed = formatCoarseElapsed(time.Since(ts.AllocSince))
				}
				stage = allocationStage(ts)
				if ts.G4Allocated {
					gpuTag := "G4 (Blackwell)"
					if ts.G4GPUName != "" {
						gpuTag = shortGPUName(ts.G4GPUName)
					}
					verifying := strings.Contains(strings.Join(lines, "\n"), "phase 2: verifying endpoint")
					step2Icon, step3Icon := "🔄", "⏳"
					if verifying {
						step2Icon, step3Icon = "✅", "🔄"
					}
					resLabel := "已抢占"
					if ts.G4Reused {
						resLabel = "复用已有"
					}
					txt = fmt.Sprintf(
						"🔄 <b>%s</b> · 已耗时 %s\n🟢 <b>G4 资源：%s</b> (<code>%s</code> · 失败也保留)\n✅ 1. 抢占 G4 机器资源\n%s 2. 引擎与权重 · %s\n%s 3. 服务就绪与公网验收",
						tgapi.Escape(title), elapsed, resLabel, tgapi.Escape(gpuTag), step2Icon, tgapi.Escape(stage), step3Icon,
					)
					if !ts.StartedAt.IsZero() {
						nano := ts.StartedAt.UnixNano()
						if ts.G4Reused {
							curMarkup = &tgapi.InlineKeyboardMarkup{
								InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
									{Text: "⏹ 取消部署 (保留原机)", CallbackData: fmt.Sprintf("cancel:keep:%d", nano), Style: "danger"},
								}},
							}
						} else {
							curMarkup = &tgapi.InlineKeyboardMarkup{
								InlineKeyboard: [][]tgapi.InlineKeyboardButton{{
									{Text: "⏹ 取消部署 (保卡)", CallbackData: fmt.Sprintf("cancel:keep:%d", nano)},
									{Text: "🛑 取消并释放 G4", CallbackData: fmt.Sprintf("cancel:release:%d", nano), Style: "danger"},
								}},
							}
						}
					}
				} else {
					txt = fmt.Sprintf("🔄 <b>%s</b> · 已耗时 %s\n🟠 <b>G4 暂未分配</b>\n%s",
						tgapi.Escape(title), elapsed, tgapi.Escape(stage))
				}
			} else {
				txt = fmt.Sprintf("🔄 <b>%s</b> · 已耗时 %s\n%s", tgapi.Escape(title), formatCoarseElapsed(time.Since(startedAt)), tgapi.Escape(stage))
			}
			updater.Push(context.Background(), txt, curMarkup)
		},
		func(taskErr error, lines []string) {
			cancelTask()
			b.tg.UnregisterDraftCancel(chatID, updater.DraftID())
			taskStartedMu.Lock()
			tsNano := taskStartedNano
			taskStartedMu.Unlock()
			b.unregisterCancelUI(tsNano)
			rawAll := strings.Join(lines, "\n")

			diag := ""
			if taskErr != nil {
				diag = tgapi.TaskFailure(lines, taskErr)
			}
			elapsed := formatElapsed(time.Since(startedAt))

			keptG4 := scriptRel == "start_g4.sh" && taskErr != nil && tgapi.HasKeptG4Session(lines)
			var hdr string
			switch {
			case taskErr == nil:
				hdr = fmt.Sprintf("✅ <b>%s 已完成</b> · <code>耗时 %s</code>", tgapi.Escape(title), elapsed)
			case scriptRel == "start_g4.sh" && tgapi.AllocationPause(lines) != "":
				hdr = fmt.Sprintf("🟠 <b>%s 已暂停</b> · 耗时 %s\n%s", tgapi.Escape(title), elapsed, tgapi.Escape(diag))
			case errors.Is(taskErr, context.Canceled) && scriptRel == "start_g4.sh" && parentCtx.Err() != nil && !keptG4:
				hdr = "⏸ <b>服务重启，抢占中断</b> · 私聊任务将在启动后核对账号、授权和停机计划。"
			case errors.Is(taskErr, context.Canceled):
				hdr = fmt.Sprintf("⏹ <b>%s 已取消</b> · <code>耗时 %s</code>", tgapi.Escape(title), elapsed)
				if scriptRel == "start_g4.sh" && !keptG4 {
					hdr += "\n<i>已执行安全清理：本次新建的 G4 会话会随之释放以避免持续扣费；复用的已有会话不受影响。</i>"
				}
			default:
				hdr = fmt.Sprintf("❌ <b>%s 失败</b> · <code>耗时 %s</code>", tgapi.Escape(title), elapsed)
				if diag != "" {
					hdr += "\n" + tgapi.QuoteBlock("💡 <b>原因定位</b>\n"+tgapi.Escape(diag))
				} else {
					hdr += "\n" + tgapi.QuoteBlock("错误: <code>"+tgapi.Escape(taskErr.Error())+"</code>")
				}
			}

			txt := hdr
			if scriptRel == "bench_agent.py" && taskErr == nil {
				if result := colab.LoadBenchSummary(b.cfg.WorkDir); result != nil {
					if result.HasQuality && !result.GatePassed || result.BurstErrors > 0 || result.IsolationLeaks > 0 {
						txt = "⚠️ <b>基准测试完成，部分检查未通过</b> · " + elapsed
					}
					txt += "\n\n" + benchResult(result)
				} else {
					txt = "⚠️ 基准测试已结束，未得到有效报告"
				}
			} else if scriptRel == "ctl_g4.sh" && len(args) > 0 && args[0] == "smoke" {
				txt += "\n" + tgapi.SmokeResult(lines)
			} else if scriptRel == "ctl_g4.sh" && len(args) > 0 && args[0] == "prune-models" && taskErr == nil {
				tail := lines
				if len(tail) > 8 {
					tail = tail[len(tail)-8:]
				}
				if len(tail) > 0 {
					txt += "\n" + tgapi.QuoteBlock(tgapi.Escape(strings.Join(tail, "\n")))
				}
			}
			if scriptRel == "start_g4.sh" && taskErr == nil {
				txt += "\n入口 <code>" + tgapi.Escape(b.cfg.EffectiveDeployment().PublicURL) + "</code>"
			}
			if keptG4 {
				txt += "\n" + tgapi.QuoteBlock(
					"⚠️ <b>已保留刚抢到的 G4 会话（正在计费）</b>\n"+
						"已编译的引擎与已下载的权重均已保留，避免重新排队。排查或改配置后点「🚀 重试部署」可复用本机秒续；暂不需要请立即点「🛑 释放 G4」。",
				)
			}
			var actionRows [][]tgapi.InlineKeyboardButton
			var actionRow []tgapi.InlineKeyboardButton
			if keptG4 {
				actionRows = append(actionRows,
					[]tgapi.InlineKeyboardButton{
						{Text: "🚀 重试部署 (复用本机)", CallbackData: "act:deploy", Style: "primary"},
						{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
					},
					[]tgapi.InlineKeyboardButton{
						{Text: "📜 任务日志", CallbackData: "tab:logs:task:50"},
						{Text: "🎛 模型与方案", CallbackData: "tab:models"},
					},
				)
			} else if taskErr != nil && (strings.Contains(diag, "登录") || strings.Contains(strings.ToLower(rawAll), "eof")) {
				acct := b.state.Snapshot().ActiveAccount
				actionRow = append(actionRow,
					tgapi.InlineKeyboardButton{Text: "🔑 立即登录 " + acct, CallbackData: config.AccountCallback("acc:login:", acct), Style: "primary"},
					tgapi.InlineKeyboardButton{Text: "🏠 主控面板", CallbackData: "tab:home"},
				)
			} else if taskErr != nil && strings.HasPrefix(diag, "SSH 回源") {
				actionRow = append(actionRow, tgapi.InlineKeyboardButton{Text: "🔗 连接运维", CallbackData: "tab:manage"},
					tgapi.InlineKeyboardButton{Text: "📜 隧道日志", CallbackData: "tab:logs:tunnel:50"})
			} else if scriptRel == "start_g4.sh" && taskErr != nil {
				actionRow = append(actionRow,
					tgapi.InlineKeyboardButton{Text: "💳 查看账号", CallbackData: "tab:accounts"},
					tgapi.InlineKeyboardButton{Text: "🗂 实例列表", CallbackData: "fleet:list"},
				)
			} else if taskErr != nil {
				actionRow = append(actionRow,
					tgapi.InlineKeyboardButton{Text: "🏠 主控面板", CallbackData: "tab:home", Style: "primary"},
					tgapi.InlineKeyboardButton{Text: "📜 查看日志", CallbackData: "tab:logs:basalt:50"},
				)
			} else if scriptRel == "ctl_g4.sh" && len(args) > 0 && args[0] == "prune-models" {
				actionRow = append(actionRow,
					tgapi.InlineKeyboardButton{Text: "📊 查看硬件", CallbackData: "tab:hw", Style: "primary"},
					tgapi.InlineKeyboardButton{Text: "🏠 返回主控面板", CallbackData: "tab:home"},
				)
			} else {
				actionRow = append(actionRow,
					tgapi.InlineKeyboardButton{Text: "🏠 返回主控面板", CallbackData: "tab:home", Style: "primary"},
				)
			}
			if len(actionRows) == 0 {
				actionRows = [][]tgapi.InlineKeyboardButton{actionRow}
			}
			finalKB := &tgapi.InlineKeyboardMarkup{
				InlineKeyboard: actionRows,
			}
			// Always send a fresh bottom message for start_g4.sh so Telegram triggers a push
			// notification even when the progress card is already the latest message in the chat.
			relocate := scriptRel == "start_g4.sh" || b.panels.isBuried(chatID, threadID, updater.MessageID())
			svcCtx := b.bgContext(parentCtx)
			if cd := b.tg.ChatCooldownRemaining(chatID); cd > 0 && cd <= 15*time.Second {
				if !sleepWithContext(svcCtx, cd+500*time.Millisecond) {
					return
				}
			}
			finalCtx, finalCancel := context.WithTimeout(context.Background(), 25*time.Second)
			finErr := updater.FinalizeAtBottom(finalCtx, txt, finalKB, relocate)
			finalCancel()
			if finErr != nil {
				var apiErr *tgapi.APIError
				if errors.As(finErr, &apiErr) && apiErr.Code == 429 && apiErr.RetryAfter > 0 {
					if apiErr.RetryAfter <= 15 {
						wait := time.Duration(apiErr.RetryAfter)*time.Second + 500*time.Millisecond
						log.Printf("[task] finalize rate-limited task=%q chat=%d retry_after=%ds; waiting %s before retry", title, chatID, apiErr.RetryAfter, wait)
						if !sleepWithContext(svcCtx, wait) {
							return
						}
						retryCtx, retryCancel := context.WithTimeout(context.Background(), 25*time.Second)
						finErr = updater.FinalizeAtBottom(retryCtx, txt, finalKB, relocate)
						retryCancel()
					} else {
						log.Printf("[task] finalize skipped retry on long Telegram 429 cooldown task=%q chat=%d retry_after=%ds", title, chatID, apiErr.RetryAfter)
					}
				}
			}
			if finErr != nil {
				log.Printf("[task] finalize failed task=%q chat=%d thread=%d relocate=%v: %v; sending fallback alert", title, chatID, threadID, relocate, finErr)
				if cd := b.tg.ChatCooldownRemaining(chatID); cd > 0 && cd <= 15*time.Second {
					if !sleepWithContext(svcCtx, cd+500*time.Millisecond) {
						return
					}
				}
				fbCtx, fbCancel := context.WithTimeout(tgapi.WithNo429Retry(context.Background()), 25*time.Second)
				msg, fbErr := b.tg.SendMessage(fbCtx, tgapi.SendMessageReq{
					ChatID:          chatID,
					MessageThreadID: threadID,
					Text:            hdr,
					ReplyMarkup:     finalKB,
				})
				fbCancel()
				if fbErr != nil {
					log.Printf("[task] fallback alert failed task=%q: %v", title, fbErr)
				} else if msg != nil {
					b.panels.noteLatest(chatID, threadID, msg.MessageID)
				}
			}
			b.panels.noteLatest(chatID, threadID, updater.MessageID())
		},
	)
	if err != nil {
		cancelTask()
		b.tg.UnregisterDraftCancel(chatID, updater.DraftID())
		_ = updater.Finalize(parentCtx, fmt.Sprintf("⚠️ <b>无法启动 %s</b>\n原因: <code>%s</code>", tgapi.Escape(title), tgapi.Escape(err.Error())), &tgapi.InlineKeyboardMarkup{
			InlineKeyboard: [][]tgapi.InlineKeyboardButton{
				{{Text: "🏠 返回主控面板", CallbackData: "tab:home", Style: "primary"}},
			},
		})
		b.panels.noteLatest(chatID, threadID, updater.MessageID())
		return
	}
	if ts := b.mgr.TaskState(); ts.Running && !ts.StartedAt.IsZero() {
		tsNano := ts.StartedAt.UnixNano()
		taskStartedMu.Lock()
		taskStartedNano = tsNano
		taskStartedMu.Unlock()
		b.registerCancelUI(tsNano, markCancelling)
		if cur := b.mgr.TaskState(); !cur.Running || cur.StartedAt.UnixNano() != tsNano {
			b.unregisterCancelUI(tsNano)
		}
	}
}

func parseLoginID(data string) int64 {
	id, _ := strconv.ParseInt(strings.TrimPrefix(data, "cancel:login:"), 10, 64)
	return id
}

func (b *Bot) reserveLogin(uid int64, acc string) (pendingLogin, bool) {
	b.loginMu.Lock()
	defer b.loginMu.Unlock()
	now := time.Now()
	for owner, login := range b.pendingLogin {
		if !login.busy && !now.Before(login.expiresAt) {
			delete(b.pendingLogin, owner)
			continue
		}
		if owner == uid || strings.EqualFold(login.account, acc) {
			return pendingLogin{}, false
		}
	}
	b.hfLogins.del(uid)
	login := pendingLogin{account: acc, expiresAt: now.Add(10 * time.Minute), busy: true}
	b.pendingLogin[uid] = login
	return login, true
}

func (b *Bot) releaseLogin(uid int64, login pendingLogin) {
	b.loginMu.Lock()
	defer b.loginMu.Unlock()
	if b.pendingLogin[uid].expiresAt == login.expiresAt {
		delete(b.pendingLogin, uid)
	}
}

func (b *Bot) startLoginFlow(ctx context.Context, chatID, threadID, uid int64, acc string) {
	if chatID != uid {
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: chatID, MessageThreadID: threadID, Text: "请私聊 Bot 发送 /login 账号别名，授权码只在私聊中提交。"})
		return
	}
	if !config.ValidAccountName(acc) {
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: uid, Text: "账号别名最多 64 个字符，以英文字母或数字开头，可含 . _ @ -，不能含连续两个点。"})
		return
	}
	b.loginMu.Lock()
	if b.loginAliases == nil {
		b.loginAliases = make(map[string]struct{})
	}
	if len(b.loginAliases) >= 256 {
		b.loginAliases = make(map[string]struct{})
	}
	b.loginAliases[acc] = struct{}{}
	b.loginMu.Unlock()
	login, ok := b.reserveLogin(uid, acc)
	if !ok {
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: uid, Text: "你或该账号已有授权进行中。请完成当前授权，或用 /cancel 取消自己的授权。"})
		return
	}
	url, raw, err := b.mgr.StartOAuthLogin(ctx, acc)
	if url == "" || err != nil {
		b.releaseLogin(uid, login)

		diag := tgapi.DiagnoseLogError(raw, err)
		hdr := fmt.Sprintf("❌ <b>无法提取 <code>%s</code> 的授权链接</b>", tgapi.Escape(acc))
		if diag != "" {
			hdr += "\n" + tgapi.QuoteBlock("💡 "+tgapi.Escape(diag))
		}
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          chatID,
			MessageThreadID: threadID,
			Text:            hdr,
		})
		return
	}

	b.loginMu.Lock()
	login.busy = false
	b.pendingLogin[uid] = login
	b.loginMu.Unlock()

	kb := &tgapi.InlineKeyboardMarkup{
		InlineKeyboard: [][]tgapi.InlineKeyboardButton{
			{{Text: "🔗 打开 Google 授权页", URL: url, Style: "primary"}},
			{{Text: "❌ 取消登录", CallbackData: fmt.Sprintf("cancel:login:%d", login.expiresAt.UnixNano()), Style: "danger"}},
		},
	}
	_, sendErr := b.tg.SendMessage(ctx, tgapi.SendMessageReq{
		ChatID:          chatID,
		MessageThreadID: threadID,
		Text: fmt.Sprintf(
			"🔑 <b>无头登录 / 续签账号 <code>%s</code></b>\n\n"+
				"1. 点击下方按钮在浏览器完成 Google 授权\n"+
				"2. 复制页面返回的授权码（<code>code</code>）\n"+
				"3. <b>直接回复本 bot 粘贴该授权码</b>（10 分钟内有效，发送 /cancel 可取消）",
			tgapi.Escape(acc),
		),
		ReplyMarkup: kb,
	})
	if sendErr != nil {
		b.releaseLogin(uid, login)
	}
}

func lookupMetaEmail(meta map[string]config.ColabAccountMeta, account, cliOut string) string {
	if e := strings.TrimSpace(meta[account].Email); e != "" {
		return e
	}
	for k, v := range meta {
		if strings.EqualFold(k, account) {
			if e := strings.TrimSpace(v.Email); e != "" {
				return e
			}
		}
	}
	if m := reParenEmail.FindStringSubmatch(cliOut); len(m) > 1 {
		return strings.TrimSpace(m[1])
	}
	return ""
}

func parseCommand(text string) (cmd, arg string) {
	if !strings.HasPrefix(text, "/") {
		return "", text
	}
	space := strings.IndexAny(text, " \t\n")
	head := text[1:]
	if space > 0 {
		head = text[1:space]
		arg = strings.TrimSpace(text[space+1:])
	}
	if at := strings.IndexByte(head, '@'); at >= 0 {
		head = head[:at]
	}
	return strings.ToLower(head), arg
}
