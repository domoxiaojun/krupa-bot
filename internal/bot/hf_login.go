package bot

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

const (
	hfCreateTokenURL = "https://huggingface.co/settings/tokens/new?tokenType=read"
	hfLTX25RepoURL   = "https://huggingface.co/Lightricks/LTX-2.5"
	hfLoginTTL       = 10 * time.Minute
)

type pendingHFLogin struct {
	busy      bool
	expiresAt time.Time
}

type hfLoginStore struct {
	mu      sync.Mutex
	pending map[int64]pendingHFLogin
}

func newHFLoginStore() *hfLoginStore {
	return &hfLoginStore{pending: make(map[int64]pendingHFLogin)}
}

func (s *hfLoginStore) set(uid int64, p pendingHFLogin) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.pending[uid] = p
	s.mu.Unlock()
}

func (s *hfLoginStore) del(uid int64) {
	if s == nil {
		return
	}
	s.mu.Lock()
	delete(s.pending, uid)
	s.mu.Unlock()
}

func (s *hfLoginStore) hasActive(uid int64) bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[uid]
	if !ok {
		return false
	}
	if !p.busy && time.Now().After(p.expiresAt) {
		delete(s.pending, uid)
		return false
	}
	return true
}

func (s *hfLoginStore) acquire(uid int64) bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[uid]
	if !ok {
		return false
	}
	if !p.busy && time.Now().After(p.expiresAt) {
		delete(s.pending, uid)
		return false
	}
	if p.busy {
		return false
	}
	p.busy = true
	s.pending[uid] = p
	return true
}

func (s *hfLoginStore) cancel(uid int64) (cancelled, busy bool) {
	if s == nil {
		return false, false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[uid]
	if !ok {
		return false, false
	}
	if p.busy {
		return false, true
	}
	delete(s.pending, uid)
	return time.Now().Before(p.expiresAt), false
}

func (b *Bot) hfRootDir() string {
	if b.fleet != nil && b.fleet.root != nil {
		return b.fleet.root.cfg.RootDir()
	}
	return b.cfg.RootDir()
}

func (b *Bot) hfConfig() *config.Config {
	if b.fleet != nil && b.fleet.root != nil {
		return b.fleet.root.cfg
	}
	return b.cfg
}

func (b *Bot) invalidateAllHF() {
	if b.fleet != nil {
		b.fleet.invalidateAllSnapshots()
	} else if b.mgr != nil {
		b.mgr.InvalidateSnapshotCache()
	}
}

func preserveKnownLTX25Access(rootDir, got string) string {
	if got != "" && got != "unknown" {
		return got
	}
	prev := config.ReadHFMeta(rootDir).LTX25Access
	if prev == "granted" || prev == "gated" {
		return prev
	}
	if got != "" {
		return got
	}
	return prev
}

func formatLTX25Access(access string) string {
	switch access {
	case "granted":
		return "🟢 已通过授权（可访问官方受限仓 Lightricks/LTX-2.5）"
	case "gated":
		return "⚠️ 官方受限仓无访问权限（内置媒体已免授权；仅手工切官方受限仓时才需同意协议并勾选 Read access to public gated repos）"
	default:
		return "⚪ 未检测（内置媒体默认免授权，可点下方检测受限仓权限）"
	}
}

func formatHFSource(src string) string {
	switch src {
	case "bot":
		return "Bot 安全登录 (hf.token · 0600 · 全实例共享)"
	case "workdir_env":
		return "工作目录 .env (HF_TOKEN)"
	case "env":
		return "容器环境变量 (HF_TOKEN)"
	default:
		return "未配置"
	}
}

// RenderHFStatusCard renders the HuggingFace token management & gated-repo status panel.
func RenderHFStatusCard(cfg *config.Config, live *colab.HFVerifyResult) (string, *tgapi.InlineKeyboardMarkup) {
	tok, src := cfg.HFToken()
	meta := config.ReadHFMeta(cfg.RootDir())

	var b strings.Builder
	b.WriteString("<b>🤗 HuggingFace 授权管理</b>\n\n")

	if tok == "" {
		info := strings.Join([]string{
			"当前状态: ⚪ 未配置",
			"什么时候需要: 当前内置对话与媒体权重（含 LTX-2.5 v1.1 音视频与 Wan2.2）均默认公开免授权；仅拉取自定义受限仓或提高 HF 下载限额时才需要",
			"安全说明: Token 仅保存在本机私密文件 (<code>0600</code>)，全实例共享且无需重启容器",
		}, "\n")
		b.WriteString(tgapi.QuoteBlock(info))
		kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{
			{{Text: "🔑 登录配置 HF Token", CallbackData: "hf:login", Style: "primary"}},
			{
				{Text: "🔗 创建 Read Token", URL: hfCreateTokenURL},
				{Text: "🎬 申请 LTX-2.5 权限", URL: hfLTX25RepoURL},
			},
			{
				{Text: "🎛 模型方案", CallbackData: "tab:models"},
				{Text: "💳 账号池", CallbackData: "fleet:accounts"},
				{Text: "🗂 控制台", CallbackData: "fleet:list"},
			},
		}}
		return b.String(), kb
	}

	user := meta.Username
	preview := meta.TokenPreview
	ltxAccess := meta.LTX25Access
	if preview == "" {
		preview = config.MaskHFToken(tok)
	}
	if live != nil {
		if live.Username != "" {
			user = live.Username
		}
		if live.TokenPreview != "" {
			preview = live.TokenPreview
		}
		if live.LTX25Access != "" && (live.LTX25Access != "unknown" || ltxAccess == "") {
			ltxAccess = live.LTX25Access
		}
	}

	userDisplay := "<i>未识别（点下方实时检测）</i>"
	if user != "" {
		userDisplay = "<code>@" + tgapi.Escape(user) + "</code>"
	}
	lines := []string{
		"当前状态: 🟢 已配置",
		"HF 账号: " + userDisplay,
		"Token: <code>" + tgapi.Escape(preview) + "</code>",
		"来源: " + tgapi.Escape(formatHFSource(src)),
		"LTX-2.5 权限: " + formatLTX25Access(ltxAccess),
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(lines, "\n")))

	rows := [][]tgapi.InlineKeyboardButton{
		{
			{Text: "🔍 检测 LTX-2.5 权限", CallbackData: "hf:check", Style: "primary"},
			{Text: "🔑 更换 Token", CallbackData: "hf:login"},
		},
	}
	if ltxAccess != "granted" {
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: "🎬 去 HF 同意 LTX-2.5 协议", URL: hfLTX25RepoURL},
		})
	}
	if src == "bot" {
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: "🗑 退出 HF 登录", CallbackData: "hf:logout", Style: "danger"},
		})
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{
		{Text: "🎛 模型方案", CallbackData: "tab:models"},
		{Text: "💳 账号池", CallbackData: "fleet:accounts"},
		{Text: "🗂 控制台", CallbackData: "fleet:list"},
	})
	return b.String(), &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

func (b *Bot) startHFLoginFlow(ctx context.Context, uid, chatID, threadID int64) {
	b.loginMu.Lock()
	delete(b.pendingLogin, uid)
	b.loginMu.Unlock()
	if b.fleet != nil && b.fleet.root != nil && b.fleet.root != b {
		b.fleet.root.loginMu.Lock()
		delete(b.fleet.root.pendingLogin, uid)
		b.fleet.root.loginMu.Unlock()
	}
	b.hfLogins.set(uid, pendingHFLogin{expiresAt: time.Now().Add(hfLoginTTL)})

	guide := strings.Join([]string{
		"<b>🤗 HuggingFace Token 安全登录向导</b>",
		"",
		"<b>第 1 步</b>：点击下方「创建 Read Token」，勾选 <code>Read</code> 权限（或 Fine-grained 开启 <code>Read access to contents of all public gated repos you can access</code>）并复制生成的 <code>hf_...</code> 字符串。",
		"<b>第 2 步</b>：当前内置 LTX-2.5 v1.1 与 Wan2.2 均已默认公开免授权；仅手工切换官方受限仓库时才需点开「申请 LTX-2.5 权限」同意协议。",
		"<b>第 3 步</b>：直接在此私聊回复粘贴 <code>hf_...</code> Token 即可。",
		"",
		"<i>🔒 收到后我会立刻尝试撤回你的明文消息，实时校验账号与 LTX-2.5 权限，并以 0600 权限安全保存（10 分钟内有效，发送 /cancel 可取消）。</i>",
	}, "\n")
	kb := &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{
		{
			{Text: "🔑 创建 Read Token", URL: hfCreateTokenURL},
			{Text: "🎬 申请 LTX-2.5 权限", URL: hfLTX25RepoURL},
		},
		{{Text: "❌ 取消登录", CallbackData: "hf:cancel"}},
	}}

	targetChat := uid
	targetThread := int64(0)
	if chatID == uid {
		targetThread = threadID
	}
	_, sendErr := b.tg.SendMessage(ctx, tgapi.SendMessageReq{
		ChatID:          targetChat,
		MessageThreadID: targetThread,
		Text:            guide,
		ReplyMarkup:     kb,
	})
	if chatID != uid {
		if sendErr != nil {
			b.hfLogins.del(uid)
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
				ChatID:          chatID,
				MessageThreadID: threadID,
				Text:            "⚠️ 无法向你发送私信（请先点击 Bot 头像开启私聊会话），然后再在私聊中发送 <code>/hf</code> 完成安全登录。",
			})
			return
		}
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          chatID,
			MessageThreadID: threadID,
			Text:            "🔒 为避免群聊泄露密钥，已将 <b>HuggingFace 登录向导</b> 私信发送给你，请在私聊中粘贴 Token。",
		})
	}
}

func (b *Bot) submitHFToken(ctx context.Context, msg *tgapi.Message, rawToken string) {
	uid := msg.From.ID
	// Best-effort remove the user's plaintext secret message immediately.
	_ = b.tg.DeleteMessage(ctx, msg.Chat.ID, msg.MessageID)

	if !msg.Chat.IsPrivate() {
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          msg.Chat.ID,
			MessageThreadID: msg.MessageThreadID,
			Text:            "⚠️ <b>请勿在群聊发送 HF Token！</b>已尝试撤回该消息；请立即前往 HuggingFace 吊销刚暴露的 Token，并在私聊中使用 <code>/hf</code> 重新配置。",
		})
		return
	}

	verifyCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	res, err := colab.VerifyHFToken(verifyCtx, rawToken)
	if err != nil {
		// Keep pending state open so user can immediately paste a corrected token.
		b.hfLogins.set(uid, pendingHFLogin{expiresAt: time.Now().Add(hfLoginTTL)})
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID: msg.Chat.ID,
			Text: fmt.Sprintf("❌ <b>HuggingFace Token 校验失败</b>\n%s\n\n请直接重新粘贴正确的 <code>hf_...</code> Token，或点下方取消。",
				tgapi.QuoteBlock(tgapi.Escape(err.Error()))),
			ReplyMarkup: &tgapi.InlineKeyboardMarkup{InlineKeyboard: [][]tgapi.InlineKeyboardButton{
				{{Text: "🔑 重新生成 Read Token", URL: hfCreateTokenURL}},
				{{Text: "❌ 取消登录", CallbackData: "hf:cancel"}},
			}},
		})
		return
	}

	meta := config.HFMeta{
		Username:    res.Username,
		FullName:    res.FullName,
		AccountType: res.AccountType,
		LTX25Access: res.LTX25Access,
	}
	if err := config.SaveHFToken(b.hfRootDir(), rawToken, meta); err != nil {
		b.hfLogins.del(uid)
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID: msg.Chat.ID,
			Text:   "❌ 保存 HF Token 失败: <code>" + tgapi.Escape(err.Error()) + "</code>",
		})
		return
	}

	b.hfLogins.del(uid)
	b.invalidateAllHF()

	summary := strings.Join([]string{
		fmt.Sprintf("账号: <code>@%s</code> (%s)", tgapi.Escape(res.Username), tgapi.Escape(res.TokenPreview)),
		"凭据保存: <code>hf.token (0600 · 全实例即时生效，无需重启容器)</code>",
		"LTX-2.5 权限: " + formatLTX25Access(res.LTX25Access),
	}, "\n")
	rows := [][]tgapi.InlineKeyboardButton{}
	if res.LTX25Access != "granted" {
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: "🎬 去 HF 同意 LTX-2.5 协议", URL: hfLTX25RepoURL},
			{Text: "🔍 同意后重新检测", CallbackData: "hf:check", Style: "primary"},
		})
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{
		{Text: "🎛 打开模型设置", CallbackData: "tab:models", Style: "primary"},
		{Text: "🤗 HF 状态", CallbackData: "hf:panel"},
	})
	_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
		ChatID:      msg.Chat.ID,
		Text:        "✅ <b>HuggingFace 登录成功</b>\n\n" + tgapi.QuoteBlock(summary) + "\n\n<i>💡 提示：直接进入「🎛 模型」点击「🔄 热重启生效」即可使用新 Token 拉取模型。</i>",
		ReplyMarkup: &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows},
	})
}

func (b *Bot) handleHFCommand(ctx context.Context, msg *tgapi.Message, arg string) {
	uid := msg.From.ID
	trimmed := strings.TrimSpace(arg)
	low := strings.ToLower(trimmed)
	switch {
	case trimmed == "" || low == "status":
		body, kb := RenderHFStatusCard(b.hfConfig(), nil)
		_, _ = b.sendSingletonPanel(ctx, msg.Chat.ID, msg.MessageThreadID, body, kb)
	case low == "login":
		b.startHFLoginFlow(ctx, uid, msg.Chat.ID, msg.MessageThreadID)
	case low == "logout" || low == "clear":
		_ = config.ClearHFToken(b.hfRootDir())
		b.invalidateAllHF()
		body, kb := RenderHFStatusCard(b.hfConfig(), nil)
		prefix := "🗑 已清除 Bot 保存的 HuggingFace Token。\n\n"
		if remTok, remSrc := b.hfConfig().HFToken(); remTok != "" {
			prefix = fmt.Sprintf("🗑 已清除 Bot 保存的 HF Token；注意当前仍存在兜底凭据（<code>%s</code>）。\n\n", tgapi.Escape(formatHFSource(remSrc)))
		}
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          msg.Chat.ID,
			MessageThreadID: msg.MessageThreadID,
			Text:            prefix + body,
			ReplyMarkup:     kb,
		})
	case low == "check":
		tok, _ := b.hfConfig().HFToken()
		if tok == "" {
			b.startHFLoginFlow(ctx, uid, msg.Chat.ID, msg.MessageThreadID)
			return
		}
		vCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
		defer cancel()
		res, err := colab.VerifyHFToken(vCtx, tok)
		if err != nil {
			_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
				ChatID:          msg.Chat.ID,
				MessageThreadID: msg.MessageThreadID,
				Text:            "❌ <b>HF Token 检测失败</b>\n" + tgapi.QuoteBlock(tgapi.Escape(err.Error())),
			})
			return
		}
		if _, src := b.hfConfig().HFToken(); src == "bot" && vCtx.Err() == nil {
			res.LTX25Access = preserveKnownLTX25Access(b.hfRootDir(), res.LTX25Access)
			_ = config.SaveHFToken(b.hfRootDir(), tok, config.HFMeta{
				Username:    res.Username,
				FullName:    res.FullName,
				AccountType: res.AccountType,
				LTX25Access: res.LTX25Access,
			})
			b.invalidateAllHF()
		}
		body, kb := RenderHFStatusCard(b.hfConfig(), &res)
		_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{
			ChatID:          msg.Chat.ID,
			MessageThreadID: msg.MessageThreadID,
			Text:            body,
			ReplyMarkup:     kb,
		})
	default:
		// Treat `/hf hf_xxx` as a direct token submission (private chat only; deletes group message if leaked).
		b.submitHFToken(ctx, msg, trimmed)
	}
}

func (b *Bot) handleHFCallback(ctx context.Context, cq *tgapi.CallbackQuery, data string) bool {
	if !strings.HasPrefix(data, "hf:") {
		return false
	}
	uid := cq.From.ID
	chatID := cq.Message.Chat.ID
	msgID := cq.Message.MessageID
	threadID := cq.Message.MessageThreadID

	switch data {
	case "hf:panel":
		body, kb := RenderHFStatusCard(b.hfConfig(), nil)
		b.ackAndEditCard(ctx, cq, false, "", body, kb)
		return true

	case "hf:login":
		if chatID == uid {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "请直接回复粘贴 HF Token", false)
		} else {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "已私信发送安全登录向导", false)
		}
		b.startHFLoginFlow(ctx, uid, chatID, threadID)
		return true

	case "hf:cancel":
		b.hfLogins.del(uid)
		body, kb := RenderHFStatusCard(b.hfConfig(), nil)
		b.ackAndEditCard(ctx, cq, false, "已取消 HuggingFace 登录", body, kb)
		return true

	case "hf:check":
		tok, src := b.hfConfig().HFToken()
		if tok == "" {
			body, kb := RenderHFStatusCard(b.hfConfig(), nil)
			b.ackAndEditCard(ctx, cq, false, "当前未配置 HF Token", body, kb)
			return true
		}
		seq := b.nextCardSeq(chatID, msgID)
		bodyPre, kbPre := RenderHFStatusCard(b.hfConfig(), nil)
		b.ackAndEditCard(ctx, cq, false, "正在检测 HF 账号与 LTX-2.5 权限...", bodyPre+"\n<i>🔄 正在检测 HF 权限…</i>", kbPre)
		baseCtx := b.bgContext(ctx)
		if baseCtx.Err() != nil {
			return true
		}
		b.goBg(func() {
			vCtx, cancel := context.WithTimeout(baseCtx, 20*time.Second)
			defer cancel()
			res, err := colab.VerifyHFToken(vCtx, tok)
			if vCtx.Err() != nil || !b.isCardSeqCurrent(chatID, msgID, seq) {
				return
			}
			if err != nil {
				body, kb := RenderHFStatusCard(b.hfConfig(), nil)
				body = "⚠️ <b>实时检测失败</b>: <code>" + tgapi.Escape(err.Error()) + "</code>\n\n" + body
				_ = b.tg.EditMessageText(vCtx, tgapi.EditMessageTextReq{
					ChatID:      chatID,
					MessageID:   msgID,
					Text:        body,
					ReplyMarkup: kb,
				})
				return
			}
			res.LTX25Access = preserveKnownLTX25Access(b.hfRootDir(), res.LTX25Access)
			if src == "bot" && vCtx.Err() == nil {
				_ = config.SaveHFToken(b.hfRootDir(), tok, config.HFMeta{
					Username:    res.Username,
					FullName:    res.FullName,
					AccountType: res.AccountType,
					LTX25Access: res.LTX25Access,
				})
				b.invalidateAllHF()
			}
			if vCtx.Err() != nil || !b.isCardSeqCurrent(chatID, msgID, seq) {
				return
			}
			body, kb := RenderHFStatusCard(b.hfConfig(), &res)
			_ = b.tg.EditMessageText(vCtx, tgapi.EditMessageTextReq{
				ChatID:      chatID,
				MessageID:   msgID,
				Text:        body,
				ReplyMarkup: kb,
			})
		})
		return true

	case "hf:logout":
		if err := config.ClearHFToken(b.hfRootDir()); err != nil {
			_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "清除失败: "+err.Error(), true)
			return true
		}
		b.invalidateAllHF()
		body, kb := RenderHFStatusCard(b.hfConfig(), nil)
		toast := "已清除 Bot 保存的 HF Token"
		if remTok, remSrc := b.hfConfig().HFToken(); remTok != "" {
			toast = "已清除 Bot 登录态（当前回退使用 " + remSrc + " 兜底 Token）"
		}
		b.ackAndEditCard(ctx, cq, false, toast, body, kb)
		return true
	}
	return false
}
