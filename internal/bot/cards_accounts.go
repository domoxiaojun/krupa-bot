package bot

import (
	"fmt"
	"strings"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

var accountFilters = []struct{ id, label string }{
	{"all", "全部"}, {"bound", "已绑定"}, {"free", "未绑定"}, {"login", "待登录"},
}

// RenderGlobalAccountsCard renders the Layer-1 Global Account Pool with real Google emails,
// custom notes, CCU balances/remaining hours, bound instances, and auth controls.
func RenderGlobalAccountsCard(entries []GlobalAccountEntry, page int, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	return renderAccountPool(entries, page, "all", now)
}

func renderAccountPool(all []GlobalAccountEntry, page int, filter string, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	entries := make([]GlobalAccountEntry, 0, len(all))
	for _, e := range all {
		if filter == "all" || (filter == "bound" && e.BoundInstance != "") || (filter == "free" && e.BoundInstance == "") || (filter == "login" && e.Usage.AuthState == "unauthenticated") {
			entries = append(entries, e)
		}
	}
	logged, g4Count, measured := 0, 0, 0
	totalCCU := 0.0
	for _, e := range entries {
		if e.Usage.AuthState == "ok" {
			logged++
		}
		if e.Usage.AnyActiveG4 || e.Usage.ActiveG4 {
			g4Count++
		}
		if e.Usage.HasBalance {
			totalCCU += e.Usage.Balance
			measured++
		}
	}
	quota := "余额尚未取得"
	if measured > 0 {
		quota = fmt.Sprintf("已知余额 <code>%.1f CCU</code>（%d/%d 个账号）", totalCCU, measured, len(entries))
	}
	var b strings.Builder
	b.WriteString("<b>💳 全局账号池</b>\n")
	headerSummary := []string{
		fmt.Sprintf("当前列表 %d 个账号 · 已确认登录 %d · 有 G4 会话 %d\n%s", len(entries), logged, g4Count, quota),
		"<i>发送 <code>/accounts 关键词</code> 查找别名、邮箱或备注。</i>",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(headerSummary, "\n")) + "\n\n")

	lo, hi, nav := pageBounds(len(entries), page, "pool:"+filter)
	if len(entries) == 0 {
		b.WriteString("当前筛选下没有账号。\n")
	}
	var rows [][]tgapi.InlineKeyboardButton
	for _, e := range entries[lo:hi] {
		au := e.Usage
		card := []string{
			fmt.Sprintf("🏷 <b>%s</b> · %s", tgapi.Escape(au.Account), accountStateBadge(au)),
		}
		emailTxt := "<i>尚未取得邮箱</i>"
		if au.AuthState == "unauthenticated" && !au.Registered {
			emailTxt = "<i>尚未登录（默认占位槽）</i>"
		}
		if au.Email != "" {
			emailTxt = "<code>" + tgapi.Escape(au.Email) + "</code>"
		} else if au.Registered {
			emailTxt = "<i>已注册（点击「刷新配额」自动同步邮箱）</i>"
		}
		idLine := "邮箱: " + emailTxt
		if au.Note != "" {
			idLine += " · 标签: <b>" + tgapi.Escape(au.Note) + "</b>"
		}
		card = append(card, idLine)

		bindTxt := "未绑定"
		if e.BoundInstance != "" {
			bindTxt = fmt.Sprintf("<code>%s</code> (会话 <code>%s</code>)", tgapi.Escape(e.BoundInstance), tgapi.Escape(e.SessionName))
		}
		card = append(card, "绑定实例: "+bindTxt)

		if au.HasBalance {
			card = append(card, "算力余额: "+formatCCUCompact(au))
		} else if au.AuthState == "unauthenticated" {
			card = append(card, "算力: <i>请先点击下方登录，授权后自动读取配额</i>")
		} else {
			card = append(card, "算力: <i>暂未获取到配额信息</i>")
		}

		if metaLine := formatAccountMetaLine(au); metaLine != "" {
			card = append(card, "状态: "+metaLine)
		}

		block := tgapi.QuoteBlock(strings.Join(card, "\n")) + "\n"
		if tgapi.UTF16Len(b.String())+tgapi.UTF16Len(block)+96 > tgapi.MaxMessageUTF16-64 {
			compactBlock := tgapi.QuoteBlock(strings.Join(card[:min(3, len(card))], "\n")) + "\n"
			if tgapi.UTF16Len(b.String())+tgapi.UTF16Len(compactBlock)+96 <= tgapi.MaxMessageUTF16-64 {
				block = compactBlock
			} else {
				b.WriteString("<i>… 其余账号因消息长度限制已折叠</i>\n")
				break
			}
		}
		b.WriteString(block)

		loginBtn := tgapi.InlineKeyboardButton{
			Text:         "🔑 登录/续签 " + au.Account,
			CallbackData: config.AccountCallback("acc:login:", au.Account),
		}
		if au.AuthState == "unauthenticated" {
			loginBtn.Text = "🔑 登录 " + au.Account
			loginBtn.Style = "primary"
		}
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: "🔍 详情 " + au.Account, CallbackData: config.AccountCallback("fleet:acc:", au.Account)},
			loginBtn,
		})
	}

	b.WriteString(fmt.Sprintf("\n<i>🕒 更新于 %s</i>", now.Format("15:04:05 MST")))
	if len(nav) > 0 {
		rows = append(rows, nav)
	}
	filters := make([]tgapi.InlineKeyboardButton, 0, len(accountFilters))
	for _, opts := range accountFilters {
		btn := tgapi.InlineKeyboardButton{Text: opts.label, CallbackData: "page:pool:" + opts.id + ":0"}
		if filter == opts.id {
			btn.Text = "✓ " + btn.Text
		}
		filters = append(filters, btn)
	}
	rows = append(rows, filters, []tgapi.InlineKeyboardButton{
		settingsButton("🔎 搜索账号", "fleet:search"),
		settingsButton("🤗 HF 授权", "hf:panel"),
	})
	rows = append(rows, []tgapi.InlineKeyboardButton{
		{Text: "➕ 添加新账号", CallbackData: "fleet:add_account", Style: "success"},
		{Text: "🔄 刷新配额", CallbackData: fmt.Sprintf("refresh:pool:%s:%d", filter, lo/accountsPerPage)},
		{Text: "🗂 实例管理", CallbackData: "fleet:list"},
	})
	return b.String(), &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

func formatAccountMetaLine(au colab.AccountUsage) string {
	var parts []string
	if au.AuthProvider != "" {
		prov := au.AuthProvider
		if au.AuthStorage != "" {
			prov += "/" + au.AuthStorage
		}
		parts = append(parts, "凭据 "+prov)
	}
	if au.DriveLabel != "" {
		parts = append(parts, "Drive "+au.DriveLabel)
	}
	if len(au.Sessions) > 0 {
		parts = append(parts, "活跃会话 "+strings.Join(au.Sessions, ", "))
	}
	if len(parts) == 0 {
		return ""
	}
	return "<code>" + tgapi.Escape(strings.Join(parts, " · ")) + "</code>"
}

// RenderAccountDetailCard builds the full dossier card for a single Colab account alias.
func RenderAccountDetailCard(e GlobalAccountEntry, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	au := e.Usage
	var b strings.Builder
	b.WriteString(fmt.Sprintf("<b>🗂 控制台 › 💳 账号池 › <code>%s</code></b>\n\n", tgapi.Escape(au.Account)))

	emailTxt := "<i>尚未取得邮箱</i>"
	if au.Email != "" {
		emailTxt = "<code>" + tgapi.Escape(au.Email) + "</code>"
	}
	noteTxt := "<i>无</i>"
	if au.Note != "" {
		noteTxt = "<b>" + tgapi.Escape(au.Note) + "</b>"
	}
	regTxt := "未在本地登记"
	if au.Registered {
		regTxt = "已登记"
	}
	bindTxt := "未绑定实例"
	if e.BoundInstance != "" {
		bindTxt = fmt.Sprintf("<code>%s</code>（会话 <code>%s</code>）", tgapi.Escape(e.BoundInstance), tgapi.Escape(e.SessionName))
	}

	info := []string{
		"状态: " + accountStateBadge(au) + " (" + tgapi.Escape(regTxt) + ")",
		"Google 邮箱: " + emailTxt,
		"自定义标签: " + noteTxt,
		"绑定实例: " + bindTxt,
	}
	if au.HasBalance {
		info = append(info, "算力余额: "+formatCCUCompact(au))
	}
	if au.AuthProvider != "" || au.AuthStorage != "" {
		info = append(info, fmt.Sprintf("认证方式: <code>%s</code> (<code>%s</code>)",
			tgapi.Escape(au.AuthProvider), tgapi.Escape(au.AuthStorage)))
	}
	if au.DriveLabel != "" {
		info = append(info, "Drive 状态: <code>"+tgapi.Escape(au.DriveLabel)+"</code>")
	}
	if len(au.Sessions) > 0 {
		info = append(info, "活跃会话: <code>"+tgapi.Escape(strings.Join(au.Sessions, ", "))+"</code>")
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(info, "\n")) + "\n")

	if raw := strings.TrimSpace(au.UsageRaw + "\n" + au.SessionsRaw); raw != "" {
		b.WriteString("\n" + tgapi.SafeExpandableText("<b>📜 原始 CLI 输出</b>", tgapi.CleanLogOutput(raw, ""), "", 1600) + "\n")
	}
	b.WriteString(fmt.Sprintf("\n<i>更新于 %s</i>", now.Format("15:04:05")))

	row1 := []tgapi.InlineKeyboardButton{
		{Text: "🔑 登录 / 续签 " + au.Account, CallbackData: config.AccountCallback("acc:login:", au.Account), Style: "primary"},
	}
	if e.BoundInstance != "" {
		row1 = append(row1, tgapi.InlineKeyboardButton{
			Text: "🎛 进入实例 " + e.BoundInstance, CallbackData: "fleet:use:" + e.BoundInstance, Style: "success",
		})
	} else if accountCanDeploy(e) {
		row1 = append(row1, tgapi.InlineKeyboardButton{
			Text: "➕ 用此账号建实例", CallbackData: config.AccountCallback("fleet:bind:", au.Account), Style: "success",
		})
	}
	noteRow := []tgapi.InlineKeyboardButton{settingsButton("编辑备注", config.AccountCallback("fleet:note:", au.Account))}
	if au.Note != "" {
		noteRow = append(noteRow, settingsButton("清空备注", config.AccountCallback("fleet:clear_note:", au.Account)))
	}
	rows := [][]tgapi.InlineKeyboardButton{
		row1,
		noteRow,
		{
			{Text: "🔄 刷新此账号", CallbackData: config.AccountCallback("fleet:check:", au.Account)},
			{Text: "‹ 返回账号池", CallbackData: "fleet:accounts"},
			{Text: "🗂 实例管理", CallbackData: "fleet:list"},
		},
	}
	return b.String(), &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

// RenderAddAccountGuideCard explains auto-email discovery and offers 1-tap login shortcuts.
func RenderAddAccountGuideCard(unlogged []string, nextSlot string) (string, *tgapi.InlineKeyboardMarkup) {
	guide := strings.Join([]string{
		"<b>➕ 添加或登录 Colab 账号</b>",
		"",
		"• <b>无需手动输入邮箱</b>：点击下方按钮完成 Google 授权后，系统会自动读取对应邮箱并展示在卡片中",
		"• <code>acc1</code> / <code>acc2</code> 仅是内部槽位名；已登录的旧账号点击「🔄 刷新配额」也会自动补全邮箱",
		"• 可用推荐别名，也可点击「自定义别名」填写。请在私聊中完成登录授权。",
	}, "\n")

	var rows [][]tgapi.InlineKeyboardButton
	for i, acc := range unlogged {
		if i >= 4 {
			break
		}
		if i%2 == 0 {
			rows = append(rows, nil)
		}
		rows[len(rows)-1] = append(rows[len(rows)-1], tgapi.InlineKeyboardButton{
			Text:         "🔑 登录 " + acc,
			CallbackData: config.AccountCallback("acc:login:", acc),
			Style:        "primary",
		})
	}
	if nextSlot != "" {
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{
				Text:         "➕ 一键新增并登录 " + nextSlot,
				CallbackData: config.AccountCallback("acc:login:", nextSlot),
				Style:        "success",
			},
		})
	}
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{settingsButton("自定义别名", "fleet:alias")},
		[]tgapi.InlineKeyboardButton{
			{Text: "‹ 返回账号池", CallbackData: "fleet:accounts"},
			{Text: "🗂 实例管理", CallbackData: "fleet:list"},
		},
	)
	return tgapi.QuoteBlock(guide), &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

// RenderAddInstanceGuideCard lists eligible accounts for the instance setup.
func RenderAddInstanceGuideCard(ready []GlobalAccountEntry, hasAnyLogged bool, sshPort string, page int) (string, *tgapi.InlineKeyboardMarkup) {
	body := "<b>新建独立实例</b>\n\n选择要绑定的账号。"
	if len(ready) == 0 {
		body = "<b>新建独立实例</b>\n\n当前没有已登录、未绑定且空闲的账号。"
		if !hasAnyLogged {
			body += " 请先在账号池完成登录。"
		}
	} else if sshPort != "" {
		body += "\n可用 SSH 端口包括 " + tgapi.Code(sshPort) + "。"
	}
	lo, hi, nav := pageBounds(len(ready), page, "add_instance")
	var rows [][]tgapi.InlineKeyboardButton
	if len(ready) == 0 {
		rows = append(rows, []tgapi.InlineKeyboardButton{settingsButton("添加或登录账号", "fleet:add_account")})
	}
	for _, entry := range ready[lo:hi] {
		account := entry.Usage.Account
		body += "\n\n" + formatAccountOverviewLine(entry.Usage)
		rows = append(rows, []tgapi.InlineKeyboardButton{settingsButton("选择 "+account, config.AccountCallback("fleet:bind:", account))})
	}
	if len(nav) > 0 {
		rows = append(rows, nav)
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{settingsButton("全局账号池", "fleet:accounts"), settingsButton("返回实例管理", "fleet:list")})
	return body, settingsMarkup(rows...)
}

// RenderAccountsCard builds the instance-scoped account & CCU detail card.
func RenderAccountsCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	return renderAccountsPage(snap, st, 0)
}

func renderAccountsPage(snap colab.Snapshot, st config.BotStateData, page int) (string, *tgapi.InlineKeyboardMarkup) {
	lo, hi, nav := pageBounds(len(snap.Accounts), page, "accounts")
	paged := snap.Accounts[lo:hi]
	var b strings.Builder
	b.WriteString("<b>💳 本实例账号</b>\n")
	b.WriteString(fmt.Sprintf("当前绑定账号: <code>%s</code> · 会话 <code>%s</code>\n\n",
		tgapi.Escape(st.ActiveAccount), tgapi.Escape(st.SessionName)))

	var rows [][]tgapi.InlineKeyboardButton
	for _, acc := range paged {
		tag := "▫️ 备选"
		if strings.EqualFold(acc.Account, st.ActiveAccount) {
			tag = "⭐ 当前绑定"
		}
		card := []string{
			fmt.Sprintf("<b>%s</b> (%s) · %s", tgapi.Escape(acc.Account), tag, accountStateBadge(acc)),
		}
		emailTxt := "<i>尚未登录（无邮箱记录）</i>"
		if acc.Email != "" {
			emailTxt = "<code>" + tgapi.Escape(acc.Email) + "</code>"
		}
		idLine := "邮箱: " + emailTxt
		if acc.Note != "" {
			idLine += " · 标签: <b>" + tgapi.Escape(acc.Note) + "</b>"
		}
		card = append(card, idLine)
		if acc.HasBalance {
			card = append(card, "算力余额: "+formatCCUCompact(acc))
		} else if acc.AuthState == "unauthenticated" {
			card = append(card, "算力余额: <i>登录后可查询</i>")
		} else {
			card = append(card, "算力余额: <i>尚未取得</i>")
		}
		if metaLine := formatAccountMetaLine(acc); metaLine != "" {
			card = append(card, metaLine)
		}
		block := tgapi.QuoteBlock(strings.Join(card, "\n")) + "\n"
		if tgapi.UTF16Len(b.String())+tgapi.UTF16Len(block)+96 > tgapi.MaxMessageUTF16-64 {
			compactBlock := tgapi.QuoteBlock(strings.Join(card[:min(3, len(card))], "\n")) + "\n"
			if tgapi.UTF16Len(b.String())+tgapi.UTF16Len(compactBlock)+96 <= tgapi.MaxMessageUTF16-64 {
				block = compactBlock
			} else {
				b.WriteString("<i>… 其余账号因消息长度限制已折叠</i>\n")
				break
			}
		}
		b.WriteString(block)

		loginBtn := tgapi.InlineKeyboardButton{
			Text:         "🔑 登录/续签 " + acc.Account,
			CallbackData: config.AccountCallback("acc:login:", acc.Account),
		}
		if acc.AuthState == "unauthenticated" {
			loginBtn.Style = "primary"
		}
		rows = append(rows, []tgapi.InlineKeyboardButton{
			loginBtn,
			{Text: "🔍 档案详情", CallbackData: config.AccountCallback("fleet:acc:", acc.Account)},
		})
	}

	if len(nav) > 0 {
		rows = append(rows, nav)
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{
		{Text: "🔄 刷新配额", CallbackData: "refresh:accounts"},
		{Text: "🌐 全局账号池", CallbackData: "fleet:accounts", Style: "primary"},
	})
	b.WriteString("\n<i>💡 Google 邮箱会在授权或刷新配额时自动识别，无需手动输入；<code>/note 别名 备注</code> 仅用于可选标签。</i>")
	return b.String(), appendNav(rows)
}
