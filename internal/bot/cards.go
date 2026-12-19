package bot

import (
	"context"
	"crypto/sha256"
	"fmt"
	"strconv"
	"strings"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

const (
	menuHome     = "🏠 实例总览"
	menuGrab     = "🗂 实例管理"
	menuAccounts = "💳 全局账号"
	menuHardware = "📊 硬件监控"
)

const accountsPerPage = 4

// FleetInstanceSummary captures one instance's state and latest snapshot for Layer-1 Fleet Console.
type FleetInstanceSummary struct {
	Name    string
	Config  *config.Config
	State   config.BotStateData
	Snap    colab.Snapshot
	HasSnap bool
}

// GlobalAccountEntry represents an account profile in the Layer-1 Global Account Pool.
type GlobalAccountEntry struct {
	Usage         colab.AccountUsage
	BoundInstance string
	SessionName   string
}

func pageBounds(count, page int, kind string) (int, int, []tgapi.InlineKeyboardButton) {
	pages := max(1, (count+accountsPerPage-1)/accountsPerPage)
	page = min(max(page, 0), pages-1)
	var nav []tgapi.InlineKeyboardButton
	if page > 0 {
		nav = append(nav, tgapi.InlineKeyboardButton{Text: "‹ 上一页", CallbackData: fmt.Sprintf("page:%s:%d", kind, page-1)})
	}
	if page+1 < pages {
		nav = append(nav, tgapi.InlineKeyboardButton{Text: "下一页 ›", CallbackData: fmt.Sprintf("page:%s:%d", kind, page+1)})
	}
	return page * accountsPerPage, min((page+1)*accountsPerPage, count), nav
}

// Detail pages return to the same instance or to the shared instance management panel.
func appendNav(rows [][]tgapi.InlineKeyboardButton) *tgapi.InlineKeyboardMarkup {
	rows = append(rows, []tgapi.InlineKeyboardButton{
		{Text: "‹ 实例总览", CallbackData: "tab:home", Style: "primary"},
		{Text: "🗂 控制台", CallbackData: "fleet:list"},
	})
	return &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

func appendModelSubNav(rows [][]tgapi.InlineKeyboardButton) *tgapi.InlineKeyboardMarkup {
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{
			{Text: "🔄 应用配置 (热重启)", CallbackData: "act:restart_basalt", Style: "primary"},
		},
		[]tgapi.InlineKeyboardButton{
			{Text: "‹ 模型与方案", CallbackData: "tab:models", Style: "primary"},
			{Text: "‹ 实例总览", CallbackData: "tab:home"},
		},
	)
	return &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

// RenderLoadingCard builds a lightweight, safe placeholder shown immediately on cold cache
// while remote status is fetched asynchronously. It intentionally omits state-dependent action buttons.
func RenderLoadingCard(title, hint, refreshCB, backCB, backLabel string) (string, *tgapi.InlineKeyboardMarkup) {
	body := fmt.Sprintf("<b>%s</b>\n\n%s",
		tgapi.Escape(title),
		tgapi.QuoteBlock("⏳ <b>"+tgapi.Escape(hint)+"</b>\n<i>完成后将自动更新此卡片，无需重复点击。</i>"),
	)
	var row []tgapi.InlineKeyboardButton
	if refreshCB != "" {
		row = append(row, tgapi.InlineKeyboardButton{Text: "🔄 重新同步", CallbackData: refreshCB})
	}
	if backCB != "" && backLabel != "" {
		row = append(row, tgapi.InlineKeyboardButton{Text: backLabel, CallbackData: backCB})
	}
	var rows [][]tgapi.InlineKeyboardButton
	if len(row) > 0 {
		rows = append(rows, row)
	}
	return body, &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

// RenderHardwareLoadingCard builds an immediate loading placeholder for the hardware monitor page.
func RenderHardwareLoadingCard(st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	body := fmt.Sprintf("<b>📊 硬件监控</b>\n账号 <code>%s</code> · 会话 <code>%s</code>\n\n%s",
		tgapi.Escape(st.ActiveAccount),
		tgapi.Escape(st.SessionName),
		tgapi.QuoteBlock("⏳ <b>正在采集远端 GPU 显存、温度与主机资源…</b>\n<i>通常需要 2–5 秒，采集完成后将自动刷新此卡片。</i>"),
	)
	return body, appendNav([][]tgapi.InlineKeyboardButton{
		{{Text: "🔄 重新采集", CallbackData: "refresh:hw"}},
	})
}

func yesNoIcon(ok bool) string {
	if ok {
		return "✅"
	}
	return "❌"
}

func formatRemainHours(balance, rate float64, hasBalance, hasRate bool) string {
	if !hasBalance || !hasRate || rate <= 0 || balance <= 0 {
		return ""
	}
	hrs := balance / rate
	if hrs < 1.0 {
		return "<1h"
	}
	if hrs >= 10.0 {
		return fmt.Sprintf("~%.0fh", hrs)
	}
	return fmt.Sprintf("~%.1fh", hrs)
}

func formatIdentityHTML(account, email, note string) string {
	out := tgapi.Code(account)
	if email != "" {
		out += " · " + tgapi.Code(email)
	}
	if note != "" {
		out += " [" + tgapi.Escape(note) + "]"
	}
	return out
}

func formatCCUCompact(acc colab.AccountUsage) string {
	if !acc.HasBalance {
		return ""
	}
	s := fmt.Sprintf("<code>%.1f CCU</code>", acc.Balance)
	if acc.HasRate {
		rem := formatRemainHours(acc.Balance, acc.RatePerHr, acc.HasBalance, acc.HasRate)
		if rem != "" {
			s += fmt.Sprintf(" (<code>%.1f/h</code> · <code>%s</code>)", acc.RatePerHr, tgapi.Escape(rem))
		} else {
			s += fmt.Sprintf(" (<code>%.1f/h</code>)", acc.RatePerHr)
		}
	}
	return s
}

func accountStateBadge(acc colab.AccountUsage) string {
	switch {
	case acc.ActiveG4 || acc.AnyActiveG4:
		return "🟢 G4 运行中"
	case acc.ActiveHW != "":
		return "🟡 " + tgapi.Escape(trimShortHW(acc.ActiveHW))
	case acc.AuthState == "unauthenticated":
		return "🔑 未登录"
	case acc.AuthState == "no_colab_ext":
		return "⚠️ 需 colab-ext"
	case acc.AuthState == "cli_missing":
		return "❌ 无 CLI"
	case acc.AuthState == "error":
		note := acc.AuthNote
		if note == "" {
			note = "查询异常"
		}
		return "⚠️ " + tgapi.Escape(trimShortHW(note))
	default:
		if acc.AuthState == "ok" {
			return "✅ 已登录"
		}
		return "⚪ 状态待确认"
	}
}

func formatKeepaliveSummary(ka *colab.KeepaliveResult, st config.BotStateData) string {
	if ka == nil {
		if st.KeepaliveEnabled {
			return fmt.Sprintf("⏳ 待机（每 %ds 巡检）", st.KeepaliveIntervalSec)
		}
		return "⏸ 已暂停"
	}
	switch {
	case ka.OK || ka.ExitCode == 0:
		return fmt.Sprintf("🟢 正常（间隔 <code>%ds</code>）", ka.WallGapSec)
	case ka.ExitCode == 3 || ka.Status == "idle_no_session":
		return "⚪ 待机（当前无运行中的机器）"
	case ka.ExitCode == 4 || ka.Status == "unauthenticated":
		return "🔑 待登录（需重新授权账号）"
	case ka.ExitCode == 2 || ka.Status == "missing":
		return "⚠️ 连接已断开（等待自动重连）"
	default:
		reason := ka.Status
		if reason == "" {
			reason = ka.Error
		}
		if reason == "" {
			reason = fmt.Sprintf("rc=%d", ka.ExitCode)
		}
		if len([]rune(reason)) > 48 {
			reason = string([]rune(reason)[:45]) + "..."
		}
		return fmt.Sprintf("⚠️ 异常 (<code>%s</code>)", tgapi.Escape(reason))
	}
}

func formatKeepaliveDetail(ka *colab.KeepaliveResult) string {
	if ka == nil {
		return "尚未执行过保活心跳检测"
	}
	ts := ka.Timestamp.Format("15:04:05")
	switch {
	case ka.OK || ka.ExitCode == 0:
		return fmt.Sprintf(
			"🟢 <b>保活正常</b> (<code>%s</code>)\n耗时 <code>%dms</code> · 间隔 <code>%ds</code> · 健康 <code>%s</code>\n<i>底层心跳: TFE %s / Kernel %s / Token %s</i>",
			ts, ka.RunMS, ka.WallGapSec, tgapi.Escape(ka.Health), tgapi.Escape(ka.TFE), tgapi.Escape(ka.Kernel), tgapi.Escape(ka.Token),
		)
	case ka.ExitCode == 3 || ka.Status == "idle_no_session":
		return fmt.Sprintf("⚪ <b>待机</b> (<code>%s</code>) — 当前没有运行中的机器，已跳过检测", ts)
	case ka.ExitCode == 4 || ka.Status == "unauthenticated":
		return fmt.Sprintf("🔑 <b>需要登录</b> (<code>%s</code>) — 账号登录已失效，请重新授权", ts)
	case ka.ExitCode == 2 || ka.Status == "missing":
		return fmt.Sprintf("⚠️ <b>机器已离线</b> (<code>%s</code>) — 若已开启掉线重连，将自动重新抢卡", ts)
	default:
		diag := tgapi.DiagnoseLogError(ka.Error, nil)
		if diag == "" {
			diag = ka.Error
		}
		if diag == "" {
			diag = fmt.Sprintf("rc=%d (%s)", ka.ExitCode, ka.Status)
		}
		return fmt.Sprintf("⚠️ <b>检测异常</b> (<code>%s</code>)\n<code>%s</code>", ts, tgapi.Escape(diag))
	}
}

func probeLabel(status int, detail string) string {
	if detail != "" {
		return tgapi.Escape(detail)
	}
	if status == 0 {
		return "未探测"
	}
	return fmt.Sprintf("%d", status)
}

func dualRouteSummary(snap colab.Snapshot) string {
	cfReady := snap.HealthOK && snap.ModelsOK
	sshReady := snap.SSHRoute != nil && snap.SSHRoute.OK
	switch {
	case cfReady && sshReady:
		return "🟢 CF 和 SSH 均可用"
	case cfReady:
		return "🟡 CF 可用 · SSH 回源未就绪"
	case sshReady:
		return "🟡 SSH 回源可用 · CF 未就绪"
	default:
		return "⚪ CF 和 SSH 均未就绪"
	}
}

func formatUptime(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	d = d.Round(time.Second)
	if d < time.Minute {
		return fmt.Sprintf("%ds", int(d.Seconds()))
	}
	if d < time.Hour {
		return fmt.Sprintf("%dm", int(d.Minutes()))
	}
	if d < 24*time.Hour {
		h := int(d.Hours())
		m := int(d.Minutes()) % 60
		return fmt.Sprintf("%dh%dm", h, m)
	}
	days := int(d.Hours()) / 24
	h := int(d.Hours()) % 24
	return fmt.Sprintf("%dd%dh", days, h)
}

func trimShortHW(s string) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) > 28 {
		return string(runes[:25]) + "..."
	}
	return s
}

func shortGPUName(name string) string {
	s := strings.TrimSpace(name)
	s = strings.TrimPrefix(s, "NVIDIA ")
	s = strings.TrimSuffix(s, " Server Edition")
	runes := []rune(s)
	if len(runes) > 26 {
		return string(runes[:23]) + "..."
	}
	return s
}

func formatGiB(b int64) string {
	if b <= 0 {
		return "0Gi"
	}
	g := float64(b) / float64(1<<30)
	if g >= 10 {
		return fmt.Sprintf("%.0fGi", g)
	}
	return fmt.Sprintf("%.1fGi", g)
}

func formatDiskG(b int64) string {
	if b <= 0 {
		return "0G"
	}
	g := float64(b) / float64(1<<30)
	if g >= 10 {
		return fmt.Sprintf("%.0fG", g)
	}
	return fmt.Sprintf("%.1fG", g)
}

func collectBlockers(snap colab.Snapshot) []string {
	var out []string
	envPresent := snap.Env.RuntimeLabel != ""
	if envPresent {
		if snap.Env.ColabCLIPath == "" {
			out = append(out, "未找到 colab CLI")
		} else if snap.Env.ColabExtCheckFailed {
			out = append(out, "多账号支持检测失败，请重新检测")
		} else if !snap.Env.HasColabExt {
			out = append(out, "缺少 colab-ext 多账号插件")
		}
	}

	if envPresent {
		if !snap.Env.HasBasaltKey {
			out = append(out, "未配置 BASALT_KEY（/v1/models 与对话鉴权不可用）")
		}
		if !snap.Env.HasTunnelToken {
			out = append(out, "缺少隧道凭据（cf-tunnel.token 或 SSH 隧道配置）")
		}
		if snap.Env.ManualStopLocked {
			out = append(out, "存在 manual_stop 锁文件（自动重抢已暂停，重新部署后自动清除）")
		}
	}
	return out
}

func formatAccountOverviewLine(acc colab.AccountUsage) string {
	line := fmt.Sprintf("%s · %s", formatIdentityHTML(acc.Account, acc.Email, acc.Note), accountStateBadge(acc))
	if ccu := formatCCUCompact(acc); ccu != "" {
		line += " · " + ccu
	}
	return line
}

func formatTaskOverview(task colab.TaskStatus, loc *time.Location) string {
	if task.Running {
		elapsed := formatElapsed(time.Since(task.StartedAt))
		return fmt.Sprintf("任务: 🔄 <b>%s</b> (<code>%s</code>)\n进度: <code>%s</code>",
			tgapi.Escape(task.Name), elapsed, tgapi.Escape(tgapi.Timeline(task.RecentLines)))
	}
	if task.Name == "" {
		return "任务: ⚪ 暂无运行任务"
	}
	finTag := ""
	if !task.FinishedAt.IsZero() {
		if loc != nil {
			finTag = task.FinishedAt.In(loc).Format("15:04:05")
		} else {
			finTag = task.FinishedAt.Format("15:04:05")
		}
	}
	if task.LastErr == context.Canceled.Error() {
		return fmt.Sprintf("任务: ⏹ <code>%s</code> 已取消", tgapi.Escape(task.Name))
	}
	if task.LastErr != "" {
		recentRaw := strings.Join(task.RecentLines, "\n")
		diag := tgapi.DiagnoseLogError(recentRaw, fmt.Errorf("%s", task.LastErr))
		reason := diag
		if reason == "" {
			reason = task.LastErr
		}
		if len([]rune(reason)) > 160 {
			reason = string([]rune(reason)[:157]) + "..."
		}
		if finTag != "" {
			return fmt.Sprintf("任务: ❌ <code>%s</code> (<code>%s</code>) · %s",
				tgapi.Escape(task.Name), finTag, tgapi.Escape(reason))
		}
		return fmt.Sprintf("任务: ❌ <code>%s</code> · %s", tgapi.Escape(task.Name), tgapi.Escape(reason))
	}
	if finTag != "" {
		return fmt.Sprintf("任务: ✅ <code>%s</code> · 完成于 <code>%s</code>", tgapi.Escape(task.Name), finTag)
	}
	return fmt.Sprintf("任务: ✅ <code>%s</code> · 已完成", tgapi.Escape(task.Name))
}

func displayModelAlias(snap colab.Snapshot) string {
	if s := strings.TrimSpace(snap.ModelAlias); s != "" {
		return s
	}
	if s := strings.TrimSpace(snap.Preset.Alias); s != "" {
		return s
	}
	return "qwen4"
}

func findAccountInSnapshot(snap colab.Snapshot, name string) (colab.AccountUsage, bool) {
	for _, acc := range snap.Accounts {
		if strings.EqualFold(acc.Account, name) {
			return acc, true
		}
	}
	return colab.AccountUsage{}, false
}

// RenderFleetCard renders the Layer-1 Instance Management Console.
// Running/online instances show expanded live GPU/Host/endpoint/model/account telemetry.
func RenderFleetCard(items []FleetInstanceSummary, poolAccounts []colab.AccountUsage, page int, botMode string, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	if botMode == "" {
		botMode = "polling"
	}

	acctMap := make(map[string]colab.AccountUsage, len(poolAccounts))
	for _, a := range poolAccounts {
		acctMap[strings.ToLower(a.Account)] = a
	}
	runningCount := 0
	for _, it := range items {
		for _, a := range it.Snap.Accounts {
			key := strings.ToLower(a.Account)
			if _, exists := acctMap[key]; !exists {
				acctMap[key] = a
			}
		}
		boundAU, hasBound := findAccountInSnapshot(it.Snap, it.State.ActiveAccount)
		if it.Snap.HealthOK || it.Snap.ModelsOK || (it.Snap.SSHRoute != nil && it.Snap.SSHRoute.OK) || (hasBound && boundAU.ActiveG4) || it.Snap.Task.Running || (it.Snap.Hardware != nil && it.Snap.Hardware.OK) {
			runningCount++
		}
	}

	loggedCount := 0
	measuredCount := 0
	totalCCU := 0.0
	for _, a := range acctMap {
		if a.AuthState == "ok" {
			loggedCount++
		}
		if a.HasBalance {
			totalCCU += a.Balance
			measuredCount++
		}
	}

	var b strings.Builder
	b.WriteString("<b>🗂 实例控制台</b>\n")
	summaryLine := fmt.Sprintf("实例 <b>%d/%d 运行中</b> · 账号 <b>%d/%d 已登录</b>",
		runningCount, len(items), loggedCount, len(acctMap))
	if measuredCount > 0 {
		summaryLine += fmt.Sprintf("\n算力总余量 <code>%.1f CCU</code>（%d/%d 账号）", totalCCU, measuredCount, len(acctMap))
	}
	summaryLine += "\n<i>点下方「管理」进入该实例；可独立配置模型、保活与定时。</i>"
	b.WriteString(tgapi.QuoteBlock(summaryLine) + "\n\n")

	if len(items) == 0 {
		guide := strings.Join([]string{
			"<b>👋 当前尚无配置实例</b>",
			"1. 先点下方「💳 全局账号池」完成 Google 无头登录（支持 <code>/login 别名</code>）",
			"2. 再点「➕ 新建实例」绑定账号、模型预设与独立入口",
		}, "\n")
		b.WriteString(tgapi.QuoteBlock(guide) + "\n\n")
		b.WriteString(fmt.Sprintf("<i>🕒 更新于 %s</i>", now.Format("15:04:05 MST")))
		kb := &tgapi.InlineKeyboardMarkup{
			InlineKeyboard: [][]tgapi.InlineKeyboardButton{
				{
					{Text: "💳 全局账号池", CallbackData: "fleet:accounts", Style: "primary"},
					{Text: "➕ 新建实例", CallbackData: "fleet:add", Style: "success"},
				},
				{
					{Text: "🔄 刷新", CallbackData: "fleet:refresh"},
				},
			},
		}
		return b.String(), kb
	}

	lo, hi, nav := pageBounds(len(items), page, "instances")
	var rows [][]tgapi.InlineKeyboardButton
	for _, it := range items[lo:hi] {
		snap := it.Snap
		st := it.State
		boundAU, hasBound := findAccountInSnapshot(snap, st.ActiveAccount)
		if !hasBound {
			if pooled, ok := acctMap[strings.ToLower(st.ActiveAccount)]; ok {
				boundAU = pooled
				hasBound = true
			} else {
				boundAU = colab.AccountUsage{Account: st.ActiveAccount}
			}
		}

		isOnline := snap.HealthOK && snap.ModelsOK
		isRunning := isOnline || snap.HealthOK || (snap.SSHRoute != nil && snap.SSHRoute.OK) || boundAU.ActiveG4 || snap.Task.Running || (snap.Hardware != nil && snap.Hardware.OK)
		isUnauth := hasBound && boundAU.AuthState == "unauthenticated"

		hasG4 := boundAU.ActiveG4 || (snap.Hardware != nil && snap.Hardware.OK) || (snap.Task.Running && snap.Task.G4Allocated)
		var titleBadge string
		switch {
		case snap.SSHRoute != nil && (isOnline || snap.SSHRoute.OK):
			titleBadge = fmt.Sprintf("<b>%s</b> · %s", tgapi.Escape(it.Name), dualRouteSummary(snap))
		case isOnline:
			titleBadge = fmt.Sprintf("🟢 <b>%s</b> · 接口在线", tgapi.Escape(it.Name))
			if snap.HealthLatencyMS > 0 {
				titleBadge += fmt.Sprintf(" · 健康 <code>200 (%dms)</code>", snap.HealthLatencyMS)
			}
		case snap.Task.Running && snap.Task.G4Allocated:
			titleBadge = fmt.Sprintf("🟢 <b>%s</b> · G4 已抢占 · 部署中 (<code>%s</code>)",
				tgapi.Escape(it.Name), formatElapsed(time.Since(snap.Task.StartedAt)))
		case snap.Task.Running:
			titleBadge = fmt.Sprintf("🟠 <b>%s</b> · %s (<code>%s</code>)",
				tgapi.Escape(it.Name), tgapi.Escape(snap.Task.Name), formatElapsed(time.Since(snap.Task.StartedAt)))
		case snap.HealthOK:
			titleBadge = fmt.Sprintf("🟡 <b>%s</b> · 隧道就绪（模型启动中）", tgapi.Escape(it.Name))
		case hasG4:
			titleBadge = fmt.Sprintf("🟢 <b>%s</b> · G4 已抢占（待启动服务 · 计费中）", tgapi.Escape(it.Name))
		case isUnauth:
			titleBadge = fmt.Sprintf("🔑 <b>%s</b> · 账号待登录", tgapi.Escape(it.Name))
		case snap.SSHRoute != nil:
			titleBadge = fmt.Sprintf("<b>%s</b> · %s", tgapi.Escape(it.Name), dualRouteSummary(snap))
		case snap.HealthErr != "" || snap.HealthStatus > 0:
			titleBadge = fmt.Sprintf("⚪ <b>%s</b> · 离线待机 (<code>%s</code>)",
				tgapi.Escape(it.Name), probeLabel(snap.HealthStatus, snap.HealthErr))
		default:
			titleBadge = fmt.Sprintf("⚪ <b>%s</b> · 离线待机", tgapi.Escape(it.Name))
		}

		accLine := "账号: " + formatIdentityHTML(st.ActiveAccount, boundAU.Email, boundAU.Note)
		if ccu := formatCCUCompact(boundAU); ccu != "" {
			accLine += " · " + ccu
		} else if isUnauth {
			accLine += " · 🔑 未登录"
		}
		accLine += fmt.Sprintf(" · 会话 <code>%s</code>", tgapi.Escape(st.SessionName))

		_, presetLabel, _, _ := resolvedModelDetail(snap, st)
		tunnelTag := snap.Env.TunnelMode
		if tunnelTag == "" {
			tunnelTag = "cf"
		}
		endpoint := snap.PublicURL
		if endpoint == "" && it.Config != nil {
			endpoint = it.Config.EffectiveDeployment().PublicURL
		}
		_, comboLabel := detectActiveCombo(snap, st)
		modelLine := fmt.Sprintf("方案: <code>%s</code> · <code>%s</code>\n入口: <code>%s</code> (<code>%s</code>)",
			tgapi.Escape(comboLabel), tgapi.Escape(presetLabel), tgapi.Escape(endpoint), tgapi.Escape(tunnelTag))

		dutyTag := "关"
		if st.ScheduleEnabled {
			dutyTag = fmt.Sprintf("%s→%s", st.ScheduleStartHHMM, st.ScheduleStopHHMM)
		}
		regrabTag := "关"
		if st.AutoRegrab {
			regrabTag = "开"
		}
		if snap.Env.ManualStopLocked {
			regrabTag += "·🔒停机锁"
		}
		schedSummaryLine := fmt.Sprintf("⏰ 值班 <code>%s</code> · ♻️ 自动重抢 <code>%s</code>", tgapi.Escape(dutyTag), tgapi.Escape(regrabTag))

		cardLines := []string{titleBadge, accLine, modelLine, schedSummaryLine}
		if isRunning {
			if hw := snap.Hardware; hw != nil && hw.OK {
				if g := hw.GPU; g != nil && g.Name != "" && g.MemTotalMiB > 0 {
					vramPct := float64(g.MemUsedMiB) * 100.0 / float64(g.MemTotalMiB)
					cardLines = append(cardLines, fmt.Sprintf(
						"🎮 GPU: <code>%s</code> · 显存 <code>%.1f/%.1fG (%.0f%%)</code> · <code>%d°C</code> · 负载 <code>%d%%</code> · <code>%.0f/%.0fW</code>",
						tgapi.Escape(shortGPUName(g.Name)),
						float64(g.MemUsedMiB)/1024, float64(g.MemTotalMiB)/1024, vramPct,
						g.TempC, g.UtilGPUPct, g.PowerW, g.PowerLimitW,
					))
				}
				var hostParts []string
				if h := hw.Host; h != nil && h.MemTotalBytes > 0 {
					hostParts = append(hostParts, fmt.Sprintf("内存 <code>%s/%s</code>", formatGiB(h.MemUsedBytes), formatGiB(h.MemTotalBytes)))
					if h.DiskTotalBytes > 0 {
						hostParts = append(hostParts, fmt.Sprintf("磁盘 <code>%s/%s (%.0f%%)</code>",
							formatDiskG(h.DiskUsedBytes), formatDiskG(h.DiskTotalBytes), h.DiskUsedPct))
					}
				}
				if sv := hw.Services; sv != nil && len(sv.TmuxSessions) > 0 {
					hostParts = append(hostParts, fmt.Sprintf("服务 <code>%s</code>", tgapi.Escape(strings.Join(sv.TmuxSessions, ", "))))
				}
				if len(hostParts) > 0 {
					cardLines = append(cardLines, "🧠 "+strings.Join(hostParts, " · "))
				}
			}
			if snap.Task.Running {
				cardLines = append(cardLines, "⏳ 进度: <code>"+tgapi.Escape(tgapi.Timeline(snap.Task.RecentLines))+"</code>")
			} else if st.KeepaliveEnabled || snap.Keepalive != nil {
				cardLines = append(cardLines, "🛡 保活: "+formatKeepaliveSummary(snap.Keepalive, st))
			}
		} else {
			if snap.Task.LastErr != "" && snap.Task.LastErr != context.Canceled.Error() {
				cardLines = append(cardLines, formatTaskOverview(snap.Task, now.Location()))
			} else if snap.Env.ManualStopLocked {
				cardLines = append(cardLines, "🔒 manual_stop 已锁定（重新部署自动解除）")
			}
		}

		block := tgapi.QuoteBlock(strings.Join(cardLines, "\n")) + "\n"
		if tgapi.UTF16Len(b.String())+tgapi.UTF16Len(block)+96 > tgapi.MaxMessageUTF16-64 {
			compactBlock := tgapi.QuoteBlock(strings.Join(cardLines[:min(3, len(cardLines))], "\n")) + "\n"
			if tgapi.UTF16Len(b.String())+tgapi.UTF16Len(compactBlock)+96 <= tgapi.MaxMessageUTF16-64 {
				block = compactBlock
			} else {
				b.WriteString("<i>… 其余条目因消息长度限制已折叠</i>\n")
				break
			}
		}
		b.WriteString(block)

		var instRow []tgapi.InlineKeyboardButton
		manageBtn := tgapi.InlineKeyboardButton{Text: "🎛 管理 " + it.Name, CallbackData: "fleet:use:" + it.Name}
		if snap.Task.Running {
			manageBtn.Style = "primary"
			cancelLbl := "⏹ 取消"
			if snap.Task.G4Allocated && isDeployTaskName(snap.Task.Name) {
				cancelLbl = "⏹ 取消(保卡)"
			}
			instRow = append(instRow,
				manageBtn,
				tgapi.InlineKeyboardButton{Text: "📜 进度", CallbackData: "i:" + it.Name + ":tab:logs:task:50", Style: "primary"},
				tgapi.InlineKeyboardButton{Text: cancelLbl, CallbackData: fmt.Sprintf("i:%s:cancel:task:%d", it.Name, snap.Task.StartedAt.UnixNano()), Style: "danger"},
			)
		} else if isRunning {
			manageBtn.Style = "primary"
			instRow = append(instRow,
				manageBtn,
				tgapi.InlineKeyboardButton{Text: "📊 硬件显存", CallbackData: "i:" + it.Name + ":tab:hw"},
			)
		} else if isUnauth {
			instRow = append(instRow, manageBtn,
				tgapi.InlineKeyboardButton{Text: "🔑 登录 " + st.ActiveAccount, CallbackData: config.AccountCallback("acc:login:", st.ActiveAccount), Style: "primary"},
			)
		} else {
			instRow = append(instRow, manageBtn,
				tgapi.InlineKeyboardButton{Text: "🚀 启动部署", CallbackData: "i:" + it.Name + ":act:deploy", Style: "success"},
			)
		}
		rows = append(rows, instRow)
	}

	b.WriteString(fmt.Sprintf("\n<i>🕒 更新于 %s</i>", now.Format("15:04:05 MST")))

	if len(nav) > 0 {
		rows = append(rows, nav)
	}
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{
			{Text: "💳 全局账号池", CallbackData: "fleet:accounts", Style: "primary"},
			{Text: "🤗 HF 授权", CallbackData: "hf:panel"},
		},
		[]tgapi.InlineKeyboardButton{
			{Text: "➕ 新建实例", CallbackData: "fleet:add", Style: "success"},
			{Text: "🔄 刷新", CallbackData: "fleet:refresh"},
		},
	)
	return b.String(), &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

// RenderGlobalAccountsCard renders the Layer-1 Global Account Pool with real Google emails,
// custom notes, CCU balances/remaining hours, bound instances, and auth controls.
func RenderGlobalAccountsCard(entries []GlobalAccountEntry, page int, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	return renderAccountPool(entries, page, "all", now)
}

var accountFilters = []struct{ id, label string }{{"all", "全部"}, {"bound", "已绑定"}, {"free", "未绑定"}, {"login", "待登录"}}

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

		var metaParts []string
		if au.AuthProvider != "" {
			prov := au.AuthProvider
			if au.AuthStorage != "" {
				prov += "/" + au.AuthStorage
			}
			metaParts = append(metaParts, "凭据 "+prov)
		}
		if au.DriveLabel != "" {
			metaParts = append(metaParts, "Drive "+au.DriveLabel)
		}
		if len(au.Sessions) > 0 {
			metaParts = append(metaParts, "活跃会话 "+strings.Join(au.Sessions, ", "))
		}
		if len(metaParts) > 0 {
			card = append(card, "状态: <code>"+tgapi.Escape(strings.Join(metaParts, " · "))+"</code>")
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
		[]tgapi.InlineKeyboardButton{
			settingsButton("自定义别名", "fleet:alias"),
		},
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

func isDeployTaskName(name string) bool {
	low := strings.ToLower(name)
	return strings.Contains(name, "部署") || strings.Contains(low, "regrab") || strings.Contains(low, "grab")
}

// RenderHomeCard renders the Layer-2 Instance Overview Dashboard with structured blockquote sections
// and 4 categorized action rows.
func RenderHomeCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	return RenderHomeCardForInstance(snap, st, "")
}

// RenderHomeCardForInstance renders the Layer-2 Instance Overview Dashboard for a known instance name.
// Passing the explicit instance name avoids guessing managed instances from SessionName prefixes.
func RenderHomeCardForInstance(snap colab.Snapshot, st config.BotStateData, instanceName string) (string, *tgapi.InlineKeyboardMarkup) {
	boundAU, hasBound := findAccountInSnapshot(snap, st.ActiveAccount)
	isUnauth := hasBound && boundAU.AuthState == "unauthenticated"

	hasG4 := boundAU.ActiveG4 || (snap.Hardware != nil && snap.Hardware.OK) || (snap.Task.Running && snap.Task.G4Allocated)
	verdict := "⚪ <b>离线待机 · 当前无 G4 机器</b>"
	switch {
	case snap.SSHRoute != nil && ((snap.HealthOK && snap.ModelsOK) || snap.SSHRoute.OK):
		verdict = "<b>" + dualRouteSummary(snap) + "</b>"
	case snap.HealthOK && snap.ModelsOK:
		verdict = "🟢 <b>G4 在线 · 接口在线</b>"
	case snap.Task.Running && snap.Task.G4Allocated:
		verdict = fmt.Sprintf("🟢 <b>G4 已抢占</b> · 🔄 正在%s", tgapi.Escape(snap.Task.Name))
	case snap.Task.Running && isDeployTaskName(snap.Task.Name):
		verdict = fmt.Sprintf("🟠 <b>G4 抢占排队中</b> · %s", tgapi.Escape(snap.Task.Name))
	case snap.Task.Running:
		verdict = fmt.Sprintf("🔄 <b>任务执行中 · %s</b>", tgapi.Escape(snap.Task.Name))
	case snap.HealthOK:
		verdict = "🟡 <b>隧道在线 · 模型加载中</b>"
	case hasG4:
		verdict = "🟢 <b>G4 机器已抢占 · 待启动服务 (计费中)</b>"
	case snap.ModelsStatus == 401:
		verdict = "🔑 <b>模型列表鉴权失败 (401)</b>"
	case isUnauth:
		verdict = "🔑 <b>绑定账号待登录</b>"
	case snap.SSHRoute != nil:
		verdict = "<b>" + dualRouteSummary(snap) + "</b>"
	case snap.HealthErr != "" || snap.ModelsErr != "" || snap.HealthStatus > 0 || snap.ModelsStatus > 0:
		verdict = "🟠 <b>接口检查异常</b>"
	}

	var b strings.Builder
	b.WriteString("<b>🖥 实例总览</b>\n" + verdict + "\n\n")

	// 1. 服务与方案
	tunnelMode := snap.Env.TunnelMode
	if tunnelMode == "" {
		tunnelMode = "cf"
	}
	alias := displayModelAlias(snap)
	_, _, modelDesc, _ := resolvedModelDetail(snap, st)
	_, activeComboLabel := detectActiveCombo(snap, st)
	applyStatus, hasDrift := configApplyStatus(snap, st)
	svcLines := []string{
		"<b>📡 当前方案与接口</b>",
		fmt.Sprintf("方案: <b>%s</b> · 别名 <code>%s</code>", tgapi.Escape(activeComboLabel), tgapi.Escape(alias)),
		fmt.Sprintf("对话: %s · <code>%s KV</code>", tgapi.Escape(modelDesc), tgapi.Escape(activeKVDtype(snap, st))),
		ragSummaryLine(snap, st),
	}
	if comfyLine := comfySummaryLine(snap, st); comfyLine != "" {
		svcLines = append(svcLines, comfyLine)
	}
	if activeAudioEnabled(snap, st) {
		aPacks := activeAudioPacks(snap, st)
		aRes := activeAudioResidency(snap, st)
		aDot := "🟢"
		if snap.Audio != nil && !snap.Audio.OK {
			aDot = "🟡"
		}
		svcLines = append(svcLines, fmt.Sprintf("语音: %s %s (%s)", aDot, tgapi.Escape(audioPackShortLabel(aPacks)), tgapi.Escape(audioResidencyShortLabel(aRes))))
	}
	if hasDrift {
		svcLines = append(svcLines, "配置状态: "+tgapi.Escape(applyStatus))
	}
	apiStatus := probeLabel(snap.HealthStatus, snap.HealthErr)
	if snap.HealthOK && snap.ModelsOK {
		apiStatus = fmt.Sprintf("🟢 正常 (%dms)", snap.HealthLatencyMS)
	} else if snap.HealthOK {
		apiStatus = "🟡 隧道通 · 模型加载中"
	}
	svcLines = append(svcLines,
		fmt.Sprintf("入口: <code>%s</code> (<code>%s</code>)", tgapi.Escape(snap.PublicURL), tgapi.Escape(tunnelMode)),
		"接口: "+apiStatus,
	)
	if outInfo := instanceOutputInfo(snap); outInfo != "" {
		svcLines = append(svcLines, outInfo)
	}
	if ssh := snap.SSHRoute; ssh != nil {
		svcLines = append(svcLines, "SSH 回源: <code>"+tgapi.Escape(ssh.URL)+"</code> · "+probeLabel(ssh.Status, ssh.Err))
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(svcLines, "\n")) + "\n\n")

	// 2. 显卡、账号与保活
	accID := formatIdentityHTML(st.ActiveAccount, boundAU.Email, boundAU.Note)
	accBadge := accountStateBadge(boundAU)
	if !hasBound {
		accBadge = "⚪ 未探测"
	}
	g4StatusLine := "G4 显卡: ⚪ <b>未分配（未计费）</b>"
	switch {
	case hasG4:
		gpuSuffix := ""
		if snap.Task.G4GPUName != "" {
			gpuSuffix = " · <code>" + tgapi.Escape(shortGPUName(snap.Task.G4GPUName)) + "</code>"
		}
		g4StatusLine = "G4 显卡: 🟢 <b>已分配（计费中）</b>" + gpuSuffix
	case snap.Task.Running && isDeployTaskName(snap.Task.Name):
		if snap.Task.AllocAttempts > 0 {
			g4StatusLine = fmt.Sprintf("G4 显卡: 🟠 <b>抢占排队中（第 %d 轮）</b>", snap.Task.AllocAttempts)
		} else {
			g4StatusLine = "G4 显卡: 🟠 <b>抢占排队中</b>"
		}
	}
	accLines := []string{
		"<b>💳 显卡、账号与保活</b>",
		g4StatusLine,
		fmt.Sprintf("账号: %s · %s", accID, accBadge),
	}
	if ccu := formatCCUCompact(boundAU); ccu != "" {
		accLines = append(accLines, fmt.Sprintf("算力: %s · 会话 <code>%s</code>", ccu, tgapi.Escape(st.SessionName)))
	} else {
		accLines = append(accLines, fmt.Sprintf("会话: <code>%s</code>", tgapi.Escape(st.SessionName)))
	}
	if hw := snap.Hardware; hw != nil && hw.OK {
		if g := hw.GPU; g != nil && g.Name != "" && g.MemTotalMiB > 0 {
			vramPct := float64(g.MemUsedMiB) * 100.0 / float64(g.MemTotalMiB)
			accLines = append(accLines, fmt.Sprintf(
				"显存: <code>%.1f/%.1fG (%.0f%%)</code> · <code>%d°C</code> · 负载 <code>%d%%</code> · <code>%.0fW</code>",
				float64(g.MemUsedMiB)/1024, float64(g.MemTotalMiB)/1024, vramPct,
				g.TempC, g.UtilGPUPct, g.PowerW,
			))
		}
		if h := hw.Host; h != nil && h.MemTotalBytes > 0 {
			accLines = append(accLines, fmt.Sprintf("主机: 内存 <code>%s/%s</code> · 磁盘 <code>%s/%s</code>",
				formatGiB(h.MemUsedBytes), formatGiB(h.MemTotalBytes),
				formatDiskG(h.DiskUsedBytes), formatDiskG(h.DiskTotalBytes)))
		}
	}
	kaSwitch := "关"
	if st.KeepaliveEnabled {
		kaSwitch = fmt.Sprintf("开(%ds)", st.KeepaliveIntervalSec)
	}
	dutySwitch := "关"
	if st.ScheduleEnabled {
		dutySwitch = fmt.Sprintf("%s→%s", st.ScheduleStartHHMM, st.ScheduleStopHHMM)
	}
	regrabTag := "关"
	if st.AutoRegrab {
		regrabTag = "开"
	}
	if snap.Env.ManualStopLocked {
		regrabTag += "·🔒停机保护"
	}
	kaLine := fmt.Sprintf("保活: %s · 自动重连 %s · 定时 %s",
		tgapi.Escape(kaSwitch), tgapi.Escape(regrabTag), tgapi.Escape(dutySwitch))
	if snap.Keepalive != nil {
		kaLine += "\n心跳: " + formatKeepaliveSummary(snap.Keepalive, st)
	}
	accLines = append(accLines, kaLine)
	b.WriteString(tgapi.QuoteBlock(strings.Join(accLines, "\n")) + "\n")

	// 4. 任务与提醒（按需展示）
	blockers := collectBlockers(snap)
	if snap.Task.Name != "" || len(blockers) > 0 {
		var misc []string
		misc = append(misc, "<b>🧩 任务与提醒</b>")
		if snap.Task.Name != "" {
			misc = append(misc, formatTaskOverview(snap.Task, snap.CollectedAt.Location()))
		}
		for _, blk := range blockers {
			misc = append(misc, "⚠️ "+tgapi.Escape(blk))
		}
		b.WriteString("\n" + tgapi.QuoteBlock(strings.Join(misc, "\n")) + "\n")
	}

	b.WriteString(fmt.Sprintf("\n<i>🕒 更新于 %s</i>", snap.CollectedAt.Format("15:04:05 MST")))

	var row1 []tgapi.InlineKeyboardButton
	switch {
	case snap.Task.Running:
		cancelLbl := "⏹ 取消任务"
		if snap.Task.G4Allocated && isDeployTaskName(snap.Task.Name) {
			cancelLbl = "⏹ 取消部署 (保卡)"
		}
		row1 = []tgapi.InlineKeyboardButton{
			{Text: "📜 查看任务进度", CallbackData: "tab:logs:task:50", Style: "primary"},
			{Text: cancelLbl, CallbackData: fmt.Sprintf("cancel:task:%d", snap.Task.StartedAt.UnixNano()), Style: "danger"},
		}
	case isUnauth:
		row1 = []tgapi.InlineKeyboardButton{
			{Text: "🔑 登录账号 " + st.ActiveAccount, CallbackData: config.AccountCallback("acc:login:", st.ActiveAccount), Style: "primary"},
			{Text: "🔄 刷新状态", CallbackData: "refresh:home"},
		}
	case snap.HealthOK && snap.ModelsOK || snap.SSHRoute != nil && snap.SSHRoute.OK:
		row1 = []tgapi.InlineKeyboardButton{
			{Text: "🔄 应用配置 (热重启)", CallbackData: "act:restart_basalt", Style: "primary"},
			{Text: "🛑 停机释放", CallbackData: "confirm:stop", Style: "danger"},
		}
	case hasG4:
		row1 = []tgapi.InlineKeyboardButton{
			{Text: "🚀 继续部署 (复用G4)", CallbackData: "act:deploy", Style: "success"},
			{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
		}
	default:
		row1 = []tgapi.InlineKeyboardButton{
			{Text: "🚀 一键部署启动", CallbackData: "act:deploy", Style: "success"},
			{Text: "🔄 刷新状态", CallbackData: "refresh:home"},
		}
	}

	rows := [][]tgapi.InlineKeyboardButton{
		row1,
		{
			{Text: "🎛 模型与方案", CallbackData: "tab:models", Style: "primary"},
			{Text: "🛡 保活与定时", CallbackData: "tab:schedule"},
		},
		{
			{Text: "📊 硬件显存", CallbackData: "tab:hw"},
			{Text: "🔗 API 与维护", CallbackData: "tab:manage"},
		},
		{
			{Text: "📜 运行日志", CallbackData: "tab:logs:basalt:50"},
			{Text: "🧪 体检测速", CallbackData: "tab:bench"},
		},
		{
			{Text: "💳 账号配额", CallbackData: "tab:accounts"},
			{Text: "‹ 实例控制台", CallbackData: "fleet:list"},
		},
	}
	instName := strings.TrimSpace(instanceName)
	if instName != "" && !strings.EqualFold(instName, "main") && config.ValidInstanceName(instName) {
		busyTag := ""
		if snap.Task.Running || hasG4 || snap.HealthOK || snap.ModelsOK || (snap.SSHRoute != nil && snap.SSHRoute.OK) {
			busyTag = " (需空闲)"
		}
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: "✏️ 重命名" + busyTag, CallbackData: "fleet:rename:" + instName},
			{Text: "🗑 删除实例" + busyTag, CallbackData: "fleet:delete:" + instName},
		})
	}
	return b.String(), &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

func renderManageCard(snap colab.Snapshot, alias string, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	base := strings.TrimRight(snap.PublicURL, "/")
	if base == "" {
		base = "https://your-domain.example.com"
	}
	boundAU, hasBound := findAccountInSnapshot(snap, st.ActiveAccount)
	accLine := formatIdentityHTML(st.ActiveAccount, boundAU.Email, boundAU.Note)
	if !hasBound {
		accLine = tgapi.Code(st.ActiveAccount)
	}
	tunnelMode := snap.Env.TunnelMode
	if tunnelMode == "" {
		tunnelMode = "cf"
	}

	infoLines := []string{
		"<b>📋 接入信息</b>",
		fmt.Sprintf("账号: %s · 会话 <code>%s</code>", accLine, tgapi.Escape(st.SessionName)),
		fmt.Sprintf("模型别名: <code>%s</code> · 隧道 <code>%s</code>", tgapi.Escape(alias), tgapi.Escape(tunnelMode)),
		fmt.Sprintf("凭据状态: 密钥 %s · 隧道 %s · HF %s",
			yesNoIcon(snap.Env.HasBasaltKey), yesNoIcon(snap.Env.HasTunnelToken), yesNoIcon(snap.Env.HasHFToken)),
	}
	if outInfo := instanceOutputInfo(snap); outInfo != "" {
		infoLines = append(infoLines, outInfo)
	}
	epLines := []string{
		"<b>🌐 API 地址（点下方按钮一键复制）</b>",
		"OpenAI 格式: <code>" + tgapi.Escape(base+"/v1") + "</code>",
		"Anthropic 格式: <code>" + tgapi.Escape(base) + "</code>",
		"健康检查: <code>" + tgapi.Escape(base+"/health") + "</code>",
	}
	if activeRAGEnabled(snap, st) {
		epLines = append(epLines,
			"向量/重排 (RAG): <code>"+tgapi.Escape(base+"/v1/embeddings")+"</code> · <code>/v1/rerank</code>",
		)
	}
	if activeComfyUIEnabled(snap, st) {
		epLines = append(epLines,
			"生图工作台 (ComfyUI): <code>"+tgapi.Escape(base+"/")+"</code>",
		)
	}
	if activeAudioEnabled(snap, st) {
		epLines = append(epLines,
			"语音 (ASR/TTS): <code>"+tgapi.Escape(base+"/v1/audio/speech")+"</code> · <code>/v1/audio/transcriptions</code>",
		)
	}
	if ssh := snap.SSHRoute; ssh != nil {
		epLines = append(epLines, dualRouteSummary(snap), "SSH 回源: <code>"+tgapi.Escape(ssh.URL+"/v1")+"</code> · "+probeLabel(ssh.Status, ssh.Err))
	}
	opsGuide := strings.Join([]string{
		"<b>🧭 按钮功能说明</b>",
		"• <b>🚀 部署启动</b>：离线时抢占或复用 G4 显卡并完整启动服务",
		"• <b>🔄 应用配置 (热重启)</b>：改完模型/生图/RAG 后点此生效，不断开显卡（约 30 秒）",
		"• <b>🩺 接口体检</b>：自动检测鉴权、对话与健康接口是否正常",
		"• <b>🔨 更新推理引擎</b>：拉取最新 Basalt 代码重新编译（升级引擎时用，耗时数分钟）",
		"• <b>🛑 停机释放</b>：释放 G4 虚拟机停止计费，并开启停机保护防止自动重抢",
	}, "\n")
	body := "<b>🔗 API 地址与维护</b>\n\n" +
		tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n" +
		tgapi.QuoteBlock(strings.Join(epLines, "\n")) + "\n\n" +
		tgapi.QuoteBlock(opsGuide)

	rows := [][]tgapi.InlineKeyboardButton{
		{
			tgapi.SafeCopyButton("📋 OpenAI", base+"/v1"),
			tgapi.SafeCopyButton("📋 Anthropic", base),
			tgapi.SafeCopyButton("📋 模型名", alias),
		},
		{
			{Text: "🚀 部署启动", CallbackData: "act:deploy", Style: "success"},
			{Text: "🔄 应用配置 (热重启)", CallbackData: "act:restart_basalt", Style: "primary"},
		},
		{
			{Text: "🩺 接口体检", CallbackData: "act:smoke"},
			{Text: "🔨 更新推理引擎", CallbackData: "act:rebuild_basalt"},
		},
		{
			{Text: "🛑 停机释放 G4", CallbackData: "confirm:stop", Style: "danger"},
		},
	}
	if tunnelMode == "both" {
		rows = append(rows, []tgapi.InlineKeyboardButton{{Text: "🔌 接入 SSH 副入口", CallbackData: "act:attach_ssh"}})
	}
	return body, appendNav(rows)
}

// RenderHardwareCard builds the dedicated remote GPU, host RAM/Disk/CPU, and service process telemetry card.
func RenderHardwareCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	hw := snap.Hardware
	acct := st.ActiveAccount
	sess := st.SessionName
	if hw != nil && hw.Account != "" {
		acct = hw.Account
	}
	if hw != nil && hw.Session != "" {
		sess = hw.Session
	}
	boundAU, _ := findAccountInSnapshot(snap, acct)
	var b strings.Builder
	b.WriteString("<b>📊 硬件监控</b>\n")
	b.WriteString(fmt.Sprintf("账号/会话: %s / <code>%s</code>\n\n",
		formatIdentityHTML(acct, boundAU.Email, boundAU.Note), tgapi.Escape(sess)))

	if hw == nil || !hw.OK {
		hasG4 := boundAU.ActiveG4 || (snap.Task.Running && snap.Task.G4Allocated)
		var rows [][]tgapi.InlineKeyboardButton
		if hasG4 {
			gpuInfo := "已抢占到 Colab G4 机器资源（正在计费）。远端服务尚未完全就绪或监控采集暂未返回，稍后可点「🔄 刷新硬件」查看显存与温度。"
			if snap.Task.G4GPUName != "" {
				gpuInfo = fmt.Sprintf("已抢占到 <code>%s</code>（正在计费）。远端部署/初始化尚未完成或服务未启动，稍后可点「🔄 刷新硬件」查看显存与温度。", tgapi.Escape(shortGPUName(snap.Task.G4GPUName)))
			}
			b.WriteString(tgapi.QuoteBlock("🟢 <b>G4 机器资源已抢占</b>\n"+gpuInfo) + "\n\n")
			b.WriteString(fmt.Sprintf("<i>🕒 采集于 %s</i>", snap.CollectedAt.Format("15:04:05 MST")))
			if snap.Task.Running {
				rows = [][]tgapi.InlineKeyboardButton{{
					{Text: "📜 任务日志", CallbackData: "tab:logs:task:50", Style: "primary"},
					{Text: "🔄 刷新硬件", CallbackData: "refresh:hw"},
				}}
			} else {
				rows = [][]tgapi.InlineKeyboardButton{{
					{Text: "🚀 继续部署 (复用G4)", CallbackData: "act:deploy", Style: "success"},
					{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
					{Text: "🔄 刷新硬件", CallbackData: "refresh:hw", Style: "primary"},
				}}
			}
			return b.String(), appendNav(rows)
		}
		if snap.Task.Running && isDeployTaskName(snap.Task.Name) {
			roundMsg := ""
			if snap.Task.AllocAttempts > 0 {
				roundMsg = fmt.Sprintf("（第 %d 轮尝试）", snap.Task.AllocAttempts)
			}
			b.WriteString(tgapi.QuoteBlock("🟠 <b>正在抢占 G4 机器资源"+roundMsg+"</b>\n尚未分配到显卡，请等待部署卡片更新。") + "\n\n")
			b.WriteString(fmt.Sprintf("<i>🕒 采集于 %s</i>", snap.CollectedAt.Format("15:04:05 MST")))
			rows = [][]tgapi.InlineKeyboardButton{{
				{Text: "📜 任务日志", CallbackData: "tab:logs:task:50", Style: "primary"},
				{Text: "🔄 刷新硬件", CallbackData: "refresh:hw"},
			}}
			return b.String(), appendNav(rows)
		}
		reason := "当前无活跃的 Colab G4 运行实例（未计费），未获取到远端硬件信息。"
		if hw != nil && hw.Error != "" {
			diag := tgapi.DiagnoseLogError(hw.Error, nil)
			if diag != "" {
				reason = diag
			} else {
				reason = hw.Error
			}
		}
		b.WriteString(tgapi.QuoteBlock("⚪ "+tgapi.Escape(reason)) + "\n\n")
		b.WriteString(fmt.Sprintf("<i>🕒 采集于 %s</i>", snap.CollectedAt.Format("15:04:05 MST")))
		rows = [][]tgapi.InlineKeyboardButton{
			{
				{Text: "🚀 部署启动", CallbackData: "act:deploy", Style: "success"},
				{Text: "📜 启动日志", CallbackData: "tab:logs:boot:50"},
				{Text: "🔄 刷新硬件", CallbackData: "refresh:hw", Style: "primary"},
			},
		}
		return b.String(), appendNav(rows)
	}

	if g := hw.GPU; g != nil && g.Name != "" {
		gpuTitle := "<b>🎮 GPU</b>"
		metaParts := []string{}
		if g.DriverVersion != "" {
			metaParts = append(metaParts, "驱动 "+g.DriverVersion)
		}
		if g.CUDAVersion != "" {
			metaParts = append(metaParts, "CUDA "+g.CUDAVersion)
		}
		var gpuLines []string
		gpuLines = append(gpuLines, gpuTitle)
		if len(metaParts) > 0 {
			gpuLines = append(gpuLines, fmt.Sprintf("• %s (<code>%s</code>)", tgapi.Escape(g.Name), tgapi.Escape(strings.Join(metaParts, " · "))))
		} else {
			gpuLines = append(gpuLines, "• "+tgapi.Escape(g.Name))
		}
		vramRatio := 0.0
		if g.MemTotalMiB > 0 {
			vramRatio = float64(g.MemUsedMiB) / float64(g.MemTotalMiB)
		}
		gpuLines = append(gpuLines,
			fmt.Sprintf("• 显存：<code>%d / %d MiB</code>（余 <code>%d MiB</code>）", g.MemUsedMiB, g.MemTotalMiB, g.MemFreeMiB),
			"  显存已用 <code>"+tgapi.ProgressBar(vramRatio, 10)+"</code>",
			fmt.Sprintf("• 温度 <code>%d°C</code> · P-State <code>%s</code> · GPU 活跃率 <code>%d%%</code> · 显存读写活跃率 <code>%d%%</code>",
				g.TempC, tgapi.Escape(g.PState), g.UtilGPUPct, g.UtilMemPct),
		)
		pwrLine := fmt.Sprintf("• 功耗 <code>%.2f W</code> / 上限 <code>%.2f W</code>", g.PowerW, g.PowerLimitW)
		if g.ClockSMMHz > 0 {
			pwrLine += fmt.Sprintf(" · SM <code>%dMHz</code>", g.ClockSMMHz)
		}
		gpuLines = append(gpuLines, pwrLine)
		b.WriteString(tgapi.QuoteBlock(strings.Join(gpuLines, "\n")) + "\n\n")
	}

	if h := hw.Host; h != nil {
		memRatio := 0.0
		if h.MemTotalBytes > 0 {
			memRatio = float64(h.MemUsedBytes) / float64(h.MemTotalBytes)
		}
		diskRatio := h.DiskUsedPct / 100.0
		if diskRatio <= 0 && h.DiskTotalBytes > 0 {
			diskRatio = float64(h.DiskUsedBytes) / float64(h.DiskTotalBytes)
		}
		diskLine := fmt.Sprintf("• 磁盘 (<code>%s</code>)：<code>%s / %s</code>（余 <code>%s</code> · <code>%.1f%%</code>）",
			tgapi.Escape(h.DiskMount), formatDiskG(h.DiskUsedBytes), formatDiskG(h.DiskTotalBytes),
			formatDiskG(h.DiskFreeBytes), h.DiskUsedPct)
		if h.ModelBytes > 0 {
			diskLine += fmt.Sprintf(" · 权重 <code>%s</code>", formatGiB(h.ModelBytes))
		}
		if h.ComfyModelBytes > 0 {
			diskLine += fmt.Sprintf(" · 生图 <code>%s</code>", formatGiB(h.ComfyModelBytes))
		}
		hostLines := []string{
			"<b>🧠 主机资源</b>",
			fmt.Sprintf("• 内存：<code>%s / %s</code>（缓存 <code>%s</code> · 可用 <code>%s</code>）",
				formatGiB(h.MemUsedBytes), formatGiB(h.MemTotalBytes),
				formatGiB(h.MemCacheBytes), formatGiB(h.MemAvailBytes)),
			"  内存已用 <code>" + tgapi.ProgressBar(memRatio, 10) + "</code>",
			diskLine,
			"  磁盘已用 <code>" + tgapi.ProgressBar(diskRatio, 10) + "</code>",
		}
		if len(h.ModelFiles) > 1 {
			names := make([]string, 0, min(len(h.ModelFiles), 3))
			for _, mf := range h.ModelFiles[:min(len(h.ModelFiles), 3)] {
				names = append(names, fmt.Sprintf("%s (%s)", mf.Name, formatDiskG(mf.Bytes)))
			}
			more := ""
			if len(h.ModelFiles) > 3 {
				more = fmt.Sprintf(" 等 %d 个", len(h.ModelFiles))
			}
			hostLines = append(hostLines, fmt.Sprintf("• 权重文件：<code>%s%s</code>（可点清理释放空间）", tgapi.Escape(strings.Join(names, ", ")), more))
		}
		hostLines = append(hostLines, fmt.Sprintf("• CPU：<code>%d 核</code> · Load <code>%.2f / %.2f / %.2f</code> · 运行 <code>%s</code>",
			h.CPUCores, h.Load1m, h.Load5m, h.Load15m,
			formatUptime(time.Duration(h.UptimeSec)*time.Second)))
		b.WriteString(tgapi.QuoteBlock(strings.Join(hostLines, "\n")) + "\n\n")
	}

	if sv := hw.Services; sv != nil {
		portBadge := "🔴 未监听"
		if sv.Port18060Open {
			portBadge = "🟢 18060 监听中"
		}
		tmuxTxt := "无"
		if len(sv.TmuxSessions) > 0 {
			tmuxTxt = strings.Join(sv.TmuxSessions, ", ")
		}
		svcLines := []string{
			"<b>⚙️ 服务与进程</b>",
			fmt.Sprintf("• tmux: <code>%s</code> · 端口: %s", tgapi.Escape(tmuxTxt), portBadge),
		}
		if sv.BootReady != nil {
			var extras []string
			if sv.BootReady.KVDtype != "" {
				extras = append(extras, sv.BootReady.KVDtype+" KV")
			}
			if sv.BootReady.RAGEnabled {
				extras = append(extras, "RAG")
			}
			if sv.BootReady.ComfyUIEnabled {
				if sv.BootReady.ComfyUIPacks != "" {
					extras = append(extras, "ComfyUI:"+sv.BootReady.ComfyUIPacks)
				} else {
					extras = append(extras, "ComfyUI")
				}
			}
			readySuffix := ""
			if len(extras) > 0 {
				readySuffix = " · " + strings.Join(extras, " · ")
			}
			svcLines = append(svcLines, fmt.Sprintf("• 就绪信息: <code>%s</code> · <code>%s</code> (<code>%s%s</code>)",
				tgapi.Escape(sv.BootReady.Alias), tgapi.Escape(sv.BootReady.Model), tgapi.Escape(sv.BootReady.TunnelMode), tgapi.Escape(readySuffix)))
		}
		for _, pr := range sv.Processes {
			svcLines = append(svcLines, fmt.Sprintf("• <code>%s</code> (pid <code>%d</code>): RSS <code>%.0f MiB</code> · CPU <code>%.1f%%</code> · <code>%s</code>",
				tgapi.Escape(pr.Name), pr.PID, pr.RSSMiB, pr.CPUPct, tgapi.Escape(pr.Elapsed)))
		}
		b.WriteString(tgapi.QuoteBlock(strings.Join(svcLines, "\n")) + "\n\n")
	}

	b.WriteString(fmt.Sprintf("<i>🕒 采集于 %s</i>", snap.CollectedAt.Format("15:04:05 MST")))

	rows := [][]tgapi.InlineKeyboardButton{
		{
			{Text: "🔄 刷新硬件", CallbackData: "refresh:hw", Style: "primary"},
			{Text: "🧹 清理旧权重", CallbackData: "act:prune_models"},
		},
		{
			{Text: "🔄 热重启", CallbackData: "act:restart_basalt"},
			{Text: "📜 日志", CallbackData: "tab:logs:basalt:50"},
		},
	}
	return b.String(), appendNav(rows)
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
		var extras []string
		if acc.AuthProvider != "" {
			stPart := acc.AuthProvider
			if acc.AuthStorage != "" {
				stPart += "/" + acc.AuthStorage
			}
			extras = append(extras, "凭据 "+stPart)
		}
		if acc.DriveLabel != "" {
			extras = append(extras, "Drive "+acc.DriveLabel)
		}
		if len(acc.Sessions) > 0 {
			extras = append(extras, "会话 "+strings.Join(acc.Sessions, ", "))
		}
		if len(extras) > 0 {
			card = append(card, "<code>"+tgapi.Escape(strings.Join(extras, " · "))+"</code>")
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

func instanceOutputInfo(snap colab.Snapshot) string {
	if snap.MaxContextTokens <= 0 {
		return ""
	}
	return fmt.Sprintf("上下文窗口: <code>%d tokens</code>", snap.MaxContextTokens)
}

func activeKVDtype(snap colab.Snapshot, st config.BotStateData) string {
	if kv, ok := config.NormalizeKVDtype(st.KVDtype); ok {
		return kv
	}
	if kv, ok := config.NormalizeKVDtype(snap.KVDtype); ok {
		return kv
	}
	return "int8"
}

func displayRAGAliases(snap colab.Snapshot) (string, string) {
	embedAlias := strings.TrimSpace(snap.EmbedAlias)
	if embedAlias == "" && snap.RAG != nil {
		embedAlias = strings.TrimSpace(snap.RAG.Embed.Alias)
	}
	if embedAlias == "" {
		embedAlias = "qwen3-embed"
	}
	rerankAlias := strings.TrimSpace(snap.RerankAlias)
	if rerankAlias == "" && snap.RAG != nil {
		rerankAlias = strings.TrimSpace(snap.RAG.Rerank.Alias)
	}
	if rerankAlias == "" {
		rerankAlias = "qwen3-rerank"
	}
	return embedAlias, rerankAlias
}

func activeRAGEnabled(snap colab.Snapshot, st config.BotStateData) bool {
	if rag, ok := config.NormalizeRAGEnabled(st.RAGEnabled); ok {
		return rag == "1"
	}
	if snap.RAG != nil {
		return snap.RAG.Enabled
	}
	if snap.EmbedAlias != "" || snap.RerankAlias != "" {
		return snap.RAGEnabled
	}
	if strings.Contains(snap.EngineFeatures, "RAG 关") {
		return false
	}
	return true
}

func ragStatusDot(ok bool) string {
	if ok {
		return "🟢"
	}
	return "🔴"
}

func ragSummaryLine(snap colab.Snapshot, st config.BotStateData) string {
	embedAlias, rerankAlias := displayRAGAliases(snap)
	if snap.RAG != nil && snap.RAG.Enabled {
		if snap.RAG.Embed.Alias != "" {
			embedAlias = snap.RAG.Embed.Alias
		}
		if snap.RAG.Rerank.Alias != "" {
			rerankAlias = snap.RAG.Rerank.Alias
		}
		return fmt.Sprintf("RAG: %s <code>%s</code> · %s <code>%s</code>",
			ragStatusDot(snap.RAG.Embed.OK), tgapi.Escape(embedAlias),
			ragStatusDot(snap.RAG.Rerank.OK), tgapi.Escape(rerankAlias))
	}
	if activeRAGEnabled(snap, st) {
		return fmt.Sprintf("RAG: ⚪ 已启用 (<code>%s</code> · <code>%s</code>)",
			tgapi.Escape(embedAlias), tgapi.Escape(rerankAlias))
	}
	return "RAG: ⚪ 关闭"
}

func activeComfyUIEnabled(snap colab.Snapshot, st config.BotStateData) bool {
	if v, ok := config.NormalizeComfyUIEnabled(st.ComfyUIEnabled); ok {
		return v == "1"
	}
	if snap.ComfyUI != nil {
		return snap.ComfyUI.Enabled
	}
	return snap.ComfyUIEnabled
}

func activeComfyUIPacks(snap colab.Snapshot, st config.BotStateData) string {
	if p, ok := config.NormalizeComfyUIPacks(st.ComfyUIPacks); ok {
		return p
	}
	if snap.ComfyUI != nil && snap.ComfyUI.Packs != "" {
		return snap.ComfyUI.Packs
	}
	if p, ok := config.NormalizeComfyUIPacks(snap.ComfyUIPacks); ok {
		return p
	}
	return "all"
}

func comfySummaryLine(snap colab.Snapshot, st config.BotStateData) string {
	packs := activeComfyUIPacks(snap, st)
	if snap.ComfyUI != nil && snap.ComfyUI.Enabled {
		if snap.ComfyUI.Packs != "" {
			packs = snap.ComfyUI.Packs
		}
		return fmt.Sprintf("ComfyUI: %s <code>%s</code> · 同域 <code>/</code>",
			ragStatusDot(snap.ComfyUI.OK), tgapi.Escape(comfyPackShortLabel(packs)))
	}
	if activeComfyUIEnabled(snap, st) {
		return fmt.Sprintf("ComfyUI: ⚪ 已启用 (<code>%s</code>)", tgapi.Escape(comfyPackShortLabel(packs)))
	}
	return ""
}

func activeAudioEnabled(snap colab.Snapshot, st config.BotStateData) bool {
	if v, ok := config.NormalizeAudioEnabled(st.AudioEnabled); ok {
		return v == "1"
	}
	if snap.Audio != nil {
		return snap.Audio.Enabled
	}
	return snap.AudioEnabled
}

func activeAudioPacks(snap colab.Snapshot, st config.BotStateData) string {
	if p, ok := config.NormalizeAudioPacks(st.AudioPacks); ok {
		return p
	}
	if snap.Audio != nil && snap.Audio.Packs != "" {
		if p, ok := config.NormalizeAudioPacks(snap.Audio.Packs); ok {
			return p
		}
	}
	if p, ok := config.NormalizeAudioPacks(snap.AudioPacks); ok {
		return p
	}
	return "standard"
}

func audioPackShortLabel(packs string) string {
	switch strings.ToLower(strings.TrimSpace(packs)) {
	case "standard", "":
		return "标准(ASR+TTS+克隆)"
	case "full":
		return "全套(+音色设计)"
	case "asr":
		return "仅STT(Qwen3-ASR)"
	case "tts":
		return "仅TTS(合成+克隆)"
	case "tts_basic":
		return "仅TTS(基础9音色)"
	default:
		return packs
	}
}

func activeAudioResidency(snap colab.Snapshot, st config.BotStateData) string {
	if r, ok := config.NormalizeAudioResidency(st.AudioResidency); ok {
		return r
	}
	if snap.Audio != nil && snap.Audio.Residency != "" {
		if r, ok := config.NormalizeAudioResidency(snap.Audio.Residency); ok {
			return r
		}
	}
	if r, ok := config.NormalizeAudioResidency(snap.AudioResidency); ok {
		return r
	}
	return "ondemand"
}

func audioResidencyShortLabel(r string) string {
	if strings.EqualFold(strings.TrimSpace(r), "resident") {
		return "常驻GPU · 不卸载"
	}
	return "按需加载 · 120s卸载"
}

// audioResidentBudgetConflict mirrors boot_g4.resolve_audio_residency: returns a Chinese
// explanation when resident audio cannot fit alongside the current model/RAG/ComfyUI reserve.
func audioResidentBudgetConflict(snap colab.Snapshot, st config.BotStateData, packs string) string {
	models := audioPackModelCount(packs)
	if models <= 0 {
		return ""
	}
	audioGiB := float64(models) * 4.3
	_, _, _, modelFile := resolvedModelDetail(snap, st)
	isMXFP8 := config.IsMXFP8Model(modelFile, snap.Env.ModelHFRepo)
	basaltGiB := 32.0
	if isMXFP8 {
		basaltGiB = 57.6
	}
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	ragGiB := 0.0
	reserveGiB := 0.0
	if ragOn {
		if comfyOn {
			ragGiB = 7.5
		} else {
			ragGiB = 10.5
		}
	}
	if comfyOn {
		reserveGiB = comfyReserveGiB(activeComfyUIPacks(snap, st), ragOn)
	}
	remaining := 95.6 - basaltGiB - ragGiB - reserveGiB - audioGiB
	if remaining >= 16.0 {
		return ""
	}
	tag := ""
	if isMXFP8 {
		tag += " MXFP8"
	}
	if comfyOn {
		tag += fmt.Sprintf(" ComfyUI预留%.0fG", reserveGiB)
	}
	return fmt.Sprintf("%s显存预算不足：模型%.1fG + RAG%.1fG + 常驻语音%.1fG(%d模型) 仅剩%.1fG &lt; 16G 工作区%s",
		tag, basaltGiB, ragGiB, audioGiB, models, remaining, "")
}

var comfyPackMeta = map[string][]string{
	"all":        {"qwen_image", "ltx25"},
	"adult_omni": {"qwen_image_unc", "ltx25_unc"},
	"omni_img":   {"qwen_image_unc", "noobai"},
	"adult":      {"chroma", "illustrious", "wan22_hq"},
	"adult_fp8":  {"chroma", "illustrious", "wan22_fp8"},
	"adult_img":  {"chroma", "illustrious"},
	"anime":      {"noobai", "wan22_hq"},
	"photo":      {"chroma", "wan22_hq"},
}

var comfyImagePackOrder = []string{"qwen_image_unc", "qwen_image", "chroma", "illustrious", "noobai", "anima", "zimage", "krea2"}
var comfyVideoPackOrder = []string{"wan22_hq", "wan22_fp8", "ltx25_unc", "ltx25"}
var comfyMetaCanonicalOrder = []string{"all", "adult_omni", "omni_img", "adult", "adult_fp8", "adult_img", "anime", "photo"}

// Approximate download size in decimal GB for each individual ComfyUI pack (mirrors boot_g4.COMFYUI_PACK_SPECS).
var comfyPackDiskGB = map[string]float64{
	"qwen_image":     24.3,
	"qwen_image_unc": 24.9,
	"krea2":          35.4,
	"ltx25":          40.0,
	"ltx25_unc":      37.7,
	"chroma":         23.3,
	"illustrious":    6.9,
	"noobai":         7.1,
	"anima":          5.6,
	"zimage":         20.7,
	"wan22_hq":       66.6,
	"wan22_fp8":      69.0,
}

// comfyPackSharedEncoderDeductionGB subtracts shared text encoders/VAEs/upscalers when packs are co-selected.
func comfyPackDiskGiB(packs string) float64 {
	tokens := comfyPackTokens(packs)
	has := map[string]bool{}
	total := 0.0
	for _, t := range tokens {
		has[t] = true
		total += comfyPackDiskGB[t]
	}
	// Qwen-Image 2.1 SFW & Uncensored share Qwen3-VL-8B INT8 (9.35G) + VAE (0.68G) = ~10.0G.
	if has["qwen_image"] && has["qwen_image_unc"] {
		total -= 10.0
	}
	// Wan2.2 FP16 & FP8 share UMT5 (6.73G) + VAE (0.25G) + I2V LoRAs (2.45G) = ~9.4G.
	if has["wan22_hq"] && has["wan22_fp8"] {
		total -= 9.4
	}
	// LTX-2.5 Official & Uncensored share spatial/temporal upscalers (~1.26G).
	if has["ltx25"] && has["ltx25_unc"] {
		total -= 1.26
	}
	if total < 0 {
		return 0
	}
	return total
}

// resourceEstimate summarizes predicted GPU VRAM, elastic KV room, and NVMe disk footprint for the current combo.
type resourceEstimate struct {
	TotalVRAMGiB    float64
	LLMVRAMGiB      float64
	RAGVRAMGiB      float64
	ComfyReserveGiB float64
	AudioVRAMGiB    float64
	KVFreeGiB       float64
	DiskTotalGiB    float64
	DiskLimitGiB    float64
	VRAMLevel       string // "🟢 充裕" / "🟡 偏紧" / "🔴 会挤爆"
	DiskLevel       string // "🟢 充裕" / "🟡 偏紧" / "🔴 会爆盘"
	Warnings        []string
}

func estimateComboResources(snap colab.Snapshot, st config.BotStateData) resourceEstimate {
	const totalVRAM = 95.6
	const usableDisk = 185.0 // Colab G4 /content overlay (~236G total, ~50G OS/CUDA/venvs)

	_, _, _, modelFile := resolvedModelDetail(snap, st)
	isMXFP8 := config.IsMXFP8Model(modelFile, snap.Env.ModelHFRepo)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	comfyTokens := comfyPackTokens(comfyPacks)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)
	activeKV := activeKVDtype(snap, st)

	est := resourceEstimate{
		TotalVRAMGiB: totalVRAM,
		DiskLimitGiB: usableDisk,
	}

	// 1. LLM VRAM & Disk
	if isMXFP8 {
		est.LLMVRAMGiB = 41.0
		est.DiskTotalGiB += 61.9
	} else {
		est.LLMVRAMGiB = 22.0
		lowFile := strings.ToLower(modelFile)
		if strings.Contains(lowFile, "q8ple") || strings.Contains(lowFile, "q8_0") {
			est.DiskTotalGiB += 44.6
		} else {
			est.DiskTotalGiB += 34.4
		}
	}

	// 2. RAG VRAM & Disk
	if ragOn {
		if comfyOn {
			est.RAGVRAMGiB = 7.5
			est.DiskTotalGiB += 6.8
		} else {
			est.RAGVRAMGiB = 10.5
			est.DiskTotalGiB += 8.7
		}
	}

	// 3. ComfyUI Reserve VRAM & Disk
	if comfyOn && len(comfyTokens) > 0 {
		est.ComfyReserveGiB = comfyReserveGiB(comfyPacks, ragOn)
		est.DiskTotalGiB += comfyPackDiskGiB(comfyPacks)
	}

	// 4. Audio VRAM & Disk
	if audioOn {
		nModels := audioPackModelCount(audioPacks)
		est.DiskTotalGiB += float64(nModels) * 4.5
		if audioRes == "resident" {
			est.AudioVRAMGiB = float64(nModels) * 4.3
		} else {
			// On-demand spawns temporary ~6G worker on demand (shared with ComfyUI reserve if enabled)
			if !comfyOn {
				est.AudioVRAMGiB = 6.0
			}
		}
	}

	est.KVFreeGiB = totalVRAM - est.LLMVRAMGiB - est.RAGVRAMGiB - est.ComfyReserveGiB - est.AudioVRAMGiB

	switch {
	case isMXFP8 && comfyOn:
		est.VRAMLevel = "🔴 显存冲突"
		est.Warnings = append(est.Warnings, "🔴 MXFP8 (41G VRAM) 不能与生图/视频共卡，应用时会自动回切 NVFP4")
	case est.KVFreeGiB < 8.0:
		est.VRAMLevel = "🔴 显存会挤爆"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🔴 剩余 KV 仅 %.1fG（&lt;8G），极易 OOM；请关闭 RAG、改语音为按需加载或减少重视频组合", est.KVFreeGiB))
	case est.KVFreeGiB < 14.0:
		est.VRAMLevel = "🟡 显存偏紧"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🟡 剩余 KV 约 %.1fG，建议 KV 用 nvfp4；若跑 Wan2.2 720p 建议关 RAG", est.KVFreeGiB))
	default:
		est.VRAMLevel = "🟢 显存充裕"
	}

	if activeKV == "fp16" && comfyOn && est.KVFreeGiB < 20.0 {
		est.Warnings = append(est.Warnings, "🟡 共卡场景选 fp16 KV 会缩短上下文窗口，建议改 nvfp4 KV")
	}

	switch {
	case est.DiskTotalGiB > usableDisk:
		est.DiskLevel = "🔴 磁盘会爆盘"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🔴 预计权重 %.1fG 超过 Colab 可用盘 (~%.0fG)，下载必然爆盘！请精简视频/生图多选", est.DiskTotalGiB, usableDisk))
	case est.DiskTotalGiB > 145.0:
		est.DiskLevel = "🟡 磁盘偏紧"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🟡 预计权重 %.1fG（上限 ~%.0fG），下载缓存空间紧张，建议只保留 1 个视频模型", est.DiskTotalGiB, usableDisk))
	default:
		est.DiskLevel = "🟢 磁盘充裕"
	}

	if warn := audioResidencyConflictWarning(snap, st); warn != "" {
		est.Warnings = append(est.Warnings, "🟡 "+strings.TrimSpace(warn)+"（启动时会自动降级为按需加载）")
	}
	return est
}

func formatResourceBudgetBlock(est resourceEstimate) []string {
	parts := []string{fmt.Sprintf("对话 %.0fG", est.LLMVRAMGiB)}
	if est.RAGVRAMGiB > 0 {
		parts = append(parts, fmt.Sprintf("RAG %.1fG", est.RAGVRAMGiB))
	}
	if est.ComfyReserveGiB > 0 {
		parts = append(parts, fmt.Sprintf("生图视频预留 %.0fG", est.ComfyReserveGiB))
	}
	if est.AudioVRAMGiB > 0 {
		parts = append(parts, fmt.Sprintf("语音 %.1fG", est.AudioVRAMGiB))
	}
	kvDisp := est.KVFreeGiB
	if kvDisp < 0 {
		kvDisp = 0
	}
	lines := []string{
		fmt.Sprintf("📊 <b>资源预估 (G4 95.6G VRAM / ~%.0fG 可用盘)</b>", est.DiskLimitGiB),
		fmt.Sprintf("显存: %s · %s · 剩余KV <code>~%.1fG</code>", est.VRAMLevel, strings.Join(parts, " + "), kvDisp),
		fmt.Sprintf("磁盘: %s · 预计总权重 <code>~%.1fG / %.0fG</code>", est.DiskLevel, est.DiskTotalGiB, est.DiskLimitGiB),
	}
	lines = append(lines, est.Warnings...)
	return lines
}

func comfyTokenFeatureDesc(id string) string {
	switch id {
	case "qwen_image_unc":
		return "<b>Qwen图·无审查</b> (25G·BF16·免HF)｜全能生图+原生指令改图，中文排版极强，4步加速，无审查"
	case "qwen_image":
		return "<b>Qwen图 2.1</b> (24G·BF16·免HF)｜正常版全能生图+原生改图，中英文文字渲染天花板，8步出图"
	case "chroma":
		return "<b>Chroma 写实</b> (23G·BF16·免HF)｜无审查长提示词写实主力，光影质感真实，支持 LoRA"
	case "illustrious":
		return "<b>二次元 v17</b> (7G·FP16·免HF)｜WAI-NSFW-Illustrious，轻快二次元/半写实全能"
	case "noobai":
		return "<b>NoobAI 二次元</b> (7G·V-Pred·免HF)｜强角色/画师标签遵循，显性二次元主力（禁商用）"
	case "anima":
		return "<b>Anima v1.2b</b> (6G·2B·免HF)｜超轻极速日系插画（8步），仅 5.6G 盘"
	case "zimage":
		return "<b>Z-Image 写实</b> (21G·BF16·免HF)｜Apache 2.0 商用写实，自然光影与人像构图强"
	case "krea2":
		return "<b>Krea2 官方</b> (35G·BF16·免HF)｜旧版官方极速生图（推荐优先用 Qwen图 2.1）"
	case "wan22_hq":
		return "<b>Wan2.2 FP16</b> (67G·无声·免HF)｜开源画质天花板，图生视频/两段式文生视频，支持4步草稿"
	case "wan22_fp8":
		return "<b>Wan2.2 FP8</b> (69G·无声·免HF)｜内置原生 T2V+I2V 双模型，省一步生图但占盘略大"
	case "ltx25_unc":
		return "<b>LTX2.5 无审查</b> (38G·带同步音频·免HF)｜Eros10+DMD 4-8步极速出片，原生人声/音效同步"
	case "ltx25":
		return "<b>LTX2.5 官方</b> (40G·带同步音频·需HF)｜官方22B音视频同步最长20s，需登录 HF 授权"
	default:
		return id
	}
}

func isComfyPackToken(p string) bool {
	p = strings.TrimSpace(strings.ToLower(p))
	for _, id := range comfyImagePackOrder {
		if p == id {
			return true
		}
	}
	for _, id := range comfyVideoPackOrder {
		if p == id {
			return true
		}
	}
	return false
}

func comfyTicketAllSelected(selected map[string]bool, want []string) bool {
	if len(selected) != len(want) {
		return false
	}
	for _, p := range want {
		if !selected[p] {
			return false
		}
	}
	return true
}

// canonicalComfySelection turns a token selection back into a canonical pack string,
// preferring named meta presets when the exact member set matches one.
func canonicalComfySelection(selected map[string]bool) string {
	for _, metaID := range comfyMetaCanonicalOrder {
		if comfyTicketAllSelected(selected, comfyPackMeta[metaID]) {
			return metaID
		}
	}
	var parts []string
	for _, id := range append(append([]string{}, comfyImagePackOrder...), comfyVideoPackOrder...) {
		if selected[id] {
			parts = append(parts, id)
		}
	}
	if len(parts) == 0 {
		return "none"
	}
	return strings.Join(parts, ",")
}

func toggleComfyPack(current, target string) string {
	target = strings.TrimSpace(strings.ToLower(target))
	if !isComfyPackToken(target) {
		return current
	}
	selected := map[string]bool{}
	for _, t := range comfyPackTokens(current) {
		if t != "" && t != "none" {
			selected[t] = true
		}
	}
	if selected[target] {
		delete(selected, target)
	} else {
		selected[target] = true
	}
	return canonicalComfySelection(selected)
}

func comfyPackTokens(packs string) []string {
	seen := map[string]bool{}
	var out []string
	add := func(p string) {
		p = strings.TrimSpace(strings.ToLower(p))
		if p == "" || p == "none" || seen[p] {
			return
		}
		if subs, ok := comfyPackMeta[p]; ok {
			for _, s := range subs {
				if !seen[s] {
					seen[s] = true
					out = append(out, s)
				}
			}
			return
		}
		seen[p] = true
		out = append(out, p)
	}
	for _, p := range strings.Split(strings.ToLower(packs), ",") {
		add(p)
	}
	return out
}

// comfyReserveGiB mirrors boot_g4 photo/heavy/wan720 VRAM reserve selection.
func comfyReserveGiB(packs string, ragOn bool) float64 {
	packList := comfyPackTokens(packs)
	heavy := containsAny(packList, "wan22_hq", "wan22_fp8")
	wan720 := heavy &&
		containsAll(packList, "wan22_hq") &&
		containsAny(packList, "noobai", "anima", "zimage", "chroma") &&
		!containsAny(packList, "illustrious", "krea2", "qwen_image", "qwen_image_unc", "ltx25", "ltx25_unc")
	switch {
	case wan720:
		if ragOn {
			return 43.0
		}
		return 52.0
	case heavy:
		if ragOn {
			return 36.0
		}
		return 42.0
	default:
		if ragOn {
			return 28.0
		}
		return 32.0
	}
}

func comfyTokenShortLabel(id string) string {
	switch id {
	case "qwen_image_unc":
		return "Qwen图·无审查"
	case "qwen_image":
		return "Qwen图 2.1"
	case "chroma":
		return "Chroma 写实"
	case "illustrious":
		return "二次元 v17"
	case "noobai":
		return "NoobAI 二次元"
	case "anima":
		return "Anima v1.2b"
	case "zimage":
		return "Z-Image 写实"
	case "krea2":
		return "Krea2 官方"
	case "wan22_hq":
		return "Wan2.2 FP16"
	case "wan22_fp8":
		return "Wan2.2 FP8"
	case "ltx25_unc":
		return "LTX2.5 无审查"
	case "ltx25":
		return "LTX2.5 官方"
	default:
		return id
	}
}

func comfyCustomPacksLabel(packs string) string {
	tokens := comfyPackTokens(packs)
	if len(tokens) == 0 {
		return "仅空壳 (不拉权重)"
	}
	parts := make([]string, 0, len(tokens))
	for _, t := range tokens {
		parts = append(parts, comfyTokenShortLabel(t))
	}
	return strings.Join(parts, " + ")
}

func comfyPackShortLabel(packs string) string {
	switch packs {
	case "adult":
		return "成人满血 (Chroma+二次元v17+Wan2.2 FP16)"
	case "adult_fp8":
		return "成人FP8双视频 (Chroma+二次元+Wan2.2 FP8)"
	case "adult_img":
		return "成人双生图 (Chroma+二次元v17)"
	case "anime":
		return "方案C 二次元 (NoobAI-XL V-Pred + Wan 720p)"
	case "photo":
		return "方案D 写实 (Chroma1-HD + Wan 720p)"
	case "all":
		return "正常全套 (Qwen图2.1+LTX-2.5音视频)"
	case "adult_omni":
		return "无审查全能带声 (Qwen图无审查+LTX2.5无审查)"
	case "omni_img":
		return "轻快无审查双图 (Qwen图无审查+NoobAI)"
	case "qwen_image":
		return "Qwen-Image 2.1 (中文/改图 BF16)"
	case "qwen_image_unc":
		return "Qwen-Image 2.1 无审查 (4步全能)"
	case "krea2":
		return "仅Krea2生图 (BF16)"
	case "ltx25":
		return "仅LTX-2.5音视频 (需HF)"
	case "ltx25_unc":
		return "LTX-2.5 无审查音视频 (免HF)"
	case "none":
		return "仅空壳 (不拉权重)"
	case "noobai":
		return "NoobAI-XL V-Pred (二次元生图)"
	case "chroma":
		return "Chroma1-HD (写实生图 BF16)"
	case "illustrious":
		return "WAI-Illustrious v17 (二次元生图)"
	case "anima":
		return "Anima Turbo v1.2b (二次元生图)"
	case "zimage":
		return "Z-Image (快速生图)"
	case "wan22_hq":
		return "Wan2.2 14B FP16 (720p 视频)"
	case "wan22_fp8":
		return "Wan2.2 14B FP8 (快速视频)"
	default:
		return comfyCustomPacksLabel(packs)
	}
}

func comfyPackDisplayLabel(packs string) string {
	switch packs {
	case "adult":
		return "成人满血 (Chroma BF16 + 二次元 v17 + Wan2.2 14B FP16 · 97G · 免HF)"
	case "adult_fp8":
		return "成人 FP8 双视频 (Chroma + 二次元 + Wan2.2 T2V/I2V FP8 · 99G · 免HF)"
	case "adult_img":
		return "仅成人双生图 (Chroma BF16 + 二次元 v17 · 30G · 免HF)"
	case "anime":
		return "方案C 二次元 (NoobAI-XL V-Pred + Wan2.2 FP16 720p · 52G 预留 · 免HF)"
	case "photo":
		return "方案D 写实 (Chroma1-HD BF16 + Wan2.2 FP16 720p · 52G 预留 · 免HF)"
	case "all":
		return "正常全套 (Qwen-Image 2.1 + LTX-2.5 音视频 · 64G · LTX 需HF)"
	case "adult_omni":
		return "无审查全能带声 (Qwen-Image 2.1 无审查 4步 + LTX-2.5 无审查音视频 · 63G · 免HF)"
	case "omni_img":
		return "轻快无审查双图 (Qwen-Image 2.1 无审查 + NoobAI 二次元 · 32G · 免HF)"
	case "qwen_image":
		return "Qwen-Image 2.1 Turbo BF16 (~24G · 中文排版/改图 · 免HF)"
	case "qwen_image_unc":
		return "Qwen-Image 2.1 无审查 Omni BF16 (~25G · 4步生图+改图 · 免HF)"
	case "krea2":
		return "仅 Krea2 生图 (Krea2 Turbo BF16 · 35G · 免HF)"
	case "ltx25":
		return "仅官方视频 (LTX-2.5 INT8 音视频 · 40G · 需HF)"
	case "ltx25_unc":
		return "LTX-2.5 无审查 v1.1 音视频 (FP8 · 38G · 免HF)"
	case "none":
		return "仅空壳 (仅启 ComfyUI 服务，不自动拉模型)"
	case "noobai":
		return "NoobAI-XL V-Pred 二次元生图 (~7G · 免HF)"
	case "chroma":
		return "Chroma1-HD 写实生图 BF16 (~23G · 免HF)"
	case "illustrious":
		return "WAI-Illustrious v17 二次元生图 (~6.9G · 免HF)"
	case "anima":
		return "Anima Turbo 二次元生图 (~5.6G · 免HF)"
	case "zimage":
		return "Z-Image Turbo 生图 (~20.7G · 免HF)"
	case "wan22_hq":
		return "Wan2.2 14B FP16 视频 (~66.6G · 免HF)"
	case "wan22_fp8":
		return "Wan2.2 14B FP8 视频 (~69G · 免HF)"
	default:
		return "自定义组合 (" + comfyCustomPacksLabel(packs) + ")"
	}
}

func containsAny(list []string, values ...string) bool {
	for _, v := range list {
		for _, x := range values {
			if v == x {
				return true
			}
		}
	}
	return false
}

func containsAll(list []string, values ...string) bool {
	for _, x := range values {
		found := false
		for _, v := range list {
			if v == x {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func audioPackModelCount(packs string) int {
	groups := map[string][]string{
		"standard":   {"qwen3-asr", "qwen3-tts", "qwen3-tts-clone"},
		"full":       {"qwen3-asr", "qwen3-tts", "qwen3-tts-clone", "qwen3-tts-design"},
		"asr":        {"qwen3-asr"},
		"tts":        {"qwen3-tts", "qwen3-tts-clone"},
		"tts_basic":  {"qwen3-tts"},
		"tts_design": {"qwen3-tts-design"},
	}
	knownModels := map[string]bool{"qwen3-asr": true, "qwen3-tts": true, "qwen3-tts-clone": true, "qwen3-tts-design": true}
	seen := map[string]bool{}
	for _, part := range strings.Split(strings.TrimSpace(strings.ToLower(packs)), ",") {
		p := strings.TrimSpace(part)
		if p == "" || p == "none" {
			continue
		}
		if g, ok := groups[p]; ok {
			for _, m := range g {
				seen[m] = true
			}
		} else if knownModels[p] {
			seen[p] = true
		}
	}
	return len(seen)
}

func audioResidencyConflictWarning(snap colab.Snapshot, st config.BotStateData) string {
	if !activeAudioEnabled(snap, st) || activeAudioResidency(snap, st) != "resident" {
		return ""
	}
	reason := audioResidentBudgetConflict(snap, st, activeAudioPacks(snap, st))
	if reason == "" {
		return ""
	}
	return "⚠️ " + reason + "（已按你的选择保留常驻显存，如遇 OOM 可切回按需加载）"
}

type comboSpec struct {
	ID             string
	Label          string
	ButtonText     string
	SelectedText   string
	ModelPreset    string
	KVDtype        string
	RAGEnabled     string
	ComfyUIEnabled string
	ComfyUIPacks   string
	Toast          string
}

func (c comboSpec) Apply(st *config.BotStateData) {
	st.ModelPreset = c.ModelPreset
	st.ModelPresetSelected = true
	st.KVDtype = c.KVDtype
	st.RAGEnabled = c.RAGEnabled
	st.ComfyUIEnabled = c.ComfyUIEnabled
	if c.ComfyUIEnabled == "1" {
		st.ComfyUIPacks = c.ComfyUIPacks
		// Prevent VRAM overflow when switching into a heavy Wan2.2 preset while resident audio was active.
		if config.ComfyUIPacksHasHeavyVideo(c.ComfyUIPacks) && strings.EqualFold(strings.TrimSpace(st.AudioResidency), "resident") {
			st.AudioResidency = "ondemand"
		}
	}
}

func (c comboSpec) Matches(presetID, kv string, ragOn, comfyOn bool, comfyPacks string) bool {
	wantRAG := c.RAGEnabled == "1"
	wantComfy := c.ComfyUIEnabled == "1"
	if presetID != c.ModelPreset || kv != c.KVDtype || ragOn != wantRAG || comfyOn != wantComfy {
		return false
	}
	if wantComfy && comfyPacks != c.ComfyUIPacks {
		return false
	}
	return true
}

var builtinCombos = []comboSpec{
	{
		ID:             "plan_omni_unc",
		Label:          "🔥 无审查 · 全能带声",
		ButtonText:     "🔥 无审查 · 全能带声",
		SelectedText:   "✅ 无审查 · 全能带声",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "1",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "adult_omni",
		Toast:          "已选无审查全能带声（Qwen图无审查+LTX2.5无审查+RAG，免HF），点「应用配置」生效",
	},
	{
		ID:             "plan_a",
		Label:          "⚡ 正常 · 全能带声",
		ButtonText:     "⚡ 正常 · 全能带声",
		SelectedText:   "✅ 正常 · 全能带声",
		ModelPreset:    "official-nvfp4",
		KVDtype:        "nvfp4",
		RAGEnabled:     "1",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "all",
		Toast:          "已选正常全能带声（Swift+Qwen图2.1+LTX2.5+RAG），点「应用配置」生效",
	},
	{
		ID:             "plan_c_anime",
		Label:          "🌸 二次元 · 720p顶配",
		ButtonText:     "🌸 二次元 · 720p顶配",
		SelectedText:   "✅ 二次元 · 720p顶配",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "0",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "anime",
		Toast:          "已选二次元 720p 顶配（NoobAI+Wan2.2 FP16），点「应用配置」生效",
	},
	{
		ID:             "plan_d_photo",
		Label:          "📷 写实 · 720p顶配",
		ButtonText:     "📷 写实 · 720p顶配",
		SelectedText:   "✅ 写实 · 720p顶配",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "0",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "photo",
		Toast:          "已选写实 720p 顶配（Chroma1-HD+Wan2.2 FP16），点「应用配置」生效",
	},
	{
		ID:             "plan_b_adult",
		Label:          "🔞 成人经典 · 双图+Wan",
		ButtonText:     "🔞 成人经典 · 双图+Wan",
		SelectedText:   "✅ 成人经典 · 双图+Wan",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "0",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "adult",
		Toast:          "已选成人经典（Chroma+二次元v17+Wan2.2 FP16），点「应用配置」生效",
	},
	{
		ID:             "plan_img_rag",
		Label:          "🎨 轻快纯生图 + RAG",
		ButtonText:     "🎨 轻快纯生图 + RAG",
		SelectedText:   "✅ 轻快纯生图 + RAG",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "1",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "omni_img",
		Toast:          "已选轻快纯生图+RAG（Qwen图无审查+NoobAI，无视频省盘），点「应用配置」生效",
	},
	{
		ID:             "pure_unbound",
		Label:          "🔓 纯对话 · 无审查62G",
		ButtonText:     "🔓 纯对话 · 无审查62G",
		SelectedText:   "✅ 纯对话 · 无审查62G",
		ModelPreset:    "unbound-mxfp8",
		KVDtype:        "int8",
		RAGEnabled:     "1",
		ComfyUIEnabled: "0",
		Toast:          "已选纯对话无审查 62G 满血 + RAG，点「应用配置」生效",
	},
	{
		ID:             "pure_mxfp8",
		Label:          "⚡ 纯对话 · 正常62G",
		ButtonText:     "⚡ 纯对话 · 正常62G",
		SelectedText:   "✅ 纯对话 · 正常62G",
		ModelPreset:    "official-mxfp8",
		KVDtype:        "int8",
		RAGEnabled:     "1",
		ComfyUIEnabled: "0",
		Toast:          "已选纯对话正常 62G 满血 + RAG，点「应用配置」生效",
	},
}

func lookupComboSpec(id string) (comboSpec, bool) {
	for _, c := range builtinCombos {
		if c.ID == id {
			return c, true
		}
	}
	return comboSpec{}, false
}

func resolvedModelPresetID(snap colab.Snapshot, st config.BotStateData) string {
	id := st.ModelPreset
	if id == "" {
		id = snap.Preset.ID
	}
	if migrated, ok := config.MigrateLegacyPresetID(id); ok {
		id = migrated
	}
	if id != "" {
		return id
	}
	if len(config.BuiltinModelPresets) > 0 {
		return config.BuiltinModelPresets[0].ID
	}
	return "official-mxfp8"
}

func isBuiltinModelFile(fileName string) bool {
	for _, p := range config.BuiltinModelPresets {
		if p.FileName == fileName {
			return true
		}
	}
	return false
}

func hasCustomModelOverride(snap colab.Snapshot, st config.BotStateData) bool {
	return !st.ModelPresetSelected && snap.ModelName != "" && !isBuiltinModelFile(snap.ModelName)
}

func resolvedModelDetail(snap colab.Snapshot, st config.BotStateData) (presetID, shortLabel, detailDesc, fileName string) {
	presetID = resolvedModelPresetID(snap, st)
	preset, ok := config.LookupPreset(presetID)
	if !ok && snap.Preset.ID != "" {
		preset = snap.Preset
		ok = true
	}
	if ok {
		shortLabel = preset.Label
		detailDesc = preset.Desc
		if detailDesc == "" {
			detailDesc = preset.Label
		}
		fileName = preset.FileName
	} else {
		shortLabel = presetID
		detailDesc = presetID
		fileName = snap.ModelName
	}
	if hasCustomModelOverride(snap, st) {
		shortLabel = snap.ModelName
		detailDesc = snap.ModelName + " (自定义权重)"
		fileName = snap.ModelName
	}
	return presetID, shortLabel, detailDesc, fileName
}

// detectActiveCombo returns the exact matching combo ID ("plan_b_adult" | "plan_a" | "pure_unbound" | "pure_mxfp8" | "")
// and a concise Chinese label. Only exact tuple matches light up a preset combo checkmark.
func detectActiveCombo(snap colab.Snapshot, st config.BotStateData) (id string, label string) {
	if hasCustomModelOverride(snap, st) {
		return "", "🧩 自定义组合"
	}
	presetID := resolvedModelPresetID(snap, st)
	kv := activeKVDtype(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)

	for _, c := range builtinCombos {
		if c.Matches(presetID, kv, ragOn, comfyOn, comfyPacks) {
			return c.ID, c.Label
		}
	}
	return "", "🧩 自定义组合"
}

func isInstanceOnline(snap colab.Snapshot) bool {
	return snap.HealthOK || snap.ModelsOK || (snap.SSHRoute != nil && snap.SSHRoute.OK) || (snap.Hardware != nil && snap.Hardware.OK)
}

// configApplyStatus compares saved configuration against live instance telemetry (.boot_ready / health)
// so users can immediately tell whether edits are offline, in sync, or waiting for a hot restart.
func configApplyStatus(snap colab.Snapshot, st config.BotStateData) (text string, hasDrift bool) {
	if snap.Task.Running {
		name := strings.TrimSpace(snap.Task.Name)
		if name == "" {
			name = "运维任务"
		}
		return fmt.Sprintf("🔄 任务执行中 (%s)，完成后生效", name), false
	}
	if !isInstanceOnline(snap) {
		return "⚪ 当前离线 · 下次「🚀 部署启动」自动生效", false
	}

	var diffs []string
	wantKV := activeKVDtype(snap, st)
	wantRAG := activeRAGEnabled(snap, st)
	wantComfy := activeComfyUIEnabled(snap, st)
	wantPacks := activeComfyUIPacks(snap, st)
	wantAudio := activeAudioEnabled(snap, st)
	wantAudioPacks := activeAudioPacks(snap, st)
	wantAudioRes := activeAudioResidency(snap, st)
	_, _, _, wantModel := resolvedModelDetail(snap, st)

	if snap.Hardware != nil && snap.Hardware.Services != nil && snap.Hardware.Services.BootReady != nil {
		br := snap.Hardware.Services.BootReady
		if brModel := strings.TrimSpace(br.Model); brModel != "" && wantModel != "" && brModel != wantModel {
			diffs = append(diffs, "对话模型")
		}
		if brKV, ok := config.NormalizeKVDtype(br.KVDtype); ok && brKV != wantKV {
			diffs = append(diffs, "KV精度")
		}
		if wantRAG != br.RAGEnabled {
			diffs = append(diffs, "RAG")
		}
		if wantComfy != br.ComfyUIEnabled {
			diffs = append(diffs, "ComfyUI")
		} else if wantComfy && br.ComfyUIEnabled {
			livePacks := strings.TrimSpace(br.ComfyUIPacks)
			if norm, ok := config.NormalizeComfyUIPacks(livePacks); ok {
				livePacks = norm
			}
			if livePacks != "" && wantPacks != livePacks {
				diffs = append(diffs, "生图视频包")
			}
		}
		if wantAudio != br.AudioEnabled {
			diffs = append(diffs, "语音")
		} else if wantAudio && br.AudioEnabled {
			liveAP := strings.TrimSpace(br.AudioPacks)
			if norm, ok := config.NormalizeAudioPacks(liveAP); ok {
				liveAP = norm
			}
			if liveAP != "" && wantAudioPacks != liveAP {
				diffs = append(diffs, "语音包")
			}
			liveAR := strings.TrimSpace(br.AudioResidency)
			if norm, ok := config.NormalizeAudioResidency(liveAR); ok {
				liveAR = norm
			} else if liveAR == "" {
				liveAR = "ondemand"
			}
			if wantAudioRes != liveAR {
				diffs = append(diffs, "语音驻留")
			}
		}
		if br.HFRepo != "" && strings.EqualFold(snap.Env.ModelSource, "hf") && snap.Env.ModelHFRepo != "" &&
			!strings.EqualFold(strings.TrimSpace(br.HFRepo), strings.TrimSpace(snap.Env.ModelHFRepo)) {
			diffs = append(diffs, "权重仓库")
		}
		if br.Alias != "" && snap.Env.ModelAlias != "" && strings.TrimSpace(br.Alias) != strings.TrimSpace(snap.Env.ModelAlias) {
			diffs = append(diffs, "模型别名")
		}
		if br.TunnelMode != "" && snap.Env.TunnelMode != "" {
			wantT := strings.ToLower(strings.TrimSpace(snap.Env.TunnelMode))
			gotT := strings.ToLower(strings.TrimSpace(br.TunnelMode))
			if gotT != wantT && !(gotT == "both" && (wantT == "cf" || wantT == "ssh")) {
				diffs = append(diffs, "隧道模式")
			}
		}
		if brPool := strings.TrimSpace(br.KVPool); brPool != "" {
			wantPool := strings.TrimSpace(snap.Env.BasaltKVPool)
			if wantPool == "" {
				if idx := strings.Index(snap.EngineFeatures, "--kv-pool "); idx >= 0 {
					rest := strings.TrimSpace(snap.EngineFeatures[idx+len("--kv-pool "):])
					if fields := strings.Fields(rest); len(fields) > 0 {
						wantPool = fields[0]
					}
				}
			}
			if wantPool != "" && brPool != wantPool {
				diffs = append(diffs, "KV底限")
			}
		}
		if len(diffs) > 0 {
			return fmt.Sprintf("🟡 有未生效改动 (%s) · 点「🔄 应用配置」", strings.Join(diffs, "/")), true
		}
		return "🟢 运行中且配置一致", false
	}

	if snap.ModelAlias != "" && len(snap.Models) > 0 {
		found := false
		for _, m := range snap.Models {
			if m == snap.ModelAlias {
				found = true
				break
			}
		}
		if !found {
			diffs = append(diffs, "模型/别名")
		}
	}
	if snap.RAG != nil && wantRAG != snap.RAG.Enabled {
		diffs = append(diffs, "RAG")
	}
	if snap.ComfyUI != nil {
		if wantComfy != snap.ComfyUI.Enabled {
			diffs = append(diffs, "ComfyUI")
		} else if wantComfy && snap.ComfyUI.Enabled {
			livePacks := strings.TrimSpace(snap.ComfyUI.Packs)
			if norm, ok := config.NormalizeComfyUIPacks(livePacks); ok {
				livePacks = norm
			}
			if livePacks != "" && wantPacks != livePacks {
				diffs = append(diffs, "生图视频包")
			}
		}
	}
	if snap.Audio != nil {
		if wantAudio != snap.Audio.Enabled {
			diffs = append(diffs, "语音")
		} else if wantAudio && snap.Audio.Enabled {
			liveAP := strings.TrimSpace(snap.Audio.Packs)
			if norm, ok := config.NormalizeAudioPacks(liveAP); ok {
				liveAP = norm
			}
			if liveAP != "" && wantAudioPacks != liveAP {
				diffs = append(diffs, "语音包")
			}
			liveAR := strings.TrimSpace(snap.Audio.Residency)
			if norm, ok := config.NormalizeAudioResidency(liveAR); ok {
				liveAR = norm
			} else if liveAR == "" {
				liveAR = "ondemand"
			}
			if wantAudioRes != liveAR {
				diffs = append(diffs, "语音驻留")
			}
		}
	}
	if len(diffs) > 0 {
		return fmt.Sprintf("🟡 有未生效改动 (%s) · 点「🔄 应用配置」", strings.Join(diffs, "/")), true
	}
	return "🟢 实例在线 · 修改后点「🔄 应用配置」", false
}

func formatEngineQuotaLine(features, activeKV string) string {
	raw := strings.TrimSpace(features)
	if raw == "" {
		return ""
	}
	dupKV := strings.ToLower(strings.TrimSpace(activeKV)) + " kv"
	var kept []string
	for _, part := range strings.Split(raw, " · ") {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		low := strings.ToLower(p)
		if low == dupKV || strings.HasPrefix(p, "RAG ") || p == "RAG 关" || strings.HasPrefix(p, "ComfyUI(") {
			continue
		}
		kept = append(kept, p)
	}
	return strings.Join(kept, " · ")
}

func replaceLeadingIcon(label, icon string) string {
	if _, rest, ok := strings.Cut(label, " "); ok && rest != "" {
		return icon + " " + rest
	}
	return icon + " " + label
}

func modelOtherComponentsLine(snap colab.Snapshot, st config.BotStateData, skip string) string {
	_, shortModel, _, _ := resolvedModelDetail(snap, st)
	activeKV := activeKVDtype(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)

	var parts []string
	if skip != "llm" {
		parts = append(parts, fmt.Sprintf("🧠 %s · %s KV", shortModel, activeKV))
	}
	if skip != "comfy" {
		if comfyOn {
			parts = append(parts, "🎨 "+comfyPackShortLabel(comfyPacks))
		} else {
			parts = append(parts, "🎨 媒体关")
		}
	}
	if skip != "audio" {
		if audioOn {
			parts = append(parts, fmt.Sprintf("🎙 语音开(%s·%s)", audioPackShortLabel(audioPacks), audioResidencyShortLabel(audioRes)))
		} else {
			parts = append(parts, "🎙 语音关")
		}
	}
	if skip != "rag" {
		if ragOn {
			if comfyOn {
				parts = append(parts, "🔎 RAG 开(Q6)")
			} else {
				parts = append(parts, "🔎 RAG 开(Q8)")
			}
		} else {
			parts = append(parts, "🔎 RAG 关")
		}
	}
	return strings.Join(parts, " · ")
}

// RenderModelsCard builds the Layer-3 Models & Plans Hub with clean 2-column mobile-friendly layout.
func RenderModelsCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	var b strings.Builder
	b.WriteString("<b>🎛 模型与方案</b>\n\n")

	comboID, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	_, _, modelDesc, _ := resolvedModelDetail(snap, st)
	activeKV := activeKVDtype(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)
	embedAlias, rerankAlias := displayRAGAliases(snap)

	ragText := "⚪ 关闭"
	if ragOn {
		if comfyOn {
			ragText = fmt.Sprintf("🟢 开启 · 精简 Q6 (%s + %s)", embedAlias, rerankAlias)
		} else {
			ragText = fmt.Sprintf("🟢 开启 · 标准 Q8 (%s + %s)", embedAlias, rerankAlias)
		}
	}
	comfyText := "⚪ 关闭（纯文字对话）"
	if comfyOn {
		comfyText = "🟢 开启 · " + comfyPackShortLabel(comfyPacks)
	}
	audioText := "⚪ 关闭"
	if audioOn {
		audioText = fmt.Sprintf("🟢 开启 · %s（%s）", audioPackShortLabel(audioPacks), audioResidencyShortLabel(audioRes))
	}
	hfStatusText := "⚪ 未登录（仅 LTX-2.5 需要）"
	if snap.Env.HasHFToken {
		if snap.Env.HFUsername != "" {
			hfStatusText = fmt.Sprintf("🟢 已登录 (@%s)", snap.Env.HFUsername)
		} else {
			hfStatusText = "🟢 已配置 HF Token"
		}
	}

	statusLines := []string{
		"<b>📋 当前配置清单</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		fmt.Sprintf("🧠 对话: %s · <code>%s KV</code> · <code>%s</code>",
			tgapi.Escape(modelDesc), tgapi.Escape(activeKV), tgapi.Escape(displayModelAlias(snap))),
		fmt.Sprintf("🎨 媒体: %s", tgapi.Escape(comfyText)),
		fmt.Sprintf("🎙 语音: %s", tgapi.Escape(audioText)),
		fmt.Sprintf("🔎 RAG: %s", tgapi.Escape(ragText)),
		fmt.Sprintf("🤗 HF 授权: %s", tgapi.Escape(hfStatusText)),
	}
	if quota := formatEngineQuotaLine(snap.EngineFeatures, activeKV); quota != "" {
		statusLines = append(statusLines, fmt.Sprintf("⚙️ 显存配额: <code>%s</code>", tgapi.Escape(quota)))
	}
	if snap.MaxContextTokens > 0 {
		statusLines = append(statusLines, fmt.Sprintf("📏 上下文窗口: <code>%d tokens</code>", snap.MaxContextTokens))
	}
	if snap.Hardware != nil && snap.Hardware.Host != nil && len(snap.Hardware.Host.ModelFiles) > 1 {
		statusLines = append(statusLines, fmt.Sprintf("💾 磁盘权重: %d 个文件（共 <code>%s</code>，切换自动清理）",
			len(snap.Hardware.Host.ModelFiles), formatDiskG(snap.Hardware.Host.ModelBytes)))
	}
	statusLines = append(statusLines, "")
	statusLines = append(statusLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(statusLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📚 一键整套方案（均已校准显存/磁盘，选好点「应用配置」生效）</b>",
		"• <b>🔥 无审查·全能带声</b>（推荐）：Swift-Heretic + Qwen图无审查(4步改图) + LTX2.5无审查(带声) + RAG，免HF｜KV ~38G · 盘 ~114G",
		"• <b>⚡ 正常·全能带声</b>：Swift正常 + Qwen图2.1(中文排版/改图) + LTX2.5官方(带声) + RAG（LTX需HF）｜KV ~38G · 盘 ~106G",
		"• <b>🌸 二次元 720p / 📷 写实 720p</b>：NoobAI 或 Chroma + Wan2.2 FP16 720p 电影级无声视频，免HF｜KV ~22G",
		"• <b>🔞 成人经典</b>：Chroma + 二次元v17 + Wan2.2 FP16 · <b>🎨 轻快纯生图+RAG</b>：Qwen图无审查 + NoobAI（无视频，盘仅 ~83G）",
		"• <b>🔓/⚡ 纯对话 62G</b>：MXFP8 最高精度独享显存 + 完整 Q8 RAG（关闭生图视频）｜KV ~44G",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	comboBtn := func(id string, defaultStyle string) tgapi.InlineKeyboardButton {
		spec, _ := lookupComboSpec(id)
		btn := tgapi.InlineKeyboardButton{Text: spec.ButtonText, CallbackData: "combo:" + spec.ID, Style: defaultStyle}
		if comboID == spec.ID {
			btn.Text = spec.SelectedText
			btn.Style = "success"
		}
		return btn
	}

	hfBtnLabel := "🤗 HF 授权"
	if snap.Env.HasHFToken && snap.Env.HFUsername != "" {
		hfBtnLabel = "🤗 HF 已登录"
	}

	rows := [][]tgapi.InlineKeyboardButton{
		{comboBtn("plan_omni_unc", "primary"), comboBtn("plan_a", "")},
		{comboBtn("plan_c_anime", ""), comboBtn("plan_d_photo", "")},
		{comboBtn("plan_b_adult", ""), comboBtn("plan_img_rag", "")},
		{comboBtn("pure_unbound", ""), comboBtn("pure_mxfp8", "")},
		{
			{Text: "🧠 对话模型 / KV", CallbackData: "tab:models:llm"},
			{Text: "🔎 知识库检索 (RAG)", CallbackData: "tab:models:rag"},
		},
		{
			{Text: "🖼 生图模型", CallbackData: "tab:models:image"},
			{Text: "🎬 视频模型", CallbackData: "tab:models:video"},
		},
		{
			{Text: "🎙 语音合成 / 识别", CallbackData: "tab:models:audio"},
			{Text: "🎨 生图与视频预设", CallbackData: "tab:models:comfy"},
		},
		{
			{Text: hfBtnLabel, CallbackData: "hf:panel"},
			{Text: "🧹 清理闲置模型", CallbackData: "act:prune_models"},
		},
		{
			{Text: "🔄 应用配置 (热重启)", CallbackData: "act:restart_basalt", Style: "primary"},
			{Text: "🔨 更新推理引擎", CallbackData: "act:rebuild_basalt"},
		},
	}
	return b.String(), appendNav(rows)
}

// RenderModelsLLMCard builds Layer-4 sub-page for selecting LLM weights & KV cache precision.
func RenderModelsLLMCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	presetID, _, modelDesc, _ := resolvedModelDetail(snap, st)
	activeKV := activeKVDtype(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)

	var b strings.Builder
	b.WriteString("<b>🧠 对话模型与上下文缓存 (KV)</b>\n\n")

	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		fmt.Sprintf("对话模型: %s", tgapi.Escape(modelDesc)),
		fmt.Sprintf("KV 缓存: <code>%s</code> · 别名 <code>%s</code>", tgapi.Escape(activeKV), tgapi.Escape(displayModelAlias(snap))),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "llm"))),
	}
	if comfyOn {
		infoLines = append(infoLines, "⚠️ 生图 (ComfyUI) 已开启，若切到 61.9G MXFP8 将自动关闭生图以防显存溢出。")
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📖 各模型特性对比</b>",
		"• <b>⚡ Swift 正常版 (MXFP8 62G / NVFP4 34G)</b>：思考 token 减半(-54%)，编程/Agent 强，默认安全对齐",
		"• <b>🔓 Swift-Heretic 无审查 (MXFP8 62G / NVFP4+Q8PLE 45G)</b>：无拒答 + 多语言防串码 + 思考减半，Q8PLE 提升记忆/细节",
		"• <b>左列 MXFP8</b> 占 ~41G 显存（仅纯对话独享）· <b>右列 NVFP4</b> 占 ~22G 显存（支持生图/视频共卡）",
		"• <b>KV 缓存</b>：<code>nvfp4</code> 上下文最长(共卡推荐) · <code>int8</code> 均衡 · <code>fp16</code> 无损",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	presetBtn := func(id string) tgapi.InlineKeyboardButton {
		p, ok := config.LookupPreset(id)
		if !ok {
			return tgapi.InlineKeyboardButton{Text: id, CallbackData: "model:set:" + id}
		}
		btn := tgapi.InlineKeyboardButton{Text: p.Label, CallbackData: "model:set:" + p.ID}
		if p.ID == presetID {
			btn.Text = replaceLeadingIcon(p.Label, "✅")
			btn.Style = "success"
		}
		return btn
	}

	rows := [][]tgapi.InlineKeyboardButton{
		{presetBtn("unbound-mxfp8"), presetBtn("unbound-nvfp4-q8ple")},
		{presetBtn("official-mxfp8"), presetBtn("official-nvfp4")},
	}
	kvLabels := map[string]string{
		"nvfp4": "超长 nvfp4",
		"int8":  "均衡 int8",
		"fp16":  "无损 fp16",
	}
	var kvRow []tgapi.InlineKeyboardButton
	for _, opt := range config.BuiltinKVDtypes {
		lbl := kvLabels[opt.ID]
		if lbl == "" {
			lbl = opt.Label
		}
		btn := tgapi.InlineKeyboardButton{Text: lbl, CallbackData: "kv:set:" + opt.ID}
		if opt.ID == activeKV {
			btn.Text = "✅ " + lbl
			btn.Style = "success"
		}
		kvRow = append(kvRow, btn)
	}
	rows = append(rows, kvRow)
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsImageCard builds a dedicated Layer-4 sub-page for selecting image models with full per-model feature descriptions.
func RenderModelsImageCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	tokens := comfyPackTokens(comfyPacks)
	selected := make(map[string]bool, len(tokens))
	for _, t := range tokens {
		selected[t] = true
	}

	var imgSel, vidSel []string
	for _, id := range comfyImagePackOrder {
		if selected[id] {
			imgSel = append(imgSel, comfyTokenShortLabel(id))
		}
	}
	for _, id := range comfyVideoPackOrder {
		if selected[id] {
			vidSel = append(vidSel, comfyTokenShortLabel(id))
		}
	}
	imgSelText := "（已关闭 / 未选）"
	if comfyOn && len(imgSel) > 0 {
		imgSelText = strings.Join(imgSel, "、")
	}
	vidSelText := "（未选）"
	if comfyOn && len(vidSel) > 0 {
		vidSelText = strings.Join(vidSel, "、")
	}

	var b strings.Builder
	b.WriteString("<b>🖼 生图模型自定义</b>\n\n")
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b> · %s", tgapi.Escape(comboLabel), tgapi.Escape(applyStatus)),
		"🖼 生图已选: " + tgapi.Escape(imgSelText),
		"🎬 视频已选: " + tgapi.Escape(vidSelText),
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	featLines := []string{"<b>📖 生图模型特性对照（点下方按钮可多选 / 取消）</b>"}
	for _, id := range comfyImagePackOrder {
		mark := "⬜"
		if comfyOn && selected[id] {
			mark = "✅"
		}
		featLines = append(featLines, fmt.Sprintf("%s %s", mark, comfyTokenFeatureDesc(id)))
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(featLines, "\n")))

	var rows [][]tgapi.InlineKeyboardButton
	for i := 0; i < len(comfyImagePackOrder); i += 2 {
		var row []tgapi.InlineKeyboardButton
		for j := i; j < min(i+2, len(comfyImagePackOrder)); j++ {
			id := comfyImagePackOrder[j]
			btn := tgapi.InlineKeyboardButton{Text: "⬜ " + comfyTokenShortLabel(id), CallbackData: "comfy:toggle_img:" + id}
			if comfyOn && selected[id] {
				btn.Text = "✅ " + comfyTokenShortLabel(id)
				btn.Style = "success"
			}
			row = append(row, btn)
		}
		rows = append(rows, row)
	}
	clearImgBtn := tgapi.InlineKeyboardButton{Text: "⚪ 关闭全部生图", CallbackData: "comfy:clear:image"}
	if !comfyOn || len(imgSel) == 0 {
		clearImgBtn.Text = "✅ 生图已关闭"
		clearImgBtn.Style = "success"
	}
	offAllBtn := tgapi.InlineKeyboardButton{Text: "🛑 关闭生图+视频", CallbackData: "comfy:set:off"}
	if !comfyOn {
		offAllBtn.Text = "✅ 媒体已全关"
		offAllBtn.Style = "success"
	}
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{clearImgBtn, offAllBtn},
		[]tgapi.InlineKeyboardButton{
			{Text: "🎬 去选视频模型", CallbackData: "tab:models:video"},
			{Text: "🧩 快捷预设", CallbackData: "tab:models:comfy"},
		},
	)
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsVideoCard builds a dedicated Layer-4 sub-page for selecting video models with full per-model feature descriptions.
func RenderModelsVideoCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	tokens := comfyPackTokens(comfyPacks)
	selected := make(map[string]bool, len(tokens))
	for _, t := range tokens {
		selected[t] = true
	}

	var imgSel, vidSel []string
	for _, id := range comfyImagePackOrder {
		if selected[id] {
			imgSel = append(imgSel, comfyTokenShortLabel(id))
		}
	}
	for _, id := range comfyVideoPackOrder {
		if selected[id] {
			vidSel = append(vidSel, comfyTokenShortLabel(id))
		}
	}
	imgSelText := "（未选）"
	if comfyOn && len(imgSel) > 0 {
		imgSelText = strings.Join(imgSel, "、")
	}
	vidSelText := "（已关闭 / 未选）"
	if comfyOn && len(vidSel) > 0 {
		vidSelText = strings.Join(vidSel, "、")
	}

	var b strings.Builder
	b.WriteString("<b>🎬 视频模型自定义</b>\n\n")
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b> · %s", tgapi.Escape(comboLabel), tgapi.Escape(applyStatus)),
		"🎬 视频已选: " + tgapi.Escape(vidSelText),
		"🖼 生图已选: " + tgapi.Escape(imgSelText),
	}
	if comfyOn && selected["ltx25"] && !snap.Env.HasHFToken {
		infoLines = append(infoLines, "⚠️ 已选官方 LTX-2.5 但未登录 HF，可改选免授权的「LTX2.5 无审查」或先授权 HF")
	}
	if comfyOn && (selected["ltx25"] || selected["ltx25_unc"]) && (selected["wan22_hq"] || selected["wan22_fp8"]) {
		infoLines = append(infoLines, "⚠️ 同时选 LTX-2.5 与 Wan2.2 会保留两套视频（总磁盘 &gt;100G），建议单选")
	}
	if comfyOn && selected["wan22_hq"] && selected["wan22_fp8"] {
		infoLines = append(infoLines, "⚠️ 同时选 Wan2.2 FP16 与 FP8 会双份下载（~126G），建议二选一")
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	featLines := []string{"<b>📖 视频模型特性对照（点下方按钮切换，建议单选省盘）</b>"}
	for _, id := range comfyVideoPackOrder {
		mark := "⬜"
		if comfyOn && selected[id] {
			mark = "✅"
		}
		featLines = append(featLines, fmt.Sprintf("%s %s", mark, comfyTokenFeatureDesc(id)))
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(featLines, "\n")))

	var rows [][]tgapi.InlineKeyboardButton
	for i := 0; i < len(comfyVideoPackOrder); i += 2 {
		var row []tgapi.InlineKeyboardButton
		for j := i; j < min(i+2, len(comfyVideoPackOrder)); j++ {
			id := comfyVideoPackOrder[j]
			btn := tgapi.InlineKeyboardButton{Text: "⬜ " + comfyTokenShortLabel(id), CallbackData: "comfy:toggle_vid:" + id}
			if comfyOn && selected[id] {
				btn.Text = "✅ " + comfyTokenShortLabel(id)
				btn.Style = "success"
			}
			row = append(row, btn)
		}
		rows = append(rows, row)
	}
	clearVidBtn := tgapi.InlineKeyboardButton{Text: "⚪ 关闭全部视频", CallbackData: "comfy:clear:video"}
	if !comfyOn || len(vidSel) == 0 {
		clearVidBtn.Text = "✅ 视频已关闭"
		clearVidBtn.Style = "success"
	}
	offAllBtn := tgapi.InlineKeyboardButton{Text: "🛑 关闭生图+视频", CallbackData: "comfy:set:off"}
	if !comfyOn {
		offAllBtn.Text = "✅ 媒体已全关"
		offAllBtn.Style = "success"
	}
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{clearVidBtn, offAllBtn},
		[]tgapi.InlineKeyboardButton{
			{Text: "🖼 去选生图模型", CallbackData: "tab:models:image"},
			{Text: "🤗 HF 授权管理", CallbackData: "hf:panel"},
		},
	)
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsComfyCard builds Layer-4 sub-page for selecting ComfyUI image/video model packs
// as fine-grained independent toggles, plus one-click presets for convenience.
func RenderModelsComfyCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	tokens := comfyPackTokens(comfyPacks)
	selected := make(map[string]bool, len(tokens))
	for _, t := range tokens {
		selected[t] = true
	}

	var imgSel, vidSel []string
	for _, id := range comfyImagePackOrder {
		if selected[id] {
			imgSel = append(imgSel, comfyTokenShortLabel(id))
		}
	}
	for _, id := range comfyVideoPackOrder {
		if selected[id] {
			vidSel = append(vidSel, comfyTokenShortLabel(id))
		}
	}
	imgSelText := "（未选）"
	if len(imgSel) > 0 {
		imgSelText = strings.Join(imgSel, "、")
	}
	vidSelText := "（未选）"
	if len(vidSel) > 0 {
		vidSelText = strings.Join(vidSel, "、")
	}

	var b strings.Builder
	b.WriteString("<b>🎨 生图与视频 (ComfyUI)</b>\n\n")

	status := "⚪ 已关闭（保留上次选择，点任意模型可重新开启）"
	if comfyOn {
		status = "🟢 已开启 · " + comfyPackDisplayLabel(comfyPacks)
	}
	hfNote := "⚪ 未登录"
	if snap.Env.HasHFToken {
		hfNote = "🟢 已授权"
	}
	budgetLine := "⚪ 未开启（不预留显存）"
	if comfyOn {
		if len(tokens) == 0 {
			budgetLine = "⚪ 仅空壳（未选模型，不拉取权重）"
		} else {
			budgetLine = fmt.Sprintf("ComfyUI 预留 %.0fG · 权重约 %.1fG", comfyReserveGiB(comfyPacks, activeRAGEnabled(snap, st)), comfyPackDiskGiB(comfyPacks))
		}
	}
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		"媒体包: " + tgapi.Escape(status),
		"🖼 生图已选: " + tgapi.Escape(imgSelText),
		"🎬 视频已选: " + tgapi.Escape(vidSelText),
		"预算估算: " + tgapi.Escape(budgetLine),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "comfy"))),
		"HF 授权: " + tgapi.Escape(hfNote) + "<i>（仅官方 LTX-2.5 需要，成人/二次元/写实免授权）</i>",
	}
	if selected["ltx25"] && !snap.Env.HasHFToken {
		infoLines = append(infoLines, "⚠️ 已选官方 LTX-2.5 但未登录 HF，可改选免授权的「LTX2.5 无审查」或先点「🤗 HF 授权管理」")
	}
	if (selected["ltx25"] || selected["ltx25_unc"]) && (selected["wan22_hq"] || selected["wan22_fp8"]) {
		infoLines = append(infoLines, "⚠️ 同时选择 LTX-2.5 与 Wan2.2 会保留两套视频模型（总磁盘 &gt;100G）")
	}
	if selected["wan22_hq"] && selected["wan22_fp8"] {
		infoLines = append(infoLines, "⚠️ 同时选择 Wan2.2 FP16 与 FP8 会双份下载（~126G），建议二选一")
	}
	if len(tokens) == 0 {
		infoLines = append(infoLines, "ℹ️ 未选任何模型：仅启用 ComfyUI 空壳，不拉取权重")
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	var featLines []string
	featLines = append(featLines, "<b>🧩 细选自定义 · 模型特性速查（点击下方按钮任意组合）</b>", "<i>🖼 生图模型：</i>")
	for _, id := range comfyImagePackOrder {
		mark := "⬜"
		if selected[id] {
			mark = "✅"
		}
		featLines = append(featLines, fmt.Sprintf("%s %s", mark, comfyTokenFeatureDesc(id)))
	}
	featLines = append(featLines, "<i>🎬 视频模型：</i>")
	for _, id := range comfyVideoPackOrder {
		mark := "⬜"
		if selected[id] {
			mark = "✅"
		}
		featLines = append(featLines, fmt.Sprintf("%s %s", mark, comfyTokenFeatureDesc(id)))
	}
	b.WriteString("<blockquote expandable>" + strings.Join(featLines, "\n") + "</blockquote>")

	toggleBtn := func(id string) tgapi.InlineKeyboardButton {
		btn := tgapi.InlineKeyboardButton{Text: "⬜ " + comfyTokenShortLabel(id), CallbackData: "comfy:toggle:" + id}
		if selected[id] {
			btn.Text = "✅ " + comfyTokenShortLabel(id)
			btn.Style = "success"
		}
		return btn
	}
	var imgBtns, vidBtns []tgapi.InlineKeyboardButton
	for _, id := range comfyImagePackOrder {
		imgBtns = append(imgBtns, toggleBtn(id))
	}
	for _, id := range comfyVideoPackOrder {
		vidBtns = append(vidBtns, toggleBtn(id))
	}

	comfyOffBtn := tgapi.InlineKeyboardButton{Text: "⚪ 关闭生图视频", CallbackData: "comfy:set:off"}
	comfyAdultBtn := tgapi.InlineKeyboardButton{Text: "🔞 成人满血", CallbackData: "comfy:set:adult"}
	comfyAdultFP8Btn := tgapi.InlineKeyboardButton{Text: "🔞 成人 FP8", CallbackData: "comfy:set:adult_fp8"}
	comfyAdultImgBtn := tgapi.InlineKeyboardButton{Text: "🔞 仅成人双图", CallbackData: "comfy:set:adult_img"}
	comfyAnimeBtn := tgapi.InlineKeyboardButton{Text: "🌸 方案C 二次元", CallbackData: "comfy:set:anime"}
	comfyPhotoBtn := tgapi.InlineKeyboardButton{Text: "📷 方案D 写实", CallbackData: "comfy:set:photo"}
	comfyAllBtn := tgapi.InlineKeyboardButton{Text: "🏛 正常全套", CallbackData: "comfy:set:all"}
	comfyHFBtn := tgapi.InlineKeyboardButton{Text: "🤗 HF 授权管理", CallbackData: "hf:panel"}
	if !comfyOn {
		comfyOffBtn.Text = "✅ 关闭生图视频"
		comfyOffBtn.Style = "success"
	} else {
		switch comfyPacks {
		case "adult":
			comfyAdultBtn.Text = "✅ 成人满血"
			comfyAdultBtn.Style = "success"
		case "adult_fp8":
			comfyAdultFP8Btn.Text = "✅ 成人 FP8"
			comfyAdultFP8Btn.Style = "success"
		case "adult_img":
			comfyAdultImgBtn.Text = "✅ 仅成人双图"
			comfyAdultImgBtn.Style = "success"
		case "anime":
			comfyAnimeBtn.Text = "✅ 方案C 二次元"
			comfyAnimeBtn.Style = "success"
		case "photo":
			comfyPhotoBtn.Text = "✅ 方案D 写实"
			comfyPhotoBtn.Style = "success"
		case "all":
			comfyAllBtn.Text = "✅ 正常全套"
			comfyAllBtn.Style = "success"
		}
	}

	var rows [][]tgapi.InlineKeyboardButton
	for i := 0; i < len(imgBtns); i += 2 {
		row := imgBtns[i:min(i+2, len(imgBtns))]
		rows = append(rows, row)
	}
	for i := 0; i < len(vidBtns); i += 2 {
		row := vidBtns[i:min(i+2, len(vidBtns))]
		rows = append(rows, row)
	}
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{comfyAdultBtn, comfyAdultFP8Btn},
		[]tgapi.InlineKeyboardButton{comfyAnimeBtn, comfyPhotoBtn},
		[]tgapi.InlineKeyboardButton{comfyAdultImgBtn, comfyAllBtn},
		[]tgapi.InlineKeyboardButton{comfyOffBtn, comfyHFBtn},
	)
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsRAGCard builds Layer-4 sub-page for toggling RAG embedding & rerank sidecars.
func RenderModelsRAGCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	embedAlias, rerankAlias := displayRAGAliases(snap)

	var b strings.Builder
	b.WriteString("<b>🔎 知识库检索 (RAG)</b>\n\n")

	status := "⚪ 已关闭（把 7.5–10.5G 显存留给对话和生图）"
	if ragOn {
		if comfyOn {
			status = fmt.Sprintf("🟢 已开启 · 精简 Q6 (%s + %s, ~7.5G)", embedAlias, rerankAlias)
		} else {
			status = fmt.Sprintf("🟢 已开启 · 标准 Q8 (%s + %s, ~10.5G)", embedAlias, rerankAlias)
		}
	}
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		"RAG 检索: " + tgapi.Escape(status),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "rag"))),
		fmt.Sprintf("接口路径: <code>/v1/embeddings</code> · <code>/v1/rerank</code>"),
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📖 什么时候开 / 关？</b>",
		"• <b>开启</b>：需要给知识库/文档搜索提供向量检索与重排时开启",
		"• <b>关闭</b>：不用知识库，或跑 Wan2.2 FP16 视频时建议关闭以省显存",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	ragOnBtn := tgapi.InlineKeyboardButton{Text: "🟢 开启 RAG 检索", CallbackData: "rag:set:1"}
	ragOffBtn := tgapi.InlineKeyboardButton{Text: "⚪ 关闭 (省显存)", CallbackData: "rag:set:0"}
	if ragOn {
		ragOnBtn.Text = "✅ 开启 RAG 检索"
		ragOnBtn.Style = "success"
	} else {
		ragOffBtn.Text = "✅ 关闭 (省显存)"
		ragOffBtn.Style = "success"
	}

	rows := [][]tgapi.InlineKeyboardButton{
		{ragOnBtn, ragOffBtn},
	}
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsAudioCard builds Layer-4 sub-page for toggling Qwen3-ASR + Qwen3-TTS audio sidecar.
func RenderModelsAudioCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)

	var b strings.Builder
	b.WriteString("<b>🎙 语音合成与识别 (ASR / TTS)</b>\n\n")

	status := "⚪ 已关闭（不下载语音模型）"
	if audioOn {
		status = "🟢 已开启 · " + audioPackShortLabel(audioPacks)
	}
	resLine := "⚡ 按需加载（空闲 120s 自动释放显存，共卡推荐）"
	if audioRes == "resident" {
		resLine = "🚀 常驻显存（0s 冷启动，每模型占 ~4.3G 显存）"
	}
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		"语音组件: " + tgapi.Escape(status),
		"显存策略: " + tgapi.Escape(resLine),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "audio"))),
		"API 路径: <code>/v1/audio/speech</code> · <code>/v1/audio/transcriptions</code>",
	}
	if warn := audioResidencyConflictWarning(snap, st); warn != "" {
		infoLines = append(infoLines, warn)
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📖 各语音模型与策略特性（全公开免 HF）</b>",
		"• <b>Qwen3-ASR 1.7B</b> (4.4G)：中英多语高精度语音识别",
		"• <b>Qwen3-TTS CustomVoice + Base</b> (9.0G)：9 预设音色 + 零样本声音克隆",
		"• <b>Qwen3-TTS VoiceDesign</b> (+4.5G)：用自然语言描述捏出任意新音色",
		"• <b>⚡ 按需加载</b>：空闲 120s 彻底释放显存，推荐与生图/视频共卡",
		"• <b>🚀 常驻显存</b>：0s 响应，每模型占 ~4.3G 显存（装不下时自动降级按需）",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	mkBtn := func(label, cb string, selected bool) tgapi.InlineKeyboardButton {
		btn := tgapi.InlineKeyboardButton{Text: label, CallbackData: cb}
		if selected {
			btn.Text = "✅ " + label
			btn.Style = "success"
		}
		return btn
	}

	var toggleBtn tgapi.InlineKeyboardButton
	if audioOn {
		toggleBtn = tgapi.InlineKeyboardButton{Text: "🛑 关闭语音组件", CallbackData: "audio:set:off", Style: "danger"}
	} else {
		toggleBtn = tgapi.InlineKeyboardButton{Text: "🟢 开启语音组件", CallbackData: "audio:set:on", Style: "success"}
	}

	rows := [][]tgapi.InlineKeyboardButton{
		{
			mkBtn("🎙 标准 (识别+合成+克隆)", "audio:set:standard", audioOn && audioPacks == "standard"),
			mkBtn("✨ 全套 (+音色设计)", "audio:set:full", audioOn && audioPacks == "full"),
		},
		{
			mkBtn("🎧 仅语音转文字 (ASR)", "audio:set:asr", audioOn && audioPacks == "asr"),
			mkBtn("🗣 仅文字转语音 (TTS)", "audio:set:tts", audioOn && audioPacks == "tts"),
		},
		{
			mkBtn("⚡ 按需加载 (省显存)", "audio:residency:ondemand", audioRes == "ondemand"),
			mkBtn("🚀 常驻显存 (秒响应)", "audio:residency:resident", audioRes == "resident"),
		},
		{
			toggleBtn,
		},
	}
	return b.String(), appendModelSubNav(rows)
}

var logSources = []struct{ id, label string }{
	{"task", "任务"}, {"basalt", "推理"}, {"rag", "RAG"}, {"video", "视频"}, {"comfyui", "生图"},
	{"audio", "语音"}, {"tunnel", "隧道"}, {"boot", "启动"}, {"keepalive", "保活"}, {"all", "汇总"},
}

func RenderLogsCard(target string, lines int, logBody string) (string, *tgapi.InlineKeyboardMarkup) {
	return renderLogsView(target, lines, logBody, false, nil, time.Now())
}

type logSourceLayout struct {
	label string
	row1  []tgapi.InlineKeyboardButton
	row2  []tgapi.InlineKeyboardButton
}

func logsSourceLayoutFor(target string, lines int) logSourceLayout {
	callback := func(src string, n int, details bool) string {
		cb := fmt.Sprintf("tab:logs:%s:%d", src, n)
		if details {
			cb += ":raw"
		}
		return cb
	}
	layout := logSourceLayout{label: target}
	for idx, src := range logSources {
		btn := tgapi.InlineKeyboardButton{Text: src.label, CallbackData: callback(src.id, lines, false)}
		if src.id == target {
			layout.label = src.label
			btn.Style = "primary"
		}
		if idx < 5 {
			layout.row1 = append(layout.row1, btn)
		} else {
			layout.row2 = append(layout.row2, btn)
		}
	}
	return layout
}

func logsHeader(layout logSourceLayout, lines int) string {
	scope := fmt.Sprintf("最近 %d 行", lines)
	if layout.label == "汇总" {
		scope = fmt.Sprintf("每项最近 %d 行", lines)
	}
	return fmt.Sprintf("<b>📜 运行日志 · %s</b>（%s）\n<i>任务=部署进度 · 推理=对话引擎 · 生图=ComfyUI · 视频=视频任务 · 隧道=公网通道</i>", tgapi.Escape(layout.label), scope)
}

// renderNoSessionLogsView explains that remote logs cannot be fetched because
// no Colab session is currently allocated, instead of surfacing a raw CLI error.
func renderNoSessionLogsView(target string, lines int, expanded bool, st config.BotStateData, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	if now.IsZero() {
		now = time.Now()
	}
	layout := logsSourceLayoutFor(target, lines)
	header := logsHeader(layout, lines)
	callback := func(src string, n int, details bool) string {
		cb := fmt.Sprintf("tab:logs:%s:%d", src, n)
		if details {
			cb += ":raw"
		}
		return cb
	}
	note := strings.Join([]string{
		header,
		"",
		"⚪ <b>当前没有活动的 Colab 会话</b>",
		tgapi.QuoteBlock(fmt.Sprintf("账号: <code>%s</code> · 会话: <code>%s</code>\n尚未抢占 G4 或原会话已释放，因此无法读取远端 %s 日志。\n点击下方「🚀 抢占部署」重新抢卡；就绪后再查看日志。",
			tgapi.Escape(st.ActiveAccount), tgapi.Escape(st.SessionName), tgapi.Escape(layout.label))),
		"",
		fmt.Sprintf("<i>🕒 采集于 %s</i>", now.Format("15:04:05 MST")),
	}, "\n")
	kb := appendNav([][]tgapi.InlineKeyboardButton{
		layout.row1,
		layout.row2,
		{
			{Text: "🚀 抢占部署", CallbackData: "act:deploy", Style: "success"},
			{Text: "🔄 刷新", CallbackData: callback(target, lines, expanded)},
		},
	})
	return note, kb
}

func renderLogsView(target string, lines int, raw string, expanded bool, fetchErr error, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	if now.IsZero() {
		now = time.Now()
	}
	loc := now.Location()
	layout := logsSourceLayoutFor(target, lines)
	srcRow1, srcRow2 := layout.row1, layout.row2
	callback := func(src string, n int, details bool) string {
		cb := fmt.Sprintf("tab:logs:%s:%d", src, n)
		if details {
			cb += ":raw"
		}
		return cb
	}
	header := logsHeader(layout, lines)
	if fetchErr != nil {
		header += "\n⚠️ 读取日志失败 · " + tgapi.Escape(fetchErr.Error())
	} else if diag := tgapi.DiagnoseLogError(raw, nil); diag != "" {
		header += "\n" + tgapi.QuoteBlock("💡 <b>原因定位</b>\n"+tgapi.Escape(diag))
	}
	footer := fmt.Sprintf("<i>🕒 采集于 %s</i>", now.Format("15:04:05 MST"))
	var body string
	toggle := "查看明细"
	if expanded {
		cleaned := tgapi.LocalizeLogTimestamps(tgapi.CleanLogOutput(raw, ""), loc)
		body = tgapi.SafeExpandableLog(header, cleaned, footer, 3850)
		toggle = "查看摘要"
	} else {
		maxEvents := 12
		if lines >= 100 {
			maxEvents = 20
		}
		summaryLines := tgapi.FormatLogSummary(raw, loc, maxEvents)
		body = tgapi.SafeExpandableHTML(header, summaryLines, footer, 3850)
	}
	window := 200
	if lines >= 200 {
		window = 50
	}
	refreshCB := fmt.Sprintf("logs:refresh:%s:%d", target, lines)
	if expanded {
		refreshCB += ":raw"
	}
	return body, appendNav([][]tgapi.InlineKeyboardButton{srcRow1, srcRow2, {
		{Text: toggle, CallbackData: callback(target, lines, !expanded)},
		{Text: fmt.Sprintf("最近 %d 行", window), CallbackData: callback(target, window, expanded)},
		{Text: "🔄 刷新", CallbackData: refreshCB},
	}})
}

// RenderScheduleCard builds the 3-layer keepalive & duty schedule control card.
func RenderScheduleCard(snap colab.Snapshot, st config.BotStateData, tz string) (string, *tgapi.InlineKeyboardMarkup) {
	var b strings.Builder
	b.WriteString("<b>🛡 自动保活与定时开关</b>\n\n")

	onOff := func(v bool) string {
		if v {
			return "🟢 开启"
		}
		return "⚪ 关闭"
	}

	regrabLabel := onOff(st.AutoRegrab)
	if snap.Env.ManualStopLocked {
		regrabLabel += " · 🔒 已触发手动停机保护"
	}

	ccuLabel := "关闭"
	if st.CCUAlertThreshold > 0 {
		ccuLabel = strconv.FormatFloat(st.CCUAlertThreshold, 'f', -1, 64) + " CCU"
	}
	schedBlock := strings.Join([]string{
		"绑定账号: " + tgapi.Code(st.ActiveAccount) + " · 会话 " + tgapi.Code(st.SessionName),
		fmt.Sprintf("防断连保活: %s（每 <code>%ds</code> 心跳）", onOff(st.KeepaliveEnabled), st.KeepaliveIntervalSec),
		fmt.Sprintf("掉线自动重连: %s", regrabLabel),
		fmt.Sprintf("每日定时开关 (%s): %s · <code>%s</code>", tgapi.Escape(tz), onOff(st.ScheduleEnabled), tgapi.Escape(dutyTimeLabel(currentDuty(st)))),
		"算力余额预警: " + tgapi.Code(ccuLabel),
	}, "\n")
	b.WriteString(tgapi.QuoteBlock(schedBlock) + "\n\n")

	if snap.Keepalive != nil {
		b.WriteString(tgapi.QuoteBlock("最近检测: "+formatKeepaliveDetail(snap.Keepalive)) + "\n\n")
	}

	policyGuide := strings.Join([]string{
		"<b>📖 按钮说明</b>",
		"• <b>💓 防断连保活</b>：定时发轻量心跳，防止 Colab 长时间空闲被回收",
		"• <b>♻️ 掉线自动重连</b>：20h 到期掉线后自动重抢部署（手动停机后会锁定保护，下次部署自动解除）",
		"• <b>⏰ 每日定时开关</b>：按设定时间自动开机抢卡、夜间自动关机省算力",
	}, "\n")
	b.WriteString(tgapi.QuoteBlock(policyGuide))

	toggleBtn := func(lbl string, enabled bool, cb string) tgapi.InlineKeyboardButton {
		btn := tgapi.InlineKeyboardButton{Text: lbl + " · 关", CallbackData: "sched:set:" + cb + ":1"}
		if enabled {
			btn.Text, btn.CallbackData = lbl+" · 开", "sched:set:"+cb+":0"
			btn.Style = "success"
		}
		return btn
	}

	actionRow := []tgapi.InlineKeyboardButton{
		{Text: "🔄 刷新状态", CallbackData: "refresh:schedule"},
	}
	if snap.Env.ManualStopLocked {
		actionRow = append(actionRow, tgapi.InlineKeyboardButton{
			Text: "🔓 解除停机保护", CallbackData: "act:unlock_stop", Style: "danger",
		})
	}
	if snap.Keepalive != nil && (snap.Keepalive.ExitCode == 4 || snap.Keepalive.Status == "unauthenticated") {
		acct := snap.Keepalive.Account
		if acct == "" {
			acct = st.ActiveAccount
		}
		actionRow = append(actionRow, tgapi.InlineKeyboardButton{
			Text: "🔑 立即登录 " + acct, CallbackData: config.AccountCallback("acc:login:", acct), Style: "primary",
		})
	}

	rows := [][]tgapi.InlineKeyboardButton{
		{
			toggleBtn("💓 防断连保活", st.KeepaliveEnabled, "ka"),
			toggleBtn("♻️ 掉线自动重连", st.AutoRegrab, "regrab"),
		},
		{
			toggleBtn("⏰ 每日定时开关", st.ScheduleEnabled, "duty"),
			{Text: "⚡ 立即检测保活", CallbackData: "act:keepalive_now", Style: "primary"},
		},
		{
			settingsButton("🕒 修改开关机时间", "duty:edit"),
		},
		{
			settingsButton("⏱ 心跳间隔", "setting:interval"),
			settingsButton("💳 余额预警", "setting:ccu"),
		},
		actionRow,
	}
	return b.String(), appendNav(rows)
}

// RenderBenchCard builds the smoke check & bench_agent card.
func RenderBenchCard(snap colab.Snapshot) (string, *tgapi.InlineKeyboardMarkup) {
	var b strings.Builder
	b.WriteString("<b>🧪 接口体检与速度测试</b>\n\n")

	statusLine := "⚪ 未探测"
	if snap.HealthOK && snap.ModelsOK {
		statusLine = fmt.Sprintf("🟢 正常 (%dms)", snap.HealthLatencyMS)
	} else if snap.HealthErr != "" || snap.HealthStatus > 0 {
		statusLine = "🔴 " + probeLabel(snap.HealthStatus, snap.HealthErr)
	}
	metaBlock := strings.Join([]string{
		fmt.Sprintf("接口地址: <code>%s</code> (%s)", tgapi.Escape(snap.PublicURL), statusLine),
		fmt.Sprintf("测试模型: <code>%s</code>", tgapi.Escape(displayModelAlias(snap))),
	}, "\n")
	b.WriteString(tgapi.QuoteBlock(metaBlock) + "\n\n")

	if snap.Bench != nil {
		b.WriteString(benchResult(snap.Bench) + "\n\n")
	}

	descBlock := strings.Join([]string{
		"<b>📖 测试项说明</b>",
		"• <b>🩺 一键接口体检</b>：检查密钥鉴权 (401/200)、OpenAI 与 Anthropic 对话接口是否通畅（约 10 秒）",
		"• <b>⚡ 响应速度测试</b>：实测首字延迟、生成速度、前缀缓存命中与工具调用准确率（约 1 分钟）",
	}, "\n")
	b.WriteString(tgapi.QuoteBlock(descBlock))

	rows := [][]tgapi.InlineKeyboardButton{
		{
			{Text: "🩺 一键接口体检", CallbackData: "act:smoke", Style: "success"},
			{Text: "⚡ 响应速度测试", CallbackData: "act:bench_quick", Style: "primary"},
		},
		{
			{Text: "🔄 刷新结果", CallbackData: "refresh:bench"},
		},
	}
	return b.String(), appendNav(rows)
}

func stopTarget(st config.BotStateData) string {
	sum := sha256.Sum256([]byte(st.ActiveAccount + "\x00" + st.SessionName))
	return fmt.Sprintf("stop:confirm:%x", sum[:12])
}

// RenderStopConfirmCard asks explicit confirmation before releasing the billing G4 VM.
func RenderStopConfirmCard(st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	cliMeta := config.ReadColabAccountMeta()
	email := cliMeta[st.ActiveAccount].Email
	steps := strings.Join([]string{
		fmt.Sprintf("账号/会话: %s / <code>%s</code>", formatIdentityHTML(st.ActiveAccount, email, ""), tgapi.Escape(st.SessionName)),
		"1. 标记 <code>manual_stop</code> 并暂停自动重抢",
		"2. 优雅停止远端隧道 (<code>cf</code>/<code>ssh</code>) 与 <code>basalt-server</code>",
		"3. 调用 <code>colab stop</code> 销毁虚拟机停止计费",
	}, "\n")
	text := "⚠️ <b>确认停机并释放 G4 实例？</b>\n\n" + tgapi.QuoteBlock(steps)
	kb := &tgapi.InlineKeyboardMarkup{
		InlineKeyboard: [][]tgapi.InlineKeyboardButton{
			{
				{Text: "🛑 确认停机释放", CallbackData: stopTarget(st), Style: "danger"},
				{Text: "↩️ 取消返回", CallbackData: "tab:home", Style: "primary"},
			},
		},
	}
	return text, kb
}

func benchResult(r *colab.BenchSummary) string {
	lines := []string{"<b>最近基准摘要</b> · " + tgapi.Escape(r.Model)}
	if r.TimestampUTC != "" {
		lines = append(lines, tgapi.Escape(r.TimestampUTC))
	}
	if r.HasQuality {
		icon := "✅"
		if !r.GatePassed {
			icon = "⚠️"
		}
		lines = append(lines, fmt.Sprintf("%s 功能检查 · %d/%d 通过", icon, r.QualityPassed, r.QualityTotal))
		for _, name := range r.FailedChecks {
			labels := map[string]string{"single_tool_call": "单工具调用", "parallel_tool_calls": "并行工具调用", "reasoning_separation_hygiene": "推理内容分离", "strict_json_arg_types": "JSON 参数类型", "long_context_bug_needle": "长上下文缺陷定位"}
			label := labels[name]
			if label == "" {
				label = name
			}
			lines = append(lines, "　未通过 · "+tgapi.Escape(label))
		}
	}
	if r.HasPrefix {
		if r.ContextTokens > 0 {
			lines = append(lines, fmt.Sprintf("\n<b>前缀缓存</b> · 目标输入 %d tokens", r.ContextTokens))
		}
		if r.ColdTTFTMS > 0 {
			lines = append(lines, fmt.Sprintf("冷缓存首字 · %.0f ms", r.ColdTTFTMS))
		}
		if r.WarmTTFTMS > 0 {
			if r.HasWarmCachedRatio {
				lines = append(lines, fmt.Sprintf("热缓存首字 · %.0f ms（命中 %.0f%%）", r.WarmTTFTMS, r.WarmCachedRatio*100))
			} else {
				lines = append(lines, fmt.Sprintf("热缓存首字 · %.0f ms", r.WarmTTFTMS))
			}
		}
		if r.WarmDecodeTPS > 0 {
			lines = append(lines, fmt.Sprintf("热缓存生成速度 · %.1f tok/s", r.WarmDecodeTPS))
		}
	}
	if r.HasTrajectory && r.TrajectoryAvgTTFT > 0 {
		if r.TrajectoryDecodeTPS > 0 {
			lines = append(lines, fmt.Sprintf("多轮平均首字 · %.0f ms · 解码 %.1f tok/s", r.TrajectoryAvgTTFT, r.TrajectoryDecodeTPS))
		} else {
			lines = append(lines, fmt.Sprintf("多轮平均首字 · %.0f ms", r.TrajectoryAvgTTFT))
		}
	}
	if r.HasBurst {
		lines = append(lines, fmt.Sprintf("并发峰值吞吐 · %.1f tok/s（含首字墙钟）", r.BurstPeakTPS))
		for _, lv := range r.Levels[:min(len(r.Levels), 8)] {
			if lv.DecodeTPSP50 > 0 {
				lines = append(lines, fmt.Sprintf("　%d 并发 · %d/%d 成功 · 聚合 %.1f / 单槽解码 %.1f tok/s", lv.Concurrency, lv.OK, lv.Total, lv.TPS, lv.DecodeTPSP50))
			} else {
				lines = append(lines, fmt.Sprintf("　%d 并发 · %d/%d 成功 · %.1f tok/s", lv.Concurrency, lv.OK, lv.Total, lv.TPS))
			}
		}
		if r.BurstTotal > 0 {
			lines = append(lines, fmt.Sprintf("并发请求 · %d/%d 成功 · 串话 %d 次", r.BurstTotal-r.BurstErrors, r.BurstTotal, r.IsolationLeaks))
		}
	}
	return strings.Join(lines, "\n")
}
