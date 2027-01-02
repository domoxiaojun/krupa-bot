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
		return "0 GiB"
	}
	g := float64(b) / float64(1<<30)
	if g >= 10 {
		return fmt.Sprintf("%.0f GiB", g)
	}
	return fmt.Sprintf("%.1f GiB", g)
}

func collectBlockers(snap colab.Snapshot) []string {
	var out []string
	if snap.Env.RuntimeLabel == "" {
		return out
	}
	if snap.Env.ColabCLIPath == "" {
		out = append(out, "未找到 colab CLI")
	} else if snap.Env.ColabExtCheckFailed {
		out = append(out, "多账号支持检测失败，请重新检测")
	} else if !snap.Env.HasColabExt {
		out = append(out, "缺少 colab-ext 多账号插件")
	}
	if !snap.Env.HasBasaltKey {
		out = append(out, "未配置 BASALT_KEY（/v1/models 与对话鉴权不可用）")
	}
	if !snap.Env.HasTunnelToken {
		out = append(out, "缺少隧道凭据（cf-tunnel.token 或 SSH 隧道配置）")
	}
	if snap.Env.ManualStopLocked {
		out = append(out, "存在 manual_stop 锁文件（自动重抢已暂停，重新部署后自动清除）")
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
			tgapi.Escape(task.Name), elapsed, tgapi.Escape(allocationStage(task)))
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

func displayModelAliasForState(snap colab.Snapshot, st config.BotStateData) string {
	if _, alias := resolvedModelIdentity(snap, st); alias != "" {
		return alias
	}
	return displayModelAlias(snap)
}

func findAccountInSnapshot(snap colab.Snapshot, name string) (colab.AccountUsage, bool) {
	for _, acc := range snap.Accounts {
		if strings.EqualFold(acc.Account, name) {
			return acc, true
		}
	}
	return colab.AccountUsage{}, false
}

func isDeployTaskName(name string) bool {
	low := strings.ToLower(name)
	return strings.Contains(name, "部署") || strings.Contains(name, "竞速") || strings.Contains(low, "regrab") || strings.Contains(low, "grab")
}

// RenderFleetCard renders the Layer-1 Instance Management Console.
func RenderFleetCard(items []FleetInstanceSummary, poolAccounts []colab.AccountUsage, page int, botMode string, now time.Time) (string, *tgapi.InlineKeyboardMarkup) {
	return RenderFleetCardWithRace(items, poolAccounts, page, botMode, now, nil)
}

// RenderFleetCardWithRace renders the Layer-1 Instance Management Console with optional active race state.
func RenderFleetCardWithRace(items []FleetInstanceSummary, poolAccounts []colab.AccountUsage, page int, botMode string, now time.Time, race *FleetRaceSummary) (string, *tgapi.InlineKeyboardMarkup) {
	if botMode == "" {
		botMode = "polling"
	}

	acctMap := make(map[string]colab.AccountUsage, len(poolAccounts))
	for _, a := range poolAccounts {
		acctMap[strings.ToLower(a.Account)] = a
	}
	runningCount := 0
	raceReadyCount := 0
	for _, it := range items {
		for _, a := range it.Snap.Accounts {
			key := strings.ToLower(a.Account)
			if _, exists := acctMap[key]; !exists {
				acctMap[key] = a
			}
		}
		boundAU, hasBound := findAccountInSnapshot(it.Snap, it.State.ActiveAccount)
		if !hasBound {
			if pooled, ok := acctMap[strings.ToLower(it.State.ActiveAccount)]; ok {
				boundAU = pooled
				hasBound = true
			}
		}
		busy := it.Snap.HealthOK || it.Snap.ModelsOK || (it.Snap.SSHRoute != nil && it.Snap.SSHRoute.OK) || (hasBound && (boundAU.ActiveG4 || boundAU.AnyActiveG4 || len(boundAU.Sessions) > 0)) || it.Snap.Task.Running || (it.Snap.Hardware != nil && it.Snap.Hardware.OK)
		if busy {
			runningCount++
		} else {
			unauth := hasBound && boundAU.AuthState == "unauthenticated"
			zeroBal := hasBound && boundAU.HasBalance && boundAU.Balance <= 0
			if !unauth && !zeroBal {
				raceReadyCount++
			}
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
	if race != nil {
		var raceBanner string
		if race.Winner != "" {
			raceBanner = fmt.Sprintf("🏁 <b>多账号竞速已出机</b> · 胜出 <code>%s</code> (<code>%s</code>)，其余已停",
				tgapi.Escape(race.Winner), tgapi.Escape(race.WinnerAccount))
		} else {
			raceBanner = fmt.Sprintf("🏁 <b>多账号竞速排队中</b> · 参赛 <code>%s</code> · 累计 %d 轮",
				tgapi.Escape(strings.Join(race.Participants, ", ")), race.TotalAttempts)
		}
		b.WriteString(tgapi.QuoteBlock(raceBanner) + "\n\n")
	}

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
				cardLines = append(cardLines, "⏳ 进度: <code>"+tgapi.Escape(allocationStage(snap.Task))+"</code>")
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
	if race != nil {
		if race.Winner == "" {
			rows = append(rows, []tgapi.InlineKeyboardButton{
				{Text: "⏹ 取消竞速排队", CallbackData: fmt.Sprintf("fleet:race:cancel:%d", race.ID), Style: "danger"},
			})
		} else {
			rows = append(rows, []tgapi.InlineKeyboardButton{
				{Text: "🏆 查看胜出实例 " + race.Winner, CallbackData: "fleet:use:" + race.Winner, Style: "primary"},
			})
		}
	} else if raceReadyCount >= 2 {
		rows = append(rows, []tgapi.InlineKeyboardButton{
			{Text: fmt.Sprintf("🏁 多号竞速抢 G4 (%d个空闲)", raceReadyCount), CallbackData: "fleet:race", Style: "success"},
		})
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

// RenderHomeCard renders the Layer-2 Instance Overview Dashboard.
func RenderHomeCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	return RenderHomeCardForInstance(snap, st, "")
}

// RenderHomeCardForInstance renders the Layer-2 Instance Overview Dashboard for a known instance name.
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
		verdict = fmt.Sprintf("🟠 <b>G4 暂未分配</b> · %s", tgapi.Escape(snap.Task.Name))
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

	tunnelMode := snap.Env.TunnelMode
	if tunnelMode == "" {
		tunnelMode = "cf"
	}
	alias := displayModelAliasForState(snap, st)
	_, _, modelDesc, _ := resolvedModelDetail(snap, st)
	_, activeComboLabel := detectActiveCombo(snap, st)
	applyStatus, hasDrift := configApplyStatus(snap, st)
	svcLines := []string{
		"<b>📡 当前方案与接口</b>",
		fmt.Sprintf("方案: <b>%s</b> · 别名 <code>%s</code>", tgapi.Escape(activeComboLabel), tgapi.Escape(alias)),
		fmt.Sprintf("对话: %s · <code>%s KV</code>", tgapi.Escape(modelDesc), tgapi.Escape(activeKVDtype(snap, st))),
		ragSummaryLine(snap, st),
	}
	if snap.ModelsOK && snap.ObservedPreset != "" {
		svcLines = append(svcLines, "实测权重: "+tgapi.Code(snap.ObservedPreset))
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
		g4StatusLine = "G4 显卡: 🟠 <b>申请中</b>"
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

	blockers := collectBlockers(snap)
	if snap.Task.Name != "" || len(blockers) > 0 {
		misc := []string{"<b>🧩 任务与提醒</b>"}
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
	if snap.ModelsOK && len(snap.Models) > 0 {
		infoLines = append(infoLines, "在线模型: "+tgapi.Code(snap.Models[0]))
		if snap.ObservedPreset != "" {
			infoLines = append(infoLines, "精确调用: "+tgapi.Code(snap.ObservedPreset))
		}
	}
	infoLines = append(infoLines, "<code>auto</code> 跟随部署 · 指定模型不跨家族 · 固定实例用 <code>X-G4-Instance</code>")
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
		epLines = append(epLines, "向量/重排 (RAG): <code>"+tgapi.Escape(base+"/v1/embeddings")+"</code> · <code>/v1/rerank</code>")
	}
	if activeComfyUIEnabled(snap, st) {
		epLines = append(epLines, "生图工作台 (ComfyUI): <code>"+tgapi.Escape(base+"/")+"</code>")
	}
	if activeAudioEnabled(snap, st) {
		epLines = append(epLines, "语音 (ASR/TTS): <code>"+tgapi.Escape(base+"/v1/audio/speech")+"</code> · <code>/v1/audio/transcriptions</code>")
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
			{Text: "☁️ Colab 项目 ID", CallbackData: "gcp:open"},
			{Text: "🛑 停机释放 G4", CallbackData: "confirm:stop", Style: "danger"},
		},
	}
	if tunnelMode == "both" {
		rows = append(rows, []tgapi.InlineKeyboardButton{{Text: "🔌 接入 SSH 副入口", CallbackData: "act:attach_ssh"}})
	}
	return body, appendNav(rows)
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
		{settingsButton("🕒 修改开关机时间", "duty:edit")},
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
			labels := map[string]string{
				"single_tool_call":             "单工具调用",
				"parallel_tool_calls":          "并行工具调用",
				"reasoning_separation_hygiene": "推理内容分离",
				"strict_json_arg_types":        "JSON 参数类型",
				"long_context_bug_needle":      "长上下文缺陷定位",
			}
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
