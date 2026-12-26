package bot

import (
	"fmt"
	"strings"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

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
			if diag := tgapi.DiagnoseLogError(hw.Error, nil); diag != "" {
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
		metaParts := []string{}
		if g.DriverVersion != "" {
			metaParts = append(metaParts, "驱动 "+g.DriverVersion)
		}
		if g.CUDAVersion != "" {
			metaParts = append(metaParts, "CUDA "+g.CUDAVersion)
		}
		gpuLines := []string{"<b>🎮 GPU</b>"}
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

func logTabCallback(src string, n int, details bool) string {
	cb := fmt.Sprintf("tab:logs:%s:%d", src, n)
	if details {
		cb += ":raw"
	}
	return cb
}

func logsSourceLayoutFor(target string, lines int) logSourceLayout {
	layout := logSourceLayout{label: target}
	for idx, src := range logSources {
		btn := tgapi.InlineKeyboardButton{Text: src.label, CallbackData: logTabCallback(src.id, lines, false)}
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
			{Text: "🔄 刷新", CallbackData: logTabCallback(target, lines, expanded)},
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
	return body, appendNav([][]tgapi.InlineKeyboardButton{layout.row1, layout.row2, {
		{Text: toggle, CallbackData: logTabCallback(target, lines, !expanded)},
		{Text: fmt.Sprintf("最近 %d 行", window), CallbackData: logTabCallback(target, window, expanded)},
		{Text: "🔄 刷新", CallbackData: refreshCB},
	}})
}
