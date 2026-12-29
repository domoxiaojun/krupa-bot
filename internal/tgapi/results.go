package tgapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
)

var allocationRound = regexp.MustCompile(`G4 allocate attempt ([0-9]+(?:/[0-9]+)?)`)
var downloadProgress = regexp.MustCompile(`downloading\s+([^\s:]+):\s*([0-9.]+(?:/[0-9.]+)?\s*GiB\s*\([^)]+\))`)
var downloadStart = regexp.MustCompile(`downloading\s+[^/\s]+/([^\s]+)\s+\(([0-9.]+\s*GiB)\)`)
var httpCheck = regexp.MustCompile(`^(OpenAI /v1/chat/completions|Anthropic /v1/messages|/v1/models|/v1/embeddings|/v1/rerank|/health): HTTP ([0-9]{3})`)
var authCheck = regexp.MustCompile(`auth_gate: unauth=([0-9]{3}) wrong_key=([0-9]{3})`)

var allocationRetry = regexp.MustCompile(`^\[start_g4\] G4 retry attempt=([0-9]+) http=([0-9]+) ms=([0-9]+) range=([0-9]+)-([0-9]+) delay=([0-9]+) next=([0-9]{1,12})$`)

// AllocationPause returns only the operator-facing explanation of a stopped allocation.
func AllocationPause(lines []string) string {
	for i := len(lines) - 1; i >= 0; i-- {
		if reason, ok := strings.CutPrefix(lines[i], "[start_g4] ERROR: G4_ALLOC_PAUSED "); ok {
			return reason
		}
	}
	return ""
}

func retryStage(m []string) string {
	label := "累计申请 " + m[1] + " 次"
	if m[2] != "0" {
		label += " · HTTP " + m[2]
	}
	if ms, _ := strconv.Atoi(m[3]); ms > 0 {
		label += fmt.Sprintf(" · %.1fs", float64(ms)/1000)
	}
	next, _ := strconv.ParseInt(m[7], 10, 64)
	if next == 0 {
		return label + " · 即将达到申请时限"
	}
	low, _ := strconv.Atoi(m[4])
	high, _ := strconv.Atoi(m[5])
	delay, _ := strconv.Atoi(m[6])
	window := m[6] + " 秒"
	if low != high && delay >= low && delay <= high {
		window = fmt.Sprintf("%d–%d 秒", low, high)
		if low%60 == 0 && high%60 == 0 {
			window = fmt.Sprintf("%d–%d 分钟", low/60, high/60)
		}
	}
	return label + "\n⏳ 退避 " + window + " · 下次申请 " + time.Unix(next, 0).Format("15:04:05")
}

func operationStage(line string) string {
	if m := allocationRetry.FindStringSubmatch(line); m != nil {
		return retryStage(m)
	}
	if strings.Contains(line, "G4 allocate attempt") && strings.Contains(line, "timed out") {
		return "分配请求超时，正在核对会话状态"
	}
	if m := allocationRound.FindStringSubmatch(line); m != nil {
		return "申请 G4 · 第 " + m[1] + " 轮"
	}
	if m := downloadProgress.FindStringSubmatch(line); m != nil {
		return "拉取权重 · " + m[2]
	}
	if m := downloadStart.FindStringSubmatch(line); m != nil {
		return "拉取权重 · " + m[2] + " (连接中)"
	}
	for _, stage := range [][2]string{
		{"[Scenario 1: prefix]", "测量冷、热缓存的首字延迟"},
		{"[Scenario 2: trajectory]", "测试多轮对话"},
		{"[Scenario 3: burst]", "测试并发吞吐与会话隔离"},
		{"[Scenario 4: quality]", "检查工具调用、参数与长上下文检索"},
		{"warmup request", "预热模型"},
		{"G4 session", "已检测到 G4 在线，继续部署"},
		{"G4 allocated on attempt", "已抢到 G4，准备部署环境"},
		{"reusing already-allocated G4", "复用已在线 G4 会话"},
		{"G4 allocate rate-limited", "触发限流退避，稍后重试"},
		{"G4 allocate failed", "分配失败，等待重试"},
		{"认证/配置异常", "账号认证异常，已停止抢占"},
		{"配额/资格不足", "账号配额不足，已停止抢占"},
		{"分配结果待对账", "分配结果待确认，重新核对会话"},
		{"分配状态暂不可确认", "会话状态暂不可确认，准备重试"},
		{"释放孤儿分配", "清理孤儿分配，准备重试"},
		{"preflight sessions", "检查账号会话"},
		{"preflight usage", "检查账号余额"},
		{"preparing remote dirs", "准备实例工作目录"},
		{"deploy bundle ready", "打包上传部署配置与脚本"},
		{"uploading boot_g4", "上传模型配置和启动程序"},
		{"extracting deploy bundle", "远端解包并启动 boot_g4 部署"},
		{"configuring remote permissions", "启动远端 boot_g4 部署"},
		{"superseding stale boot_g4", "清理残留启动进程"},
		{"phase 1: waiting for remote .boot_ready", "等待远端部署完成"},
		{"phase 2: verifying endpoint", "验证公网服务入口"},
		{"installing ninja wheel", "安装 Ninja 编译工具"},
		{"installing apt packages", "安装系统依赖"},
		{"installing huggingface_hub", "安装 HF 加速下载组件"},
		{"installing ComfyUI", "安装 ComfyUI 环境"},
		{"download stalled", "下载卡顿，正在自动重试"},
		{"retrying ", "重试拉取模型权重"},
		{"downloading", "拉取模型权重"},
		{"staging", "准备模型权重"},
		{"shallow-cloning ", "拉取组件源码"},
		{"cloning ", "拉取引擎源码"},
		{"building Basalt", "编译 Basalt 推理引擎"},
		{"building llama-server", "编译 RAG 推理引擎"},
		{"Building", "编译推理引擎"},
		{"Linking", "链接推理引擎"},
		{"starting basalt", "启动 Basalt 推理服务"},
		{"starting comfyui", "启动 ComfyUI 生图服务"},
		{"waiting for", "等待实例就绪"},
		{"verified release", "已确认释放会话"},
		{"already absent", "会话已释放"},
		{"handoff OK", "服务已就绪"},
		{"running boot_g4.py", "正在重启模型服务"},
		{"smoke target:", "开始检查接口"},
		{"stopping Colab session", "正在释放会话"},
	} {
		if strings.Contains(line, stage[0]) {
			return stage[1]
		}
	}
	return ""
}
func Timeline(lines []string) string {
	for i := len(lines) - 1; i >= 0; i-- {
		if stage := operationStage(lines[i]); stage != "" {
			return stage
		}
	}
	// Fall back to the latest non-empty trimmed log line so operators never fly blind.
	for i := len(lines) - 1; i >= 0; i-- {
		s := strings.TrimSpace(lines[i])
		if s == "" || strings.HasPrefix(s, "---") || strings.HasPrefix(s, "===") {
			continue
		}
		if r := []rune(s); len(r) > 48 {
			return string(r[:45]) + "..."
		}
		return s
	}
	return "等待本阶段结果"
}

// tunnelCheck decodes the result lines emitted by ctl_g4.sh verify_model_endpoint.
func tunnelCheck(line string) (message string, passed bool) {
	label, result, found := strings.Cut(strings.TrimSpace(line), " endpoint: ")
	if !found {
		return "", false
	}
	switch label {
	case "SSH":
		label = "SSH 回源"
	case "Cloudflare":
		label = "Cloudflare 入口"
	default:
		return "", false
	}
	switch {
	case result == "connection failed":
		return label + "连接失败", false
	case strings.HasPrefix(result, "expected unauthenticated HTTP 401, got "):
		code := strings.TrimPrefix(result, "expected unauthenticated HTTP 401, got ")
		if len(code) == 3 && strings.Trim(code, "0123456789") == "" {
			return label + "无密钥请求预期 401，实际 " + code, false
		}
	case strings.HasPrefix(result, "authenticated model ") && strings.HasSuffix(result, " unavailable"), result == "unexpected model":
		return label + "未能用实例密钥查到预期模型", false
	case strings.HasPrefix(result, "authenticated model ") && strings.HasSuffix(result, " available"):
		return label + "鉴权和模型列表通过", true
	}
	return "", false
}

func SmokeResult(lines []string) string {
	var out []string
	for _, line := range lines {
		if message, ok := tunnelCheck(line); message != "" {
			icon := "❌"
			if ok {
				icon = "✅"
			}
			out = append(out, icon+" "+message)
			continue
		}
		if m := authCheck.FindStringSubmatch(line); m != nil {
			icon := "✅"
			if m[1] != "401" || m[2] != "401" {
				icon = "❌"
			}
			out = append(out, fmt.Sprintf("%s 鉴权 · 无密钥 %s / 错误密钥 %s", icon, m[1], m[2]))
			continue
		}
		if m := httpCheck.FindStringSubmatch(line); m != nil {
			label := map[string]string{
				"/v1/models":                  "模型列表",
				"OpenAI /v1/chat/completions": "OpenAI 对话",
				"Anthropic /v1/messages":      "Anthropic 对话",
				"/v1/embeddings":              "向量编码",
				"/v1/rerank":                  "语义重排",
				"/health":                     "健康检查",
			}[m[1]]
			icon := "✅"
			if m[2] != "200" {
				icon = "❌"
			}
			out = append(out, icon+" "+label+" · HTTP "+m[2])
		}
	}
	return strings.Join(out, "\n")
}

var (
	buildStep           = regexp.MustCompile(`^\[(\d+/\d+)\] (Building|Linking)\b`)
	tunnelConn          = regexp.MustCompile(`Registered tunnel connection connIndex=(\d+)`)
	requestStats        = regexp.MustCompile(`\[server\] request prompt (\d+) cached (\d+) output (\d+)\b`)
	serverDoneStats     = regexp.MustCompile(`\[server\]\s+(s\d+)\s+done\s+pp=(\d+)/(\d+)c\s+([\d.]+s)(?:\s+([\d.]+t/s))?\s+tg=(\d+)(?:\s+([\d.]+t/s))?`)
	serverAcc           = regexp.MustCompile(`\bacc=([\d.]+%)`)
	serverDL            = regexp.MustCompile(`\bdl=([\d.]+)`)
	requestTiming       = regexp.MustCompile(`\bttft=([\d.]+s)\b`)
	requestEnd          = regexp.MustCompile(`\bend=([\w-]+)`)
	ragGatewayLine      = regexp.MustCompile(`^\[rag-gateway\]\s+(\S+)\s+(\S+)\s+->\s+(\S+)\s+status=(\d+)\s+([\d.]+ms)`)
	llamaListenLine     = regexp.MustCompile(`(?:main:\s+server is listening on|HTTP server listening on)\s+(\S+)`)
	tqdmProgressLine    = regexp.MustCompile(`^(?:([^\r\n|]{1,40}):\s*)?(\d{1,3})%\|[^|\r\n]*\|\s*([0-9.]+[A-Za-z]?)/([0-9.]+[A-Za-z]?)\s*\[([^\]]+)\]`)
	comfyPromptExecLine = regexp.MustCompile(`^(?:\[INFO\]\s*)?Prompt executed in ([0-9.]+ seconds)`)
	logSectionFile      = regexp.MustCompile(`^===\s+(.+?)\s+===$`)
	logIssue            = regexp.MustCompile(`(?i)\b(err|error|failed|failure|fatal|panic|warn|warning|denied|unauthorized|forbidden|timeout|oom|exception)\b|\b(?:http(?:/\d\.\d)?[ =:]*(?:[45]\d\d)|status=(?:fail|[45]\d\d)|hard_fail=true)\b|\w+Error:|失败|异常`)
)

type logEventItem struct {
	ts             string
	html           string
	pendingPrompt  string
	pendingCached  string
	isProgress     bool
	progressPrefix string
	progressTotal  string
	progressStep   int
	progressPct    int
}

func formatCompactTokens(raw string) string {
	n, err := strconv.ParseInt(raw, 10, 64)
	if err != nil {
		return raw
	}
	switch {
	case n >= 1_000_000:
		return fmt.Sprintf("%.2fM", float64(n)/1_000_000)
	case n >= 1_000:
		return fmt.Sprintf("%.1fK", float64(n)/1_000)
	default:
		return raw
	}
}

func formatDoneStatsLine(line string) string {
	m := serverDoneStats.FindStringSubmatch(line)
	if m == nil {
		return ""
	}
	slot, ppRaw, cachedRaw, tgRaw, tgTPS := m[1], m[2], m[3], m[6], m[7]
	ppVal, _ := strconv.ParseInt(ppRaw, 10, 64)
	cachedVal, _ := strconv.ParseInt(cachedRaw, 10, 64)
	cachePart := "(无缓存)"
	if cachedVal > 0 && ppVal > 0 {
		pct := float64(cachedVal) * 100.0 / float64(ppVal)
		cachePart = fmt.Sprintf("(缓存 %.1f%%)", pct)
	} else if cachedVal > 0 {
		cachePart = fmt.Sprintf("(缓存 %s)", formatCompactTokens(cachedRaw))
	}
	msg := fmt.Sprintf("[%s] 输入 %s %s → 输出 %s", slot, formatCompactTokens(ppRaw), cachePart, tgRaw)
	if tgTPS != "" {
		msg += " · " + tgTPS
	}
	if t := requestTiming.FindStringSubmatch(line); t != nil {
		msg += " · 首字 " + t[1]
	}
	if acc := serverAcc.FindStringSubmatch(line); acc != nil {
		spec := "投机 " + acc[1]
		if dl := serverDL.FindStringSubmatch(line); dl != nil {
			spec += "×" + dl[1]
		}
		msg += " · " + spec
	}
	if end := requestEnd.FindStringSubmatch(line); end != nil && end[1] != "stop" {
		msg += " · " + end[1]
	}
	return msg
}

func formatLogJSONLine(rawLine string, loc *time.Location) (ts, msg string, isIssue, ok bool) {
	var entry struct {
		Level     string `json:"level"`
		Message   string `json:"message"`
		Msg       string `json:"msg"`
		Status    string `json:"status"`
		Error     string `json:"error"`
		Timestamp string `json:"ts"`
		Time      string `json:"time"`
		OK        *bool  `json:"ok"`
		TFE       string `json:"tfe"`
		Kernel    string `json:"kernel"`
		RunMS     int64  `json:"run_ms"`
	}
	if json.Unmarshal([]byte(rawLine), &entry) != nil {
		return "", "", false, false
	}
	for _, rawTS := range []string{entry.Timestamp, entry.Time} {
		if rawTS != "" {
			if parsed, parsedOK := parseISOTimestamp(rawTS, loc); parsedOK {
				ts = parsed
				break
			}
		}
	}
	if entry.TFE != "" || entry.Kernel != "" || entry.Status == "idle_no_session" || entry.Status == "unauthenticated" {
		if entry.OK != nil && *entry.OK {
			kaMsg := fmt.Sprintf("保活正常 · TFE %s · Kernel %s", entry.TFE, entry.Kernel)
			if entry.RunMS > 0 {
				kaMsg += fmt.Sprintf(" · %dms", entry.RunMS)
			}
			return ts, kaMsg, false, true
		}
		switch entry.Status {
		case "idle_no_session":
			return ts, "保活待机 · 无活跃会话", false, true
		case "unauthenticated":
			return ts, "保活异常 · 账号未登录", true, true
		default:
			reason := strings.TrimSpace(strings.Join([]string{entry.Status, entry.Error}, " "))
			if reason == "" {
				reason = "未知异常"
			}
			return ts, "保活异常 · " + reason, true, true
		}
	}
	if joined := strings.Join(strings.Fields(strings.Join([]string{entry.Level, entry.Message, entry.Msg, entry.Status, entry.Error}, " ")), " "); joined != "" {
		return ts, joined, logIssue.MatchString(joined), true
	}
	return ts, "", false, false
}

func formatTaggedLine(ts, escapedHTML string) string {
	if ts == "" {
		return escapedHTML
	}
	return "<code>" + Escape(ts) + "</code> " + escapedHTML
}

func truncateLogText(s string, maxRunes int) string {
	if r := []rune(s); len(r) > maxRunes {
		return string(r[:maxRunes-1]) + "…"
	}
	return s
}

// FormatLogSummary parses raw log lines into concise HTML-formatted lines with localized timestamps.
func FormatLogSummary(raw string, loc *time.Location, maxEvents int) []string {
	if maxEvents <= 0 {
		maxEvents = 12
	}
	var events []logEventItem
	var issues []logEventItem
	connections := make(map[string]bool)
	var build, precheck string

	addEvent := func(ts, msg string) {
		msg = truncateLogText(msg, 180)
		escaped := formatTaggedLine(ts, Escape(msg))
		if len(events) > 0 && events[len(events)-1].html == escaped {
			return
		}
		events = append(events, logEventItem{ts: ts, html: escaped})
	}
	addIssue := func(ts, msg string) {
		msg = truncateLogText(msg, 180)
		escaped := formatTaggedLine(ts, Escape(msg))
		if len(issues) > 0 && issues[len(issues)-1].html == escaped {
			return
		}
		issues = append(issues, logEventItem{ts: ts, html: escaped})
	}

	for _, rawLine := range strings.Split(CleanLogOutput(raw, ""), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		ts, body := extractLineTimestamp(line, loc)
		if strings.HasPrefix(body, "{") {
			if jTS, jMsg, jIssue, ok := formatLogJSONLine(body, loc); ok {
				if ts == "" {
					ts = jTS
				}
				if jIssue {
					addIssue(ts, jMsg)
				} else {
					addEvent(ts, jMsg)
				}
				continue
			}
		}
		line = body
		switch {
		case strings.Trim(line, ". ") == "":
			continue
		case logSectionFile.MatchString(line):
			rawPath := logSectionFile.FindStringSubmatch(line)[1]
			if idx := strings.LastIndex(rawPath, "/"); idx >= 0 {
				rawPath = rawPath[idx+1:]
			}
			addEvent(ts, "📄 "+rawPath)
		case ragGatewayLine.MatchString(line):
			m := ragGatewayLine.FindStringSubmatch(line)
			codeVal, _ := strconv.Atoi(m[4])
			gwMsg := fmt.Sprintf("[网关] %s %s → %s · %s (%s)", m[1], m[2], m[3], m[4], m[5])
			if codeVal >= 400 {
				addIssue(ts, gwMsg)
			} else {
				addEvent(ts, gwMsg)
			}
		case llamaListenLine.MatchString(line):
			m := llamaListenLine.FindStringSubmatch(line)
			addEvent(ts, "[llama] 监听就绪 · "+m[1])
		case tqdmProgressLine.MatchString(line):
			m := tqdmProgressLine.FindStringSubmatch(line)
			prefix := strings.TrimSpace(m[1])
			pctVal, _ := strconv.Atoi(m[2])
			curStr, totStr, timing := m[3], m[4], strings.TrimSpace(m[5])
			stepVal, stepErr := strconv.Atoi(curStr)
			label := "🎨 采样进度"
			if prefix != "" {
				label = "⏳ " + prefix
			}
			progMsg := fmt.Sprintf("%s %d%% · %s/%s [%s]", label, pctVal, curStr, totStr, timing)
			item := logEventItem{
				ts:             ts,
				html:           formatTaggedLine(ts, Escape(truncateLogText(progMsg, 180))),
				isProgress:     true,
				progressPrefix: prefix,
				progressTotal:  totStr,
				progressStep:   stepVal,
				progressPct:    pctVal,
			}
			// Collapse consecutive updates within the same pass, while preserving multi-pass boundaries
			// (e.g. Wan 2.2 High-Noise 10/10 followed by Low-Noise 1/10 starts a new line).
			if n := len(events); n > 0 && events[n-1].isProgress &&
				events[n-1].progressPrefix == prefix &&
				events[n-1].progressTotal == totStr {
				samePass := pctVal >= events[n-1].progressPct
				if stepErr == nil {
					samePass = stepVal >= events[n-1].progressStep
				}
				if samePass {
					events[n-1] = item
					continue
				}
			}
			events = append(events, item)
		case comfyPromptExecLine.MatchString(line):
			m := comfyPromptExecLine.FindStringSubmatch(line)
			addEvent(ts, "✅ 生成完成 · 耗时 "+m[1])
		case logIssue.MatchString(line) || strings.HasPrefix(line, "FAILED:"):
			addIssue(ts, line)
		case buildStep.MatchString(line):
			build = "编译进度 " + buildStep.FindStringSubmatch(line)[1]
		case strings.Contains(line, "Basalt build finished in "):
			_, duration, _ := strings.Cut(line, "Basalt build finished in ")
			build = "Basalt 编译完成 · " + duration
		case tunnelConn.MatchString(line):
			connections[tunnelConn.FindStringSubmatch(line)[1]] = true
		case strings.Contains(line, "precheck complete hard_fail=false") || strings.Contains(line, "SUMMARY: Environment is healthy"):
			precheck = "隧道网络预检通过"
		case strings.Contains(line, "precheck component=") && strings.Contains(line, "status=pass"), strings.Contains(line, "INF |"), strings.Contains(line, "INF +"), strings.Contains(line, "INF Tunnel connection curve preferences"), strings.HasPrefix(line, "|"), strings.Trim(line, "+-= ") == "", line == "<redacted>":
			continue
		case strings.Contains(line, "INF Updated to new configuration"):
			addEvent(ts, "隧道路由已更新")
		case serverDoneStats.MatchString(line):
			m := serverDoneStats.FindStringSubmatch(line)
			ppRaw, cachedRaw := m[2], m[3]
			// Drop the preceding "output 0" placeholder emitted before completion for the same prompt.
			for i := len(events) - 1; i >= 0 && i >= len(events)-6; i-- {
				if events[i].pendingPrompt == ppRaw && events[i].pendingCached == cachedRaw {
					events = append(events[:i], events[i+1:]...)
					break
				}
			}
			if doneMsg := formatDoneStatsLine(line); doneMsg != "" {
				events = append(events, logEventItem{
					ts:   ts,
					html: formatTaggedLine(ts, Escape(truncateLogText(doneMsg, 180))),
				})
			}
		case requestStats.MatchString(line):
			m := requestStats.FindStringSubmatch(line)
			msg := fmt.Sprintf("输入 %s · 缓存 %s · 输出 %s tokens", m[1], m[2], m[3])
			if t := requestTiming.FindStringSubmatch(line); t != nil {
				msg += " · 首字 " + t[1]
			}
			if end := requestEnd.FindStringSubmatch(line); end != nil {
				msg += " · " + end[1]
			}
			item := logEventItem{
				ts:   ts,
				html: formatTaggedLine(ts, Escape(truncateLogText(msg, 180))),
			}
			if m[3] == "0" {
				item.pendingPrompt = m[1]
				item.pendingCached = m[2]
			}
			// Equal metrics can belong to distinct requests.
			events = append(events, item)
		case strings.Contains(line, "[boot_g4] READY"):
			addEvent(ts, "部署脚本报告服务就绪")
		case strings.Contains(line, "[boot_g4] local health ready:"):
			addEvent(ts, "本地健康检查通过")
		case strings.Contains(line, "[boot_g4] starting tmux session:"):
			_, name, _ := strings.Cut(line, "tmux session: ")
			addEvent(ts, "启动进程 · "+name)
		case strings.HasPrefix(line, "Model alias:") || strings.HasPrefix(line, "Model source:"):
			label, value, _ := strings.Cut(line, ": ")
			if label == "Model alias" {
				addEvent(ts, "模型别名 · "+value)
			} else {
				addEvent(ts, "权重 · "+value)
			}
		case strings.HasPrefix(line, "[boot_g4] basalt cmd:"), strings.HasPrefix(line, "[boot_g4] wrote "), strings.HasPrefix(line, "API key:"), strings.HasPrefix(line, "Boot nonce:"), strings.HasPrefix(line, "Tunnel mode:"), strings.HasPrefix(line, "OpenAI Base URL:"), strings.HasPrefix(line, "Anthropic Base URL:"), strings.HasPrefix(line, "Local listen:"):
			continue
		default:
			addEvent(ts, line)
		}
	}

	var out []string
	for _, issue := range issues[max(0, len(issues)-5):] {
		out = append(out, "⚠️ "+issue.html)
	}
	if build != "" {
		out = append(out, Escape(build))
	}
	if len(connections) > 0 {
		out = append(out, fmt.Sprintf("已记录 %d 条隧道连接注册", len(connections)))
	}
	if precheck != "" {
		out = append(out, precheck)
	}
	for _, event := range events[max(0, len(events)-maxEvents):] {
		out = append(out, "• "+event.html)
	}
	return out
}

// DiagnosticLines summarizes the fetched window and keeps recent failures visible
// even if later compiler progress or successful checks fill the tail.
func DiagnosticLines(raw string) string {
	lines := FormatLogSummary(raw, nil, 12)
	if len(lines) == 0 {
		return "暂无可显示的事件"
	}
	return strings.Join(lines, "\n")
}

// TaskFailure prioritizes concrete failure evidence over generic harness summary lines.
func TaskFailure(lines []string, err error) string {
	if err == nil {
		return ""
	}
	if errors.Is(err, context.Canceled) || strings.Contains(strings.ToLower(err.Error()), "context canceled") {
		return "任务已取消"
	}
	if reason := AllocationPause(lines); reason != "" {
		return reason
	}
	clean := make([]string, 0, len(lines))
	for _, raw := range lines {
		line := strings.TrimSpace(CleanLogOutput(raw, ""))
		if line != "" {
			clean = append(clean, line)
		}
	}
	for i := len(clean) - 1; i >= 0; i-- {
		line := clean[i]
		if message, passed := tunnelCheck(line); message != "" && !passed {
			return message
		}
		if isGenericHarnessFailure(line) {
			continue
		}
		low := strings.ToLower(line)
		if strings.Contains(low, "error:") || strings.Contains(low, "fatal:") || strings.Contains(low, "unconfirmed") {
			return truncateFailureLine(line)
		}
		if m := httpCheck.FindStringSubmatch(line); m != nil && m[2] != "200" {
			return m[1] + " 返回 HTTP " + m[2]
		}
		if m := authCheck.FindStringSubmatch(line); m != nil && (m[1] != "401" || m[2] != "401") {
			return "入口鉴权结果异常"
		}
		if diag := DiagnoseLogError(line, nil); diag != "" {
			return diag
		}
	}
	for i := len(clean) - 1; i >= 0; i-- {
		line := clean[i]
		if authCheck.MatchString(line) || httpCheck.MatchString(line) || strings.Contains(line, "expected 401") {
			continue
		}
		if diag := DiagnoseLogError(line, nil); diag != "" {
			return diag
		}
	}
	for i := len(clean) - 1; i >= 0; i-- {
		line := clean[i]
		if isGenericHarnessFailure(line) {
			return truncateFailureLine(line)
		}
		if strings.Contains(strings.ToLower(line), "error:") {
			return truncateFailureLine(line)
		}
	}
	if diag := DiagnoseLogError(err.Error(), err); diag != "" {
		return diag
	}
	return err.Error()
}

func isGenericHarnessFailure(line string) bool {
	low := strings.ToLower(strings.TrimSpace(line))
	if !strings.HasPrefix(low, "[start_g4] error:") {
		return false
	}
	return strings.Contains(low, "boot reported fatal") ||
		strings.Contains(low, "timed out waiting for remote .boot_ready") ||
		strings.Contains(low, "could not allocate g4 after retries") ||
		strings.Contains(low, "exited before writing .boot_ready")
}

func truncateFailureLine(line string) string {
	if len([]rune(line)) > 180 {
		return string([]rune(line)[:177]) + "…"
	}
	return line
}

// HasKeptG4Session reports whether start_g4.sh output indicates a billing G4 runtime was kept.
func HasKeptG4Session(lines []string) bool {
	joined := strings.Join(lines, "\n")
	return strings.Contains(joined, "KEEPING G4 session") || strings.Contains(joined, "KEEPING verified G4 session")
}

// RenderKeptG4Alert appends the billing-G4 retention notice and matching action keyboard
// when start_g4.sh preserved a live G4 runtime; otherwise it returns the header with a home button.
func RenderKeptG4Alert(header string, lines []string) (string, *InlineKeyboardMarkup) {
	if HasKeptG4Session(lines) {
		header += "\n⚠️ <b>已保留抢到的 G4 机器（未释放，正在计费）</b>，可直接重试部署复用或手动释放"
		return header, &InlineKeyboardMarkup{InlineKeyboard: [][]InlineKeyboardButton{{
			{Text: "🚀 重试部署 (复用本机)", CallbackData: "act:deploy", Style: "primary"},
			{Text: "🛑 释放 G4", CallbackData: "confirm:stop", Style: "danger"},
		}}}
	}
	return header, &InlineKeyboardMarkup{InlineKeyboard: [][]InlineKeyboardButton{{
		{Text: "🏠 主控面板", CallbackData: "tab:home", Style: "primary"},
	}}}
}
