package tgapi

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

var allocationRound = regexp.MustCompile(`G4 allocate attempt ([0-9]+(?:/[0-9]+)?)`)
var httpCheck = regexp.MustCompile(`^(OpenAI /v1/chat/completions|Anthropic /v1/messages|/v1/models|/health): HTTP ([0-9]{3})`)
var authCheck = regexp.MustCompile(`auth_gate: unauth=([0-9]{3}) wrong_key=([0-9]{3})`)

func operationStage(line string) string {
	if m := allocationRound.FindStringSubmatch(line); m != nil {
		return "申请 G4 · 第 " + m[1] + " 轮"
	}
	for _, stage := range [][2]string{{"[Scenario 1: prefix]", "测量冷、热缓存的首字延迟"}, {"[Scenario 2: trajectory]", "测试多轮对话"}, {"[Scenario 3: burst]", "测试并发吞吐与会话隔离"}, {"[Scenario 4: quality]", "检查工具调用、参数与长上下文检索"}, {"warmup request", "预热模型"}, {"G4 allocate failed", "分配失败，等待重试"}, {"preflight sessions", "检查账号会话"}, {"preparing remote dirs", "准备实例工作目录"}, {"uploading boot_g4", "上传模型配置和启动程序"}, {"waiting for", "等待实例就绪"}, {"verified release", "已确认释放会话"}, {"already absent", "会话已释放"}, {"handoff OK", "服务已就绪"}, {"running boot_g4.py", "正在重启模型服务"}, {"smoke target:", "开始检查接口"}, {"stopping Colab session", "正在释放会话"}} {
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
			label := map[string]string{"/v1/models": "模型列表", "OpenAI /v1/chat/completions": "OpenAI 对话", "Anthropic /v1/messages": "Anthropic 对话", "/health": "健康检查"}[m[1]]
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
	buildStep     = regexp.MustCompile(`^\[(\d+/\d+)\] (Building|Linking)\b`)
	tunnelConn    = regexp.MustCompile(`Registered tunnel connection connIndex=(\d+)`)
	requestStats  = regexp.MustCompile(`\[server\] request prompt (\d+) cached (\d+) output (\d+)\b`)
	requestTiming = regexp.MustCompile(`\bttft=([\d.]+s)\b`)
	requestEnd    = regexp.MustCompile(`\bend=([\w-]+)`)
	logIssue      = regexp.MustCompile(`(?i)\b(err|error|failed|failure|fatal|panic|warn|warning|denied|unauthorized|forbidden|timeout|oom|exception)\b|\b(?:http(?:/\d\.\d)?[ =:]*(?:[45]\d\d)|status=(?:fail|[45]\d\d)|hard_fail=true)\b|\w+Error:|失败|异常`)
)

// DiagnosticLines summarizes the fetched window and keeps recent failures visible
// even if later compiler progress or successful checks fill the tail.
func DiagnosticLines(raw string) string {
	var events, issues []string
	connections := make(map[string]bool)
	var build, precheck string
	add := func(dst *[]string, msg string) {
		if r := []rune(msg); len(r) > 144 {
			msg = string(r[:143]) + "…"
		}
		if len(*dst) == 0 || (*dst)[len(*dst)-1] != msg {
			*dst = append(*dst, msg)
		}
	}
	for _, line := range strings.Split(CleanLogOutput(raw, ""), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "{") {
			var entry struct {
				Level   string
				Message string
				Msg     string
				Status  string
				Error   string
			}
			if json.Unmarshal([]byte(line), &entry) == nil {
				if msg := strings.Join(strings.Fields(strings.Join([]string{entry.Level, entry.Message, entry.Msg, entry.Status, entry.Error}, " ")), " "); msg != "" {
					line = msg
				}
			}
		}
		switch {
		case logIssue.MatchString(line) || strings.HasPrefix(line, "FAILED:"):
			add(&issues, line)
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
			add(&events, "隧道路由已更新")
		case requestStats.MatchString(line):
			m := requestStats.FindStringSubmatch(line)
			msg := fmt.Sprintf("输入 %s · 缓存 %s · 输出 %s tokens", m[1], m[2], m[3])
			if t := requestTiming.FindStringSubmatch(line); t != nil {
				msg += " · 首字 " + t[1]
			}
			if end := requestEnd.FindStringSubmatch(line); end != nil {
				msg += " · " + end[1]
			}
			// Equal metrics can belong to distinct requests.
			events = append(events, msg)
		case strings.Contains(line, "[boot_g4] READY"):
			add(&events, "部署脚本报告服务就绪")
		case strings.Contains(line, "[boot_g4] local health ready:"):
			add(&events, "本地健康检查通过")
		case strings.Contains(line, "[boot_g4] starting tmux session:"):
			_, name, _ := strings.Cut(line, "tmux session: ")
			add(&events, "启动进程 · "+name)
		case strings.HasPrefix(line, "Model alias:") || strings.HasPrefix(line, "Model source:"):
			label, value, _ := strings.Cut(line, ": ")
			if label == "Model alias" {
				add(&events, "模型别名 · "+value)
			} else {
				add(&events, "权重 · "+value)
			}
		case strings.HasPrefix(line, "[boot_g4] basalt cmd:"), strings.HasPrefix(line, "[boot_g4] wrote "), strings.HasPrefix(line, "API key:"), strings.HasPrefix(line, "Boot nonce:"), strings.HasPrefix(line, "Tunnel mode:"), strings.HasPrefix(line, "OpenAI Base URL:"), strings.HasPrefix(line, "Anthropic Base URL:"), strings.HasPrefix(line, "Local listen:"):
			continue
		default:
			add(&events, line)
		}
	}
	var out []string
	for _, issue := range issues[max(0, len(issues)-3):] {
		out = append(out, "⚠️ "+Escape(issue))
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
	for _, event := range events[max(0, len(events)-4):] {
		out = append(out, "• "+Escape(event))
	}
	if len(out) == 0 {
		return "暂无可显示的事件"
	}
	return strings.Join(out, "\n")
}

// TaskFailure prioritizes the command's actual failure over earlier successful HTTP checks.
func TaskFailure(lines []string, err error) string {
	if err == nil {
		return ""
	}
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(CleanLogOutput(lines[i], ""))
		if message, passed := tunnelCheck(line); message != "" && !passed {
			return message
		}
		low := strings.ToLower(line)
		if strings.Contains(low, "error:") || strings.Contains(low, "fatal:") || strings.Contains(low, "unconfirmed") {
			if len([]rune(line)) > 180 {
				line = string([]rune(line)[:177]) + "…"
			}
			return line
		}
		if m := httpCheck.FindStringSubmatch(line); m != nil && m[2] != "200" {
			return m[1] + " 返回 HTTP " + m[2]
		}
		if m := authCheck.FindStringSubmatch(line); m != nil && (m[1] != "401" || m[2] != "401") {
			return "入口鉴权结果异常"
		}
	}
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(CleanLogOutput(lines[i], ""))
		if authCheck.MatchString(line) || httpCheck.MatchString(line) || strings.Contains(line, "expected 401") {
			continue
		}
		if diag := DiagnoseLogError(line, nil); diag != "" {
			return diag
		}
	}
	if diag := DiagnoseLogError(err.Error(), err); diag != "" {
		return diag
	}
	return err.Error()
}
