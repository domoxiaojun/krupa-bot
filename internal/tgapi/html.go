package tgapi

import (
	"fmt"
	"html"
	"math"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode/utf16"
)

const MaxMessageUTF16 = 4096

// Escape escapes HTML special characters for Telegram HTML parse_mode.
func Escape(s string) string {
	return html.EscapeString(s)
}

// Bold wraps escaped text in <b>...</b>.
func Bold(s string) string {
	return "<b>" + html.EscapeString(s) + "</b>"
}

// Code wraps escaped inline code in <code>...</code>.
func Code(s string) string {
	return "<code>" + html.EscapeString(s) + "</code>"
}

// Pre wraps escaped preformatted block in <pre>...</pre>.
func Pre(lang, s string) string {
	if lang != "" {
		return fmt.Sprintf(`<pre><code class="language-%s">%s</code></pre>`, html.EscapeString(lang), html.EscapeString(s))
	}
	return "<pre>" + html.EscapeString(s) + "</pre>"
}

// ExpandableQuote wraps already-formatted HTML body in <blockquote expandable>...</blockquote>.
func ExpandableQuote(innerHTML string) string {
	return "<blockquote expandable>" + innerHTML + "</blockquote>"
}

// StatusBadge returns a colored status indicator badge.
func StatusBadge(ok bool, label string) string {
	if ok {
		return "🟢 <b>" + html.EscapeString(label) + "</b>"
	}
	return "🔴 <b>" + html.EscapeString(label) + "</b>"
}

// ProgressBar renders a compact Unicode bar like "▰▰▰▰▰▰▱▱▱▱ 60%".
func ProgressBar(ratio float64, width int) string {
	if width <= 0 {
		width = 10
	}
	if math.IsNaN(ratio) || ratio < 0 {
		ratio = 0
	} else if ratio > 1 {
		ratio = 1
	}
	filled := int(math.Round(ratio * float64(width)))
	if filled > width {
		filled = width
	}
	return strings.Repeat("▰", filled) + strings.Repeat("▱", width-filled) + fmt.Sprintf(" %d%%", int(math.Round(ratio*100)))
}

// UTF16Len returns the exact Telegram UTF-16 code unit length of s.
func UTF16Len(s string) int {
	n := 0
	for _, r := range s {
		n += utf16.RuneLen(r)
	}
	return n
}

// SafeExpandableLog safely embeds rawLog's tail inside <blockquote expandable><pre>...</pre></blockquote>
// while guaranteeing total UTF-16 code units <= maxUTF16 (clamped to <= 4096) and well-formed HTML tags.
func SafeExpandableLog(headerHTML, rawLog, footerHTML string, maxUTF16 int) string {
	if maxUTF16 <= 0 || maxUTF16 > MaxMessageUTF16 {
		maxUTF16 = 3900
	}
	rawLog = strings.ReplaceAll(rawLog, "\r\n", "\n")
	if strings.TrimSpace(rawLog) == "" {
		rawLog = "(暂无日志)"
	}

	build := func(body string, truncated bool) string {
		prefix := ""
		if truncated {
			prefix = "... (earlier lines truncated)\n"
		}
		quote := "<blockquote expandable><pre>" + html.EscapeString(prefix+body) + "</pre></blockquote>"
		var parts []string
		if headerHTML != "" {
			parts = append(parts, headerHTML)
		}
		parts = append(parts, quote)
		if footerHTML != "" {
			parts = append(parts, footerHTML)
		}
		return strings.Join(parts, "\n")
	}

	full := build(rawLog, false)
	if UTF16Len(full) <= maxUTF16 {
		return full
	}

	runes := []rune(rawLog)
	// Binary search largest suffix runes[start:] that fits maxUTF16.
	// Note: start index grows => suffix shrinks => UTF-16 length decreases monotonically.
	idx := sort.Search(len(runes), func(start int) bool {
		return UTF16Len(build(string(runes[start:]), true)) <= maxUTF16
	})
	if idx >= len(runes) {
		// Header + footer alone nearly fill budget; emit minimal expandable placeholder.
		return build("", true)
	}
	return build(string(runes[idx:]), true)
}

// SafeExpandableText embeds raw text's head inside <blockquote expandable>...</blockquote>
// while guaranteeing total UTF-16 code units <= maxUTF16.
func SafeExpandableText(headerHTML, rawText, footerHTML string, maxUTF16 int) string {
	if maxUTF16 <= 0 || maxUTF16 > MaxMessageUTF16 {
		maxUTF16 = 3900
	}
	rawText = strings.ReplaceAll(rawText, "\r\n", "\n")
	build := func(body string, truncated bool) string {
		suffix := ""
		if truncated {
			suffix = "\n... (truncated)"
		}
		quote := "<blockquote expandable>" + html.EscapeString(body+suffix) + "</blockquote>"
		var parts []string
		if headerHTML != "" {
			parts = append(parts, headerHTML)
		}
		parts = append(parts, quote)
		if footerHTML != "" {
			parts = append(parts, footerHTML)
		}
		return strings.Join(parts, "\n")
	}

	full := build(rawText, false)
	if UTF16Len(full) <= maxUTF16 {
		return full
	}

	runes := []rune(rawText)
	// Binary search largest prefix runes[:length] that fits.
	lo, hi, best := 0, len(runes), 0
	for lo <= hi {
		mid := (lo + hi) / 2
		if UTF16Len(build(string(runes[:mid]), true)) <= maxUTF16 {
			best = mid
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return build(string(runes[:best]), true)
}

var (
	reLogISOTime  = regexp.MustCompile(`^\[?(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))\]?\s+(.*)$`)
	reLogClockHMS = regexp.MustCompile(`^\[?(\d{2}:\d{2}:\d{2})\]?\s+(.*)$`)
)

func parseISOTimestamp(raw string, loc *time.Location) (string, bool) {
	t, err := time.Parse(time.RFC3339Nano, strings.TrimSpace(raw))
	if err != nil {
		return "", false
	}
	if loc != nil {
		t = t.In(loc)
	}
	return t.Format("15:04:05"), true
}

func extractLineTimestamp(line string, loc *time.Location) (ts, rest string) {
	if m := reLogISOTime.FindStringSubmatch(line); m != nil {
		if formatted, ok := parseISOTimestamp(m[1], loc); ok {
			return formatted, strings.TrimSpace(m[2])
		}
	}
	if m := reLogClockHMS.FindStringSubmatch(line); m != nil {
		return m[1], strings.TrimSpace(m[2])
	}
	return "", line
}

// LocalizeLogTimestamps converts leading UTC/ISO-8601 timestamps on log lines into loc HH:MM:SS.
func LocalizeLogTimestamps(raw string, loc *time.Location) string {
	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if m := reLogISOTime.FindStringSubmatch(trimmed); m != nil {
			if formatted, ok := parseISOTimestamp(m[1], loc); ok {
				lines[i] = formatted + " " + strings.TrimSpace(m[2])
			}
		}
	}
	return strings.Join(lines, "\n")
}

// SafeExpandableHTML wraps pre-formatted HTML lines inside <blockquote expandable>...</blockquote>
// while guaranteeing total UTF-16 code units <= maxUTF16 without breaking HTML tags.
func SafeExpandableHTML(headerHTML string, bodyLines []string, footerHTML string, maxUTF16 int) string {
	if maxUTF16 <= 0 || maxUTF16 > MaxMessageUTF16 {
		maxUTF16 = 3900
	}
	build := func(lines []string, truncated bool) string {
		var inner strings.Builder
		if truncated {
			inner.WriteString("<i>… 更早条目已折叠</i>")
			if len(lines) > 0 {
				inner.WriteByte('\n')
			}
		}
		if len(lines) == 0 && !truncated {
			inner.WriteString("<i>(暂无日志)</i>")
		} else {
			inner.WriteString(strings.Join(lines, "\n"))
		}
		quote := "<blockquote expandable>" + inner.String() + "</blockquote>"
		var parts []string
		if headerHTML != "" {
			parts = append(parts, headerHTML)
		}
		parts = append(parts, quote)
		if footerHTML != "" {
			parts = append(parts, footerHTML)
		}
		return strings.Join(parts, "\n")
	}

	if full := build(bodyLines, false); UTF16Len(full) <= maxUTF16 {
		return full
	}
	idx := sort.Search(len(bodyLines), func(start int) bool {
		return UTF16Len(build(bodyLines[start:], true)) <= maxUTF16
	})
	if idx >= len(bodyLines) {
		return build(nil, true)
	}
	return build(bodyLines[idx:], true)
}

// SafeCopyButton builds a Bot API CopyTextButton respecting the 1..256 character limit.
func SafeCopyButton(label, copyVal string) InlineKeyboardButton {
	if copyVal == "" {
		return InlineKeyboardButton{Text: label, CallbackData: "noop"}
	}
	runes := []rune(copyVal)
	if len(runes) > 256 {
		copyVal = string(runes[:256])
	}
	return InlineKeyboardButton{
		Text:     label,
		CopyText: &CopyTextButton{Text: copyVal},
	}
}

// StripButtonFields returns a cloned InlineKeyboardMarkup stripping `style` (and optionally `copy_text`).
func StripButtonFields(kb *InlineKeyboardMarkup, stripStyle, stripCopy bool) *InlineKeyboardMarkup {
	if kb == nil {
		return nil
	}
	out := &InlineKeyboardMarkup{
		InlineKeyboard: make([][]InlineKeyboardButton, len(kb.InlineKeyboard)),
	}
	for r, row := range kb.InlineKeyboard {
		newRow := make([]InlineKeyboardButton, 0, len(row))
		for _, btn := range row {
			b := btn
			if stripStyle {
				b.Style = ""
			}
			if stripCopy && b.CopyText != nil {
				// Cannot retain an empty action button without callback_data or url; skip it cleanly.
				if b.CallbackData == "" && b.URL == "" {
					continue
				}
				b.CopyText = nil
			}
			newRow = append(newRow, b)
		}
		if len(newRow) > 0 {
			out.InlineKeyboard[r] = newRow
		}
	}
	// Remove empty rows
	compact := out.InlineKeyboard[:0]
	for _, row := range out.InlineKeyboard {
		if len(row) > 0 {
			compact = append(compact, row)
		}
	}
	out.InlineKeyboard = compact
	return out
}

// QuoteBlock wraps already-formatted HTML body in <blockquote>...</blockquote>.
func QuoteBlock(innerHTML string) string {
	return "<blockquote>" + innerHTML + "</blockquote>"
}

var (
	ansiEscapeRe     = regexp.MustCompile(`\x1b\[[0-9;?]*[ -/]*[@-~]`)
	richBoxEmptyTop  = regexp.MustCompile(`[╭╰][─━\s]+[╮╯]`)
	richBoxTitledTop = regexp.MustCompile(`╭[─━\s]*([^╮─━\n]+?)[─━\s]*╮`)
	boxRuneRunsRe    = regexp.MustCompile(`[│┃╭╮╰╯─━]+`)
	multiSpaceRe     = regexp.MustCompile(`[ \t]{2,}`)
)

// CleanLogOutput removes ANSI escapes, Rich box-drawing borders, and long workspace paths
// so streaming task logs and /logs render crisply inside Telegram <pre> blocks.
func CleanLogOutput(raw, workDir string) string {
	s := ansiEscapeRe.ReplaceAllString(raw, "")
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	if workDir != "" {
		cleanedWD := strings.TrimRight(workDir, "/")
		if cleanedWD != "" {
			s = strings.ReplaceAll(s, cleanedWD, "$WORKDIR")
		}
	}

	rawLines := strings.Split(s, "\n")
	out := make([]string, 0, len(rawLines))
	blankRun := 0
	for _, line := range rawLines {
		line = richBoxEmptyTop.ReplaceAllString(line, " ")
		line = richBoxTitledTop.ReplaceAllString(line, "[$1]")
		line = boxRuneRunsRe.ReplaceAllString(line, " ")
		line = multiSpaceRe.ReplaceAllString(line, " ")
		line = strings.TrimSpace(line)
		if line == "" || line == "[]" {
			blankRun++
			if blankRun <= 1 && len(out) > 0 {
				out = append(out, "")
			}
			continue
		}
		blankRun = 0
		out = append(out, line)
	}
	for len(out) > 0 && out[len(out)-1] == "" {
		out = out[:len(out)-1]
	}
	return strings.Join(out, "\n")
}

func httpStatusRegex(code, reason string) *regexp.Regexp {
	return regexp.MustCompile(fmt.Sprintf(
		`(?i)(?:\b(?:http(?:/\d(?:\.\d)?)?|status(?:_code)?|error(?:_code)?|code|httperror|returned)\s*[:=]?\s*%s\b|->\s*(?:http\s+)?%s\b|\b%s\s+%s\b)`,
		code, code, code, reason,
	))
}

var (
	reHTTP503 = httpStatusRegex("503", `service\s+unavailable`)
	reHTTP403 = httpStatusRegex("403", "forbidden")
	reHTTP401 = httpStatusRegex("401", "unauthorized")
	reCF1010  = regexp.MustCompile(`(?i)\b1010\b`)
)

// DiagnoseLogError translates common Colab CLI, keepalive, tunnel, and task errors
// into concise, actionable Chinese explanations. Returns "" if no pattern matches.
func DiagnoseLogError(rawLog string, err error) string {
	combined := rawLog
	if err != nil {
		combined += "\n" + err.Error()
	}
	lower := strings.ToLower(combined)
	timeoutLower := strings.ReplaceAll(lower, "timeout=", " ")

	switch {
	case strings.Contains(lower, "gpu 释放未确认") || strings.Contains(lower, "切换回滚未确认"):
		return "请检查账号会话与服务入口，确认 GPU 释放及当前在线账号。"
	case strings.Contains(lower, "gated model") || (strings.Contains(lower, "ltx-2.5") && (strings.Contains(lower, "hf_token") || strings.Contains(lower, "401") || strings.Contains(lower, "403"))):
		return "Lightricks/LTX-2.5 为 HuggingFace 授权仓库：请发送 /hf（或点「🎛 模型 → 🤗 登录 HuggingFace」）登录 HF_TOKEN 并同意协议，或先切换「ComfyUI: 仅 Krea2」。"
	case strings.Contains(lower, "insufficient disk space"):
		return "Colab NVMe 磁盘空间不足：请先点「🧹 清理旧权重」或将 ComfyUI 切换为「仅 Krea2」/「仅 LTX2.5」。"
	case strings.Contains(lower, "comfyui_enabled=1 is incompatible with mxfp8"):
		return "MXFP8 权重与 ComfyUI 不能同时开启，请先点「🎛 模型与方案」切换至 NVFP4 方案或关闭 ComfyUI。"
	case strings.Contains(lower, "comfyui tmux exited early"):
		return "ComfyUI 进程异常退出，请查看「📜 日志 → 生图」定位具体报错。"
	case strings.Contains(lower, "cuda out of memory") || strings.Contains(lower, "outofmemoryerror"):
		return "GPU 显存不足（CUDA OOM）：请降低分辨率/帧数，或等待当前 ComfyUI 任务释放显存后重试。"
	case strings.Contains(lower, "comfyui prompt") && strings.Contains(lower, "timed out"):
		return "ComfyUI 生成任务超时（网关已自动中断释放 GPU）：请尝试开启 fast=true（4 步模式）、降低分辨率/帧数，或调大 COMFYUI_VIDEO_TIMEOUT_SEC。"
	case strings.Contains(lower, "basalt-server tmux exited early"):
		return "Basalt 推理进程异常退出，请查看「📜 日志 → 推理」定位显存/参数报错。"
	case strings.Contains(lower, "[boot_g4] fatal:") || strings.Contains(lower, "[boot_g4] hardware fuse") || strings.Contains(lower, "hardware fuse"):
		return "远端启动自检失败（HARDWARE FUSE / FATAL）：请查看「📜 日志 → 启动」定位具体硬件或依赖报错。"
	case strings.Contains(lower, "tmux exited early"):
		return "远端推理/媒体进程异常退出，请查看「📜 日志 → 启动」定位具体报错。"
	case strings.Contains(lower, "no solution found when resolving dependencies"):
		return "Python 依赖解析冲突（通常由 +cuXXX 约束或旧缓存引起），请升级到最新版脚本后重试热重启。"
	case strings.Contains(lower, "dual race exit result=timeout"):
		return "已达到本次抢卡时限。"
	case strings.Contains(lower, "context canceled") || strings.Contains(lower, "signal: killed"):
		return "任务已中断或取消。"
	case strings.Contains(lower, "while allocating") ||
		strings.Contains(lower, "allocation refused") ||
		strings.Contains(lower, "too many active sessions") ||
		strings.Contains(lower, "too many assignments"):
		return "Google 侧 G4 分配暂时不可用（HTTP 503 容量或 412 配额限制）：Colab 会话尚未创建，请稍后重试「🚀 抢占部署」并等待容量恢复。"
	case strings.Contains(lower, "could not allocate g4"):
		return "G4 分配重试结束仍未抢到可用实例（具体原因见分配失败日志）：请稍后重试「🚀 抢占部署」，并核对账号会话与配额状态。"
	case strings.Contains(lower, "no_active_session") ||
		(strings.Contains(lower, "session '") && strings.Contains(lower, "not found")) ||
		(strings.Contains(lower, "no active sessions") && (strings.Contains(lower, "exec") || strings.Contains(lower, "log"))):
		return "当前没有活动的 Colab 会话（尚未抢占 G4 或原会话已释放），无法读取远端日志；请先点「🚀 抢占部署」。"
	case strings.Contains(lower, "gpu 分配状态未确认") || strings.Contains(lower, "会话查询失败"):
		return "查询 Colab 会话状态瞬时失败（网络或后端波动），请稍后重试部署。"
	case strings.Contains(lower, "no such option: -a") || strings.Contains(lower, "requires colab-ext"):
		return "当前环境的 colab CLI 缺少 colab-ext 多账号插件（不支持 -a），请在 Docker 容器内运行，或在账号页安装 colab-ext。"
	case strings.Contains(lower, "eoferror") ||
		strings.Contains(lower, "unauthenticated") ||
		strings.Contains(lower, "not authenticated") ||
		strings.Contains(lower, "please authenticate") ||
		strings.Contains(lower, "login required") ||
		strings.Contains(lower, "not registered") ||
		strings.Contains(lower, "are not logged in") ||
		strings.Contains(lower, "not found (configured:") ||
		strings.Contains(lower, "colab account add"):
		return "Colab 账号尚未注册或登录（无有效 OAuth 凭据），请先点击 💳 账号 → 🔑 登录/续签（或发送 /login acc1）完成授权后再试。"
	case reHTTP503.MatchString(combined) ||
		strings.Contains(lower, "service unavailable") ||
		strings.Contains(lower, "connection refused"):
		return "推理服务暂不可达（503），模型权重或 Basalt 可能仍在冷启动，请通过日志查看 boot 进度。"
	case reCF1010.MatchString(combined) && (strings.Contains(lower, "cloudflare") || strings.Contains(lower, "error code: 1010")):
		return "Cloudflare 1010 拒绝了客户端，可在域名安全事件中查看原因。"
	case reHTTP403.MatchString(combined) || strings.Contains(lower, "forbidden"):
		return "入口拒绝访问（403），请检查返回的错误信息和入口访问策略。"
	case reHTTP401.MatchString(combined) ||
		strings.Contains(lower, "unauthorized"):
		return "接口或 Colab 鉴权失败（401），请核对登录态、BASALT_KEY 或隧道 Token。"
	case strings.Contains(timeoutLower, "timeout") ||
		strings.Contains(timeoutLower, "deadline exceeded") ||
		strings.Contains(timeoutLower, "timed out"):
		return "操作等待超时，可能是网络波动或当前无空闲 G4 实例，建议稍后重试。"
	case strings.Contains(lower, "too many sessions") ||
		strings.Contains(lower, "usage limit") ||
		strings.Contains(lower, "cannot connect to gpu"):
		return "Colab GPU 配额或活跃会话已达上限，请检查 CCU 水位或先停机释放旧会话。"
	default:
		return ""
	}
}
