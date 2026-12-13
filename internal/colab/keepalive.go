package colab

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"colab-g4-tgbot/internal/config"
)

// Start heartbeats as soon as a confirmed allocation enters deployment. The serving
// account stays independent until the new endpoint passes its readiness checks.
func (m *Manager) activateGrabKeepalive(cur *activeTask, account string) {
	m.taskMu.Lock()
	if cur.keepaliveAccount == account {
		m.taskMu.Unlock()
		return
	}
	cur.keepaliveAccount = account
	m.taskMu.Unlock()
	if err := m.RemoveManualStop(); err != nil {
		cur.logs.Append("恢复保活失败: " + err.Error())
		return
	}
	if !m.state.Snapshot().KeepaliveEnabled {
		if err := m.state.Update(func(d *config.BotStateData) { d.KeepaliveEnabled = true }); err != nil {
			cur.logs.Append("保存保活设置失败: " + err.Error())
		}
	}
	m.emitTaskEvent("KEEPALIVE_DUE", account)
}

// RunKeepaliveOnce executes keepalive_3layer.py once and updates keepalive metrics.
func (m *Manager) RunKeepaliveOnce(ctx context.Context) (*KeepaliveResult, int, int) {
	st := m.state.Snapshot()
	m.taskMu.Lock()
	if m.current != nil && m.current.keepaliveAccount != "" {
		st.ActiveAccount = m.current.keepaliveAccount
	}
	m.taskMu.Unlock()
	eff := m.cfg.EffectiveDeployment()

	kaPy := filepath.Join(m.cfg.SkillDir, "scripts", "keepalive_3layer.py")
	args := []string{
		"-B", kaPy,
		"--account", st.ActiveAccount,
		"--session", st.SessionName,
		"--health-url", eff.PublicURL + "/health",
	}

	tStart := time.Now()
	runCtx, cancel := context.WithTimeout(ctx, 75*time.Second)
	defer cancel()

	cmd := exec.CommandContext(runCtx, m.cfg.ColabPython, args...)
	cmd.Env = m.buildSubprocessEnv(true, nil)
	defer configureProcessGroup(cmd, 0)()
	outBytes, err := cmd.Output()
	runMS := time.Since(tStart).Milliseconds()

	exitCode := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			exitCode = 1
		}
	}

	res := &KeepaliveResult{
		Account:   st.ActiveAccount,
		Session:   st.SessionName,
		ExitCode:  exitCode,
		RunMS:     runMS,
		Timestamp: time.Now(),
	}

	trimmed := bytes.TrimSpace(outBytes)
	lastLine := trimmed[bytes.LastIndexByte(trimmed, '\n')+1:]
	if parseErr := json.Unmarshal(lastLine, res); parseErr != nil {
		res.OK = false
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && len(exitErr.Stderr) > 0 {
			trimmed = bytes.TrimSpace(exitErr.Stderr)
		}
		res.Error = "保活脚本返回无效结果：" + string(trimmed)
		if exitCode == 0 {
			exitCode = 1
			res.ExitCode = exitCode
		}
	}
	if res.Error != "" {
		res.Error = m.redact(res.Error)
	} else if !res.OK && res.Status == "" && len(trimmed) > 0 {
		res.Error = m.redact(string(trimmed))
	}

	m.kaMu.Lock()
	if !m.prevKATime.IsZero() {
		res.WallGapSec = int64(tStart.Sub(m.prevKATime).Seconds())
	}
	m.prevKATime = tStart
	switch exitCode {
	case 0, 3, 4:
		m.kaConsecFail = 0
		m.kaMissingStreak = 0
	case 2:
		m.kaMissingStreak++
	default:
		m.kaConsecFail++
	}
	m.lastKA = res
	failStreak := m.kaConsecFail
	missStreak := m.kaMissingStreak
	m.kaMu.Unlock()

	return res, failStreak, missStreak
}

// LastKeepalive returns the latest recorded keepalive outcome.
func (m *Manager) LastKeepalive() *KeepaliveResult {
	m.kaMu.RLock()
	defer m.kaMu.RUnlock()
	if m.lastKA == nil {
		return nil
	}
	cp := *m.lastKA
	return &cp
}

// ParseUsageOutput extracts compute unit balance and burn rate from `colab usage` output.
func ParseUsageOutput(raw string) (balance float64, hasBalance bool, rate float64, hasRate bool) {
	if m := reCCUBalance.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			balance, hasBalance = v, true
		}
	} else if m := rePlainNumber.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			balance, hasBalance = v, true
		}
	}
	if m := reCCURate.FindStringSubmatch(raw); len(m) == 2 {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			rate, hasRate = v, true
		}
	}
	return
}

// ClassifyAccountOutput infers authentication and plugin readiness from `colab usage` and `colab sessions`.
func ClassifyAccountOutput(usageOut, sessOut string, usageErr, sessErr error) (string, string) {
	lower := strings.ToLower(usageOut + "\n" + sessOut)
	for _, pat := range []string{
		"to authorize colab-cli",
		"enter the authorization code",
		"not authenticated",
		"eof when reading a line",
		"login required",
		"no credentials",
		"account not found",
		"aborted.",
		"not found (configured:",
		"colab account add",
	} {
		if strings.Contains(lower, pat) {
			return "unauthenticated", "未登录"
		}
	}
	if strings.Contains(lower, "account '") && strings.Contains(lower, "not found") {
		return "unauthenticated", "未登录"
	}
	if strings.Contains(lower, "no such option: -a") || strings.Contains(lower, "no such command 'account'") {
		return "no_colab_ext", "缺少 colab-ext"
	}
	if usageErr == nil && sessErr == nil {
		return "ok", ""
	}
	msg := ""
	if sessErr != nil {
		msg = "会话查询失败：" + sessErr.Error()
	} else if usageErr != nil {
		msg = "余额查询失败：" + usageErr.Error()
	}
	if len([]rune(msg)) > 36 {
		msg = string([]rune(msg)[:33]) + "..."
	}
	return "error", msg
}

func applyUsageAndSessions(au *AccountUsage, sessionName, uOut, sOut string, redactFn func(string) string) {
	au.UsageRaw = redactFn(strings.TrimSpace(uOut))
	au.Balance, au.HasBalance, au.RatePerHr, au.HasRate = ParseUsageOutput(uOut)
	au.SessionsRaw = redactFn(strings.TrimSpace(sOut))
	for _, line := range strings.Split(sOut, "\n") {
		fields := strings.Fields(line)
		_, hw, ok := strings.Cut(line, "Hardware:")
		if !ok || len(fields) == 0 {
			continue
		}
		if au.ActiveHW == "" {
			au.ActiveHW = strings.TrimSpace(line)
		}
		hardware := strings.Fields(hw)
		hwName := strings.TrimSpace(hw)
		if len(hardware) > 0 {
			hwName = hardware[0]
		}
		sessName := strings.Trim(fields[0], "[]")
		if sessName != "" {
			au.Sessions = append(au.Sessions, fmt.Sprintf("%s (%s)", sessName, hwName))
		}
		if strings.EqualFold(hwName, "G4") {
			au.AnyActiveG4 = true
		}
		if fields[0] == "["+sessionName+"]" && strings.EqualFold(hwName, "G4") {
			au.ActiveG4 = true
			au.ActiveHW = strings.TrimSpace(line)
		}
	}
}

// IsBusyStopTask avoids a heartbeat during release or an allocation that has not handed off its session.
func (m *Manager) IsBusyStopTask() bool {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	return m.current != nil && (m.current.script == "stop_g4.sh" || (m.current.script == "start_g4.sh" && m.current.keepaliveAccount == ""))
}
