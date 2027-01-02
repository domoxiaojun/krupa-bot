package colab

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"colab-g4-tgbot/internal/config"
)

var projectID = regexp.MustCompile(`^[a-z][a-z0-9-]{4,28}[a-z0-9]$`)

// AllocationProject includes the binding so a delayed reply cannot update a
// different account, or undo another operator's change during the probe.
type AllocationProject struct {
	Account, Session, ID, Backend string
}

func (m *Manager) AllocationProject() AllocationProject {
	st := m.state.Snapshot()
	vars := m.cfg.DeploymentVars()
	id, ok := vars["COLAB_ALLOC_PROJECT"]
	if !ok {
		id = os.Getenv("COLAB_ALLOC_PROJECT")
	}
	backend := vars["COLAB_ALLOC_BACKEND"]
	if backend == "" {
		backend = os.Getenv("COLAB_ALLOC_BACKEND")
	}
	if backend == "" {
		backend = "auto"
	}
	return AllocationProject{st.ActiveAccount, st.SessionName, id, backend}
}

// ProbeAllocationProject is deliberately not an allocator entry point. The
// action and backend are constants; only an exact successful probe can pass.
func (m *Manager) ProbeAllocationProject(ctx context.Context, current AllocationProject, id string) error {
	if !projectID.MatchString(id) {
		return errors.New("项目 ID 须为 6–30 位小写字母、数字或连字符，以字母开头，不能以连字符结尾。")
	}
	if !config.ValidAccountName(current.Account) || current != m.AllocationProject() || (m.cfg.BoundAccount != "" && current.Account != m.cfg.BoundAccount) {
		return errors.New("实例或账号已变更，请重新打开设置。")
	}
	runCtx, cancel := context.WithTimeout(ctx, 35*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "uv", "run", "--no-project", "--offline", "--python", m.cfg.ColabPython, "python", "-B", filepath.Join(m.cfg.SkillDir, "scripts", "colab_allocator.py"), current.Account, current.Session, filepath.Join(m.cfg.WorkDir, "logs"), "public", "probe")
	cmd.Env = stripEnvKeys(os.Environ(), "COLAB_ALLOC_PROJECT", "COLAB_TOKEN_STORAGE")
	cmd.Env = append(cmd.Env, "COLAB_ALLOC_PROJECT="+id, "COLAB_TOKEN_STORAGE=file")
	defer configureProcessGroup(cmd, 0)()
	output, err := cmd.Output()
	if runCtx.Err() != nil {
		return errors.New("验证超时或已中断，请稍后重试。")
	}
	// Never echo arbitrary CLI output in Telegram, including error bodies.
	for _, line := range strings.Split(string(output), "\n") {
		if err == nil && line == "[g4-allocator] eligible=G4 backend=public" {
			return nil
		}
		if result, ok := strings.CutPrefix(line, "[g4-allocator] result="); ok {
			code, _, _ := strings.Cut(result, " ")
			switch code {
			case "SERVICE_DISABLED":
				return errors.New("项目尚未启用 Colab API，或刚启用还未生效。请检查项目 ID，稍后重试。")
			case "USER_PROJECT_DENIED":
				return errors.New("绑定账号没有使用该项目的权限，请检查项目 ID 和 IAM 授权。")
			case "ACCESS_TOKEN_SCOPE_INSUFFICIENT", "ACCESS_ERROR":
				return errors.New("Colab 授权不足，请重新授权绑定账号。")
			case "NOT_ELIGIBLE":
				return errors.New("此账号当前没有标准 G4 的申请资格。")
			case "RATE_LIMIT_EXCEEDED":
				return errors.New("Google 暂时限制了查询频率，请稍后重试。")
			}
		}
	}
	return errors.New("无法确认 Colab API 权限，请检查项目、账号登录或网络。")
}

// SaveAllocationProject serializes the final check/write with StartTask. A
// pending journal must remain paired with its original project until settled.
func (m *Manager) SaveAllocationProject(expected AllocationProject, id string) error {
	if id != "" && !projectID.MatchString(id) {
		return errors.New("项目 ID 格式不正确。")
	}
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	if m.current != nil {
		return errors.New("当前实例有任务运行中，请在任务结束后修改项目。")
	}
	if _, err := os.Stat(filepath.Join(m.cfg.WorkDir, "logs", "allocation_request.json")); !os.IsNotExist(err) {
		return errors.New("旧申请尚未核对完成，暂不能切换项目。")
	}
	if expected != m.AllocationProject() {
		return errors.New("项目或账号已变更，请重新打开设置。")
	}
	if err := config.UpdateAllocationProject(m.cfg.WorkDir, id); err != nil {
		return errors.New("保存失败，请检查实例目录的写入权限。")
	}
	return nil
}
