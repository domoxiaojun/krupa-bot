package colab

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

var (
	reAllocAttempt = regexp.MustCompile(`G4 allocate attempt (\d+)`)
	reBootGPUName  = regexp.MustCompile(`\[boot_g4\] GPU: name='([^']+)'`)
)

// ErrTaskRunning is returned when starting a second mutually-exclusive heavy task.
var ErrTaskRunning = errors.New("another heavy task is already running")

// TaskState returns the current or most recent task summary.
func (m *Manager) TaskState() TaskStatus {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	if m.current != nil {
		return TaskStatus{
			Running:       true,
			Name:          m.current.name,
			StartedAt:     m.current.startedAt,
			RecentLines:   m.current.logs.Tail(40),
			G4Allocated:   m.current.g4Allocated,
			G4GPUName:     m.current.g4GPUName,
			AllocAttempts: m.current.allocAttempts,
		}
	}
	return m.lastTask
}

func defaultTaskTimeout(scriptRel string, args []string) time.Duration {
	switch scriptRel {
	case "stop_g4.sh":
		return 3 * time.Minute
	case "bench_agent.py":
		return 20 * time.Minute
	case "ctl_g4.sh":
		if len(args) > 0 {
			switch args[0] {
			case "smoke":
				return 3 * time.Minute
			case "prune-models":
				return 3 * time.Minute
			case "restart-basalt":
				return 35 * time.Minute
			case "rebuild-basalt":
				return 40 * time.Minute
			}
		}
		return 10 * time.Minute
	default:
		return 0
	}
}

// CancelTask terminates any active heavy task process group.
func (m *Manager) CancelTask() (string, bool) {
	m.taskMu.Lock()
	cur := m.current
	m.taskMu.Unlock()
	if cur == nil {
		return "", false
	}
	cur.cancel()
	return cur.name, true
}

// CancelTaskStartedAt ignores buttons from an earlier task.
func (m *Manager) CancelTaskStartedAt(started int64) bool {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	if m.current == nil || m.current.startedAt.UnixNano() != started {
		return false
	}
	m.current.cancel()
	return true
}

// DrainTask waits for the active script to finish its shutdown handlers.
func (m *Manager) DrainTask(ctx context.Context) error {
	m.taskMu.Lock()
	cur := m.current
	m.taskMu.Unlock()
	if cur == nil {
		return nil
	}
	cur.cancel()
	select {
	case <-cur.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// CancelGrab lets scheduled shutdown drain a potentially unbounded capacity race.
func (m *Manager) CancelGrab() {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	if m.current != nil && m.current.script == "start_g4.sh" {
		m.current.cancel()
	}
}

func taskInvalidatesHardware(scriptRel string, args []string) bool {
	switch scriptRel {
	case "start_g4.sh", "stop_g4.sh":
		return true
	case "ctl_g4.sh":
		if len(args) > 0 {
			switch args[0] {
			case "prune-models", "restart-basalt", "rebuild-basalt", "attach-ssh":
				return true
			}
		}
	}
	return false
}

// StartTask launches a mutually-exclusive skill script in its own process group.
func (m *Manager) StartTask(
	parentCtx context.Context,
	name string,
	scriptRel string,
	args []string,
	extraEnv map[string]string,
	onProgress func(lines []string),
	onDone func(err error, lines []string),
) error {
	if scriptRel == "start_g4.sh" || (scriptRel == "ctl_g4.sh" && len(args) > 0 && args[0] == "attach-ssh") {
		if err := m.cfg.CheckReceiverPort(); err != nil {
			return err
		}
	}
	if scriptRel == "start_g4.sh" {
		if msg, corrErr := m.EnsureValidModelComfyCombo(); corrErr != nil {
			return corrErr
		} else if msg != "" {
			m.emitTaskEvent("COMBO_AUTO_CORRECT", msg)
		}
		args = nil
		merged := make(map[string]string, len(extraEnv)+3)
		for k, v := range extraEnv {
			merged[k] = v
		}
		merged["COLAB_MANAGED_INSTANCE"] = "1"
		merged["COLAB_HANDOVER_FROM"] = ""
		merged["COLAB_REUSE_SESSION"] = "0"
		// Bound the managed allocation retry loop by default so a persistent
		// 503/412 or timeout ends the task with an actionable alert instead of
		// leaving the bot stuck on "抢占排队中" forever. Explicit env (including 0=unlimited)
		// still wins.
		if _, set := merged["COLAB_ALLOC_MAX_WALL_SEC"]; !set &&
			strings.TrimSpace(m.cfg.RootValue("COLAB_ALLOC_MAX_WALL_SEC", "")) == "" &&
			strings.TrimSpace(m.cfg.RootValue("DUAL_MAX_WALL_SEC", "")) == "" {
			merged["COLAB_ALLOC_MAX_WALL_SEC"] = "1800"
		}
		extraEnv = merged
	}
	m.taskMu.Lock()
	if m.current != nil {
		curName := m.current.name
		m.taskMu.Unlock()
		return fmt.Errorf("%w: %s", ErrTaskRunning, curName)
	}

	var (
		taskCtx context.Context
		cancel  context.CancelFunc
	)
	if tout := defaultTaskTimeout(scriptRel, args); tout > 0 {
		taskCtx, cancel = context.WithTimeout(parentCtx, tout)
	} else {
		taskCtx, cancel = context.WithCancel(parentCtx)
	}
	ring := NewRingLog(250)
	cur := &activeTask{
		done:      make(chan struct{}),
		script:    scriptRel,
		name:      name,
		startedAt: time.Now(),
		cancel:    cancel,
		logs:      ring,
	}
	m.current = cur
	m.taskMu.Unlock()

	var pendingReport, finalReport string
	if scriptRel == "bench_agent.py" {
		args = append([]string(nil), args...)
		for i, arg := range args {
			if arg == "-o" && i+1 < len(args) {
				finalReport = args[i+1]
				pendingReport = fmt.Sprintf("%s.%d.tmp", finalReport, cur.startedAt.UnixNano())
				args[i+1] = pendingReport
				break
			}
		}
	}
	scriptPath := filepath.Join(m.cfg.SkillDir, "scripts", scriptRel)
	var cmd *exec.Cmd
	if strings.HasSuffix(scriptRel, ".py") {
		pyArgs := append([]string{"-B", scriptPath}, args...)
		cmd = exec.CommandContext(taskCtx, m.cfg.ColabPython, pyArgs...)
	} else {
		cmd = exec.CommandContext(taskCtx, scriptPath, args...)
	}
	cmd.Dir = m.cfg.WorkDir
	cmd.Env = m.buildSubprocessEnv(false, extraEnv)
	grace := 3 * time.Second
	if scriptRel == "start_g4.sh" {
		grace = 4 * time.Minute
	} // allow named-session release verification to finish
	markProcessDone := configureProcessGroup(cmd, grace)

	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		markProcessDone()
		m.finishTask(cur, err)
		cancel()
		return err
	}
	cmd.Stderr = cmd.Stdout

	if err := cmd.Start(); err != nil {
		markProcessDone()
		m.finishTask(cur, err)
		cancel()
		return err
	}

	go func() {
		defer cancel()
		defer markProcessDone()
		stopWatch := make(chan struct{})
		if onProgress != nil {
			go func() {
				ticker := time.NewTicker(900 * time.Millisecond)
				defer ticker.Stop()
				for {
					select {
					case <-stopWatch:
						return
					case <-ticker.C:
						onProgress(ring.Tail(30))
					}
				}
			}()
		}

		scanner := bufio.NewScanner(stdoutPipe)
		scanner.Buffer(make([]byte, 0, 64*1024), 512*1024)
		for scanner.Scan() {
			line := m.redact(scanner.Text())
			ring.Append(line)
			if scriptRel == "start_g4.sh" {
				if m.observeDeployLine(cur, line) {
					m.InvalidateAllCaches()
					m.activateGrabKeepalive(cur, m.state.Snapshot().ActiveAccount)
				}
			}
		}

		waitErr := cmd.Wait()
		markProcessDone()
		if pendingReport != "" {
			defer os.Remove(pendingReport)
			if waitErr == nil {
				if loadBenchFile(pendingReport) == nil {
					waitErr = errors.New("本次基准报告缺失或格式无效")
				} else {
					waitErr = os.Rename(pendingReport, finalReport)
				}
			}
		}
		close(stopWatch)
		var exitErr *exec.ExitError
		if scriptRel == "start_g4.sh" && errors.As(waitErr, &exitErr) && exitErr.ExitCode() == 24 {
			waitErr = fmt.Errorf("GPU 释放未确认，请检查此实例账号：%w", waitErr)
		} else if errors.Is(taskCtx.Err(), context.Canceled) && waitErr != nil {
			waitErr = context.Canceled
		} else if errors.Is(taskCtx.Err(), context.DeadlineExceeded) && waitErr != nil {
			waitErr = fmt.Errorf("任务执行超时: %w", context.DeadlineExceeded)
		}
		if scriptRel == "start_g4.sh" && (waitErr == nil || cur.g4Allocated) {
			m.activateGrabKeepalive(cur, m.state.Snapshot().ActiveAccount)
		}
		m.finishTask(cur, waitErr)
		if taskInvalidatesHardware(scriptRel, args) {
			m.InvalidateAllCaches()
		} else {
			m.InvalidateSnapshotCache()
		}
		if onDone != nil {
			onDone(waitErr, ring.Tail(40))
		}
	}()

	return nil
}

func (m *Manager) finishTask(cur *activeTask, err error) {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	errText := ""
	if err != nil {
		errText = err.Error()
	}
	m.lastTask = TaskStatus{
		Running:       false,
		Name:          cur.name,
		StartedAt:     cur.startedAt,
		FinishedAt:    time.Now(),
		LastErr:       errText,
		RecentLines:   cur.logs.Tail(40),
		G4Allocated:   cur.g4Allocated,
		G4GPUName:     cur.g4GPUName,
		AllocAttempts: cur.allocAttempts,
	}
	if m.current == cur {
		m.current = nil
	}
	close(cur.done)
}

// observeDeployLine updates sticky G4 allocation/GPU milestones from start_g4.sh stdout.
// Returns true once when G4 transitions from unallocated to allocated so caches refresh promptly.
func (m *Manager) observeDeployLine(cur *activeTask, line string) bool {
	if cur == nil {
		return false
	}
	var (
		gotAlloc  bool
		gpuName   string
		attemptNo int
	)
	if match := reAllocAttempt.FindStringSubmatch(line); len(match) == 2 {
		if n, err := strconv.Atoi(match[1]); err == nil && n > 0 {
			attemptNo = n
		}
	}
	if strings.Contains(line, "G4 allocated on attempt") ||
		strings.Contains(line, "reusing already-allocated G4") ||
		(strings.Contains(line, "G4 session ") && strings.Contains(line, "detected live")) {
		gotAlloc = true
	}
	if match := reBootGPUName.FindStringSubmatch(line); len(match) == 2 {
		gpuName = strings.TrimSpace(match[1])
		if strings.Contains(line, "compute_cap='12.") {
			gotAlloc = true
		}
	}
	if !gotAlloc && gpuName == "" && attemptNo == 0 {
		return false
	}
	m.taskMu.Lock()
	newlyAllocated := false
	if attemptNo > cur.allocAttempts {
		cur.allocAttempts = attemptNo
	}
	if gotAlloc {
		if !cur.g4Allocated {
			newlyAllocated = true
		}
		cur.g4Allocated = true
	}
	if gpuName != "" {
		cur.g4GPUName = gpuName
	}
	m.taskMu.Unlock()
	return newlyAllocated
}
