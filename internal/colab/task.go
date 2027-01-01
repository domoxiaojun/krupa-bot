package colab

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

var (
	reAllocAttempt = regexp.MustCompile(`G4 allocate attempt (\d+)`)
	reBootGPUName  = regexp.MustCompile(`\[boot_g4\] GPU: name='([^']+)'`)
)

const (
	maxTaskLogFiles  = 10
	maxTaskLogBytes  = 10 << 20 // 10 MiB per task log file cap
	maxTaskLineBytes = 512 * 1024
)

// readPipeLine reads one newline-delimited line from r, keeping at most maxBytes
// while draining any remainder through '\n' or EOF so child stdout can never deadlock on a full pipe.
func readPipeLine(r *bufio.Reader, buf []byte, maxBytes int) (line string, nextBuf []byte, ok bool, done bool) {
	buf = buf[:0]
	hasBytes := false
	for {
		frag, err := r.ReadSlice('\n')
		if len(frag) > 0 {
			hasBytes = true
			if rem := maxBytes - len(buf); rem > 0 {
				if len(frag) > rem {
					buf = append(buf, frag[:rem]...)
				} else {
					buf = append(buf, frag...)
				}
			}
		}
		if errors.Is(err, bufio.ErrBufferFull) {
			continue
		}
		if err != nil {
			if !hasBytes {
				return "", buf, false, true
			}
			line = strings.TrimSuffix(string(buf), "\n")
			line = strings.TrimSuffix(line, "\r")
			return line, buf, true, true
		}
		line = strings.TrimSuffix(string(buf), "\n")
		line = strings.TrimSuffix(line, "\r")
		return line, buf, true, false
	}
}

func taskLogSafeName(name string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(name) {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_':
			b.WriteRune(r)
		default:
			b.WriteRune('_')
		}
	}
	s := strings.Trim(b.String(), "_")
	if s == "" {
		s = "task"
	}
	if len(s) > 40 {
		s = s[:40]
	}
	return s
}

func (m *Manager) openTaskLog(name string, started time.Time) (*os.File, string) {
	if strings.TrimSpace(m.cfg.WorkDir) == "" {
		return nil, ""
	}
	dir := filepath.Join(m.cfg.WorkDir, "logs")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, ""
	}
	path := filepath.Join(dir, fmt.Sprintf("task_%s_%s.log", taskLogSafeName(name), started.Format("20060102-150405")))
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return nil, ""
	}
	pruneTaskLogs(dir, path, maxTaskLogFiles)
	return f, path
}

func pruneTaskLogs(dir, keepPath string, keep int) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	type logItem struct {
		path string
		mod  time.Time
	}
	var items []logItem
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		n := e.Name()
		if !strings.HasPrefix(n, "task_") || !strings.HasSuffix(n, ".log") {
			continue
		}
		if fi, err := e.Info(); err == nil {
			items = append(items, logItem{path: filepath.Join(dir, n), mod: fi.ModTime()})
		}
	}
	if len(items) <= keep {
		return
	}
	sort.Slice(items, func(i, j int) bool { return items[i].mod.After(items[j].mod) })
	for i := keep; i < len(items); i++ {
		if items[i].path == keepPath {
			continue
		}
		_ = os.Remove(items[i].path)
	}
}

// LatestTaskLogPath returns the newest persisted task log in WORKDIR/logs.
func (m *Manager) LatestTaskLogPath() string {
	if strings.TrimSpace(m.cfg.WorkDir) == "" {
		return ""
	}
	dir := filepath.Join(m.cfg.WorkDir, "logs")
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	var best string
	var bestMod time.Time
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		n := e.Name()
		if !strings.HasPrefix(n, "task_") || !strings.HasSuffix(n, ".log") {
			continue
		}
		fi, err := e.Info()
		if err != nil {
			continue
		}
		if best == "" || fi.ModTime().After(bestMod) {
			best = filepath.Join(dir, n)
			bestMod = fi.ModTime()
		}
	}
	return best
}

// TaskLogLines returns the latest requested lines from the persisted task log,
// falling back to the in-memory recent tail when no log file is available.
func (m *Manager) TaskLogLines(lines int) ([]string, string) {
	if lines <= 0 {
		lines = 100
	}
	task := m.TaskState()
	path := task.LogPath
	if path == "" {
		path = m.LatestTaskLogPath()
	}
	if path != "" {
		if out, err := tailFileLines(path, lines); err == nil && len(out) > 0 {
			return out, path
		}
	}
	return task.RecentLines, path
}

func tailFileLines(path string, n int) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	const chunkSize = 64 * 1024
	const maxRead = 4 * 1024 * 1024
	var data []byte
	pos := st.Size()
	for pos > 0 && bytes.Count(data, []byte{'\n'}) <= n {
		readSize := int64(chunkSize)
		if readSize > pos {
			readSize = pos
		}
		pos -= readSize
		buf := make([]byte, readSize)
		if _, err := f.ReadAt(buf, pos); err != nil && !errors.Is(err, io.EOF) {
			return nil, err
		}
		data = append(buf, data...)
		if len(data) >= maxRead {
			break
		}
	}
	text := strings.TrimRight(string(data), "\n")
	if text == "" {
		return nil, nil
	}
	all := strings.Split(text, "\n")
	if len(all) > n {
		all = all[len(all)-n:]
	}
	return all, nil
}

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
			LogPath:       m.current.logPath,
			G4Allocated:   m.current.g4Allocated,
			G4Reused:      m.current.g4Reused,
			G4GPUName:     m.current.g4GPUName,
			AllocAttempts: m.current.allocAttempts,
			AllocPosts:    m.current.allocPosts,
			AllocBackend:  m.current.allocBackend,
			AllocResult:   m.current.allocResult,
			AllocSince:    m.current.allocSince,
			AllocHistory:  m.current.allocHistory,
		}
	}
	return m.lastTask
}

// HasActiveTask reports whether any heavy task (deploy, restart, stop, etc.) is running.
func (m *Manager) HasActiveTask() bool {
	m.taskMu.Lock()
	defer m.taskMu.Unlock()
	return m.current != nil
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

func (m *Manager) writeCancelReleaseMarker(cur *activeTask) {
	if cur == nil || cur.script != "start_g4.sh" || cur.deployID == "" || strings.TrimSpace(m.cfg.WorkDir) == "" {
		return
	}
	dir := filepath.Join(m.cfg.WorkDir, "logs")
	_ = os.MkdirAll(dir, 0o755)
	marker := filepath.Join(dir, "cancel_release_"+cur.deployID)
	tmp := marker + ".tmp"
	content := fmt.Sprintf("deploy_id=%s\ntime=%s\n", cur.deployID, time.Now().UTC().Format(time.RFC3339))
	if err := os.WriteFile(tmp, []byte(content), 0o600); err == nil {
		_ = os.Rename(tmp, marker)
	}
}

// CancelTaskAuto terminates any active heavy task while preserving an already-allocated G4
// (checked atomically under taskMu at cancel time). If G4 has not yet been allocated, it
// writes the release marker so an in-flight allocation does not leak.
func (m *Manager) CancelTaskAuto() (name string, ok bool, keptG4 bool) {
	m.taskMu.Lock()
	cur := m.current
	if cur == nil {
		m.taskMu.Unlock()
		return "", false, false
	}
	releaseNewG4 := !(cur.script == "start_g4.sh" && cur.g4Allocated)
	keptG4 = cur.script == "start_g4.sh" && cur.g4Allocated
	m.taskMu.Unlock()
	if releaseNewG4 {
		m.writeCancelReleaseMarker(cur)
	}
	cur.cancel()
	return cur.name, true, keptG4
}

// CancelTaskWithMode terminates any active heavy task. When releaseNewG4 is true and
// the task is start_g4.sh, it writes the deploy-scoped release marker before SIGTERM so
// newly allocated G4 runtimes are released; when false, already-allocated G4s are kept.
func (m *Manager) CancelTaskWithMode(releaseNewG4 bool) (string, bool) {
	m.taskMu.Lock()
	cur := m.current
	m.taskMu.Unlock()
	if cur == nil {
		return "", false
	}
	if releaseNewG4 {
		m.writeCancelReleaseMarker(cur)
	}
	cur.cancel()
	return cur.name, true
}

// WaitTaskDone blocks until the currently running heavy task completes or ctx is canceled.
func (m *Manager) WaitTaskDone(ctx context.Context) error {
	m.taskMu.Lock()
	cur := m.current
	m.taskMu.Unlock()
	if cur == nil {
		return nil
	}
	select {
	case <-cur.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// CancelTaskStartedAtAuto cancels the matching task safely: if start_g4.sh already holds a G4
// (checked atomically under taskMu), it keeps the G4; otherwise it writes the release marker.
func (m *Manager) CancelTaskStartedAtAuto(started int64) (stopped bool, keptG4 bool) {
	m.taskMu.Lock()
	cur := m.current
	if cur == nil || cur.startedAt.UnixNano() != started {
		m.taskMu.Unlock()
		return false, false
	}
	releaseNewG4 := !(cur.script == "start_g4.sh" && cur.g4Allocated)
	keptG4 = cur.script == "start_g4.sh" && cur.g4Allocated
	m.taskMu.Unlock()
	if releaseNewG4 {
		m.writeCancelReleaseMarker(cur)
	}
	cur.cancel()
	return true, keptG4
}

// CancelTaskStartedAtWithMode cancels the matching task with explicit G4 release/keep semantics.
func (m *Manager) CancelTaskStartedAtWithMode(started int64, releaseNewG4 bool) bool {
	m.taskMu.Lock()
	cur := m.current
	if cur == nil || cur.startedAt.UnixNano() != started {
		m.taskMu.Unlock()
		return false
	}
	m.taskMu.Unlock()
	if releaseNewG4 {
		m.writeCancelReleaseMarker(cur)
	}
	cur.cancel()
	return true
}

// CancelTaskStartedAt ignores buttons from an earlier task and preserves an already-allocated G4.
func (m *Manager) CancelTaskStartedAt(started int64) bool {
	stopped, _ := m.CancelTaskStartedAtAuto(started)
	return stopped
}

// DrainTask waits for the active script to finish its shutdown handlers.
// Intentionally does NOT write a cancel_release marker so container restarts/upgrades
// preserve an already-allocated G4 runtime instead of destroying it.
func (m *Manager) DrainTask(ctx context.Context) error {
	m.taskMu.Lock()
	cur := m.current
	if cur != nil {
		cur.draining = true
	}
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

// CancelGrab lets scheduled shutdown drain a potentially unbounded capacity race
// (writes release marker because nightly stop intends to release any newly allocated GPU).
func (m *Manager) CancelGrab() {
	m.taskMu.Lock()
	cur := m.current
	if cur == nil || cur.script != "start_g4.sh" {
		m.taskMu.Unlock()
		return
	}
	m.taskMu.Unlock()
	m.writeCancelReleaseMarker(cur)
	cur.cancel()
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
		// Allocation retries are unlimited by default: the user can cancel from
		// the task card, and COLAB_ALLOC_MAX_WALL_SEC can still impose a bound
		// explicitly if desired.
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
	ring := NewRingLog(2000)
	startedAt := time.Now()
	deployID := ""
	if scriptRel == "start_g4.sh" {
		deployID = fmt.Sprintf("deploy-%d-%d", startedAt.UnixNano(), os.Getpid())
		if extraEnv == nil {
			extraEnv = map[string]string{"COLAB_DEPLOY_ID": deployID}
		} else {
			extraEnv["COLAB_DEPLOY_ID"] = deployID
		}
	}
	logFile, logPath := m.openTaskLog(name, startedAt)
	cur := &activeTask{
		done:      make(chan struct{}),
		script:    scriptRel,
		deployID:  deployID,
		name:      name,
		startedAt: startedAt,
		cancel:    cancel,
		logs:      ring,
		logPath:   logPath,
	}
	if scriptRel == "start_g4.sh" {
		if err := m.prepareGrab(parentCtx, cur, extraEnv); err != nil {
			m.taskMu.Unlock()
			if logFile != nil {
				_ = logFile.Close()
			}
			cancel()
			return err
		}
		cur.cancel = func() {
			m.taskMu.Lock()
			if cur.grab != nil && !cur.draining && m.current == cur {
				m.clearGrab()
				cur.grab = nil
			}
			m.taskMu.Unlock()
			cancel()
		}
	} else if scriptRel == "stop_g4.sh" {
		m.clearGrab()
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
		if logFile != nil {
			_ = logFile.Close()
		}
		markProcessDone()
		m.finishTask(cur, err)
		cancel()
		return err
	}
	cmd.Stderr = cmd.Stdout

	if err := cmd.Start(); err != nil {
		if logFile != nil {
			_ = logFile.Close()
		}
		markProcessDone()
		m.finishTask(cur, err)
		cancel()
		return err
	}

	var extraSecrets []string
	for k, v := range extraEnv {
		lowK := strings.ToLower(k)
		if strings.Contains(lowK, "key") || strings.Contains(lowK, "token") || strings.Contains(lowK, "secret") {
			extraSecrets = append(extraSecrets, v)
		}
	}
	redactSecrets := m.redactSnapshot(extraSecrets...)
	progressTick := m.progressInterval
	if progressTick <= 0 {
		progressTick = 900 * time.Millisecond
	}

	go func() {
		defer cancel()
		defer markProcessDone()
		if logFile != nil {
			defer logFile.Close()
		}
		stopWatch := make(chan struct{})
		var progressDone chan struct{}
		if onProgress != nil {
			progressDone = make(chan struct{})
			go func() {
				defer close(progressDone)
				ticker := time.NewTicker(progressTick)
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

		var waitAlert *time.Timer
		reader := bufio.NewReaderSize(stdoutPipe, 64*1024)
		var lineBuf []byte
		var writtenBytes int64
		logTruncated := false
		for {
			rawLine, nextBuf, ok, done := readPipeLine(reader, lineBuf, maxTaskLineBytes)
			lineBuf = nextBuf
			if ok {
				line := RedactSecrets(rawLine, redactSecrets...)
				ring.Append(line)
				if logFile != nil && !logTruncated {
					entry := line + "\n"
					if writtenBytes+int64(len(entry)) <= maxTaskLogBytes {
						n, _ := logFile.WriteString(entry)
						writtenBytes += int64(n)
					} else {
						_, _ = logFile.WriteString("[log truncated: exceeded 10 MiB limit]\n")
						logTruncated = true
					}
				}
				if scriptRel == "start_g4.sh" {
					if m.observeDeployLine(cur, line) {
						if waitAlert != nil {
							waitAlert.Stop()
						}
						m.InvalidateAllCaches()
						acct := m.state.Snapshot().ActiveAccount
						m.emitTaskEvent("G4_ALLOCATED", acct)
						m.activateGrabKeepalive(cur, acct)
					} else if waitAlert == nil && cur.allocAttempts > 0 && !cur.g4Allocated {
						after := time.Hour
						if !cur.allocSince.IsZero() {
							after -= time.Since(cur.allocSince)
						}
						waitAlert = m.scheduleAllocationAlert(taskCtx, cur, after)
					}
				}
			}
			if done {
				break
			}
		}

		if waitAlert != nil {
			waitAlert.Stop()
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
		if progressDone != nil {
			<-progressDone
		}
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
		if parentCtx.Err() != nil && errors.Is(waitErr, context.Canceled) {
			m.taskMu.Lock()
			cur.draining = true
			m.taskMu.Unlock()
		}
		m.finishTask(cur, waitErr)
		if taskInvalidatesHardware(scriptRel, args) {
			m.InvalidateAllCaches()
		} else {
			m.InvalidateSnapshotCache()
		}
		if onDone != nil {
			onDone(waitErr, ring.Tail(300))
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
	if cur.grab != nil && !(cur.draining && errors.Is(err, context.Canceled) && !cur.g4Allocated) {
		m.clearGrab()
	}
	m.lastTask = TaskStatus{
		Running:       false,
		Name:          cur.name,
		StartedAt:     cur.startedAt,
		FinishedAt:    time.Now(),
		LastErr:       errText,
		RecentLines:   cur.logs.Tail(40),
		LogPath:       cur.logPath,
		G4Allocated:   cur.g4Allocated,
		G4Reused:      cur.g4Reused,
		G4GPUName:     cur.g4GPUName,
		AllocAttempts: cur.allocAttempts,
		AllocPosts:    cur.allocPosts,
		AllocBackend:  cur.allocBackend,
		AllocResult:   cur.allocResult,
		AllocSince:    cur.allocSince,
		AllocHistory:  cur.allocHistory,
	}
	if m.current == cur {
		m.current = nil
	}
	close(cur.done)
}

// One timer per allocation, including scheduled tasks without progress callbacks.
func (m *Manager) scheduleAllocationAlert(ctx context.Context, cur *activeTask, after time.Duration) *time.Timer {
	return time.AfterFunc(after, func() {
		m.taskMu.Lock()
		waiting := m.current == cur && !cur.g4Allocated && cur.allocAttempts > 0
		m.taskMu.Unlock()
		if waiting && ctx.Err() == nil {
			m.emitTaskEvent("G4_WAIT_HOUR", m.state.Snapshot().ActiveAccount)
		}
	})
}

// observeDeployLine updates sticky G4 allocation/GPU milestones from start_g4.sh stdout.
// Returns true once when G4 transitions from unallocated to allocated so caches refresh promptly.
func (m *Manager) observeDeployLine(cur *activeTask, line string) bool {
	if cur == nil {
		return false
	}
	var (
		gotAlloc  bool
		reusedG4  bool
		gpuName   string
		attemptNo int
	)
	if match := reAllocAttempt.FindStringSubmatch(line); len(match) == 2 {
		if n, err := strconv.Atoi(match[1]); err == nil && n > 0 {
			attemptNo = n
		}
	}
	if strings.Contains(line, "reusing already-allocated G4") {
		gotAlloc = true
		reusedG4 = true
	} else if strings.Contains(line, "G4 allocated on attempt") ||
		(strings.Contains(line, "G4 session ") && strings.Contains(line, "detected live")) {
		gotAlloc = true
	}
	if match := reBootGPUName.FindStringSubmatch(line); len(match) == 2 {
		gpuName = strings.TrimSpace(match[1])
		if strings.Contains(line, "compute_cap='12.") {
			gotAlloc = true
		}
	}
	event, allocator := strings.CutPrefix(line, "[g4-allocator] ")
	retry := strings.HasPrefix(line, "[start_g4] G4 retry attempt=")
	if !gotAlloc && gpuName == "" && attemptNo == 0 && !allocator && !retry {
		return false
	}
	m.taskMu.Lock()
	if allocator {
		k, v, _ := strings.Cut(event, "=")
		v, _, _ = strings.Cut(v, " ")
		switch k {
		case "resume", "backend":
			cur.allocBackend = v
		case "submit":
			cur.allocPosts++
			cur.allocBackend = v
			cur.allocResult = "SUBMITTED"
		case "history":
			cur.allocHistory = v
		case "phase", "result":
			cur.allocResult = v
		}
	}
	newlyAllocated := false
	if attemptNo > cur.allocAttempts {
		cur.allocAttempts = attemptNo
	}
	if gotAlloc {
		if !cur.g4Allocated {
			newlyAllocated = true
		}
		cur.g4Allocated = true
		if reusedG4 {
			cur.g4Reused = true
		}
	}
	if gpuName != "" {
		cur.g4GPUName = gpuName
	}
	m.checkpoint(cur, line)
	m.taskMu.Unlock()
	return newlyAllocated
}
