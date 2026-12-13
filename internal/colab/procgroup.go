package colab

import (
	"errors"
	"os"
	"os/exec"
	"sync"
	"syscall"
	"time"
)

// configureProcessGroup isolates cmd in its own process group (Setpgid: true)
// so cancellation/timeout signals every child in the group (e.g. bash pipelines)
// instead of leaving orphaned descendants holding pipes open.
//
// When grace <= 0 (read-only probes), Cancel immediately sends SIGKILL to -pgid
// and WaitDelay bounds pipe draining to 3s.
// When grace > 0 (stateful tasks with cleanup traps), Cancel sends SIGTERM to -pgid
// and escalates to SIGKILL after grace while guarding against PGID reuse after Wait.
func configureProcessGroup(cmd *exec.Cmd, grace time.Duration) func() {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	var (
		mu     sync.Mutex
		reaped bool
		once   sync.Once
		done   = make(chan struct{})
	)
	markDone := func() {
		once.Do(func() {
			mu.Lock()
			reaped = true
			mu.Unlock()
			close(done)
		})
	}
	cmd.Cancel = func() error {
		mu.Lock()
		if reaped || cmd.Process == nil {
			mu.Unlock()
			return os.ErrProcessDone
		}
		pgid := cmd.Process.Pid
		sig := syscall.SIGKILL
		if grace > 0 {
			sig = syscall.SIGTERM
		}
		err := syscall.Kill(-pgid, sig)
		mu.Unlock()
		if errors.Is(err, syscall.ESRCH) {
			return os.ErrProcessDone
		}
		if grace > 0 {
			go func() {
				select {
				case <-done:
				case <-time.After(grace):
					mu.Lock()
					if !reaped {
						_ = syscall.Kill(-pgid, syscall.SIGKILL)
					}
					mu.Unlock()
				}
			}()
		}
		return err
	}
	if grace <= 0 {
		cmd.WaitDelay = 3 * time.Second
	}
	return markDone
}
