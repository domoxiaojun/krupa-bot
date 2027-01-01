package colab

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// ManualGrab is only a private Telegram delivery destination and allocation
// budget. Google request identity lives separately, in allocation_request.json.
type ManualGrab struct {
	Chat             int64
	Thread           int64
	Account, Session string
	Since            time.Time
	Attempts, Posts  int
	RetryAt          int64
}

type manualGrabKey struct{}

func WithManualGrab(ctx context.Context, g ManualGrab) context.Context {
	return context.WithValue(ctx, manualGrabKey{}, g)
}

func (m *Manager) grabPath() string { return filepath.Join(m.cfg.WorkDir, "logs", "manual_grab.json") }

func (m *Manager) saveGrab(g *ManualGrab) error {
	path := m.grabPath()
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".grab-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	err = json.NewEncoder(tmp).Encode(g)
	if err == nil {
		err = tmp.Sync()
	}
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

func (m *Manager) clearGrab() {
	if err := os.Remove(m.grabPath()); err != nil && !errors.Is(err, os.ErrNotExist) {
		log.Printf("[grab] clear intent: %v", err)
	}
}

// PendingManualGrab never resumes a different binding, an expired permission,
// a completed stop or a task spanning a missed daily shutdown.
func (m *Manager) PendingManualGrab(now time.Time) (ManualGrab, bool) {
	path := m.grabPath()
	raw, err := os.ReadFile(path)
	if err != nil {
		return ManualGrab{}, false
	}
	var g ManualGrab
	st := m.state.Snapshot()
	if json.Unmarshal(raw, &g) != nil || g.Chat <= 0 || !m.cfg.AllowedUsers[g.Chat] || g.Account != st.ActiveAccount || g.Session != st.SessionName || g.Since.IsZero() || g.Since.After(now) || g.Attempts < 0 || g.Posts < 0 {
		return ManualGrab{}, false
	}
	for _, file := range []string{"manual_stop", "allocation_paused"} {
		if info, e := os.Stat(filepath.Join(filepath.Dir(path), file)); e == nil && !info.ModTime().Before(g.Since) {
			return ManualGrab{}, false
		}
	}
	if st.ScheduleEnabled {
		if m.cfg.Location != nil {
			now = now.In(m.cfg.Location)
		}
		stop, e := time.ParseInLocation("2006-01-02 15:04", now.Format("2006-01-02 ")+st.ScheduleStopHHMM, now.Location())
		if e != nil {
			return ManualGrab{}, false
		}
		if stop.After(now) {
			stop = stop.AddDate(0, 0, -1)
		}
		if stop.Unix() >= st.ScheduleSinceUnix && !stop.Before(g.Since) {
			return ManualGrab{}, false
		}
	}
	return g, true
}

// taskMu serializes checkpoint changes with cancellation and task replacement.
func (m *Manager) checkpoint(cur *activeTask, line string) {
	if cur.grab == nil {
		return
	}
	g := cur.grab
	if cur.g4Allocated {
		m.clearGrab()
		cur.grab = nil
		return
	}
	if strings.HasPrefix(line, "[start_g4] G4 retry attempt=") {
		_, next, _ := strings.Cut(line, " next=")
		g.RetryAt, _ = strconv.ParseInt(next, 10, 64)
	} else if g.Attempts == cur.allocAttempts && g.Posts == cur.allocPosts {
		return
	}
	g.Attempts, g.Posts = cur.allocAttempts, cur.allocPosts
	if err := m.saveGrab(g); err != nil {
		log.Printf("[grab] checkpoint: %v", err)
	}
}

func (m *Manager) prepareGrab(ctx context.Context, cur *activeTask, env map[string]string) error {
	g, ok := ctx.Value(manualGrabKey{}).(ManualGrab)
	if !ok {
		return nil
	}
	st := m.state.Snapshot()
	if g.Since.IsZero() {
		g.Account, g.Session, g.Since = st.ActiveAccount, st.SessionName, cur.startedAt
	}
	if g.Account != st.ActiveAccount || g.Session != st.SessionName || !m.cfg.AllowedUsers[g.Chat] || g.Chat <= 0 {
		return fmt.Errorf("抢占恢复权限或账号绑定已变更")
	}
	if err := m.saveGrab(&g); err != nil {
		return err
	}
	cur.grab = &g
	cur.allocAttempts, cur.allocPosts, cur.allocSince = g.Attempts, g.Posts, g.Since
	env["G4BOT_GRAB_SINCE"] = strconv.FormatInt(g.Since.Unix(), 10)
	env["G4BOT_GRAB_ATTEMPTS"] = strconv.Itoa(g.Attempts)
	env["G4BOT_GRAB_RETRY_AT"] = strconv.FormatInt(g.RetryAt, 10)
	return nil
}
