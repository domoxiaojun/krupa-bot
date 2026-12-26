package colab

import (
	"bytes"
	"context"
	"sync"
)

type flightCall[V any] struct {
	done   chan struct{}
	val    V
	forced bool
}

// flightGroup coalesces concurrent in-flight operations keyed by K.
// When force is true and an existing flight is non-forced, a fresh forced flight is started;
// otherwise callers wait on the shared flight while respecting their own ctx.Done().
type flightGroup[K comparable, V any] struct {
	mu      sync.Mutex
	flights map[K]*flightCall[V]
}

func (g *flightGroup[K, V]) inFlight(key K) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.flights != nil && g.flights[key] != nil
}

// do joins an existing compatible flight or launches exec in a background goroutine.
// The second return value is true when the flight completed and val is valid,
// or false when ctx was canceled before completion.
func (g *flightGroup[K, V]) do(
	ctx context.Context,
	key K,
	force bool,
	exec func() V,
) (V, bool) {
	g.mu.Lock()
	if g.flights == nil {
		g.flights = make(map[K]*flightCall[V])
	}
	if fl := g.flights[key]; fl != nil && (!force || fl.forced) {
		g.mu.Unlock()
		return waitFlight(ctx, fl)
	}
	fl := &flightCall[V]{done: make(chan struct{}), forced: force}
	g.flights[key] = fl
	g.mu.Unlock()

	go func() {
		defer func() {
			g.mu.Lock()
			if g.flights[key] == fl {
				delete(g.flights, key)
			}
			g.mu.Unlock()
			close(fl.done)
		}()
		fl.val = exec()
	}()

	return waitFlight(ctx, fl)
}

func waitFlight[V any](ctx context.Context, fl *flightCall[V]) (V, bool) {
	select {
	case <-fl.done:
		return fl.val, true
	case <-ctx.Done():
		var zero V
		return zero, false
	}
}

// limitedBuffer caps captured subprocess output in memory while still draining the pipe
// so child processes never block on full stdout/stderr buffers.
type limitedBuffer struct {
	mu        sync.Mutex
	max       int
	buf       bytes.Buffer
	truncated bool
}

func newLimitedBuffer(maxBytes int) *limitedBuffer {
	return &limitedBuffer{max: maxBytes}
}

func (l *limitedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.max <= 0 {
		return len(p), nil
	}
	rem := l.max - l.buf.Len()
	if rem > 0 {
		if len(p) <= rem {
			_, _ = l.buf.Write(p)
		} else {
			_, _ = l.buf.Write(p[:rem])
			l.truncated = true
		}
	} else {
		l.truncated = true
	}
	return len(p), nil
}

func (l *limitedBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.truncated {
		return l.buf.String() + "\n[output truncated: exceeded 2 MiB limit]"
	}
	return l.buf.String()
}
