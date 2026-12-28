package gateway

import (
	"math"
	"sync"
	"sync/atomic"
	"time"
)

const (
	circuitFailThreshold = 3
	circuitOpenDuration  = 15 * time.Second
	ewmaAlpha            = 0.25
)

// KeyLimiter enforces per-key sliding-window RPM limits and concurrent in-flight gates
// using O(1) memory per active key.
type KeyLimiter struct {
	mu           sync.Mutex
	windows      map[string]*rpmWindow
	inflight     map[string]int
	globalFlight atomic.Int64
	lastSweep    time.Time
}

type rpmWindow struct {
	curMin    int64
	curCount  int
	prevMin   int64
	prevCount int
}

// NewKeyLimiter creates a concurrent-safe per-key rate and concurrency limiter.
func NewKeyLimiter() *KeyLimiter {
	return &KeyLimiter{
		windows:  make(map[string]*rpmWindow),
		inflight: make(map[string]int),
	}
}

// AllowRPM checks and consumes one request token in a 2-slot sliding 60s window.
// Returns (allowed, remaining, retryAfterSec).
func (l *KeyLimiter) AllowRPM(keyID string, rpm int, now time.Time) (bool, int, int) {
	if rpm <= 0 || keyID == "" {
		return true, 0, 0
	}
	unixSec := now.Unix()
	curMin := unixSec / 60
	secIntoMin := unixSec % 60

	l.mu.Lock()
	defer l.mu.Unlock()

	// Periodically evict stale key entries to keep memory bounded.
	if now.Sub(l.lastSweep) > 5*time.Minute {
		l.lastSweep = now
		for k, w := range l.windows {
			if curMin-w.curMin > 2 {
				delete(l.windows, k)
			}
		}
	}

	w := l.windows[keyID]
	if w == nil {
		w = &rpmWindow{curMin: curMin}
		l.windows[keyID] = w
	} else if w.curMin != curMin {
		if w.curMin == curMin-1 {
			w.prevMin = w.curMin
			w.prevCount = w.curCount
		} else {
			w.prevMin = 0
			w.prevCount = 0
		}
		w.curMin = curMin
		w.curCount = 0
	}

	prevWeight := 0.0
	if w.prevMin == curMin-1 && w.prevCount > 0 {
		prevWeight = float64(w.prevCount) * float64(60-secIntoMin) / 60.0
	}
	estimated := float64(w.curCount) + prevWeight
	if estimated+1.0 > float64(rpm)+1e-9 {
		retryAfter := int(60 - secIntoMin)
		if retryAfter < 1 {
			retryAfter = 1
		}
		return false, 0, retryAfter
	}

	w.curCount++
	rem := int(math.Floor(float64(rpm) - (estimated + 1.0)))
	if rem < 0 {
		rem = 0
	}
	return true, rem, 0
}

// AcquireSlot reserves one in-flight slot for keyID if maxConcurrent allows.
// Always increments global in-flight when acquired.
func (l *KeyLimiter) AcquireSlot(keyID string, maxConcurrent int) (func(), bool) {
	if maxConcurrent <= 0 || keyID == "" {
		l.globalFlight.Add(1)
		var once sync.Once
		return func() {
			once.Do(func() { l.globalFlight.Add(-1) })
		}, true
	}

	l.mu.Lock()
	cur := l.inflight[keyID]
	if cur >= maxConcurrent {
		l.mu.Unlock()
		return nil, false
	}
	l.inflight[keyID] = cur + 1
	l.mu.Unlock()
	l.globalFlight.Add(1)

	var once sync.Once
	return func() {
		once.Do(func() {
			l.globalFlight.Add(-1)
			l.mu.Lock()
			if n := l.inflight[keyID]; n <= 1 {
				delete(l.inflight, keyID)
			} else {
				l.inflight[keyID] = n - 1
			}
			l.mu.Unlock()
		})
	}, true
}

// GlobalInFlight returns the current number of active proxied requests across all keys.
func (l *KeyLimiter) GlobalInFlight() int64 {
	return l.globalFlight.Load()
}

// InstanceRouterStats is the panel-facing snapshot of per-instance live routing telemetry.
type InstanceRouterStats struct {
	Instance         string     `json:"instance"`
	InFlight         int64      `json:"in_flight"`
	EWMALatencyMs    int64      `json:"ewma_latency_ms"`
	Requests         int64      `json:"requests"`
	Errors           int64      `json:"errors"`
	Failovers        int64      `json:"failovers"`
	ConsecutiveFails int        `json:"consecutive_fails"`
	CircuitState     string     `json:"circuit_state"` // "closed", "open", "half_open"
	CircuitUntil     *time.Time `json:"circuit_until,omitempty"`
	LastStatus       int        `json:"last_status,omitempty"`
	LastError        string     `json:"last_error,omitempty"`
	LastSuccessAt    *time.Time `json:"last_success_at,omitempty"`
	LastFailureAt    *time.Time `json:"last_failure_at,omitempty"`
}

type instanceMetricState struct {
	inFlight         int64
	ewmaLatencyMs    float64
	hasLatency       bool
	requests         int64
	errors           int64
	failovers        int64
	consecutiveFails int
	circuitUntil     time.Time
	lastStatus       int
	lastError        string
	lastSuccessAt    time.Time
	lastFailureAt    time.Time
}

// RouterTelemetry tracks live per-instance concurrency, EWMA latency, and circuit-breaker state.
type RouterTelemetry struct {
	mu    sync.RWMutex
	stats map[string]*instanceMetricState
}

// NewRouterTelemetry constructs a live telemetry tracker for adaptive fleet routing.
func NewRouterTelemetry() *RouterTelemetry {
	return &RouterTelemetry{
		stats: make(map[string]*instanceMetricState),
	}
}

func (rt *RouterTelemetry) getOrCreateLocked(name string) *instanceMetricState {
	st := rt.stats[name]
	if st == nil {
		st = &instanceMetricState{}
		rt.stats[name] = st
	}
	return st
}

// BeginRequest increments in-flight concurrency for an instance and returns a release guard.
func (rt *RouterTelemetry) BeginRequest(instance string) func() {
	rt.mu.Lock()
	st := rt.getOrCreateLocked(instance)
	st.inFlight++
	rt.mu.Unlock()

	var once sync.Once
	return func() {
		once.Do(func() {
			rt.mu.Lock()
			if st := rt.stats[instance]; st != nil && st.inFlight > 0 {
				st.inFlight--
			}
			rt.mu.Unlock()
		})
	}
}

// RecordSuccess updates EWMA latency and closes any open/half-open circuit breaker.
func (rt *RouterTelemetry) RecordSuccess(instance string, status int, latencyMs int64, now time.Time) {
	if latencyMs < 0 {
		latencyMs = 0
	}
	rt.mu.Lock()
	st := rt.getOrCreateLocked(instance)
	st.requests++
	st.consecutiveFails = 0
	st.circuitUntil = time.Time{}
	st.lastStatus = status
	st.lastError = ""
	st.lastSuccessAt = now.UTC()
	if !st.hasLatency {
		st.ewmaLatencyMs = float64(latencyMs)
		st.hasLatency = true
	} else {
		st.ewmaLatencyMs = ewmaAlpha*float64(latencyMs) + (1.0-ewmaAlpha)*st.ewmaLatencyMs
	}
	rt.mu.Unlock()
}

// RecordFailure tracks upstream connectivity/5xx failures and opens the circuit on repeated errors.
func (rt *RouterTelemetry) RecordFailure(instance string, status int, errMsg string, now time.Time) {
	rt.mu.Lock()
	st := rt.getOrCreateLocked(instance)
	st.requests++
	st.errors++
	st.consecutiveFails++
	st.lastStatus = status
	if len(errMsg) > 160 {
		errMsg = errMsg[:160]
	}
	st.lastError = errMsg
	st.lastFailureAt = now.UTC()
	if st.consecutiveFails >= circuitFailThreshold {
		st.circuitUntil = now.Add(circuitOpenDuration)
	}
	rt.mu.Unlock()
}

// RecordFailover increments the failover counter for an instance that failed over to another node.
func (rt *RouterTelemetry) RecordFailover(instance string) {
	rt.mu.Lock()
	st := rt.getOrCreateLocked(instance)
	st.failovers++
	rt.mu.Unlock()
}

// CircuitState returns "closed", "open", or "half_open" for the named instance.
func (rt *RouterTelemetry) CircuitState(instance string, now time.Time) string {
	rt.mu.RLock()
	defer rt.mu.RUnlock()
	st := rt.stats[instance]
	if st == nil || st.circuitUntil.IsZero() {
		return "closed"
	}
	if now.Before(st.circuitUntil) {
		return "open"
	}
	return "half_open"
}

// RouteScore returns a lower-is-better score combining in-flight concurrency and EWMA latency,
// plus whether the instance currently has an open circuit breaker.
func (rt *RouterTelemetry) RouteScore(instance string, now time.Time) (score float64, circuitOpen bool) {
	rt.mu.RLock()
	defer rt.mu.RUnlock()
	st := rt.stats[instance]
	if st == nil {
		return 0, false
	}
	open := !st.circuitUntil.IsZero() && now.Before(st.circuitUntil)
	// Heavily weight active in-flight concurrency so concurrent traffic spreads across healthy GPUs,
	// while idle nodes with no latency history tie-break cleanly in candidate order (main first).
	s := float64(st.inFlight) * 1000.0
	if st.hasLatency {
		s += st.ewmaLatencyMs
	}
	if st.consecutiveFails > 0 {
		s += float64(min(st.consecutiveFails, 4)) * 250.0
	}
	return s, open
}

// Snapshot returns a copy of live routing metrics for all observed instances.
func (rt *RouterTelemetry) Snapshot(now time.Time) map[string]InstanceRouterStats {
	rt.mu.RLock()
	defer rt.mu.RUnlock()
	out := make(map[string]InstanceRouterStats, len(rt.stats))
	for name, st := range rt.stats {
		cState := "closed"
		var cUntil *time.Time
		if !st.circuitUntil.IsZero() {
			if now.Before(st.circuitUntil) {
				cState = "open"
				t := st.circuitUntil.UTC()
				cUntil = &t
			} else {
				cState = "half_open"
			}
		}
		item := InstanceRouterStats{
			Instance:         name,
			InFlight:         st.inFlight,
			EWMALatencyMs:    int64(math.Round(st.ewmaLatencyMs)),
			Requests:         st.requests,
			Errors:           st.errors,
			Failovers:        st.failovers,
			ConsecutiveFails: st.consecutiveFails,
			CircuitState:     cState,
			CircuitUntil:     cUntil,
			LastStatus:       st.lastStatus,
			LastError:        st.lastError,
		}
		if !st.lastSuccessAt.IsZero() {
			t := st.lastSuccessAt
			item.LastSuccessAt = &t
		}
		if !st.lastFailureAt.IsZero() {
			t := st.lastFailureAt
			item.LastFailureAt = &t
		}
		out[name] = item
	}
	return out
}
