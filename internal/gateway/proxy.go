package gateway

import (
	"bytes"
	"colab-g4-tgbot/internal/modelroute"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	maxJSONInspectBytes         = 2 << 20  // 2 MiB for full JSON model/stream inspection
	maxJSONPrefixPeekBytes      = 64 << 10 // 64 KiB initial allocation cap; oversized requests use spill.go
	maxRespSniffBytes           = 1 << 20  // 1 MiB for non-SSE JSON response usage sniffing
	maxSSELineBytes             = 256 << 10
	maxMultipartMemBytes        = 2 << 20  // 2 MiB in-memory multipart spool before spilling to temp file
	maxMultipartSpoolBytes      = 64 << 20 // 64 MiB max multipart inspection spool
	maxMultipartModelFieldBytes = 256
	proxyCopyBufSize            = 32 * 1024
	upstreamHealthTTL           = 2 * time.Second
)

var (
	sseDataPrefix  = []byte("data:")
	sseDonePayload = []byte("[DONE]")
	sseKeyUsage    = []byte(`"usage"`)
	sseKeyModel    = []byte(`"model"`)
	sseKeyError    = []byte(`"error"`)
)

// InstanceGPUInfo carries compact live GPU telemetry for the management panel.
type InstanceGPUInfo struct {
	Name        string  `json:"name,omitempty"`
	MemUsedMiB  int     `json:"mem_used_mib,omitempty"`
	MemTotalMiB int     `json:"mem_total_mib,omitempty"`
	TempC       int     `json:"temp_c,omitempty"`
	UtilGPUPct  int     `json:"util_gpu_pct,omitempty"`
	PowerW      float64 `json:"power_w,omitempty"`
	PowerLimitW float64 `json:"power_limit_w,omitempty"`
}

// InstanceHostInfo carries compact live host telemetry for the management panel.
type InstanceHostInfo struct {
	MemUsedBytes   int64   `json:"mem_used_bytes,omitempty"`
	MemTotalBytes  int64   `json:"mem_total_bytes,omitempty"`
	DiskUsedBytes  int64   `json:"disk_used_bytes,omitempty"`
	DiskTotalBytes int64   `json:"disk_total_bytes,omitempty"`
	DiskUsedPct    float64 `json:"disk_used_pct,omitempty"`
	CPUCores       int     `json:"cpu_cores,omitempty"`
	Load1m         float64 `json:"load_1m,omitempty"`
	UptimeSec      int64   `json:"uptime_sec,omitempty"`
}

// InstanceTarget describes an upstream Colab instance reachable from g4bot.
type InstanceTarget struct {
	Catalog         *modelroute.Cache `json:"-"`
	models          []modelroute.Entry
	chosen          *modelroute.Entry
	Name            string            `json:"name"`
	Account         string            `json:"account"`
	Route           string            `json:"route"`
	UpstreamURL     string            `json:"upstream_url"`
	ParsedURL       *url.URL          `json:"-"`
	BasaltKey       string            `json:"-"`
	Online          bool              `json:"online"`
	PublicURL       string            `json:"public_url,omitempty"`
	ModelAlias      string            `json:"model_alias,omitempty"`
	ModelLabel      string            `json:"model_label,omitempty"`
	ObservedPreset  string            `json:"observed_preset,omitempty"`
	HealthLatencyMs int64             `json:"health_latency_ms,omitempty"`
	CCUBalance      *float64          `json:"ccu_balance,omitempty"`
	CCURatePerHr    *float64          `json:"ccu_rate_per_hr,omitempty"`
	GPU             *InstanceGPUInfo  `json:"gpu,omitempty"`
	Host            *InstanceHostInfo `json:"host,omitempty"`
}

// InstanceResolver resolves fleet instances and master BASALT_KEY bindings.
type InstanceResolver interface {
	ResolveInstance(name string) (InstanceTarget, bool)
	MatchMasterKey(token string) (InstanceTarget, bool)
	DefaultInstance() (InstanceTarget, bool)
	ListInstances() []InstanceTarget
}

// StatusInstanceResolver is an optional extension of InstanceResolver used by
// the management panel to fetch live Online flags without taxing the proxy hot path.
type StatusInstanceResolver interface {
	ListInstancesWithStatus() []InstanceTarget
}

type proxyBufferPool struct {
	pool sync.Pool
}

func newProxyBufferPool() *proxyBufferPool {
	return &proxyBufferPool{
		pool: sync.Pool{
			New: func() any {
				buf := make([]byte, proxyCopyBufSize)
				return &buf
			},
		},
	}
}

func (bp *proxyBufferPool) Get() []byte {
	return *(bp.pool.Get().(*[]byte))
}

func (bp *proxyBufferPool) Put(b []byte) {
	if cap(b) < proxyCopyBufSize {
		return
	}
	b = b[:proxyCopyBufSize]
	bp.pool.Put(&b)
}

type healthCacheEntry struct {
	ok        bool
	checkedAt time.Time
}

type probeFlight struct {
	done chan struct{}
	ok   bool
}

type videoJobPin struct {
	instance string
	until    time.Time
}

type videoJobCache struct {
	sync.Mutex
	pins map[string]videoJobPin
}

func (c *videoJobCache) remember(jobID, instance string) {
	jobID = strings.TrimSpace(jobID)
	instance = strings.TrimSpace(instance)
	if jobID == "" || instance == "" || len(jobID) > 256 {
		return
	}
	c.Lock()
	defer c.Unlock()
	if c.pins == nil {
		c.pins = make(map[string]videoJobPin)
	}
	now := time.Now()
	if len(c.pins) >= 2048 {
		for k, v := range c.pins {
			if now.After(v.until) {
				delete(c.pins, k)
			}
		}
		if len(c.pins) >= 2048 {
			for k := range c.pins {
				delete(c.pins, k)
				break
			}
		}
	}
	c.pins[jobID] = videoJobPin{instance: instance, until: now.Add(24 * time.Hour)}
}

func (c *videoJobCache) lookup(jobID string) string {
	jobID = strings.TrimSpace(jobID)
	if jobID == "" {
		return ""
	}
	c.Lock()
	defer c.Unlock()
	pin, ok := c.pins[jobID]
	if !ok {
		return ""
	}
	if time.Now().After(pin.until) {
		delete(c.pins, jobID)
		return ""
	}
	return pin.instance
}

func extractVideoJobID(cleanPath string) string {
	for _, prefix := range []string{"/v1/videos/generations/", "/v1/images/generations/"} {
		if !strings.HasPrefix(cleanPath, prefix) {
			continue
		}
		tail := strings.TrimPrefix(cleanPath, prefix)
		tail = strings.TrimSuffix(tail, "/cancel")
		tail = strings.Trim(tail, "/")
		if tail == "" || strings.Contains(tail, "/") {
			return ""
		}
		return tail
	}
	return ""
}

const catMediaView = "media_view"

type proxyCallStateKey struct{}

type proxyCallState struct {
	expected     string
	catalog      *modelroute.Cache
	upstreamURL  *url.URL
	upstreamKey  string
	basaltKey    string
	instance     string
	cleanPath    string
	metered      bool
	plain        bool
	canFailover  bool
	failoverDone bool
	mw           *meteringResponseWriter
	probeRW      *failoverProbeWriter
}

// Proxy handles /v1/* authentication, multi-instance adaptive routing, rate limiting, and usage metering.
type Proxy struct {
	affinity     affinityCache
	videoJobs    videoJobCache
	store        *Store
	resolver     InstanceResolver
	transport    *http.Transport
	bufPool      *proxyBufferPool
	reverseProxy *httputil.ReverseProxy
	limiter      *KeyLimiter
	router       *RouterTelemetry
	reqSeq       atomic.Uint64

	healthMu      sync.RWMutex
	healthCache   map[string]healthCacheEntry
	probeMu       sync.Mutex
	probeInFlight map[string]*probeFlight
}

// NewProxy constructs a metering reverse proxy backed by store and resolver.
func NewProxy(store *Store, resolver InstanceResolver) *Proxy {
	tr := &http.Transport{
		Proxy: nil, // always direct to loopback/local SSH tunnel ports
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     false,
		DisableCompression:    true, // keep upstream responses uncompressed when Accept-Encoding is stripped
		MaxIdleConns:          128,
		MaxIdleConnsPerHost:   64,
		IdleConnTimeout:       90 * time.Second,
		ExpectContinueTimeout: 2 * time.Second,
		ResponseHeaderTimeout: 0, // long image/video generation can take minutes
	}
	p := &Proxy{
		store:         store,
		resolver:      resolver,
		transport:     tr,
		bufPool:       newProxyBufferPool(),
		limiter:       NewKeyLimiter(),
		router:        NewRouterTelemetry(),
		healthCache:   make(map[string]healthCacheEntry),
		probeInFlight: make(map[string]*probeFlight),
	}
	p.reverseProxy = &httputil.ReverseProxy{
		Transport:     tr,
		BufferPool:    p.bufPool,
		FlushInterval: -1,
		Rewrite: func(pr *httputil.ProxyRequest) {
			cs, _ := pr.In.Context().Value(proxyCallStateKey{}).(*proxyCallState)
			if cs == nil || cs.upstreamURL == nil {
				return
			}
			pr.SetURL(cs.upstreamURL)
			pr.Out.Host = "127.0.0.1"
			if cs.cleanPath == "/v1/media/view" && pr.Out.URL.RawQuery != "" {
				q := pr.Out.URL.Query()
				q.Del("instance")
				pr.Out.URL.RawQuery = q.Encode()
			}
			// Strip all client credentials so virtual keys never leak upstream.
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
			pr.Out.Header.Del("X-Comfy-Key")
			pr.Out.Header.Del("X-G4-Instance")
			pr.Out.Header.Del("X-G4-Gateway-Instance")
			pr.Out.Header.Del("X-G4-Media-Instance")
			if !cs.plain && cs.instance != "" && cs.metered && (cs.cleanPath == "/v1/videos/generations" || cs.cleanPath == "/v1/images/generations" || cs.cleanPath == "/v1/images/edits") {
				pr.Out.Header.Set("X-G4-Media-Instance", cs.instance)
			}
			pr.Out.Header.Del("X-G4-Expected-Model")
			if cs.expected != "" {
				pr.Out.Header.Set("X-G4-Expected-Model", cs.expected)
			}
			pr.Out.Header.Del("Cookie")
			if cs.metered {
				// Prevent upstream from returning compressed responses that would defeat
				// SSE/JSON usage sniffing and silently record 0 tokens.
				pr.Out.Header.Del("Accept-Encoding")
			}
			if !cs.plain {
				if cs.basaltKey != "" {
					pr.Out.Header.Set("Authorization", "Bearer "+cs.basaltKey)
				}
				if cs.instance != "" {
					pr.Out.Header.Set("X-G4-Gateway-Instance", cs.instance)
				}
				xfHost := strings.TrimSpace(strings.Split(pr.In.Header.Get("X-Forwarded-Host"), ",")[0])
				if xfHost == "" {
					xfHost = pr.In.Host
				}
				if xfHost != "" {
					pr.Out.Header.Set("X-Forwarded-Host", xfHost)
				}
				xfProto := strings.TrimSpace(strings.Split(pr.In.Header.Get("X-Forwarded-Proto"), ",")[0])
				if xfProto == "" && pr.In.TLS != nil {
					xfProto = "https"
				}
				if xfProto != "" {
					pr.Out.Header.Set("X-Forwarded-Proto", xfProto)
				}
			}
		},
		ModifyResponse: func(resp *http.Response) error {
			cs, _ := resp.Request.Context().Value(proxyCallStateKey{}).(*proxyCallState)
			if cs != nil && (resp.StatusCode == 502 || resp.StatusCode == 503 || resp.StatusCode == 504 || resp.Header.Get("X-G4-Model-Changed") == "1") {
				cs.catalog.Invalidate()
			}
			return nil
		},
		ErrorHandler: func(rw http.ResponseWriter, req *http.Request, proxyErr error) {
			cs, _ := req.Context().Value(proxyCallStateKey{}).(*proxyCallState)
			if errors.Is(proxyErr, context.Canceled) {
				if cs != nil && cs.mw != nil {
					cs.mw.clientAborted = true
					cs.mw.errMsg = "client disconnected"
				}
				return
			}
			if cs != nil {
				cs.catalog.Invalidate()
				if cs.upstreamKey != "" {
					p.invalidateUpstreamHealth(cs.upstreamKey)
				}
				if cs.canFailover && cs.probeRW != nil && !cs.probeRW.committed {
					cs.probeRW.retryableErr = proxyErr
					cs.probeRW.retryStatus = http.StatusBadGateway
					return
				}
				if !cs.plain {
					log.Printf("[gateway] upstream error instance=%s path=%s: %v", cs.instance, cs.cleanPath, proxyErr)
				}
				if cs.mw != nil {
					cs.mw.errMsg = proxyErr.Error()
				}
			}
			writeJSONError(rw, http.StatusBadGateway, "upstream_error", "upstream instance unavailable")
		},
	}
	return p
}

// RouterSnapshot returns per-instance live routing telemetry for the panel.
func (p *Proxy) RouterSnapshot() map[string]InstanceRouterStats {
	if p == nil || p.router == nil {
		return map[string]InstanceRouterStats{}
	}
	return p.router.Snapshot(time.Now())
}

// GlobalInFlight returns the current number of active proxied requests.
func (p *Proxy) GlobalInFlight() int64 {
	if p == nil || p.limiter == nil {
		return 0
	}
	return p.limiter.GlobalInFlight()
}

type routeInfo struct {
	category    string
	metered     bool
	rateLimited bool
	public      bool
}

func classifyRoute(method, cleanPath string) routeInfo {
	m := strings.ToUpper(method)
	p := strings.TrimSuffix(cleanPath, "/")
	if p == "" {
		p = "/"
	}

	if (m == http.MethodGet || m == http.MethodHead) && p == "/v1/health" {
		return routeInfo{category: CatOther, metered: false, public: true}
	}

	// Non-billable metadata / polling endpoints (still authenticated & capability-checked).
	if m == http.MethodGet || m == http.MethodHead {
		if p == "/v1/models" || strings.HasPrefix(p, "/v1/models/") || p == "/v1/loras" {
			return routeInfo{category: CatOther, metered: false}
		}
		if p == "/v1/media/view" {
			return routeInfo{category: catMediaView, metered: false}
		}
		if p == "/v1/audio/voices" {
			return routeInfo{category: CatAudio, metered: false}
		}
	}
	for _, media := range []struct{ base, category string }{
		{"/v1/videos/generations", CatVideo}, {"/v1/images/generations", CatImage},
	} {
		child := strings.HasPrefix(p, media.base+"/")
		if (m == http.MethodGet || m == http.MethodHead) && (p == media.base || child) {
			return routeInfo{category: media.category}
		}
		if child && (m == http.MethodDelete || (m == http.MethodPost && strings.HasSuffix(p, "/cancel"))) {
			return routeInfo{category: media.category, rateLimited: true}
		}
	}

	if m == http.MethodPost {
		switch p {
		case "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/messages/count_tokens":
			return routeInfo{category: CatChat, metered: true, rateLimited: true}
		case "/v1/embeddings", "/v1/rerank", "/v1/reranking":
			return routeInfo{category: CatRAG, metered: true, rateLimited: true}
		case "/v1/images/generations", "/v1/images/edits":
			return routeInfo{category: CatImage, metered: true, rateLimited: true}
		case "/v1/videos/generations":
			return routeInfo{category: CatVideo, metered: true, rateLimited: true}
		case "/v1/audio/speech", "/v1/audio/transcriptions", "/v1/audio/translations":
			return routeInfo{category: CatAudio, metered: true, rateLimited: true}
		}
	}
	return routeInfo{category: CatOther, metered: false}
}

func isForbiddenSysPath(r *http.Request) bool {
	candidates := []string{r.URL.Path, r.URL.RawPath}
	if unesc, err := url.PathUnescape(r.URL.Path); err == nil {
		candidates = append(candidates, unesc)
	}
	for _, raw := range candidates {
		if raw == "" {
			continue
		}
		if strings.Contains(raw, "..") {
			return true
		}
		lower := strings.ToLower(path.Clean("/" + raw))
		if lower == "/v1/sys" || strings.HasPrefix(lower, "/v1/sys/") {
			return true
		}
	}
	return false
}

func extractClientAPIKey(h http.Header) string {
	if auth := strings.TrimSpace(h.Get("Authorization")); auth != "" {
		const prefix = "Bearer "
		if len(auth) > len(prefix) && strings.EqualFold(auth[:len(prefix)], prefix) {
			if tok := strings.TrimSpace(auth[len(prefix):]); tok != "" {
				return tok
			}
		}
	}
	if xk := strings.TrimSpace(h.Get("X-Api-Key")); xk != "" {
		return xk
	}
	return ""
}

func writeJSONError(w http.ResponseWriter, status int, errType, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"type":    errType,
			"message": msg,
		},
	})
}

func orderMainFirst(list []InstanceTarget) []InstanceTarget {
	out := make([]InstanceTarget, 0, len(list))
	rest := make([]InstanceTarget, 0, len(list))
	for _, t := range list {
		if strings.EqualFold(t.Name, "main") {
			out = append(out, t)
		} else {
			rest = append(rest, t)
		}
	}
	return append(out, rest...)
}

func (p *Proxy) virtualKeyCandidates(k *APIKey) []InstanceTarget {
	if k == nil {
		return nil
	}
	if len(k.Instances) == 0 {
		return orderMainFirst(p.resolver.ListInstances())
	}
	out := make([]InstanceTarget, 0, len(k.Instances))
	for _, name := range k.Instances {
		if t, ok := p.resolver.ResolveInstance(name); ok {
			out = append(out, t)
		}
	}
	return out
}

func (p *Proxy) masterKeyCandidates(token string) []InstanceTarget {
	var out []InstanceTarget
	for _, t := range p.resolver.ListInstances() {
		if t.BasaltKey != "" && subtle.ConstantTimeCompare([]byte(token), []byte(t.BasaltKey)) == 1 {
			out = append(out, t)
		}
	}
	if len(out) == 0 {
		if mt, ok := p.resolver.MatchMasterKey(token); ok {
			out = append(out, mt)
		}
	}
	return orderMainFirst(out)
}

func resolveTargetURL(t InstanceTarget) (*url.URL, error) {
	if t.ParsedURL != nil && t.ParsedURL.Host != "" {
		return t.ParsedURL, nil
	}
	u, err := url.Parse(t.UpstreamURL)
	if err != nil {
		return nil, err
	}
	if u.Host == "" {
		return nil, errors.New("empty upstream host")
	}
	return u, nil
}

func targetHost(t InstanceTarget) string {
	if t.ParsedURL != nil && t.ParsedURL.Host != "" {
		return t.ParsedURL.Host
	}
	u, err := url.Parse(t.UpstreamURL)
	if err != nil {
		return ""
	}
	return u.Host
}

func dialHostReachable(host string) bool {
	if host == "" {
		return false
	}
	conn, err := net.DialTimeout("tcp", host, 250*time.Millisecond)
	if err != nil {
		return false
	}
	_ = conn.Close()
	return true
}

func (p *Proxy) hostReachable(host string) bool {
	if host == "" {
		return false
	}
	now := time.Now()
	p.healthMu.RLock()
	entry, ok := p.healthCache[host]
	p.healthMu.RUnlock()
	if ok && now.Sub(entry.checkedAt) < upstreamHealthTTL {
		return entry.ok
	}

	// Singleflight deduplication prevents concurrent 250ms dial storms on cache expiry.
	p.probeMu.Lock()
	if p.probeInFlight == nil {
		p.probeInFlight = make(map[string]*probeFlight)
	}
	if flight, inFlight := p.probeInFlight[host]; inFlight {
		p.probeMu.Unlock()
		<-flight.done
		return flight.ok
	}
	flight := &probeFlight{done: make(chan struct{})}
	p.probeInFlight[host] = flight
	p.probeMu.Unlock()

	reachable := dialHostReachable(host)
	flight.ok = reachable

	p.healthMu.Lock()
	if p.healthCache == nil {
		p.healthCache = make(map[string]healthCacheEntry)
	}
	if len(p.healthCache) > 256 {
		for k, v := range p.healthCache {
			if now.Sub(v.checkedAt) >= upstreamHealthTTL {
				delete(p.healthCache, k)
			}
		}
	}
	p.healthCache[host] = healthCacheEntry{ok: reachable, checkedAt: time.Now()}
	p.healthMu.Unlock()

	p.probeMu.Lock()
	delete(p.probeInFlight, host)
	close(flight.done)
	p.probeMu.Unlock()

	return reachable
}

func (p *Proxy) invalidateUpstreamHealth(host string) {
	if host == "" {
		return
	}
	p.healthMu.Lock()
	delete(p.healthCache, host)
	p.healthMu.Unlock()
}

func (p *Proxy) upstreamReachable(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return false
	}
	return p.hostReachable(u.Host)
}

func (p *Proxy) rankCandidates(candidates []InstanceTarget) []InstanceTarget {
	if len(candidates) <= 1 {
		return candidates
	}
	now := time.Now()
	type scored struct {
		target InstanceTarget
		tier   int // 0: reachable & circuit closed/half-open, 1: reachable & circuit open, 2: unreachable
		score  float64
		orig   int
	}
	list := make([]scored, len(candidates))
	for i, t := range candidates {
		reachable := p.hostReachable(targetHost(t))
		score, circuitOpen := 0.0, false
		if p.router != nil {
			score, circuitOpen = p.router.RouteScore(t.Name, now)
		}
		tier := 0
		if !reachable {
			tier = 2
		} else if circuitOpen {
			tier = 1
		}
		list[i] = scored{target: t, tier: tier, score: score, orig: i}
	}
	sort.SliceStable(list, func(i, j int) bool {
		if list[i].tier != list[j].tier {
			return list[i].tier < list[j].tier
		}
		if list[i].score != list[j].score {
			return list[i].score < list[j].score
		}
		return list[i].orig < list[j].orig
	})
	out := make([]InstanceTarget, len(list))
	for i := range list {
		out[i] = list[i].target
	}
	return out
}

func (p *Proxy) pickReachableTarget(candidates []InstanceTarget) InstanceTarget {
	if len(candidates) == 0 {
		return InstanceTarget{}
	}
	ranked := p.rankCandidates(candidates)
	return ranked[0]
}

type failoverProbeWriter struct {
	downstream   *meteringResponseWriter
	hdr          http.Header
	committed    bool
	suppress     bool
	retryOn404   bool
	retryStatus  int
	retryableErr error
	onCommit     func(h http.Header)
}

func newFailoverProbeWriter(mw *meteringResponseWriter, onCommit func(h http.Header)) *failoverProbeWriter {
	return &failoverProbeWriter{
		downstream: mw,
		hdr:        make(http.Header),
		onCommit:   onCommit,
	}
}

func (f *failoverProbeWriter) Header() http.Header {
	if f.committed {
		return f.downstream.Header()
	}
	return f.hdr
}

func (f *failoverProbeWriter) WriteHeader(code int) {
	if f.committed || f.suppress {
		return
	}
	if code == http.StatusBadGateway || code == http.StatusServiceUnavailable || code == http.StatusGatewayTimeout || (f.retryOn404 && code == http.StatusNotFound) {
		f.suppress = true
		f.retryStatus = code
		return
	}
	f.committed = true
	dst := f.downstream.Header()
	for k, vals := range f.hdr {
		dst[k] = append([]string(nil), vals...)
	}
	if f.onCommit != nil {
		f.onCommit(dst)
	}
	f.downstream.WriteHeader(code)
}

func (f *failoverProbeWriter) Write(p []byte) (int, error) {
	if f.suppress {
		return len(p), nil
	}
	if !f.committed {
		f.WriteHeader(http.StatusOK)
		if f.suppress {
			return len(p), nil
		}
	}
	return f.downstream.Write(p)
}

func (f *failoverProbeWriter) Flush() {
	if f.committed {
		f.downstream.Flush()
	}
}

func (p *Proxy) nextRequestID() string {
	seq := p.reqSeq.Add(1)
	return fmt.Sprintf("g4-%x-%x", time.Now().UnixMilli()&0xffffff, seq)
}

// ServeHTTP handles all /v1/* traffic.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if isForbiddenSysPath(r) {
		writeJSONError(w, http.StatusForbidden, "permission_error", "access to /v1/sys/* is forbidden via gateway")
		return
	}

	cleanPath := strings.TrimSuffix(path.Clean("/"+r.URL.Path), "/")
	route := classifyRoute(r.Method, cleanPath)

	// Unauthenticated health probe: route across all known instances (main first)
	// so health succeeds whenever at least one fleet instance is reachable.
	if route.public {
		candidates := orderMainFirst(p.resolver.ListInstances())
		var target InstanceTarget
		if len(candidates) > 0 {
			target = p.pickReachableTarget(candidates)
		} else if def, ok := p.resolver.DefaultInstance(); ok {
			target = def
		}
		if target.UpstreamURL == "" {
			writeJSONError(w, http.StatusBadGateway, "upstream_error", "no default instance configured")
			return
		}
		p.forwardPlain(w, r, target)
		return
	}

	rawKey := extractClientAPIKey(r.Header)
	if rawKey == "" {
		writeJSONError(w, http.StatusUnauthorized, "authentication_error", "missing API key")
		return
	}

	var (
		vKey       *APIKey
		keyID      string
		keyName    string
		candidates []InstanceTarget
	)

	now := time.Now().UTC()
	if k, st := p.store.AuthenticateKey(rawKey, now); st != AuthNotFound {
		switch st {
		case AuthDisabled:
			writeJSONError(w, http.StatusForbidden, "permission_error", "API key is disabled")
			return
		case AuthExpired:
			writeJSONError(w, http.StatusForbidden, "permission_error", "API key has expired")
			return
		case AuthOK:
			vKey = k
			keyID = k.ID
			keyName = k.Name
			candidates = p.virtualKeyCandidates(k)
			if len(candidates) == 0 {
				bound := "all instances"
				if len(k.Instances) > 0 {
					bound = strings.Join(k.Instances, ", ")
				}
				writeJSONError(w, http.StatusBadGateway, "upstream_error", fmt.Sprintf("bound instance(s) not found: %s", bound))
				return
			}
		}
	} else if mc := p.masterKeyCandidates(rawKey); len(mc) > 0 {
		// Backward-compatible master BASALT_KEY: matches the owning instance; duplicate
		// keys across instances prefer the reachable one (main first when reachable).
		candidates = mc
	} else {
		writeJSONError(w, http.StatusUnauthorized, "authentication_error", "invalid API key")
		return
	}

	p.serveAuthorized(w, r, candidates, vKey, keyID, keyName, cleanPath, route, "")
}

// Called only after API-key authentication or by the authenticated panel.
func (p *Proxy) serveAuthorized(w http.ResponseWriter, r *http.Request, candidates []InstanceTarget, vKey *APIKey, keyID, keyName, cleanPath string, route routeInfo, actor string) {
	now := time.Now().UTC()
	hint := strings.TrimSpace(r.Header.Get("X-G4-Instance"))
	if cleanPath == "/v1/media/view" {
		if qInst := strings.TrimSpace(r.URL.Query().Get("instance")); qInst != "" {
			if hint != "" && !strings.EqualFold(hint, qInst) {
				writeJSONError(w, http.StatusBadRequest, "invalid_request_error", "conflicting X-G4-Instance header and instance query parameter")
				return
			}
			hint = qInst
		}
	}

	// New job IDs carry their issuing instance. Always re-check it against the
	// authenticated candidate list; legacy/unpinned job IDs fall back to cache/probing.
	videoJobID := ""
	videoJobPinned := false
	if !route.metered && (route.category == CatImage || route.category == CatVideo) {
		videoJobID = extractVideoJobID(cleanPath)
		if videoJobID != "" {
			if base, owner, ok := strings.Cut(videoJobID, "."); ok && owner != "" && (strings.HasPrefix(base, "img_") || strings.HasPrefix(base, "vid_")) {
				if hint != "" && !strings.EqualFold(hint, owner) {
					writeJSONError(w, http.StatusConflict, "invalid_request_error", "job belongs to another instance")
					return
				}
				hint = owner
				videoJobPinned = true
			}
		}
	}

	if hint != "" {
		found := false
		for _, t := range candidates {
			if strings.EqualFold(t.Name, hint) {
				candidates = []InstanceTarget{t}
				found = true
				break
			}
		}
		if !found {
			writeJSONError(w, http.StatusForbidden, "permission_error", fmt.Sprintf("API key is not allowed to use instance %q", hint))
			return
		}

	} else if videoJobID != "" {
		if pinned := p.videoJobs.lookup(videoJobID); pinned != "" {
			for _, t := range candidates {
				if strings.EqualFold(t.Name, pinned) {
					candidates = []InstanceTarget{t}
					videoJobPinned = true
					break
				}
			}
		}
	}
	if len(candidates) == 0 {
		writeJSONError(w, 503, "upstream_error", "no configured instances")
		return
	}
	if (r.Method == http.MethodGet || r.Method == http.MethodHead) && (cleanPath == "/v1/models" || strings.HasPrefix(cleanPath, "/v1/models/")) {
		p.serveDirectory(w, r, candidates, vKey, cleanPath)
		return
	}
	if vKey == nil && actor == "" {
		keyID = "master:" + candidates[0].Name
	}

	// Enforce capability whitelist on virtual keys across both metered and non-metered endpoints
	// (e.g., video poll/delete/cancel, audio voices, media view, loras).
	if vKey != nil {
		if route.category == catMediaView {
			if !MatchesCapability(vKey, CatImage) && !MatchesCapability(vKey, CatVideo) {
				writeJSONError(w, http.StatusForbidden, "permission_error", "API key is not allowed to access image/video media endpoints")
				return
			}
		} else if cleanPath == "/v1/loras" {
			if !MatchesCapability(vKey, CatImage) && !MatchesCapability(vKey, CatVideo) {
				writeJSONError(w, http.StatusForbidden, "permission_error", "API key is not allowed to access image/video LoRA endpoints")
				return
			}
		} else if route.category != CatOther && !MatchesCapability(vKey, route.category) {
			writeJSONError(w, http.StatusForbidden, "permission_error", fmt.Sprintf("API key is not allowed to access %s endpoints", route.category))
			return
		}
	}

	// Block write methods on unknown/unclassified endpoints for virtual keys so callers cannot
	// piggyback on the real BASALT_KEY to hit unlisted upstream mutation endpoints.
	isReadOnlyMethod := r.Method == http.MethodGet || r.Method == http.MethodHead || r.Method == http.MethodOptions
	if vKey != nil && route.category == CatOther && !isReadOnlyMethod {
		writeJSONError(w, http.StatusForbidden, "permission_error", fmt.Sprintf("API key is not allowed to send %s requests to %s", r.Method, cleanPath))
		return
	}

	// Enforce per-key RPM rate limit (metered + video control writes) and daily token quota.
	var (
		rateLimitRPM int
		rateRemain   int
	)
	if vKey != nil && (route.metered || route.rateLimited) {
		if vKey.RateLimitRPM > 0 {
			allowed, rem, retryAfter := p.limiter.AllowRPM(vKey.ID, vKey.RateLimitRPM, now)
			w.Header().Set("X-RateLimit-Limit-Requests", strconv.Itoa(vKey.RateLimitRPM))
			w.Header().Set("X-RateLimit-Remaining-Requests", strconv.Itoa(rem))
			if !allowed {
				w.Header().Set("Retry-After", strconv.Itoa(retryAfter))
				writeJSONError(w, http.StatusTooManyRequests, "rate_limit_error",
					fmt.Sprintf("API key RPM limit (%d/min) exceeded; retry after %ds", vKey.RateLimitRPM, retryAfter))
				return
			}
			rateLimitRPM = vKey.RateLimitRPM
			rateRemain = rem
		}
		if route.metered && vKey.DailyTokenLimit > 0 {
			usedToday := p.store.TodayTokens(vKey.ID, now)
			if usedToday >= vKey.DailyTokenLimit {
				writeJSONError(w, http.StatusTooManyRequests, "quota_exceeded",
					fmt.Sprintf("API key daily token quota (%d) exceeded (used %d today)", vKey.DailyTokenLimit, usedToday))
				return
			}
		}
	}

	// Enforce per-key concurrency limit and track global in-flight counter.
	maxConc := 0
	if vKey != nil && route.metered {
		maxConc = vKey.MaxConcurrent
	}
	releaseSlot, slotOK := p.limiter.AcquireSlot(keyID, maxConc)
	if !slotOK {
		w.Header().Set("Retry-After", "2")
		writeJSONError(w, http.StatusTooManyRequests, "rate_limit_error",
			fmt.Sprintf("API key concurrency limit (%d) reached", maxConc))
		return
	}
	defer releaseSlot()

	// Inspect the bounded request body BEFORE lifting the HTTP server's read deadline, so
	// slow-loris / empty-body clients with forged Content-Length are bounded by ReadTimeout.
	reqMeta, reqBody := inspectRequestBody(r, cleanPath, route.metered)
	r.Body = reqBody
	defer func() { _ = reqBody.Close() }()

	if reqMeta.errStatus != 0 {
		errType := reqMeta.errType
		if errType == "" {
			errType = "invalid_request_error"
		}
		writeJSONError(w, reqMeta.errStatus, errType, reqMeta.errMsg)
		return
	}

	// Lift per-request read/write deadlines only after bounded inspection completes so long
	// streaming bodies, SSE streams, and media generations are not killed by 15s/60s defaults.
	rc := http.NewResponseController(w)
	_ = rc.SetReadDeadline(time.Time{})
	_ = rc.SetWriteDeadline(time.Time{})

	// If a quota-enforced virtual key sends a streaming /v1/chat/completions payload whose
	// stream_options.include_usage could not be forced to true (e.g., >2 MiB body without it),
	// reject with 400 to prevent bypassing daily token quotas.
	if vKey != nil && vKey.DailyTokenLimit > 0 && cleanPath == "/v1/chat/completions" && reqMeta.stream && !reqMeta.includeUsageOK {
		writeJSONError(w, http.StatusBadRequest, "invalid_request_error",
			"streaming request must enable stream_options.include_usage=true when daily token quota is enforced")
		return
	}

	// If a model-restricted virtual key sends a multipart upload exceeding the inspection spool
	// cap, reject rather than allowing trailing conflicting model parts to bypass validation.
	if vKey != nil && route.metered && len(vKey.AllowedModels) > 0 && reqMeta.multipartTruncated {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "invalid_request_error",
			"multipart payload exceeds maximum size for model whitelist verification")
		return
	}

	// Enforce explicit chat "auto" whitelist on virtual keys; concrete models, media "auto",
	// and canonical model aliases are checked against resolved Entry IDs inside matchTargets.
	if vKey != nil && route.metered && route.category == CatChat && strings.EqualFold(strings.TrimSpace(reqMeta.model), "auto") && !MatchesModel(vKey, "auto") {
		writeJSONError(w, http.StatusForbidden, "permission_error", fmt.Sprintf("API key is not allowed to use model %q", reqMeta.model))
		return
	}

	var ranked []InstanceTarget
	var session affinityID
	var sticky bool
	probeVideoJob404 := false
	if route.metered {
		ranked = p.matchTargets(w, r, candidates, vKey, route.category, cleanPath, reqMeta.model)
		if len(ranked) == 0 {
			return
		}
		if route.category == CatChat && hint == "" {
			session = sessionID(r, keyID, reqMeta.model, reqMeta.cacheKey)
			sticky = p.preferSession(session, ranked)
		}
		// Once selected, retries may change replicas but never weights, even for auto.
		first := identity(ranked[0])
		filtered := ranked[:1]
		for _, t := range ranked[1:] {
			if first != "" && identity(t) == first {
				filtered = append(filtered, t)
			}
		}
		ranked = filtered
	} else {
		filteredCands := candidates
		switch {
		case route.category == CatImage:
			filteredCands = p.filterTargetsByCategories(r.Context(), candidates, vKey, CatImage)
		case route.category == CatVideo:
			filteredCands = p.filterTargetsByCategories(r.Context(), candidates, vKey, CatVideo)
		case route.category == CatAudio:
			filteredCands = p.filterTargetsByCategories(r.Context(), candidates, vKey, CatAudio)
		case route.category == catMediaView || cleanPath == "/v1/loras":
			filteredCands = p.filterTargetsByCategories(r.Context(), candidates, vKey, CatImage, CatVideo)
		}
		ranked = p.rankCandidates(filteredCands)
		if videoJobID != "" && hint == "" && !videoJobPinned && len(ranked) > 1 {
			probeVideoJob404 = true
		}
	}
	target := ranked[0]
	reqID := p.nextRequestID()
	canReplay := reqMeta.file != nil || reqMeta.replayBytes != nil || r.Method == http.MethodGet || r.Method == http.MethodHead || r.Method == http.MethodDelete
	maxAttempts := 1
	// A lost POST response does not imply the GPU failed to enqueue media work;
	// only unpinned GET/DELETE/cancel job probes fan out across media nodes.
	if probeVideoJob404 {
		maxAttempts = len(ranked)
	} else if hint == "" && len(ranked) > 1 && canReplay && route.category != CatVideo && route.category != CatImage {
		maxAttempts = min(len(ranked), 3)
	}

	start := time.Now()
	mw := newMeteringResponseWriter(w, route.metered, route.category)
	mw.startTime = start
	var (
		failedOver      bool
		rethrowErrAbort bool
	)
	defer func() {
		if rethrowErrAbort {
			panic(http.ErrAbortHandler)
		}
	}()

	for attempt := 0; attempt < maxAttempts; attempt++ {
		cand := ranked[attempt]
		upstreamURL, err := resolveTargetURL(cand)
		if err != nil {
			if attempt+1 < maxAttempts {
				failedOver = true
				continue
			}
			writeJSONError(w, http.StatusBadGateway, "upstream_error", "invalid upstream URL")
			return
		}
		target = cand
		if vKey == nil && actor == "" {
			keyID = "master:" + target.Name
			keyName = "主密钥 (" + target.Name + ")"
		}
		if reqMeta.file != nil {
			r.Body = io.NopCloser(io.NewSectionReader(reqMeta.file, 0, reqMeta.fixedSize))
			r.ContentLength = reqMeta.fixedSize
		} else if attempt > 0 && reqMeta.replayBytes != nil {
			r.Body = io.NopCloser(bytes.NewReader(reqMeta.replayBytes))
			r.ContentLength = int64(len(reqMeta.replayBytes))
		}

		resolved, preset, expected := "", "", ""
		if m := target.chosen; m != nil {
			resolved, preset = m.ID, m.Exact
			if route.category == CatChat {
				expected = m.Exact
				if expected == "" {
					expected = m.ID
				}
			}
		}
		isLastAttempt := attempt+1 >= maxAttempts
		applyObsHeaders := func(h http.Header) {
			h.Set("X-G4-Instance", target.Name)
			h.Set("X-G4-Request-Id", reqID)
			if resolved != "" {
				h.Set("X-G4-Requested-Model", reqMeta.model)
				h.Set("X-G4-Resolved-Model", resolved)
				h.Set("X-G4-Route-Mode", routeMode(reqMeta.model, target))
				if preset != "" {
					h.Set("X-G4-Model-Preset", preset)
				}
				if sticky && !failedOver {
					h.Set("X-G4-Affinity", "hit")
				}
			}
			if failedOver {
				h.Set("X-G4-Failover", "1")
			}
			if rateLimitRPM > 0 {
				h.Set("X-RateLimit-Limit-Requests", strconv.Itoa(rateLimitRPM))
				h.Set("X-RateLimit-Remaining-Requests", strconv.Itoa(rateRemain))
			}
		}

		shouldContinue := false
		func() {
			endFlight := p.router.BeginRequest(target.Name)
			defer endFlight()
			defer func() {
				if rv := recover(); rv != nil {
					if rv == http.ErrAbortHandler {
						rethrowErrAbort = true
						if r.Context().Err() != nil || mw.clientAborted {
							mw.clientAborted = true
							if mw.errMsg == "" {
								mw.errMsg = "client disconnected"
							}
						} else {
							mw.clientAborted = true
							if mw.errMsg == "" {
								mw.errMsg = "upstream stream aborted"
							}
							p.invalidateUpstreamHealth(upstreamURL.Host)
							p.router.RecordFailure(target.Name, http.StatusBadGateway, mw.errMsg, time.Now())
						}
						return
					}
					panic(rv)
				}
			}()

			attemptStart := time.Now()
			callState := &proxyCallState{
				expected: expected, catalog: target.Catalog,
				upstreamURL: upstreamURL,
				upstreamKey: upstreamURL.Host,
				basaltKey:   target.BasaltKey,
				instance:    target.Name,
				cleanPath:   cleanPath,
				metered:     route.metered,
				canFailover: !isLastAttempt,
				mw:          mw,
			}

			if !isLastAttempt {
				probeRW := newFailoverProbeWriter(mw, applyObsHeaders)
				probeRW.retryOn404 = probeVideoJob404
				callState.probeRW = probeRW
				p.reverseProxy.ServeHTTP(probeRW, r.WithContext(context.WithValue(r.Context(), proxyCallStateKey{}, callState)))

				if !probeRW.committed && (probeRW.suppress || probeRW.retryableErr != nil) {
					if probeRW.retryOn404 && probeRW.retryStatus == http.StatusNotFound && probeRW.retryableErr == nil {
						shouldContinue = true
						return
					}
					errText := http.StatusText(probeRW.retryStatus)
					if probeRW.retryableErr != nil {
						errText = probeRW.retryableErr.Error()
					}
					p.router.RecordFailure(target.Name, probeRW.retryStatus, errText, time.Now())
					p.router.RecordFailover(target.Name)
					p.invalidateUpstreamHealth(upstreamURL.Host)
					failedOver = true
					log.Printf("[gateway] failover from instance=%s path=%s status=%d err=%s", target.Name, cleanPath, probeRW.retryStatus, errText)
					shouldContinue = true
					return
				}
			} else {
				applyObsHeaders(mw.Header())
				p.reverseProxy.ServeHTTP(mw, r.WithContext(context.WithValue(r.Context(), proxyCallStateKey{}, callState)))
			}

			// Record per-instance router telemetry for the completed attempt.
			attemptStatus := mw.status
			if attemptStatus == 0 {
				if mw.clientAborted {
					attemptStatus = 499
				} else {
					attemptStatus = http.StatusOK
				}
			}
			if attemptStatus == http.StatusBadGateway || attemptStatus == http.StatusServiceUnavailable || attemptStatus == http.StatusGatewayTimeout {
				p.router.RecordFailure(target.Name, attemptStatus, mw.errMsg, time.Now())
			} else if !mw.clientAborted && attemptStatus != 499 && attemptStatus < 500 {
				p.router.RecordSuccess(target.Name, attemptStatus, time.Since(attemptStart).Milliseconds(), time.Now())
			}
		}()
		if shouldContinue {
			continue
		}
		break
	}
	mw.finalize()

	if !route.metered {
		if videoJobID != "" && mw.status >= 200 && mw.status < 300 {
			p.videoJobs.remember(videoJobID, target.Name)
		}
		return
	}
	if (route.category == CatVideo || route.category == CatImage) && mw.jobID != "" && target.Name != "" {
		p.videoJobs.remember(mw.jobID, target.Name)
	}

	resolved, preset := "", ""
	if target.chosen != nil {
		resolved, preset = target.chosen.ID, target.chosen.Exact
	}
	model := mw.model
	if model == "" {
		model = resolved
	}
	if model == "" {
		model = reqMeta.model
	}
	if mw.model != "" && route.category == CatChat && mw.model != resolved {
		target.Catalog.Invalidate()
	}
	status := mw.status
	if status == 0 {
		if mw.clientAborted {
			status = 499
		} else {
			status = http.StatusOK
		}
	}
	mediaCount := mw.mediaCount
	if mediaCount == 0 && status >= 200 && status < 300 {
		if route.category == CatImage || route.category == CatVideo || route.category == CatAudio {
			mediaCount = 1
		}
	}
	errMsg := mw.errMsg
	if errMsg == "" && status >= 400 {
		errMsg = http.StatusText(status)
	}
	if len(errMsg) > 200 {
		errMsg = errMsg[:200]
	}

	if status >= 200 && status < 300 && !mw.clientAborted && model == resolved {
		p.affinity.remember(session, target)
	}
	if actor != "" {
		p.store.RecordAudit(actor, "playground.chat", target.Name, fmt.Sprintf("model=%s status=%d tokens=%d", model, status, mw.totalTokens))
	}
	p.store.RecordUsage(UsageEvent{
		RequestedModel: reqMeta.model, ResolvedModel: resolved, ModelPreset: preset, RouteMode: routeMode(reqMeta.model, target), AffinityHit: sticky && !failedOver, FailedOver: failedOver,
		Timestamp:        start.UTC(),
		KeyID:            keyID,
		KeyName:          keyName,
		Instance:         target.Name,
		Method:           r.Method,
		Path:             cleanPath,
		Category:         route.category,
		Model:            model,
		StatusCode:       status,
		DurationMs:       time.Since(start).Milliseconds(),
		ReqBytes:         reqMeta.bytesRead(),
		RespBytes:        mw.respBytes,
		Stream:           reqMeta.stream || mw.isSSE,
		UsageKnown:       mw.usageKnown,
		PromptTokens:     mw.promptTokens,
		CompletionTokens: mw.completionTokens,
		CachedTokens:     mw.cachedTokens,
		TotalTokens:      mw.totalTokens,
		MediaCount:       mediaCount,
		ClientAborted:    mw.clientAborted,
		Error:            errMsg,
	})
}

func (p *Proxy) forwardPlain(w http.ResponseWriter, r *http.Request, target InstanceTarget) {
	upstreamURL, err := resolveTargetURL(target)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "upstream_error", "invalid upstream URL")
		return
	}
	w.Header().Set("X-G4-Instance", target.Name)
	callState := &proxyCallState{
		upstreamURL: upstreamURL,
		upstreamKey: upstreamURL.Host,
		instance:    target.Name,
		plain:       true,
	}
	p.reverseProxy.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), proxyCallStateKey{}, callState)))
}

type inspectedReq struct {
	file               *os.File
	cacheKey           string
	model              string
	stream             bool
	includeUsageOK     bool
	multipartTruncated bool
	errStatus          int
	errType            string
	errMsg             string
	replayBytes        []byte
	counter            *countingReadCloser
	fixedSize          int64
}

func (ir *inspectedReq) bytesRead() int64 {
	if ir.counter != nil {
		return ir.counter.n
	}
	return ir.fixedSize
}

type countingReadCloser struct {
	io.ReadCloser
	n int64
}

func (c *countingReadCloser) Read(p []byte) (int, error) {
	n, err := c.ReadCloser.Read(p)
	c.n += int64(n)
	return n, err
}

func isJSONMeteredPath(cleanPath string) bool {
	switch cleanPath {
	case "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/messages/count_tokens",
		"/v1/embeddings", "/v1/rerank", "/v1/reranking",
		"/v1/images/generations", "/v1/videos/generations", "/v1/audio/speech":
		return true
	}
	return false
}

func readBoundedWithSlack(r io.Reader, contentLen int64, maxBytes, tailSlack int) ([]byte, bool, error) {
	initCap := 4096
	if contentLen > 0 {
		capped := min(contentLen, int64(maxJSONPrefixPeekBytes))
		if capped > int64(maxBytes) {
			capped = int64(maxBytes)
		}
		initCap = int(capped) + tailSlack + 1
	}
	buf := make([]byte, 0, initCap)
	limit := maxBytes + 1
	for len(buf) < limit {
		if len(buf) == cap(buf) {
			nextCap := cap(buf) * 2
			if nextCap > limit+tailSlack {
				nextCap = limit + tailSlack
			}
			nb := make([]byte, len(buf), nextCap)
			copy(nb, buf)
			buf = nb
		}
		readCap := cap(buf)
		if readCap > limit {
			readCap = limit
		}
		n, err := r.Read(buf[len(buf):readCap])
		buf = buf[:len(buf)+n]
		if err == io.EOF {
			return buf, len(buf) > maxBytes, nil
		}
		if err != nil {
			return buf, len(buf) > maxBytes, err
		}
	}
	return buf, true, nil
}

// ensureStreamOptionsIncludeUsage enforces stream_options.include_usage=true on
// streaming /v1/chat/completions requests, including rewriting explicit false/{}/null
// or duplicate stream_options keys.
func ensureStreamOptionsIncludeUsage(buf []byte, scanned scannedChatMeta) ([]byte, bool) {
	if scanned.includeUsageTrue && scanned.streamOptionsCount == 1 {
		return buf, true
	}
	if !scanned.hasStreamOptions {
		if scanned.closingBraceIdx < 0 {
			return buf, false
		}
		if scanned.fieldCount == 0 {
			return []byte(`{"stream_options":{"include_usage":true}}`), true
		}
		return append(buf[:scanned.closingBraceIdx], streamOptionsPatch...), true
	}
	if scanned.streamOptionsCount == 1 && scanned.streamOptionsStart >= 0 && scanned.streamOptionsEnd > scanned.streamOptionsStart {
		soRaw := buf[scanned.streamOptionsStart:scanned.streamOptionsEnd]
		var replacement []byte
		if len(soRaw) > 0 && soRaw[0] == '{' {
			var soObj map[string]json.RawMessage
			if json.Unmarshal(soRaw, &soObj) == nil && soObj != nil {
				soObj["include_usage"] = json.RawMessage("true")
				if marshaled, err := json.Marshal(soObj); err == nil {
					replacement = marshaled
				}
			}
		}
		if replacement == nil {
			replacement = []byte(`{"include_usage":true}`)
		}
		out := make([]byte, 0, len(buf)-(scanned.streamOptionsEnd-scanned.streamOptionsStart)+len(replacement))
		out = append(out, buf[:scanned.streamOptionsStart]...)
		out = append(out, replacement...)
		out = append(out, buf[scanned.streamOptionsEnd:]...)
		return out, true
	}
	// Duplicate top-level stream_options keys: normalize via map re-serialization.
	var top map[string]json.RawMessage
	if err := json.Unmarshal(buf, &top); err != nil || top == nil {
		return buf, false
	}
	top["stream_options"] = json.RawMessage(`{"include_usage":true}`)
	out, err := json.Marshal(top)
	if err != nil {
		return buf, false
	}
	return out, true
}

func startsWithJSONObject(buf []byte) bool {
	i := skipJSONWS(buf, 0)
	return i < len(buf) && buf[i] == '{'
}

type bodySpool struct {
	mem      bytes.Buffer
	tmpFile  *os.File
	tmpPath  string
	written  int64
	memLimit int64
}

func (s *bodySpool) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	if s.tmpFile == nil && s.written+int64(len(p)) > s.memLimit {
		f, err := os.CreateTemp("", "g4-gw-mp-*")
		if err == nil {
			_ = f.Chmod(0o600)
			if s.mem.Len() > 0 {
				if _, werr := f.Write(s.mem.Bytes()); werr != nil {
					_ = f.Close()
					_ = os.Remove(f.Name())
					return 0, werr
				}
				s.mem.Reset()
			}
			s.tmpFile = f
			s.tmpPath = f.Name()
		}
	}
	if s.tmpFile != nil {
		n, err := s.tmpFile.Write(p)
		s.written += int64(n)
		return n, err
	}
	n, err := s.mem.Write(p)
	s.written += int64(n)
	return n, err
}

func (s *bodySpool) cleanup() {
	if s.tmpFile != nil {
		_ = s.tmpFile.Close()
		_ = os.Remove(s.tmpPath)
		s.tmpFile = nil
		s.tmpPath = ""
	}
	s.mem.Reset()
}

type spoolFileReadCloser struct {
	r    io.Reader
	f    *os.File
	path string
	orig io.Closer
	once sync.Once
}

func (s *spoolFileReadCloser) Read(p []byte) (int, error) { return s.r.Read(p) }

func (s *spoolFileReadCloser) Close() error {
	var err error
	s.once.Do(func() {
		if s.f != nil {
			_ = s.f.Close()
		}
		if s.path != "" {
			_ = os.Remove(s.path)
		}
		if s.orig != nil {
			err = s.orig.Close()
		}
	})
	return err
}

func inspectMultipartBody(r *http.Request, boundary string, meta *inspectedReq) io.ReadCloser {
	if strings.TrimSpace(boundary) == "" {
		meta.errStatus = http.StatusBadRequest
		meta.errMsg = "missing multipart boundary"
		return r.Body
	}
	spool := &bodySpool{memLimit: maxMultipartMemBytes}
	lr := &io.LimitedReader{R: r.Body, N: maxMultipartSpoolBytes}
	tee := io.TeeReader(lr, spool)
	mr := multipart.NewReader(tee, boundary)

	var (
		foundModel string
		hasModel   bool
		sawEOF     bool
	)
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			sawEOF = true
			break
		}
		if err != nil {
			if lr.N == 0 {
				meta.multipartTruncated = true
				break
			}
			spool.cleanup()
			if os.IsTimeout(err) {
				meta.errStatus = http.StatusRequestTimeout
				meta.errMsg = "timeout reading multipart request body"
			} else {
				meta.errStatus = http.StatusBadRequest
				meta.errMsg = "malformed multipart request body"
			}
			return r.Body
		}
		if part.FormName() == "model" {
			if part.FileName() != "" {
				_ = part.Close()
				spool.cleanup()
				meta.errStatus = http.StatusBadRequest
				meta.errMsg = "model field must not be a file part"
				return r.Body
			}
			valBytes, rerr := io.ReadAll(io.LimitReader(part, maxMultipartModelFieldBytes+1))
			_ = part.Close()
			if rerr != nil {
				if lr.N == 0 {
					meta.multipartTruncated = true
					break
				}
				spool.cleanup()
				meta.errStatus = http.StatusBadRequest
				meta.errMsg = "failed reading multipart model field"
				return r.Body
			}
			if len(valBytes) > maxMultipartModelFieldBytes {
				spool.cleanup()
				meta.errStatus = http.StatusBadRequest
				meta.errMsg = "multipart model field exceeds maximum length"
				return r.Body
			}
			val := strings.TrimSpace(string(valBytes))
			if hasModel && val != foundModel {
				spool.cleanup()
				meta.errStatus = http.StatusBadRequest
				meta.errMsg = "conflicting duplicate model fields in multipart request"
				return r.Body
			}
			foundModel = val
			hasModel = true
			continue
		}
		if _, derr := io.Copy(io.Discard, part); derr != nil {
			_ = part.Close()
			if lr.N == 0 {
				meta.multipartTruncated = true
				break
			}
			spool.cleanup()
			if os.IsTimeout(derr) {
				meta.errStatus = http.StatusRequestTimeout
				meta.errMsg = "timeout reading multipart request body"
			} else {
				meta.errStatus = http.StatusBadRequest
				meta.errMsg = "malformed multipart request body"
			}
			return r.Body
		}
		_ = part.Close()
	}

	meta.model = foundModel

	// Reconstruct the exact original byte stream for forwarding upstream.
	if spool.tmpFile != nil {
		if _, err := spool.tmpFile.Seek(0, io.SeekStart); err != nil {
			spool.cleanup()
			meta.errStatus = http.StatusInternalServerError
			meta.errType = "server_error"
			meta.errMsg = "failed rewinding multipart spool"
			return r.Body
		}
		c := &countingReadCloser{
			ReadCloser: &spoolFileReadCloser{
				r:    io.MultiReader(spool.tmpFile, r.Body),
				f:    spool.tmpFile,
				path: spool.tmpPath,
				orig: r.Body,
			},
		}
		meta.counter = c
		return c
	}

	// Still entirely in memory; if we reached EOF on the multipart stream, drain any
	// tiny trailing CRLF so <=2 MiB requests can also replay cleanly on failover.
	if sawEOF {
		var tail [256]byte
		n, terr := r.Body.Read(tail[:])
		if n > 0 {
			_, _ = spool.mem.Write(tail[:n])
		}
		if terr == io.EOF {
			_ = r.Body.Close()
			raw := append([]byte(nil), spool.mem.Bytes()...)
			meta.fixedSize = int64(len(raw))
			meta.replayBytes = raw
			return io.NopCloser(bytes.NewReader(raw))
		}
	}
	raw := append([]byte(nil), spool.mem.Bytes()...)
	c := &countingReadCloser{
		ReadCloser: &multiReadCloser{
			r: io.MultiReader(bytes.NewReader(raw), r.Body),
			c: r.Body,
		},
	}
	meta.counter = c
	return c
}

func inspectRequestBody(r *http.Request, cleanPath string, metered bool) (*inspectedReq, io.ReadCloser) {
	meta := &inspectedReq{}
	if r.Body == nil || !metered {
		if r.Body != nil {
			c := &countingReadCloser{ReadCloser: r.Body}
			meta.counter = c
			return meta, c
		}
		return meta, http.NoBody
	}

	rawCT := strings.TrimSpace(r.Header.Get("Content-Type"))
	var (
		mediaType string
		ctParams  map[string]string
		ctErr     error
	)
	if rawCT != "" {
		mediaType, ctParams, ctErr = mime.ParseMediaType(rawCT)
		if ctErr == nil {
			mediaType = strings.ToLower(strings.TrimSpace(mediaType))
		}
	}

	if ctErr == nil && mediaType == "multipart/form-data" {
		if isJSONMeteredPath(cleanPath) && cleanPath != "/v1/images/generations" && cleanPath != "/v1/videos/generations" && cleanPath != "/v1/audio/speech" {
			meta.errStatus = http.StatusUnsupportedMediaType
			meta.errMsg = "multipart/form-data is not supported on JSON endpoints"
			return meta, r.Body
		}
		return meta, inspectMultipartBody(r, ctParams["boundary"], meta)
	}

	isExplicitJSON := ctErr == nil && (mediaType == "application/json" || strings.HasSuffix(mediaType, "+json"))
	jsonEndpoint := isJSONMeteredPath(cleanPath)

	if isExplicitJSON || jsonEndpoint {
		if r.ContentLength > maxJSONInspectBytes {
			return inspectSpilledJSON(r, nil, meta)
		}

		buf, exceeded, err := readBoundedWithSlack(r.Body, r.ContentLength, maxJSONInspectBytes, len(streamOptionsPatch))
		if err != nil {
			if os.IsTimeout(err) {
				meta.errStatus = http.StatusRequestTimeout
				meta.errMsg = "timeout reading request body"
			} else {
				meta.errStatus = http.StatusBadRequest
				meta.errMsg = "failed reading request body"
			}
			c := &countingReadCloser{ReadCloser: &multiReadCloser{r: io.MultiReader(bytes.NewReader(buf), r.Body), c: r.Body}}
			meta.counter = c
			return meta, c
		}
		if !exceeded {
			_ = r.Body.Close()
			if startsWithJSONObject(buf) {
				scanned, ok := scanTopLevelJSONMeta(buf)
				if !ok || scanned.modelCount > 1 || scanned.invalidModel {
					meta.errStatus = 400
					meta.errMsg = "invalid JSON or ambiguous model"
				} else {
					meta.cacheKey = scanned.cacheKey
					meta.model = scanned.model
					meta.stream = scanned.stream
					meta.includeUsageOK = scanned.includeUsageTrue && scanned.streamOptionsCount == 1
					// Enforce stream_options.include_usage=true on OpenAI chat/completions SSE streams
					// (both when omitted and when explicitly disabled or malformed).
					if cleanPath == "/v1/chat/completions" && meta.stream {
						if patched, pok := ensureStreamOptionsIncludeUsage(buf, scanned); pok {
							if len(patched) != len(buf) || !bytes.Equal(patched, buf) {
								buf = patched
								r.ContentLength = int64(len(buf))
								r.Header.Del("Content-Length")
							}
							meta.includeUsageOK = true
						}
					}
				}
			} else if jsonEndpoint && !isExplicitJSON && rawCT != "" && mediaType != "text/plain" {
				meta.errStatus = http.StatusUnsupportedMediaType
				meta.errMsg = "Content-Type must be application/json"
			}
			meta.fixedSize = int64(len(buf))
			meta.replayBytes = buf
			return meta, io.NopCloser(bytes.NewReader(buf))
		}

		return inspectSpilledJSON(r, buf, meta)
	}

	c := &countingReadCloser{ReadCloser: r.Body}
	meta.counter = c
	return meta, c
}

type multiReadCloser struct {
	r io.Reader
	c io.Closer
}

func (m *multiReadCloser) Read(p []byte) (int, error) { return m.r.Read(p) }
func (m *multiReadCloser) Close() error               { return m.c.Close() }

const streamOptionsPatch = `,"stream_options":{"include_usage":true}}`

type meteringResponseWriter struct {
	http.ResponseWriter
	metered     bool
	category    string
	startTime   time.Time
	status      int
	wroteHeader bool
	respBytes   int64
	isSSE       bool
	isJSON      bool

	sseCarry    []byte
	sseOverflow bool
	jsonBuf     bytes.Buffer
	jsonCapped  bool
	dataScan    topLevelDataCounter

	jobID            string
	model            string
	servedModelHdr   string
	usageKnown       bool
	promptTokens     int64
	completionTokens int64
	cachedTokens     int64
	totalTokens      int64
	mediaCount       int
	clientAborted    bool
	errMsg           string
}

type topLevelDataCounter struct {
	inStr      bool
	esc        bool
	depth      int
	keyBuf     [8]byte
	keyLen     int
	keyOver    bool
	readingKey bool
	afterKey   bool
	wantColon  bool
	inDataArr  bool
	count      int
}

func (dc *topLevelDataCounter) feed(chunk []byte) {
	for _, c := range chunk {
		if dc.inStr {
			if dc.esc {
				dc.esc = false
				if dc.readingKey {
					dc.keyOver = true
				}
				continue
			}
			if c == '\\' {
				dc.esc = true
				continue
			}
			if c == '"' {
				dc.inStr = false
				if dc.readingKey {
					dc.readingKey = false
					dc.wantColon = !dc.keyOver && dc.keyLen == 4 && string(dc.keyBuf[:4]) == "data"
				}
				continue
			}
			if dc.readingKey && !dc.keyOver {
				if dc.keyLen < len(dc.keyBuf) {
					dc.keyBuf[dc.keyLen] = c
					dc.keyLen++
				} else {
					dc.keyOver = true
				}
			}
			continue
		}
		switch c {
		case ' ', '\t', '\r', '\n':
			continue
		case '"':
			dc.inStr = true
			if dc.depth == 1 && !dc.afterKey && !dc.inDataArr {
				dc.readingKey = true
				dc.keyLen = 0
				dc.keyOver = false
			}
			dc.wantColon = false
		case ':':
			if dc.depth == 1 {
				dc.afterKey = true
			}
		case ',':
			if dc.depth == 1 {
				dc.afterKey = false
				dc.wantColon = false
			}
		case '{':
			if dc.inDataArr && dc.depth == 2 {
				dc.count++
			}
			dc.depth++
			dc.wantColon = false
		case '}':
			if dc.depth > 0 {
				dc.depth--
			}
			if dc.depth == 1 {
				dc.afterKey = false
			}
			dc.wantColon = false
		case '[':
			if dc.depth == 1 && dc.afterKey && dc.wantColon {
				dc.inDataArr = true
			}
			dc.depth++
			dc.wantColon = false
		case ']':
			if dc.inDataArr && dc.depth == 2 {
				dc.inDataArr = false
			}
			if dc.depth > 0 {
				dc.depth--
			}
			dc.wantColon = false
		default:
			dc.wantColon = false
		}
	}
}

func newMeteringResponseWriter(w http.ResponseWriter, metered bool, category string) *meteringResponseWriter {
	return &meteringResponseWriter{
		ResponseWriter: w,
		metered:        metered,
		category:       category,
	}
}

func (m *meteringResponseWriter) Unwrap() http.ResponseWriter {
	return m.ResponseWriter
}

func (m *meteringResponseWriter) Flush() {
	if f, ok := m.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (m *meteringResponseWriter) WriteHeader(code int) {
	if !m.wroteHeader {
		m.status = code
		m.wroteHeader = true
		ct := strings.ToLower(m.Header().Get("Content-Type"))
		m.isSSE = strings.Contains(ct, "text/event-stream")
		m.isJSON = strings.Contains(ct, "application/json")
		if sm := strings.TrimSpace(m.Header().Get("X-G4-Served-Model")); sm != "" {
			m.servedModelHdr = sm
		}
		if mcStr := strings.TrimSpace(m.Header().Get("X-G4-Media-Count")); mcStr != "" {
			if mc, err := strconv.Atoi(mcStr); err == nil && mc > 0 {
				m.mediaCount = mc
			}
		}
		if !m.startTime.IsZero() {
			ttfb := time.Since(m.startTime).Milliseconds()
			if ttfb < 0 {
				ttfb = 0
			}
			m.Header().Set("X-G4-TTFB-Ms", strconv.FormatInt(ttfb, 10))
			m.Header().Add("Server-Timing", "ttfb;dur="+strconv.FormatInt(ttfb, 10))
		}
	}
	m.ResponseWriter.WriteHeader(code)
}

func (m *meteringResponseWriter) Write(p []byte) (int, error) {
	if !m.wroteHeader {
		m.WriteHeader(http.StatusOK)
	}
	n, err := m.ResponseWriter.Write(p)
	m.respBytes += int64(n)
	if err != nil {
		m.clientAborted = true
	}
	if !m.metered || n == 0 {
		return n, err
	}
	chunk := p[:n]
	if m.isSSE {
		m.feedSSE(chunk)
	} else if m.isJSON {
		if m.category == CatImage || m.category == CatVideo {
			m.dataScan.feed(chunk)
		}
		if !m.jsonCapped {
			remain := maxRespSniffBytes - m.jsonBuf.Len()
			if remain > 0 {
				if len(chunk) > remain {
					m.jsonBuf.Write(chunk[:remain])
					m.jsonCapped = true
				} else {
					m.jsonBuf.Write(chunk)
				}
			} else {
				m.jsonCapped = true
			}
		}
	}
	return n, err
}

func (m *meteringResponseWriter) feedSSE(chunk []byte) {
	for len(chunk) > 0 {
		idx := bytes.IndexByte(chunk, '\n')
		if m.sseOverflow {
			if idx < 0 {
				return
			}
			// Reached end of oversized line; discard everything up to '\n'.
			m.sseOverflow = false
			chunk = chunk[idx+1:]
			continue
		}
		if idx < 0 {
			if len(m.sseCarry)+len(chunk) > maxSSELineBytes {
				m.sseCarry = m.sseCarry[:0]
				m.sseOverflow = true
				return
			}
			m.sseCarry = append(m.sseCarry, chunk...)
			return
		}
		var line []byte
		if len(m.sseCarry) > 0 {
			if len(m.sseCarry)+idx <= maxSSELineBytes {
				m.sseCarry = append(m.sseCarry, chunk[:idx]...)
				line = m.sseCarry
			}
			m.sseCarry = m.sseCarry[:0]
		} else if idx <= maxSSELineBytes {
			line = chunk[:idx]
		}
		if len(line) > 0 {
			m.parseSSELine(line)
		}
		chunk = chunk[idx+1:]
	}
}

func (m *meteringResponseWriter) parseSSELine(raw []byte) {
	line := bytes.TrimSpace(raw)
	if !bytes.HasPrefix(line, sseDataPrefix) {
		return
	}
	payload := bytes.TrimSpace(line[len(sseDataPrefix):])
	if len(payload) == 0 || payload[0] != '{' || bytes.Equal(payload, sseDonePayload) {
		return
	}
	// Fast-path filter: once model is known, skip chunks that only repeat "model"
	// and only unmarshal chunks carrying usage or error metadata.
	hasUsage := bytes.Contains(payload, sseKeyUsage)
	hasError := !hasUsage && bytes.Contains(payload, sseKeyError)
	hasModel := !hasUsage && !hasError && m.model == "" && bytes.Contains(payload, sseKeyModel)
	if !hasUsage && !hasError && !hasModel {
		return
	}
	m.extractUsageFromJSON(payload)
}

func (m *meteringResponseWriter) finalize() {
	if !m.metered {
		return
	}
	if m.isSSE {
		if !m.sseOverflow && len(m.sseCarry) > 0 {
			m.parseSSELine(m.sseCarry)
		}
		m.sseCarry = nil
		m.sseOverflow = false
	}
	if m.isJSON && m.jsonBuf.Len() > 0 && !m.jsonCapped {
		m.extractUsageFromJSON(m.jsonBuf.Bytes())
	}
	if m.mediaCount == 0 && m.dataScan.count > 0 && (m.category == CatImage || m.category == CatVideo) {
		m.mediaCount = m.dataScan.count
	}
	if m.model == "" && m.servedModelHdr != "" {
		m.model = m.servedModelHdr
	}
}

type usageEnvelope struct {
	ID       string          `json:"id"`
	Model    string          `json:"model"`
	Usage    *rawUsage       `json:"usage"`
	Message  *nestedMessage  `json:"message"`
	Response *nestedResponse `json:"response"`
	Data     []any           `json:"data"`
	Error    *rawAPIError    `json:"error"`
}

type nestedMessage struct {
	Model string    `json:"model"`
	Usage *rawUsage `json:"usage"`
}

type nestedResponse struct {
	Model string    `json:"model"`
	Usage *rawUsage `json:"usage"`
}

type rawAPIError struct {
	Message string `json:"message"`
}

type rawUsage struct {
	PromptTokens         *int64 `json:"prompt_tokens"`
	CompletionTokens     *int64 `json:"completion_tokens"`
	TotalTokens          *int64 `json:"total_tokens"`
	InputTokens          *int64 `json:"input_tokens"`
	OutputTokens         *int64 `json:"output_tokens"`
	CacheReadInputTokens *int64 `json:"cache_read_input_tokens"`
	PromptTokensDetails  *struct {
		CachedTokens *int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	InputTokensDetails *struct {
		CachedTokens *int64 `json:"cached_tokens"`
	} `json:"input_tokens_details"`
}

func (m *meteringResponseWriter) extractUsageFromJSON(data []byte) {
	var env usageEnvelope
	if err := json.Unmarshal(data, &env); err != nil {
		return
	}
	if env.ID != "" && m.jobID == "" {
		m.jobID = strings.TrimSpace(env.ID)
	}
	if env.Model != "" && m.model == "" {
		m.model = strings.TrimSpace(env.Model)
	}
	if env.Message != nil {
		if env.Message.Model != "" && m.model == "" {
			m.model = strings.TrimSpace(env.Message.Model)
		}
		if env.Message.Usage != nil {
			m.applyRawUsage(env.Message.Usage)
		}
	}
	if env.Response != nil {
		if env.Response.Model != "" && m.model == "" {
			m.model = strings.TrimSpace(env.Response.Model)
		}
		if env.Response.Usage != nil {
			m.applyRawUsage(env.Response.Usage)
		}
	}
	if env.Usage != nil {
		m.applyRawUsage(env.Usage)
	}
	if m.category == CatImage && len(env.Data) > 0 {
		m.mediaCount = len(env.Data)
	}
	if env.Error != nil && env.Error.Message != "" && m.errMsg == "" {
		m.errMsg = strings.TrimSpace(env.Error.Message)
	}
}

func (m *meteringResponseWriter) applyRawUsage(u *rawUsage) {
	if u == nil {
		return
	}
	got := false
	if u.PromptTokens != nil {
		m.promptTokens = *u.PromptTokens
		got = true
	} else if u.InputTokens != nil {
		m.promptTokens = *u.InputTokens
		got = true
	}
	if u.CompletionTokens != nil {
		m.completionTokens = *u.CompletionTokens
		got = true
	} else if u.OutputTokens != nil {
		m.completionTokens = *u.OutputTokens
		got = true
	}
	if u.CacheReadInputTokens != nil {
		m.cachedTokens = *u.CacheReadInputTokens
	} else if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens != nil {
		m.cachedTokens = *u.PromptTokensDetails.CachedTokens
	} else if u.InputTokensDetails != nil && u.InputTokensDetails.CachedTokens != nil {
		m.cachedTokens = *u.InputTokensDetails.CachedTokens
	}
	if u.TotalTokens != nil {
		m.totalTokens = *u.TotalTokens
		got = true
	} else if got {
		m.totalTokens = m.promptTokens + m.completionTokens
	}
	if got {
		m.usageKnown = true
	}
}
