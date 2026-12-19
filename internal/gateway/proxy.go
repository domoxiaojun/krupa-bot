package gateway

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"path"
	"regexp"
	"strings"
	"time"
)

const (
	maxJSONInspectBytes   = 2 << 20 // 2 MiB for JSON model/stream inspection
	maxRespSniffBytes     = 1 << 20 // 1 MiB for non-SSE JSON response usage sniffing
	maxSSELineBytes       = 256 << 10
	maxMultipartPeekBytes = 64 << 10
)

// InstanceTarget describes an upstream Colab instance reachable from g4bot.
type InstanceTarget struct {
	Name        string `json:"name"`
	Account     string `json:"account"`
	Route       string `json:"route"`
	UpstreamURL string `json:"upstream_url"`
	BasaltKey   string `json:"-"`
	Online      bool   `json:"online"`
}

// InstanceResolver resolves fleet instances and master BASALT_KEY bindings.
type InstanceResolver interface {
	ResolveInstance(name string) (InstanceTarget, bool)
	MatchMasterKey(token string) (InstanceTarget, bool)
	DefaultInstance() (InstanceTarget, bool)
	ListInstances() []InstanceTarget
}

// Proxy handles /v1/* authentication, multi-instance routing, and usage metering.
type Proxy struct {
	store     *Store
	resolver  InstanceResolver
	transport *http.Transport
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
		MaxIdleConns:          64,
		MaxIdleConnsPerHost:   32,
		IdleConnTimeout:       90 * time.Second,
		ExpectContinueTimeout: 2 * time.Second,
		ResponseHeaderTimeout: 0, // long image/video generation can take minutes
	}
	return &Proxy{
		store:     store,
		resolver:  resolver,
		transport: tr,
	}
}

type routeInfo struct {
	category string
	metered  bool
	public   bool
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

	// Non-billable metadata / polling endpoints (still authenticated).
	if m == http.MethodGet || m == http.MethodHead {
		if p == "/v1/models" || strings.HasPrefix(p, "/v1/models/") ||
			p == "/v1/loras" || p == "/v1/audio/voices" ||
			p == "/v1/videos/generations" || strings.HasPrefix(p, "/v1/videos/generations/") {
			return routeInfo{category: CatOther, metered: false}
		}
	}
	if m == http.MethodDelete && strings.HasPrefix(p, "/v1/videos/generations/") {
		return routeInfo{category: CatOther, metered: false}
	}
	if m == http.MethodPost && strings.HasPrefix(p, "/v1/videos/generations/") && strings.HasSuffix(p, "/cancel") {
		return routeInfo{category: CatOther, metered: false}
	}

	if m == http.MethodPost {
		switch p {
		case "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses":
			return routeInfo{category: CatChat, metered: true}
		case "/v1/embeddings", "/v1/rerank", "/v1/reranking":
			return routeInfo{category: CatRAG, metered: true}
		case "/v1/images/generations", "/v1/images/edits":
			return routeInfo{category: CatImage, metered: true}
		case "/v1/videos/generations":
			return routeInfo{category: CatVideo, metered: true}
		case "/v1/audio/speech", "/v1/audio/transcriptions", "/v1/audio/translations":
			return routeInfo{category: CatAudio, metered: true}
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

func upstreamReachable(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return false
	}
	conn, err := net.DialTimeout("tcp", u.Host, 250*time.Millisecond)
	if err != nil {
		return false
	}
	_ = conn.Close()
	return true
}

func pickReachableTarget(candidates []InstanceTarget) InstanceTarget {
	if len(candidates) == 0 {
		return InstanceTarget{}
	}
	if len(candidates) == 1 {
		return candidates[0]
	}
	for _, t := range candidates {
		if upstreamReachable(t.UpstreamURL) {
			return t
		}
	}
	return candidates[0]
}

// ServeHTTP handles all /v1/* traffic.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// Lift per-request read/write deadlines only on the proxy route so long SSE streams
	// and media generations are never terminated by the HTTP server's default 15s/60s timeouts.
	rc := http.NewResponseController(w)
	_ = rc.SetReadDeadline(time.Time{})
	_ = rc.SetWriteDeadline(time.Time{})

	if isForbiddenSysPath(r) {
		writeJSONError(w, http.StatusForbidden, "permission_error", "access to /v1/sys/* is forbidden via gateway")
		return
	}

	cleanPath := path.Clean("/" + r.URL.Path)
	route := classifyRoute(r.Method, cleanPath)

	// Unauthenticated health probe.
	if route.public {
		target, ok := p.resolver.DefaultInstance()
		if !ok || target.UpstreamURL == "" {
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

	hint := strings.TrimSpace(r.Header.Get("X-G4-Instance"))
	var target InstanceTarget
	if hint != "" {
		found := false
		for _, t := range candidates {
			if strings.EqualFold(t.Name, hint) {
				target = t
				found = true
				break
			}
		}
		if !found {
			writeJSONError(w, http.StatusForbidden, "permission_error", fmt.Sprintf("API key is not allowed to use instance %q", hint))
			return
		}
	} else {
		target = pickReachableTarget(candidates)
	}
	if target.Name == "" {
		writeJSONError(w, http.StatusBadGateway, "upstream_error", "no reachable instance found")
		return
	}
	if vKey == nil {
		keyID = "master:" + target.Name
		keyName = "主密钥 (" + target.Name + ")"
	}

	if target.UpstreamURL == "" {
		writeJSONError(w, http.StatusBadGateway, "upstream_error", fmt.Sprintf("instance %q has no upstream URL", target.Name))
		return
	}

	// Enforce capability whitelist on virtual keys.
	if vKey != nil && route.metered && !MatchesCapability(vKey, route.category) {
		writeJSONError(w, http.StatusForbidden, "permission_error", fmt.Sprintf("API key is not allowed to access %s endpoints", route.category))
		return
	}

	// Inspect request body (model, stream, auto-inject stream_options.include_usage on chat/completions).
	reqMeta, reqBody := inspectRequestBody(r, cleanPath, route.metered)
	r.Body = reqBody

	// Enforce model whitelist on virtual keys for metered calls.
	if vKey != nil && route.metered && !MatchesModel(vKey, reqMeta.model) {
		writeJSONError(w, http.StatusForbidden, "permission_error", fmt.Sprintf("API key is not allowed to use model %q", reqMeta.model))
		return
	}

	upstreamURL, err := url.Parse(target.UpstreamURL)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "upstream_error", "invalid upstream URL")
		return
	}

	start := time.Now()
	mw := newMeteringResponseWriter(w, route.metered, route.category)

	rp := &httputil.ReverseProxy{
		Transport:     p.transport,
		FlushInterval: -1,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(upstreamURL)
			pr.Out.Host = "127.0.0.1"
			// Strip all client credentials so virtual keys never leak upstream.
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
			pr.Out.Header.Del("X-Comfy-Key")
			pr.Out.Header.Del("X-G4-Instance")
			pr.Out.Header.Del("Cookie")
			if target.BasaltKey != "" {
				pr.Out.Header.Set("Authorization", "Bearer "+target.BasaltKey)
			}
			if pr.In.Host != "" {
				pr.Out.Header.Set("X-Forwarded-Host", pr.In.Host)
			}
		},
		ErrorHandler: func(rw http.ResponseWriter, req *http.Request, proxyErr error) {
			if errors.Is(proxyErr, context.Canceled) {
				mw.clientAborted = true
				mw.errMsg = "client disconnected"
				return
			}
			log.Printf("[gateway] upstream error instance=%s path=%s: %v", target.Name, cleanPath, proxyErr)
			mw.errMsg = proxyErr.Error()
			writeJSONError(rw, http.StatusBadGateway, "upstream_error", "upstream instance unavailable")
		},
	}

	rp.ServeHTTP(mw, r)
	mw.finalize()

	if !route.metered {
		return
	}

	model := mw.model
	if model == "" {
		model = reqMeta.model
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

	p.store.RecordUsage(UsageEvent{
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
	upstreamURL, err := url.Parse(target.UpstreamURL)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "upstream_error", "invalid upstream URL")
		return
	}
	rp := &httputil.ReverseProxy{
		Transport:     p.transport,
		FlushInterval: -1,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(upstreamURL)
			pr.Out.Host = "127.0.0.1"
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
			pr.Out.Header.Del("Cookie")
		},
		ErrorHandler: func(rw http.ResponseWriter, _ *http.Request, _ error) {
			writeJSONError(rw, http.StatusBadGateway, "upstream_error", "upstream instance unavailable")
		},
	}
	rp.ServeHTTP(w, r)
}

type inspectedReq struct {
	model     string
	stream    bool
	counter   *countingReadCloser
	fixedSize int64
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

var multipartModelRe = regexp.MustCompile(`(?i)name="model"[^\r\n]*\r?\n\r?\n([^\r\n]{1,120})`)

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

	ct := strings.ToLower(r.Header.Get("Content-Type"))
	if strings.Contains(ct, "application/json") && (r.ContentLength < 0 || r.ContentLength <= maxJSONInspectBytes) {
		limited := io.LimitReader(r.Body, maxJSONInspectBytes+1)
		buf, err := io.ReadAll(limited)
		if err == nil && len(buf) <= maxJSONInspectBytes {
			_ = r.Body.Close()
			var obj map[string]any
			if json.Unmarshal(buf, &obj) == nil && obj != nil {
				if m, ok := obj["model"].(string); ok {
					meta.model = strings.TrimSpace(m)
				}
				if st, ok := obj["stream"].(bool); ok {
					meta.stream = st
				}
				// Auto-request usage chunk on OpenAI chat/completions SSE streams if client omitted stream_options.
				if cleanPath == "/v1/chat/completions" && meta.stream {
					if _, hasSO := obj["stream_options"]; !hasSO {
						obj["stream_options"] = map[string]any{"include_usage": true}
						if patched, perr := json.Marshal(obj); perr == nil {
							buf = patched
							r.ContentLength = int64(len(buf))
							r.Header.Del("Content-Length")
						}
					}
				}
			}
			meta.fixedSize = int64(len(buf))
			return meta, io.NopCloser(bytes.NewReader(buf))
		}
		// Exceeded 2 MiB: stitch already-read prefix back to streaming body.
		c := &countingReadCloser{ReadCloser: &multiReadCloser{r: io.MultiReader(bytes.NewReader(buf), r.Body), c: r.Body}}
		meta.counter = c
		return meta, c
	}

	if strings.Contains(ct, "multipart/form-data") {
		peekBuf := make([]byte, maxMultipartPeekBytes)
		n, _ := io.ReadFull(r.Body, peekBuf)
		peekBuf = peekBuf[:n]
		if m := multipartModelRe.FindSubmatch(peekBuf); len(m) == 2 {
			meta.model = strings.TrimSpace(string(m[1]))
		}
		c := &countingReadCloser{ReadCloser: &multiReadCloser{r: io.MultiReader(bytes.NewReader(peekBuf), r.Body), c: r.Body}}
		meta.counter = c
		return meta, c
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

type meteringResponseWriter struct {
	http.ResponseWriter
	metered     bool
	category    string
	status      int
	wroteHeader bool
	respBytes   int64
	isSSE       bool
	isJSON      bool

	sseCarry   []byte
	jsonBuf    bytes.Buffer
	jsonCapped bool

	model            string
	usageKnown       bool
	promptTokens     int64
	completionTokens int64
	cachedTokens     int64
	totalTokens      int64
	mediaCount       int
	clientAborted    bool
	errMsg           string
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
	} else if m.isJSON && !m.jsonCapped {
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
	return n, err
}

func (m *meteringResponseWriter) feedSSE(chunk []byte) {
	for len(chunk) > 0 {
		idx := bytes.IndexByte(chunk, '\n')
		if idx < 0 {
			if len(m.sseCarry)+len(chunk) <= maxSSELineBytes {
				m.sseCarry = append(m.sseCarry, chunk...)
			}
			return
		}
		var line []byte
		if len(m.sseCarry) > 0 {
			if len(m.sseCarry)+idx <= maxSSELineBytes {
				m.sseCarry = append(m.sseCarry, chunk[:idx]...)
				line = m.sseCarry
			}
			m.sseCarry = m.sseCarry[:0]
		} else {
			line = chunk[:idx]
		}
		m.parseSSELine(line)
		chunk = chunk[idx+1:]
	}
}

func (m *meteringResponseWriter) parseSSELine(raw []byte) {
	line := strings.TrimSpace(string(raw))
	if !strings.HasPrefix(line, "data:") {
		return
	}
	payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
	if payload == "" || payload == "[DONE]" || payload[0] != '{' {
		return
	}
	// Fast-path filter: only unmarshal chunks likely to contain usage or model/error metadata.
	if !strings.Contains(payload, `"usage"`) && !strings.Contains(payload, `"model"`) && !strings.Contains(payload, `"error"`) {
		return
	}
	m.extractUsageFromJSON([]byte(payload))
}

func (m *meteringResponseWriter) finalize() {
	if !m.metered {
		return
	}
	if m.isSSE && len(m.sseCarry) > 0 {
		m.parseSSELine(m.sseCarry)
		m.sseCarry = nil
	}
	if m.isJSON && m.jsonBuf.Len() > 0 && !m.jsonCapped {
		m.extractUsageFromJSON(m.jsonBuf.Bytes())
	}
}

type usageEnvelope struct {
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
