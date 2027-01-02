package gateway

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

type precompressedAsset struct {
	raw         []byte
	gz          []byte
	etag        string
	contentType string
	isHTML      bool
}

const defaultPanelLoginRPM = 10

// PanelHandler serves the embedded Web UI / TG Mini App under /panel/ and its JSON/SSE API under /panel/api/*.
type PanelHandler struct {
	store        *Store
	resolver     InstanceResolver
	auth         *PanelAuth
	proxy        *Proxy
	uiFS         fs.FS
	assets       map[string]precompressedAsset
	loginLimiter *KeyLimiter
	loginRPM     int
}

var gzipWriterPool = sync.Pool{
	New: func() any {
		w, _ := gzip.NewWriterLevel(io.Discard, gzip.DefaultCompression)
		return w
	},
}

// NewPanelHandler creates the panel HTTP handler with precompressed static assets and ETag support.
func NewPanelHandler(store *Store, resolver InstanceResolver, auth *PanelAuth) *PanelHandler {
	sub, err := fs.Sub(embeddedUI, "ui")
	if err != nil {
		panic("embed ui fs: " + err.Error())
	}
	h := &PanelHandler{
		store:        store,
		resolver:     resolver,
		auth:         auth,
		uiFS:         sub,
		assets:       make(map[string]precompressedAsset),
		loginLimiter: NewKeyLimiter(),
		loginRPM:     defaultPanelLoginRPM,
	}
	h.preloadAssets()
	return h
}

// SetProxy attaches the live gateway Proxy so the panel can expose router telemetry,
// fleet health, live model discovery, and the streaming playground.
func (h *PanelHandler) SetProxy(p *Proxy) {
	if h != nil {
		h.proxy = p
	}
}

func (h *PanelHandler) preloadAssets() {
	_ = fs.WalkDir(h.uiFS, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		raw, rerr := fs.ReadFile(h.uiFS, p)
		if rerr != nil {
			return nil
		}
		sum := sha256.Sum256(raw)
		etag := `"` + hex.EncodeToString(sum[:8]) + `"`

		var gzBuf bytes.Buffer
		if gw, gerr := gzip.NewWriterLevel(&gzBuf, gzip.BestCompression); gerr == nil {
			_, _ = gw.Write(raw)
			_ = gw.Close()
		}
		ct := "application/octet-stream"
		isHTML := false
		switch {
		case strings.HasSuffix(p, ".html"):
			ct = "text/html; charset=utf-8"
			isHTML = true
		case strings.HasSuffix(p, ".js"):
			ct = "application/javascript; charset=utf-8"
		case strings.HasSuffix(p, ".css"):
			ct = "text/css; charset=utf-8"
		case strings.HasSuffix(p, ".svg"):
			ct = "image/svg+xml"
		}
		h.assets[p] = precompressedAsset{
			raw:         raw,
			gz:          gzBuf.Bytes(),
			etag:        etag,
			contentType: ct,
			isHTML:      isHTML,
		}
		return nil
	})
}

func setPanelSecurityHeaders(w http.ResponseWriter, isHTML bool) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "same-origin")
	if isHTML {
		w.Header().Set("Content-Security-Policy",
			"default-src 'self'; script-src 'self' https://telegram.org; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors https://web.telegram.org https://*.telegram.org 'self'")
	}
}

func clientAcceptsGzip(r *http.Request) bool {
	if r == nil {
		return false
	}
	return strings.Contains(strings.ToLower(r.Header.Get("Accept-Encoding")), "gzip")
}

func writePanelJSON(w http.ResponseWriter, status int, v any) {
	writePanelJSONReq(w, nil, status, v)
}

func writePanelJSONReq(w http.ResponseWriter, r *http.Request, status int, v any) {
	setPanelSecurityHeaders(w, false)
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	raw, err := json.Marshal(v)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"ok":false,"error":"marshal error"}`))
		return
	}
	raw = append(raw, '\n')
	if len(raw) >= 512 && clientAcceptsGzip(r) {
		w.Header().Set("Content-Encoding", "gzip")
		w.Header().Add("Vary", "Accept-Encoding")
		w.WriteHeader(status)
		gw := gzipWriterPool.Get().(*gzip.Writer)
		gw.Reset(w)
		_, _ = gw.Write(raw)
		_ = gw.Close()
		gw.Reset(io.Discard)
		gzipWriterPool.Put(gw)
		return
	}
	w.WriteHeader(status)
	_, _ = w.Write(raw)
}

func decodeJSONBody(r *http.Request, dst any) error {
	defer r.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil {
		return err
	}
	if len(strings.TrimSpace(string(raw))) == 0 {
		return errors.New("empty request body")
	}
	return json.Unmarshal(raw, dst)
}

// ServeHTTP dispatches /panel and /panel/* requests.
func (h *PanelHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p := r.URL.Path
	if p == "/panel" {
		http.Redirect(w, r, "/panel/", http.StatusFound)
		return
	}
	if strings.HasPrefix(p, "/panel/api/") {
		h.serveAPI(w, r, strings.TrimPrefix(p, "/panel/api/"))
		return
	}

	rel := strings.TrimPrefix(p, "/panel/")
	if rel == "" {
		rel = "index.html"
	}
	asset, ok := h.assets[rel]
	if !ok {
		http.NotFound(w, r)
		return
	}
	setPanelSecurityHeaders(w, asset.isHTML)
	w.Header().Set("Content-Type", asset.contentType)
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("ETag", asset.etag)
	w.Header().Add("Vary", "Accept-Encoding")

	if inm := strings.TrimSpace(r.Header.Get("If-None-Match")); inm != "" && (inm == asset.etag || inm == "W/"+asset.etag) {
		w.WriteHeader(http.StatusNotModified)
		return
	}

	if len(asset.gz) > 0 && len(asset.gz) < len(asset.raw) && clientAcceptsGzip(r) {
		w.Header().Set("Content-Encoding", "gzip")
		w.Header().Set("Content-Length", strconv.Itoa(len(asset.gz)))
		w.WriteHeader(http.StatusOK)
		if r.Method != http.MethodHead {
			_, _ = w.Write(asset.gz)
		}
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(asset.raw)))
	w.WriteHeader(http.StatusOK)
	if r.Method != http.MethodHead {
		_, _ = w.Write(asset.raw)
	}
}

func (h *PanelHandler) serveAPI(w http.ResponseWriter, r *http.Request, sub string) {
	// Auth endpoints (public / CSRF-checked for POST).
	switch sub {
	case "auth/login":
		h.handleWebLogin(w, r)
		return
	case "auth/tg":
		h.handleTGLogin(w, r)
		return
	case "auth/logout":
		h.handleLogout(w, r)
		return
	case "auth/me":
		h.handleMe(w, r)
		return
	}

	// All remaining API routes require an authenticated session.
	claims, ok := h.auth.AuthenticateRequest(r)
	if !ok {
		writePanelJSON(w, http.StatusUnauthorized, map[string]any{"ok": false, "error": "unauthorized"})
		return
	}
	if !CheckCSRF(r) {
		writePanelJSON(w, http.StatusForbidden, map[string]any{"ok": false, "error": "csrf check failed"})
		return
	}

	switch {
	case sub == "overview" && r.Method == http.MethodGet:
		h.handleOverview(w, r)
	case sub == "instances" && r.Method == http.MethodGet:
		h.handleInstances(w, r)
	case sub == "fleet" && r.Method == http.MethodGet:
		h.handleFleet(w, r)
	case sub == "stream" && r.Method == http.MethodGet:
		h.handleStream(w, r)
	case sub == "audit" && r.Method == http.MethodGet:
		h.handleAudit(w, r)
	case sub == "models" && r.Method == http.MethodGet:
		h.handleModels(w, r)
	case sub == "playground/chat" && r.Method == http.MethodPost:
		h.handlePlaygroundChat(w, r, claims)
	case sub == "keys" && r.Method == http.MethodGet:
		h.handleListKeys(w, r)
	case sub == "keys" && r.Method == http.MethodPost:
		h.handleCreateKey(w, r, claims)
	case strings.HasPrefix(sub, "keys/"):
		rest := strings.TrimPrefix(sub, "keys/")
		if strings.HasSuffix(rest, "/rotate") {
			id := strings.TrimSuffix(rest, "/rotate")
			if id == "" || strings.Contains(id, "/") {
				writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "not found"})
				return
			}
			if r.Method != http.MethodPost {
				writePanelJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
				return
			}
			h.handleRotateKey(w, r, claims, id)
			return
		}
		if rest == "" || strings.Contains(rest, "/") {
			writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "not found"})
			return
		}
		switch r.Method {
		case http.MethodPatch:
			h.handleUpdateKey(w, r, claims, rest)
		case http.MethodDelete:
			h.handleDeleteKey(w, r, claims, rest)
		default:
			writePanelJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
		}
	case sub == "logs" && r.Method == http.MethodGet:
		h.handleLogs(w, r)
	case sub == "logs/export" && r.Method == http.MethodGet:
		h.handleLogsExport(w, r)
	default:
		writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "not found"})
	}
}

func panelClientIP(r *http.Request) string {
	host := strings.TrimSpace(r.RemoteAddr)
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	if ip := net.ParseIP(host); ip != nil && (ip.IsLoopback() || ip.IsPrivate()) {
		if xri := strings.TrimSpace(r.Header.Get("X-Real-IP")); xri != "" && net.ParseIP(xri) != nil {
			return xri
		}
		if xff := strings.TrimSpace(r.Header.Get("X-Forwarded-For")); xff != "" {
			parts := strings.Split(xff, ",")
			for i := len(parts) - 1; i >= 0; i-- {
				cand := strings.TrimSpace(parts[i])
				if net.ParseIP(cand) != nil {
					return cand
				}
			}
		}
	}
	if host == "" {
		return "unknown"
	}
	return host
}

func (h *PanelHandler) allowLoginAttempt(w http.ResponseWriter, r *http.Request, ip string) bool {
	if h.loginLimiter == nil || h.loginRPM <= 0 {
		return true
	}
	allowed, _, retryAfter := h.loginLimiter.AllowRPM("panel-login:"+ip, h.loginRPM, time.Now())
	if allowed {
		return true
	}
	w.Header().Set("Retry-After", strconv.Itoa(retryAfter))
	log.Printf("[panel] auth rate limit exceeded ip=%s path=%s retry_after=%ds", ip, r.URL.Path, retryAfter)
	if h.store != nil {
		h.store.RecordAudit("anon:"+ip, "login.rate_limited", r.URL.Path, fmt.Sprintf("retry_after=%ds", retryAfter))
	}
	writePanelJSON(w, http.StatusTooManyRequests, map[string]any{
		"ok":    false,
		"error": fmt.Sprintf("登录尝试过于频繁，请 %d 秒后重试", retryAfter),
	})
	return false
}

func (h *PanelHandler) handleWebLogin(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writePanelJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
		return
	}
	if !CheckCSRF(r) {
		writePanelJSON(w, http.StatusForbidden, map[string]any{"ok": false, "error": "csrf check failed"})
		return
	}
	ip := panelClientIP(r)
	if !h.allowLoginAttempt(w, r, ip) {
		return
	}
	var req struct {
		Key string `json:"key"`
	}
	if err := decodeJSONBody(r, &req); err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "invalid request body"})
		return
	}
	ok, configured := h.auth.VerifyAdminKey(req.Key)
	if !configured {
		writePanelJSON(w, http.StatusServiceUnavailable, map[string]any{"ok": false, "error": "未配置 PANEL_ADMIN_KEY 或 BOT_API_KEY，请在服务端 .env 配置或从 Telegram Mini App 打开"})
		return
	}
	if !ok {
		log.Printf("[panel] web login failed ip=%s", ip)
		if h.store != nil {
			h.store.RecordAudit("anon:"+ip, "login.failed", "web", "invalid_admin_key")
		}
		writePanelJSON(w, http.StatusUnauthorized, map[string]any{"ok": false, "error": "管理密钥错误"})
		return
	}
	token, claims, err := h.auth.IssueSession("web:admin", "web", 0, "")
	if err != nil {
		writePanelJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": "failed to issue session"})
		return
	}
	SetSessionCookie(w, r, token)
	h.store.RecordAudit(claims.Actor, "login", "", "web")
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok":     true,
		"token":  token,
		"actor":  claims.Actor,
		"method": claims.Method,
	})
}

func (h *PanelHandler) handleTGLogin(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writePanelJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
		return
	}
	if !CheckCSRF(r) {
		writePanelJSON(w, http.StatusForbidden, map[string]any{"ok": false, "error": "csrf check failed"})
		return
	}
	ip := panelClientIP(r)
	if !h.allowLoginAttempt(w, r, ip) {
		return
	}
	var req struct {
		InitData string `json:"init_data"`
	}
	if err := decodeJSONBody(r, &req); err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "invalid request body"})
		return
	}
	user, err := h.auth.VerifyTGInitData(req.InitData)
	if err != nil {
		log.Printf("[panel] tg login failed ip=%s: %v", ip, err)
		if h.store != nil {
			h.store.RecordAudit("anon:"+ip, "login.failed", "tg_miniapp", err.Error())
		}
		writePanelJSON(w, http.StatusUnauthorized, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	actor := "tg:" + strconv.FormatInt(user.ID, 10)
	if user.Username != "" {
		actor += " (@" + user.Username + ")"
	}
	token, claims, err := h.auth.IssueSession(actor, "tg", user.ID, user.Username)
	if err != nil {
		writePanelJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": "failed to issue session"})
		return
	}
	SetSessionCookie(w, r, token)
	h.store.RecordAudit(claims.Actor, "login", "", "tg_miniapp")
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"token":   token,
		"actor":   claims.Actor,
		"method":  claims.Method,
		"tg_user": user,
	})
}

func (h *PanelHandler) handleLogout(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writePanelJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
		return
	}
	if !CheckCSRF(r) {
		writePanelJSON(w, http.StatusForbidden, map[string]any{"ok": false, "error": "csrf check failed"})
		return
	}
	if claims, ok := h.auth.AuthenticateRequest(r); ok {
		h.auth.RevokeSession(claims)
		h.store.RecordAudit(claims.Actor, "logout", "", "")
	}
	ClearSessionCookie(w, r)
	writePanelJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (h *PanelHandler) handleMe(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writePanelJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
		return
	}
	claims, ok := h.auth.AuthenticateRequest(r)
	if !ok {
		writePanelJSON(w, http.StatusOK, map[string]any{
			"ok":              true,
			"authenticated":   false,
			"web_login_ready": h.auth.EffectiveAdminKey() != "",
		})
		return
	}
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok":            true,
		"authenticated": true,
		"actor":         claims.Actor,
		"method":        claims.Method,
		"tg_user_id":    claims.TGUserID,
		"tg_username":   claims.TGUsername,
	})
}

func (h *PanelHandler) handleOverview(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	stats := h.store.QueryOverview(StatsFilter{
		Range:    q.Get("range"),
		Instance: strings.TrimSpace(q.Get("instance")),
		KeyID:    strings.TrimSpace(q.Get("key_id")),
		Model:    strings.TrimSpace(q.Get("model")),
		Category: strings.TrimSpace(q.Get("category")),
	})
	var inFlight int64
	if h.proxy != nil {
		inFlight = h.proxy.GlobalInFlight()
	}
	writePanelJSONReq(w, r, http.StatusOK, map[string]any{
		"ok":        true,
		"overview":  stats,
		"in_flight": inFlight,
	})
}

func (h *PanelHandler) resolveInstancesList() []InstanceTarget {
	var list []InstanceTarget
	if sr, ok := h.resolver.(StatusInstanceResolver); ok {
		list = sr.ListInstancesWithStatus()
	} else {
		list = h.resolver.ListInstances()
	}
	if list == nil {
		list = []InstanceTarget{}
	}
	return list
}

func (h *PanelHandler) handleInstances(w http.ResponseWriter, r *http.Request) {
	writePanelJSONReq(w, r, http.StatusOK, map[string]any{
		"ok":        true,
		"instances": h.resolveInstancesList(),
	})
}

func (h *PanelHandler) handleFleet(w http.ResponseWriter, r *http.Request) {
	instances := h.resolveInstancesList()
	var routerStats map[string]InstanceRouterStats
	var inFlight int64
	if h.proxy != nil {
		routerStats = h.proxy.RouterSnapshot()
		inFlight = h.proxy.GlobalInFlight()
	} else {
		routerStats = map[string]InstanceRouterStats{}
	}

	type fleetNode struct {
		InstanceTarget
		Reachable bool                `json:"reachable"`
		Router    InstanceRouterStats `json:"router"`
	}
	nodes := make([]fleetNode, 0, len(instances))
	for _, inst := range instances {
		rs, ok := routerStats[inst.Name]
		if !ok {
			rs = InstanceRouterStats{
				Instance:     inst.Name,
				CircuitState: "closed",
			}
		}
		reachable := inst.Online
		if h.proxy != nil && inst.UpstreamURL != "" {
			reachable = h.proxy.hostReachable(targetHost(inst))
		}
		nodes = append(nodes, fleetNode{
			InstanceTarget: inst,
			Reachable:      reachable,
			Router:         rs,
		})
	}
	writePanelJSONReq(w, r, http.StatusOK, map[string]any{
		"ok":        true,
		"in_flight": inFlight,
		"nodes":     nodes,
		"ts":        time.Now().UTC().Format(time.RFC3339),
	})
}

func (h *PanelHandler) handleStream(w http.ResponseWriter, r *http.Request) {
	// Lift write deadline so SSE live telemetry stream stays open indefinitely.
	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Time{})

	flusher, ok := w.(http.Flusher)
	if !ok {
		writePanelJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": "streaming unsupported"})
		return
	}

	setPanelSecurityHeaders(w, false)
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache, no-store")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	writeSSE := func(event string, payload any) bool {
		b, err := json.Marshal(payload)
		if err != nil {
			return true
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b); err != nil {
			return false
		}
		flusher.Flush()
		return true
	}

	inFlight := int64(0)
	if h.proxy != nil {
		inFlight = h.proxy.GlobalInFlight()
	}
	if !writeSSE("hello", map[string]any{
		"ts":        time.Now().UTC().Format(time.RFC3339),
		"in_flight": inFlight,
	}) {
		return
	}

	subID, ch := h.store.SubscribeEvents(64)
	defer h.store.UnsubscribeEvents(subID)

	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()

	ctx := r.Context()
	for {
		select {
		case <-ctx.Done():
			return
		case ev := <-ch:
			if !writeSSE("usage", ev) {
				return
			}
		case <-ticker.C:
			curFlight := int64(0)
			if h.proxy != nil {
				curFlight = h.proxy.GlobalInFlight()
			}
			if !writeSSE("heartbeat", map[string]any{
				"ts":        time.Now().UTC().Format(time.RFC3339),
				"in_flight": curFlight,
			}) {
				return
			}
		}
	}
}

func (h *PanelHandler) handleAudit(w http.ResponseWriter, r *http.Request) {
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	events := h.store.QueryAudit(limit)
	if events == nil {
		events = []AuditEvent{}
	}
	writePanelJSONReq(w, r, http.StatusOK, map[string]any{
		"ok":    true,
		"audit": events,
	})
}

func (h *PanelHandler) handleModels(w http.ResponseWriter, r *http.Request) {
	if h.proxy == nil {
		writePanelJSON(w, 503, map[string]any{"error": "网关未启动"})
		return
	}
	t0 := time.Now()
	hint := strings.TrimSpace(r.URL.Query().Get("instance"))
	targets := h.resolver.ListInstances()
	if hint != "" {
		t, ok := h.resolver.ResolveInstance(hint)
		if !ok {
			writePanelJSON(w, 404, map[string]any{"error": "没有此实例"})
			return
		}
		targets = []InstanceTarget{t}
	} else {
		hint = "全部实例"
	}
	rows, online, _, _ := h.proxy.directory(r.Context(), targets, nil, "")
	if !online {
		writePanelJSON(w, 503, map[string]any{"error": "没有可用实例"})
		return
	}
	writePanelJSONReq(w, r, 200, map[string]any{"ok": true, "instance": hint, "latency_ms": time.Since(t0).Milliseconds(), "data": rows})
}

func (h *PanelHandler) handlePlaygroundChat(w http.ResponseWriter, r *http.Request, claims *SessionClaims) {
	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Time{})

	var reqBody struct {
		Instance    string   `json:"instance"`
		Model       string   `json:"model"`
		System      string   `json:"system"`
		Prompt      string   `json:"prompt"`
		MaxTokens   int      `json:"max_tokens"`
		Temperature *float64 `json:"temperature"`
	}
	if err := decodeJSONBody(r, &reqBody); err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "请求格式无效: " + err.Error()})
		return
	}
	reqBody.Prompt = strings.TrimSpace(reqBody.Prompt)
	if reqBody.Prompt == "" {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "请输入测试提示词"})
		return
	}
	if h.proxy == nil {
		writePanelJSON(w, 503, map[string]any{"error": "网关未启动"})
		return
	}
	model := strings.TrimSpace(reqBody.Model)
	if model == "" {
		model = "auto"
	}
	maxTokens := reqBody.MaxTokens
	if maxTokens <= 0 || maxTokens > 4096 {
		maxTokens = 512
	}
	messages := make([]map[string]string, 0, 2)
	if sys := strings.TrimSpace(reqBody.System); sys != "" {
		messages = append(messages, map[string]string{"role": "system", "content": sys})
	}
	messages = append(messages, map[string]string{"role": "user", "content": reqBody.Prompt})
	upstreamPayload := map[string]any{
		"model":          model,
		"messages":       messages,
		"max_tokens":     maxTokens,
		"stream":         true,
		"stream_options": map[string]bool{"include_usage": true},
	}
	if reqBody.Temperature != nil {
		upstreamPayload["temperature"] = *reqBody.Temperature
	}
	encoded, err := json.Marshal(upstreamPayload)
	if err != nil {
		writePanelJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	const path = "/v1/chat/completions"
	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, path, bytes.NewReader(encoded))
	if err != nil {
		writePanelJSON(w, 500, map[string]any{"error": "创建请求失败"})
		return
	}
	upReq.Host = r.Host
	upReq.Header.Set("Content-Type", "application/json")
	upReq.Header.Set("Accept", "text/event-stream")
	upReq.Header.Set("X-G4-Instance", strings.TrimSpace(reqBody.Instance))
	actor := "panel"
	if claims != nil && claims.Actor != "" {
		actor = claims.Actor
	}
	setPanelSecurityHeaders(w, false)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Accel-Buffering", "no")
	h.proxy.serveAuthorized(w, upReq, h.resolver.ListInstances(), nil, "panel:playground", "在线测速台", path, classifyRoute(http.MethodPost, path), actor)
}

func (h *PanelHandler) handleListKeys(w http.ResponseWriter, r *http.Request) {
	keys := h.store.ListPublicKeys(time.Now().UTC())
	writePanelJSONReq(w, r, http.StatusOK, map[string]any{
		"ok":   true,
		"keys": keys,
	})
}

func (h *PanelHandler) handleCreateKey(w http.ResponseWriter, r *http.Request, claims *SessionClaims) {
	var in CreateKeyInput
	if err := decodeJSONBody(r, &in); err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "请求格式无效: " + err.Error()})
		return
	}
	in.Instances = NormalizeKeyInstances(in.Instances, in.Instance)
	in.Instance = ""
	for _, inst := range in.Instances {
		if _, ok := h.resolver.ResolveInstance(inst); !ok {
			writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "未知实例: " + inst})
			return
		}
	}
	k, plaintext, err := h.store.CreateKey(in)
	if err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	instLabel := strings.Join(k.Instances, ",")
	if instLabel == "" {
		instLabel = "all"
	}
	h.store.RecordAudit(claims.Actor, "key.create", k.ID, "name="+k.Name+" instances="+instLabel)
	outInstances := k.Instances
	if outInstances == nil {
		outInstances = []string{}
	}
	writePanelJSON(w, http.StatusCreated, map[string]any{
		"ok":        true,
		"key":       plaintext, // one-time plaintext secret
		"id":        k.ID,
		"prefix":    k.Prefix,
		"name":      k.Name,
		"instances": outInstances,
	})
}

func (h *PanelHandler) handleRotateKey(w http.ResponseWriter, r *http.Request, claims *SessionClaims, id string) {
	k, plaintext, err := h.store.RotateKey(id)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "Key 不存在"})
			return
		}
		writePanelJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	h.store.RecordAudit(claims.Actor, "key.rotate", k.ID, "name="+k.Name+" prefix="+k.Prefix)
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok":     true,
		"id":     k.ID,
		"name":   k.Name,
		"prefix": k.Prefix,
		"key":    plaintext,
	})
}

func (h *PanelHandler) handleUpdateKey(w http.ResponseWriter, r *http.Request, claims *SessionClaims, id string) {
	var in UpdateKeyInput
	if err := decodeJSONBody(r, &in); err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "请求格式无效: " + err.Error()})
		return
	}
	if requestedInstances, ok := normalizeUpdateKeyInstances(in.Instances, in.Instance); ok {
		for _, inst := range requestedInstances {
			if _, ok := h.resolver.ResolveInstance(inst); !ok {
				writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "未知实例: " + inst})
				return
			}
		}
		in.Instances = &requestedInstances
		in.Instance = nil
	}
	k, err := h.store.UpdateKey(id, in)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "Key 不存在"})
			return
		}
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	h.store.RecordAudit(claims.Actor, "key.update", k.ID, "name="+k.Name+" enabled="+strconv.FormatBool(k.Enabled))
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok": true,
		"id": k.ID,
	})
}

func (h *PanelHandler) handleDeleteKey(w http.ResponseWriter, r *http.Request, claims *SessionClaims, id string) {
	if err := h.store.DeleteKey(id); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "Key 不存在"})
			return
		}
		writePanelJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	h.store.RecordAudit(claims.Actor, "key.delete", id, "")
	writePanelJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (h *PanelHandler) parseLogFilter(r *http.Request, defaultLimit int) LogFilter {
	q := r.URL.Query()
	limit, _ := strconv.Atoi(q.Get("limit"))
	if limit <= 0 {
		limit = defaultLimit
	}
	return LogFilter{
		Limit:    limit,
		KeyID:    strings.TrimSpace(q.Get("key_id")),
		Instance: strings.TrimSpace(q.Get("instance")),
		Model:    strings.TrimSpace(q.Get("model")),
		Category: strings.TrimSpace(q.Get("category")),
		Status:   strings.TrimSpace(q.Get("status")),
	}
}

func (h *PanelHandler) handleLogs(w http.ResponseWriter, r *http.Request) {
	logs := h.store.QueryLogs(h.parseLogFilter(r, 150))
	writePanelJSONReq(w, r, http.StatusOK, map[string]any{
		"ok":   true,
		"logs": logs,
	})
}

// sanitizeCSVCell neutralizes CSV/Excel formula injection on text cells whose
// first non-leading-whitespace character is one of '=', '+', '-', '@', '\t', '\r'.
func sanitizeCSVCell(s string) string {
	if s == "" {
		return ""
	}
	trimmedSpaces := strings.TrimLeft(s, " ")
	if trimmedSpaces != "" {
		switch trimmedSpaces[0] {
		case '=', '+', '-', '@', '\t', '\r':
			return "'" + s
		}
	}
	trimmedAll := strings.TrimLeft(s, " \t\r\n")
	if trimmedAll != "" {
		switch trimmedAll[0] {
		case '=', '+', '-', '@':
			return "'" + s
		}
	}
	return s
}

func (h *PanelHandler) handleLogsExport(w http.ResponseWriter, r *http.Request) {
	format := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("format")))
	if format == "" {
		format = "csv"
	}
	logs := h.store.QueryLogs(h.parseLogFilter(r, 500))
	stamp := time.Now().UTC().Format("20060102-150405")
	setPanelSecurityHeaders(w, false)
	w.Header().Set("Cache-Control", "no-store")

	if format == "json" {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="g4-usage-%s.json"`, stamp))
		w.WriteHeader(http.StatusOK)
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		_ = enc.Encode(logs)
		return
	}

	w.Header().Set("Content-Type", "text/csv; charset=utf-8")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="g4-usage-%s.csv"`, stamp))
	w.WriteHeader(http.StatusOK)
	// UTF-8 BOM for clean Excel rendering of Chinese labels.
	_, _ = w.Write([]byte{0xEF, 0xBB, 0xBF})
	cw := csv.NewWriter(w)
	_ = cw.Write([]string{
		"timestamp", "key_id", "key_name", "instance", "category", "model",
		"method", "path", "status", "duration_ms", "prompt_tokens",
		"completion_tokens", "cached_tokens", "total_tokens", "media_count",
		"req_bytes", "resp_bytes", "stream", "error", "requested_model", "resolved_model", "model_preset", "route_mode", "affinity_hit", "failed_over",
	})
	for _, ev := range logs {
		_ = cw.Write([]string{
			ev.Timestamp.Format(time.RFC3339),
			sanitizeCSVCell(ev.KeyID),
			sanitizeCSVCell(ev.KeyName),
			sanitizeCSVCell(ev.Instance),
			sanitizeCSVCell(ev.Category),
			sanitizeCSVCell(ev.Model),
			sanitizeCSVCell(ev.Method),
			sanitizeCSVCell(ev.Path),
			strconv.Itoa(ev.StatusCode),
			strconv.FormatInt(ev.DurationMs, 10),
			strconv.FormatInt(ev.PromptTokens, 10),
			strconv.FormatInt(ev.CompletionTokens, 10),
			strconv.FormatInt(ev.CachedTokens, 10),
			strconv.FormatInt(ev.TotalTokens, 10),
			strconv.Itoa(ev.MediaCount),
			strconv.FormatInt(ev.ReqBytes, 10),
			strconv.FormatInt(ev.RespBytes, 10),
			strconv.FormatBool(ev.Stream),
			sanitizeCSVCell(ev.Error), sanitizeCSVCell(ev.RequestedModel), sanitizeCSVCell(ev.ResolvedModel), sanitizeCSVCell(ev.ModelPreset), sanitizeCSVCell(ev.RouteMode), strconv.FormatBool(ev.AffinityHit), strconv.FormatBool(ev.FailedOver),
		})
	}
	cw.Flush()
}
