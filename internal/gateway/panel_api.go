package gateway

import (
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

// PanelHandler serves the embedded Web UI / TG Mini App under /panel/ and its JSON API under /panel/api/*.
type PanelHandler struct {
	store    *Store
	resolver InstanceResolver
	auth     *PanelAuth
	uiFS     fs.FS
}

// NewPanelHandler creates the panel HTTP handler.
func NewPanelHandler(store *Store, resolver InstanceResolver, auth *PanelAuth) *PanelHandler {
	sub, err := fs.Sub(embeddedUI, "ui")
	if err != nil {
		panic("embed ui fs: " + err.Error())
	}
	return &PanelHandler{
		store:    store,
		resolver: resolver,
		auth:     auth,
		uiFS:     sub,
	}
}

func setPanelSecurityHeaders(w http.ResponseWriter, isHTML bool) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "same-origin")
	if isHTML {
		w.Header().Set("Content-Security-Policy",
			"default-src 'self'; script-src 'self' https://telegram.org; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors https://web.telegram.org https://*.telegram.org 'self'")
	}
}

func writePanelJSON(w http.ResponseWriter, status int, v any) {
	setPanelSecurityHeaders(w, false)
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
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

	// Serve static embedded SPA assets.
	rel := strings.TrimPrefix(p, "/panel/")
	if rel == "" || rel == "index.html" {
		data, err := fs.ReadFile(h.uiFS, "index.html")
		if err != nil {
			http.Error(w, "panel index missing", http.StatusInternalServerError)
			return
		}
		setPanelSecurityHeaders(w, true)
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(data)
		return
	}

	// Any other static file in ui/
	data, err := fs.ReadFile(h.uiFS, rel)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	setPanelSecurityHeaders(w, false)
	switch {
	case strings.HasSuffix(rel, ".js"):
		w.Header().Set("Content-Type", "application/javascript; charset=utf-8")
	case strings.HasSuffix(rel, ".css"):
		w.Header().Set("Content-Type", "text/css; charset=utf-8")
	case strings.HasSuffix(rel, ".svg"):
		w.Header().Set("Content-Type", "image/svg+xml")
	}
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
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
	case sub == "keys" && r.Method == http.MethodGet:
		h.handleListKeys(w, r)
	case sub == "keys" && r.Method == http.MethodPost:
		h.handleCreateKey(w, r, claims)
	case strings.HasPrefix(sub, "keys/"):
		id := strings.TrimPrefix(sub, "keys/")
		if id == "" || strings.Contains(id, "/") {
			writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "not found"})
			return
		}
		switch r.Method {
		case http.MethodPatch:
			h.handleUpdateKey(w, r, claims, id)
		case http.MethodDelete:
			h.handleDeleteKey(w, r, claims, id)
		default:
			writePanelJSON(w, http.StatusMethodNotAllowed, map[string]any{"ok": false, "error": "method not allowed"})
		}
	case sub == "logs" && r.Method == http.MethodGet:
		h.handleLogs(w, r)
	default:
		writePanelJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "not found"})
	}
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
	var req struct {
		InitData string `json:"init_data"`
	}
	if err := decodeJSONBody(r, &req); err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "invalid request body"})
		return
	}
	user, err := h.auth.VerifyTGInitData(req.InitData)
	if err != nil {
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
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok":       true,
		"overview": stats,
	})
}

func (h *PanelHandler) handleInstances(w http.ResponseWriter, r *http.Request) {
	list := h.resolver.ListInstances()
	if list == nil {
		list = []InstanceTarget{}
	}
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok":        true,
		"instances": list,
	})
}

func (h *PanelHandler) handleListKeys(w http.ResponseWriter, r *http.Request) {
	keys := h.store.ListPublicKeys(time.Now().UTC())
	writePanelJSON(w, http.StatusOK, map[string]any{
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

func (h *PanelHandler) handleUpdateKey(w http.ResponseWriter, r *http.Request, claims *SessionClaims, id string) {
	var in UpdateKeyInput
	if err := decodeJSONBody(r, &in); err != nil {
		writePanelJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "请求格式无效: " + err.Error()})
		return
	}
	var requestedInstances []string
	if in.Instances != nil {
		requestedInstances = NormalizeKeyInstances(*in.Instances, "")
	} else if in.Instance != nil {
		requestedInstances = NormalizeKeyInstances(nil, *in.Instance)
	}
	if in.Instances != nil || in.Instance != nil {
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

func (h *PanelHandler) handleLogs(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	limit, _ := strconv.Atoi(q.Get("limit"))
	logs := h.store.QueryLogs(LogFilter{
		Limit:    limit,
		KeyID:    strings.TrimSpace(q.Get("key_id")),
		Instance: strings.TrimSpace(q.Get("instance")),
		Model:    strings.TrimSpace(q.Get("model")),
		Category: strings.TrimSpace(q.Get("category")),
		Status:   strings.TrimSpace(q.Get("status")),
	})
	writePanelJSON(w, http.StatusOK, map[string]any{
		"ok":   true,
		"logs": logs,
	})
}
