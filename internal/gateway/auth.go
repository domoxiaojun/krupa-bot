package gateway

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	sessionCookieName = "g4_panel_session"
	sessionTTL        = 7 * 24 * time.Hour
	tgInitDataMaxAge  = 15 * time.Minute
	revokedStateFile  = "session_revoked.json"
)

// PanelAuthConfig holds credentials used to authenticate Web UI and TG Mini App sessions.
type PanelAuthConfig struct {
	StoreDir      string
	TGBotToken    string
	AllowedUsers  map[int64]bool
	PanelAdminKey string // dedicated PANEL_ADMIN_KEY (takes precedence if set)
	BotAPIKey     string // fallback BOT_API_KEY when PANEL_ADMIN_KEY is empty
}

// SessionClaims represents a verified panel session.
type SessionClaims struct {
	JTI        string `json:"jti"`
	Actor      string `json:"actor"`
	Method     string `json:"method"` // "web" or "tg"
	TGUserID   int64  `json:"tg_user_id,omitempty"`
	TGUsername string `json:"tg_username,omitempty"`
	Exp        int64  `json:"exp"`
}

// PanelAuth verifies Web UI logins, TG Mini App initData, and signed session tokens.
type PanelAuth struct {
	cfg         PanelAuthConfig
	secret      []byte
	revokedFile string

	mu          sync.Mutex
	revoked     map[string]time.Time // jti -> exp
	usedTGHash  map[string]time.Time // sha256(expectedHash) -> exp
	nowOverride func() time.Time
	writeMu     sync.Mutex // serializes atomic writes to session_revoked.json outside mu
}

type revokedStatePayload struct {
	Version    int              `json:"version"`
	Revoked    map[string]int64 `json:"revoked,omitempty"`
	UsedTGHash map[string]int64 `json:"used_tg_hash,omitempty"`
}

// NewPanelAuth initializes PanelAuth and loads/creates the persistent HMAC session secret
// as well as any persisted session revocations / TG anti-replay hashes.
func NewPanelAuth(cfg PanelAuthConfig) (*PanelAuth, error) {
	secret, err := loadOrCreateSessionSecret(cfg.StoreDir)
	if err != nil {
		return nil, err
	}
	revFile := ""
	if dir := strings.TrimSpace(cfg.StoreDir); dir != "" {
		revFile = filepath.Join(dir, revokedStateFile)
	}
	a := &PanelAuth{
		cfg:         cfg,
		secret:      secret,
		revokedFile: revFile,
		revoked:     make(map[string]time.Time),
		usedTGHash:  make(map[string]time.Time),
	}
	a.loadRevokedState()
	return a, nil
}

func (a *PanelAuth) loadRevokedState() {
	if a.revokedFile == "" {
		return
	}
	raw, err := os.ReadFile(a.revokedFile)
	if err != nil {
		if !os.IsNotExist(err) {
			log.Printf("[panel] warn read %s: %v", revokedStateFile, err)
		}
		return
	}
	var payload revokedStatePayload
	if err := json.Unmarshal(raw, &payload); err != nil {
		log.Printf("[panel] warn parse %s: %v", revokedStateFile, err)
		return
	}
	now := a.now()
	nowUnix := now.Unix()
	pruned := false

	a.mu.Lock()
	for jti, expSec := range payload.Revoked {
		if jti == "" || expSec <= nowUnix {
			pruned = true
			continue
		}
		a.revoked[jti] = time.Unix(expSec, 0).UTC()
	}
	for h, expSec := range payload.UsedTGHash {
		if h == "" || expSec <= nowUnix {
			pruned = true
			continue
		}
		a.usedTGHash[h] = time.Unix(expSec, 0).UTC()
	}
	a.mu.Unlock()

	if pruned {
		a.persistRevokedState()
	}
}

func (a *PanelAuth) persistRevokedState() {
	if a.revokedFile == "" {
		return
	}
	a.writeMu.Lock()
	defer a.writeMu.Unlock()

	now := a.now()
	a.mu.Lock()
	for k, exp := range a.revoked {
		if !now.Before(exp) {
			delete(a.revoked, k)
		}
	}
	for k, exp := range a.usedTGHash {
		if !now.Before(exp) {
			delete(a.usedTGHash, k)
		}
	}
	payload := revokedStatePayload{
		Version:    1,
		Revoked:    make(map[string]int64, len(a.revoked)),
		UsedTGHash: make(map[string]int64, len(a.usedTGHash)),
	}
	for k, exp := range a.revoked {
		payload.Revoked[k] = exp.Unix()
	}
	for k, exp := range a.usedTGHash {
		payload.UsedTGHash[k] = exp.Unix()
	}
	a.mu.Unlock()

	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		log.Printf("[panel] warn marshal %s: %v", revokedStateFile, err)
		return
	}
	data = append(data, '\n')
	if err := atomicWriteFile(a.revokedFile, data, 0o600); err != nil {
		log.Printf("[panel] warn persist %s: %v", revokedStateFile, err)
	}
}

func loadOrCreateSessionSecret(dir string) ([]byte, error) {
	if strings.TrimSpace(dir) == "" {
		buf := make([]byte, 32)
		if _, err := rand.Read(buf); err != nil {
			return nil, err
		}
		return buf, nil
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	p := filepath.Join(dir, "session.secret")
	if raw, err := os.ReadFile(p); err == nil {
		trimmed := strings.TrimSpace(string(raw))
		if decoded, derr := hex.DecodeString(trimmed); derr == nil && len(decoded) >= 32 {
			return decoded, nil
		}
	}
	buf := make([]byte, 32)
	if _, err := rand.Read(buf); err != nil {
		return nil, err
	}
	if err := atomicWriteFile(p, []byte(hex.EncodeToString(buf)+"\n"), 0o600); err != nil {
		return nil, err
	}
	return buf, nil
}

func (a *PanelAuth) now() time.Time {
	if a.nowOverride != nil {
		return a.nowOverride()
	}
	return time.Now().UTC()
}

// EffectiveAdminKey returns PANEL_ADMIN_KEY if set, otherwise falls back to BOT_API_KEY.
func (a *PanelAuth) EffectiveAdminKey() string {
	if k := strings.TrimSpace(a.cfg.PanelAdminKey); k != "" {
		return k
	}
	return strings.TrimSpace(a.cfg.BotAPIKey)
}

// VerifyAdminKey checks a Web UI admin key in constant time.
func (a *PanelAuth) VerifyAdminKey(candidate string) (bool, bool) {
	expected := a.EffectiveAdminKey()
	if expected == "" {
		return false, false // not configured
	}
	c := strings.TrimSpace(candidate)
	if len(c) == 0 {
		return false, true
	}
	return subtle.ConstantTimeCompare([]byte(c), []byte(expected)) == 1, true
}

// TGUser holds the user object embedded inside Telegram WebApp initData.
type TGUser struct {
	ID        int64  `json:"id"`
	FirstName string `json:"first_name"`
	LastName  string `json:"last_name"`
	Username  string `json:"username"`
}

// VerifyTGInitData validates Telegram WebApp initData HMAC-SHA256, freshness, replay, and AllowedUsers.
func (a *PanelAuth) VerifyTGInitData(initData string) (*TGUser, error) {
	raw := strings.TrimSpace(initData)
	if raw == "" {
		return nil, errors.New("missing initData")
	}
	if strings.TrimSpace(a.cfg.TGBotToken) == "" {
		return nil, errors.New("TG_BOT_TOKEN not configured")
	}
	vals, err := url.ParseQuery(raw)
	if err != nil {
		return nil, errors.New("invalid initData query format")
	}
	gotHash := strings.ToLower(strings.TrimSpace(vals.Get("hash")))
	if len(gotHash) != 64 {
		return nil, errors.New("invalid initData hash")
	}

	keys := make([]string, 0, len(vals))
	for k := range vals {
		if k == "hash" {
			continue
		}
		keys = append(keys, k)
	}
	sort.Strings(keys)
	lines := make([]string, 0, len(keys))
	for _, k := range keys {
		lines = append(lines, k+"="+vals.Get(k))
	}
	dataCheckString := strings.Join(lines, "\n")

	// Telegram WebApp spec:
	// secret_key = HMAC_SHA256("WebAppData", bot_token)
	// expected   = hex(HMAC_SHA256(secret_key, data_check_string))
	skMac := hmac.New(sha256.New, []byte("WebAppData"))
	skMac.Write([]byte(a.cfg.TGBotToken))
	secretKey := skMac.Sum(nil)

	checkMac := hmac.New(sha256.New, secretKey)
	checkMac.Write([]byte(dataCheckString))
	expectedHash := hex.EncodeToString(checkMac.Sum(nil))

	if subtle.ConstantTimeCompare([]byte(gotHash), []byte(expectedHash)) != 1 {
		return nil, errors.New("initData signature mismatch")
	}

	authDateRaw := strings.TrimSpace(vals.Get("auth_date"))
	authDateSec, err := strconv.ParseInt(authDateRaw, 10, 64)
	if err != nil || authDateSec <= 0 {
		return nil, errors.New("invalid auth_date")
	}
	now := a.now()
	authTime := time.Unix(authDateSec, 0).UTC()
	age := now.Sub(authTime)
	if age < -time.Minute || age > tgInitDataMaxAge {
		return nil, errors.New("initData expired")
	}

	userRaw := strings.TrimSpace(vals.Get("user"))
	if userRaw == "" {
		return nil, errors.New("missing user in initData")
	}
	var user TGUser
	if err := json.Unmarshal([]byte(userRaw), &user); err != nil || user.ID <= 0 {
		return nil, errors.New("invalid user in initData")
	}
	if !a.cfg.AllowedUsers[user.ID] {
		return nil, fmt.Errorf("telegram user %d is not in TG_ALLOWED_USERS", user.ID)
	}

	// Anti-replay check keyed by the canonical HMAC digest (expectedHash) so
	// parameter reordering, hash case changes, or trailing '&' cannot bypass replay protection.
	digest := HashKey(expectedHash)
	a.mu.Lock()
	for k, exp := range a.usedTGHash {
		if now.After(exp) {
			delete(a.usedTGHash, k)
		}
	}
	if exp, seen := a.usedTGHash[digest]; seen && now.Before(exp) {
		a.mu.Unlock()
		return nil, errors.New("initData already consumed (replay rejected)")
	}
	a.usedTGHash[digest] = authTime.Add(tgInitDataMaxAge + time.Minute)
	a.mu.Unlock()
	a.persistRevokedState()

	return &user, nil
}

// IssueSession creates a signed session token for the authenticated user.
func (a *PanelAuth) IssueSession(actor, method string, tgUserID int64, tgUsername string) (string, SessionClaims, error) {
	jti, err := generateRandomHex(12)
	if err != nil {
		return "", SessionClaims{}, err
	}
	claims := SessionClaims{
		JTI:        jti,
		Actor:      actor,
		Method:     method,
		TGUserID:   tgUserID,
		TGUsername: tgUsername,
		Exp:        a.now().Add(sessionTTL).Unix(),
	}
	payload, err := json.Marshal(claims)
	if err != nil {
		return "", SessionClaims{}, err
	}
	encPayload := base64.RawURLEncoding.EncodeToString(payload)
	mac := hmac.New(sha256.New, a.secret)
	mac.Write([]byte(encPayload))
	sig := base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
	return encPayload + "." + sig, claims, nil
}

// VerifySession validates a signed session token and checks expiration and revocation.
func (a *PanelAuth) VerifySession(token string) (*SessionClaims, bool) {
	parts := strings.Split(strings.TrimSpace(token), ".")
	if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
		return nil, false
	}
	mac := hmac.New(sha256.New, a.secret)
	mac.Write([]byte(parts[0]))
	expectedSig := base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
	if subtle.ConstantTimeCompare([]byte(parts[1]), []byte(expectedSig)) != 1 {
		return nil, false
	}
	rawPayload, err := base64.RawURLEncoding.DecodeString(parts[0])
	if err != nil {
		return nil, false
	}
	var claims SessionClaims
	if err := json.Unmarshal(rawPayload, &claims); err != nil {
		return nil, false
	}
	now := a.now()
	if claims.Exp <= now.Unix() || claims.JTI == "" {
		return nil, false
	}
	a.mu.Lock()
	if exp, rev := a.revoked[claims.JTI]; rev {
		if now.After(exp) {
			delete(a.revoked, claims.JTI)
		} else {
			a.mu.Unlock()
			return nil, false
		}
	}
	a.mu.Unlock()
	return &claims, true
}

// RevokeSession invalidates a session token immediately.
func (a *PanelAuth) RevokeSession(claims *SessionClaims) {
	if claims == nil || claims.JTI == "" {
		return
	}
	now := a.now()
	a.mu.Lock()
	for k, exp := range a.revoked {
		if now.After(exp) {
			delete(a.revoked, k)
		}
	}
	a.revoked[claims.JTI] = time.Unix(claims.Exp, 0).UTC()
	a.mu.Unlock()
	a.persistRevokedState()
}

// AuthenticateRequest extracts and validates a session from X-Panel-Token or the HttpOnly cookie.
func (a *PanelAuth) AuthenticateRequest(r *http.Request) (*SessionClaims, bool) {
	if tok := strings.TrimSpace(r.Header.Get("X-Panel-Token")); tok != "" {
		if c, ok := a.VerifySession(tok); ok {
			return c, true
		}
	}
	if cookie, err := r.Cookie(sessionCookieName); err == nil && cookie.Value != "" {
		if c, ok := a.VerifySession(cookie.Value); ok {
			return c, true
		}
	}
	return nil, false
}

// SetSessionCookie writes the HttpOnly session cookie.
func SetSessionCookie(w http.ResponseWriter, r *http.Request, token string) {
	secure := r.TLS != nil || strings.EqualFold(strings.TrimSpace(r.Header.Get("X-Forwarded-Proto")), "https")
	http.SetCookie(w, &http.Cookie{
		Name:     sessionCookieName,
		Value:    token,
		Path:     "/panel",
		HttpOnly: true,
		Secure:   secure,
		SameSite: http.SameSiteLaxMode,
		MaxAge:   int(sessionTTL.Seconds()),
	})
}

// ClearSessionCookie clears the HttpOnly session cookie.
func ClearSessionCookie(w http.ResponseWriter, r *http.Request) {
	secure := r.TLS != nil || strings.EqualFold(strings.TrimSpace(r.Header.Get("X-Forwarded-Proto")), "https")
	http.SetCookie(w, &http.Cookie{
		Name:     sessionCookieName,
		Value:    "",
		Path:     "/panel",
		HttpOnly: true,
		Secure:   secure,
		SameSite: http.SameSiteLaxMode,
		MaxAge:   -1,
	})
}

// CheckCSRF enforces Origin/Host matching and a custom header on state-changing requests.
func CheckCSRF(r *http.Request) bool {
	if r.Method == http.MethodGet || r.Method == http.MethodHead || r.Method == http.MethodOptions {
		return true
	}
	if strings.TrimSpace(r.Header.Get("X-Panel-CSRF")) != "1" && strings.TrimSpace(r.Header.Get("X-Panel-Token")) == "" {
		return false
	}
	if origin := strings.TrimSpace(r.Header.Get("Origin")); origin != "" && origin != "null" {
		u, err := url.Parse(origin)
		if err != nil || !strings.EqualFold(u.Host, r.Host) {
			return false
		}
	}
	return true
}
