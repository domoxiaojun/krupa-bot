package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	hfTokenFilename = "hf.token"
	hfMetaFilename  = "hf-meta.json"
)

var hfTokenMu sync.Mutex

// HFMeta stores non-secret metadata for an authenticated HuggingFace token.
type HFMeta struct {
	Username     string `json:"username,omitempty"`
	FullName     string `json:"fullname,omitempty"`
	AccountType  string `json:"account_type,omitempty"`
	TokenPreview string `json:"token_preview,omitempty"`
	LTX25Access  string `json:"ltx25_access,omitempty"` // granted | gated | unknown
	UpdatedAt    string `json:"updated_at,omitempty"`
}

// MaskHFToken returns a safe preview such as "hf_ab••••yz" without exposing the secret body.
func MaskHFToken(token string) string {
	t := strings.TrimSpace(token)
	if len(t) <= 8 {
		return "••••"
	}
	return t[:5] + "••••" + t[len(t)-4:]
}

// ValidateHFTokenFormat performs basic structural sanity checks on a pasted token string.
func ValidateHFTokenFormat(raw string) (string, error) {
	t := strings.TrimSpace(raw)
	if t == "" {
		return "", fmt.Errorf("Token 不能为空")
	}
	if strings.ContainsAny(t, " \t\r\n") {
		return "", fmt.Errorf("Token 不能包含空格或换行，请只发送纯 Token 字符串")
	}
	if len(t) < 16 || len(t) > 512 {
		return "", fmt.Errorf("Token 长度异常，请确认复制了完整的 HuggingFace Access Token（通常以 hf_ 开头）")
	}
	return t, nil
}

// SaveHFToken atomically persists a HuggingFace token (mode 0600) and redacted metadata under rootDir.
func SaveHFToken(rootDir, token string, meta HFMeta) error {
	clean, err := ValidateHFTokenFormat(token)
	if err != nil {
		return err
	}
	if strings.TrimSpace(rootDir) == "" {
		return fmt.Errorf("无效的工作目录")
	}
	hfTokenMu.Lock()
	defer hfTokenMu.Unlock()

	if err := os.MkdirAll(rootDir, 0o700); err != nil {
		return err
	}
	tokPath := filepath.Join(rootDir, hfTokenFilename)
	tokTmp := tokPath + ".tmp"
	if err := os.WriteFile(tokTmp, []byte(clean+"\n"), 0o600); err != nil {
		return err
	}
	if err := os.Rename(tokTmp, tokPath); err != nil {
		_ = os.Remove(tokTmp)
		return err
	}

	meta.TokenPreview = MaskHFToken(clean)
	if meta.UpdatedAt == "" {
		meta.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	b, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	metaPath := filepath.Join(rootDir, hfMetaFilename)
	metaTmp := metaPath + ".tmp"
	if err := os.WriteFile(metaTmp, b, 0o600); err != nil {
		return err
	}
	if err := os.Rename(metaTmp, metaPath); err != nil {
		_ = os.Remove(metaTmp)
		return err
	}
	return nil
}

// ClearHFToken deletes the Bot-managed hf.token and hf-meta.json files from rootDir.
func ClearHFToken(rootDir string) error {
	if strings.TrimSpace(rootDir) == "" {
		return nil
	}
	hfTokenMu.Lock()
	defer hfTokenMu.Unlock()
	var firstErr error
	for _, name := range []string{hfTokenFilename, hfMetaFilename} {
		err := os.Remove(filepath.Join(rootDir, name))
		if err != nil && !os.IsNotExist(err) && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// ReadHFMeta loads non-secret metadata for the Bot-managed HF token if present.
func ReadHFMeta(rootDir string) HFMeta {
	if strings.TrimSpace(rootDir) == "" {
		return HFMeta{}
	}
	b, err := os.ReadFile(filepath.Join(rootDir, hfMetaFilename))
	if err != nil {
		return HFMeta{}
	}
	var m HFMeta
	if json.Unmarshal(b, &m) != nil {
		return HFMeta{}
	}
	return m
}

// ReadStoredHFToken reads only the Bot-managed hf.token file (shared across all instances via RootDir).
func ReadStoredHFToken(rootDir string) string {
	if strings.TrimSpace(rootDir) == "" {
		return ""
	}
	b, err := os.ReadFile(filepath.Join(rootDir, hfTokenFilename))
	if err != nil {
		return ""
	}
	tok := strings.TrimSpace(string(b))
	if strings.ContainsAny(tok, "\r\n") {
		tok = strings.TrimSpace(strings.Split(tok, "\n")[0])
	}
	return tok
}

// HFToken resolves the effective HuggingFace token and its source ("bot" | "workdir_env" | "env" | "").
// Priority: Bot-managed RootDir/hf.token > WORKDIR/.env HF_TOKEN > process env HF_TOKEN.
func (c *Config) HFToken() (string, string) {
	if c == nil {
		if v := strings.TrimSpace(os.Getenv("HF_TOKEN")); v != "" {
			return v, "env"
		}
		return "", ""
	}
	if tok := ReadStoredHFToken(c.RootDir()); tok != "" {
		return tok, "bot"
	}
	if v := strings.TrimSpace(c.DeploymentVars()["HF_TOKEN"]); v != "" {
		return v, "workdir_env"
	}
	if v := strings.TrimSpace(os.Getenv("HF_TOKEN")); v != "" {
		return v, "env"
	}
	return "", ""
}
