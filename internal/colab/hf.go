package colab

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/config"
)

const (
	defaultHFBaseURL = "https://huggingface.co"
	ltx25ProbePath   = "/Lightricks/LTX-2.5/resolve/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
)

var (
	hfBaseMu     sync.RWMutex
	hfBaseURL    = defaultHFBaseURL
	hfHTTPClient = &http.Client{
		Timeout: 15 * time.Second,
		Transport: &http.Transport{
			Proxy:                 http.ProxyFromEnvironment,
			MaxIdleConns:          8,
			MaxIdleConnsPerHost:   4,
			IdleConnTimeout:       90 * time.Second,
			TLSHandshakeTimeout:   8 * time.Second,
			ExpectContinueTimeout: 1 * time.Second,
		},
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
)

// SetHFAPIBaseForTest overrides the HuggingFace base URL (returns a restore func) for offline tests.
func SetHFAPIBaseForTest(base string) func() {
	hfBaseMu.Lock()
	prev := hfBaseURL
	hfBaseURL = strings.TrimRight(strings.TrimSpace(base), "/")
	if hfBaseURL == "" {
		hfBaseURL = defaultHFBaseURL
	}
	hfBaseMu.Unlock()
	return func() {
		hfBaseMu.Lock()
		hfBaseURL = prev
		hfBaseMu.Unlock()
	}
}

func currentHFBaseURL() string {
	hfBaseMu.RLock()
	defer hfBaseMu.RUnlock()
	return hfBaseURL
}

// HFVerifyResult summarizes live HuggingFace token identity & gated repo access checks.
type HFVerifyResult struct {
	Username     string
	FullName     string
	AccountType  string
	TokenPreview string
	LTX25Access  string // granted | gated | unknown
}

// VerifyHFToken checks token validity via /api/whoami-v2 and probes Lightricks/LTX-2.5 gated access.
func VerifyHFToken(ctx context.Context, rawToken string) (HFVerifyResult, error) {
	token, err := config.ValidateHFTokenFormat(rawToken)
	if err != nil {
		return HFVerifyResult{}, err
	}
	base := currentHFBaseURL()
	client := hfHTTPClient

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/api/whoami-v2", nil)
	if err != nil {
		return HFVerifyResult{}, err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("User-Agent", "colab-g4-tgbot/1.0")
	resp, err := client.Do(req)
	if err != nil {
		return HFVerifyResult{}, fmt.Errorf("连接 HuggingFace 失败: %s", RedactSecrets(err.Error(), token))
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	_ = resp.Body.Close()

	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return HFVerifyResult{}, fmt.Errorf("HuggingFace Token 无效或已失效 (HTTP %d)，请重新生成 Read Token", resp.StatusCode)
	}
	if resp.StatusCode != http.StatusOK {
		return HFVerifyResult{}, fmt.Errorf("HuggingFace 验证接口返回异常 (HTTP %d)", resp.StatusCode)
	}

	var whoami struct {
		Name     string `json:"name"`
		FullName string `json:"fullname"`
		Type     string `json:"type"`
	}
	if err := json.Unmarshal(body, &whoami); err != nil || strings.TrimSpace(whoami.Name) == "" {
		return HFVerifyResult{}, fmt.Errorf("HuggingFace 返回的身份信息格式异常")
	}

	ltxAccess, probeErr := probeHFLTX25Access(ctx, client, base, token)
	if probeErr != nil {
		return HFVerifyResult{}, probeErr
	}
	res := HFVerifyResult{
		Username:     strings.TrimSpace(whoami.Name),
		FullName:     strings.TrimSpace(whoami.FullName),
		AccountType:  strings.TrimSpace(whoami.Type),
		TokenPreview: config.MaskHFToken(token),
		LTX25Access:  ltxAccess,
	}
	return res, nil
}

func probeHFLTX25Access(ctx context.Context, client *http.Client, base, token string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodHead, base+ltx25ProbePath, nil)
	if err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		return "unknown", nil
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("User-Agent", "colab-g4-tgbot/1.0")
	resp, err := client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		return "unknown", nil
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
		return "granted", nil
	case http.StatusMovedPermanently, http.StatusFound, http.StatusSeeOther, http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
		loc := strings.ToLower(strings.TrimSpace(resp.Header.Get("Location")))
		if strings.Contains(loc, "/login") || strings.Contains(loc, "auth") {
			return "gated", nil
		}
		return "granted", nil
	case http.StatusUnauthorized, http.StatusForbidden:
		return "gated", nil
	default:
		return "unknown", nil
	}
}
