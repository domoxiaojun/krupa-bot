package config

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

var (
	accountPoolMu sync.Mutex
	workEnvMu     sync.Mutex
	accountNameRE = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._@-]{0,63}$`)
	envKeyRE      = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
)

func ValidAccountName(name string) bool {
	return accountNameRE.MatchString(name) && !strings.Contains(name, "..")
}

// AccountCallback keeps long CLI aliases within Telegram's callback data limit.
func AccountCallback(prefix, name string) string {
	if len(prefix)+len(name) <= 48 {
		return prefix + name
	}
	sum := sha256.Sum256([]byte(name))
	return fmt.Sprintf("%s~%x", prefix, sum[:12])
}

func matchAccount(peers []string, name string) string {
	for _, peer := range peers {
		if strings.EqualFold(peer, name) {
			return peer
		}
	}
	return ""
}

var reWebhookSecret = regexp.MustCompile(`^[A-Za-z0-9_-]{1,256}$`)

// ModelPreset defines a curated HuggingFace Basalt model preset.
type ModelPreset struct {
	ID       string
	Label    string
	Desc     string
	HFRepo   string
	FileName string
	Alias    string
}

var BuiltinModelPresets = []ModelPreset{
	{
		ID:       "official-mxfp8",
		Label:    "⚡ Swift MXFP8",
		Desc:     "Swift 正常版 · MXFP8 (思考减半 · 纯推理独享)",
		HFRepo:   "ukisai/Swift-Qwen4-35B-A3B-Basalt",
		FileName: "Swift-Qwen4-35B-A3B-MXFP8.basalt",
		Alias:    "qwen4",
	},
	{
		ID:       "official-nvfp4",
		Label:    "⚡ Swift NVFP4",
		Desc:     "Swift 正常版 · NVFP4 (思考减半 · 可共卡)",
		HFRepo:   "ukisai/Swift-Qwen4-35B-A3B-Basalt",
		FileName: "Swift-Qwen4-35B-A3B-NVFP4.basalt",
		Alias:    "qwen4",
	},
	{
		ID:       "unbound-mxfp8",
		Label:    "🔓 无审查 MXFP8",
		Desc:     "Swift-Heretic v3 无审查 · MXFP8 (多语言修复 · 纯推理)",
		HFRepo:   "CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt",
		FileName: "Swift-Qwen4-35B-A3B-Heretic-MXFP8-Multilingual-Fix.basalt",
		Alias:    "qwen4",
	},
	{
		ID:       "unbound-nvfp4-q8ple",
		Label:    "🔓 无审查 NVFP4+Q8",
		Desc:     "Swift-Heretic v3 无审查 · NVFP4+Q8 PLE (多语言修复 · 可共卡)",
		HFRepo:   "CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt",
		FileName: "Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt",
		Alias:    "qwen4",
	},
	{
		ID:       "cyber-mxfp8",
		Label:    "🛡️ 逆向安全 MXFP8",
		Desc:     "Swift-Heretic Dual-Cyber v4 · MXFP8 (逆向/反编译/红蓝队 · 纯推理)",
		HFRepo:   "CreeJee/Swift-Qwen4-35B-A3B-Heretic-Cyber-Multilingual-Fix-Basalt",
		FileName: "Swift-Qwen4-35B-A3B-Heretic-Cyber-MXFP8-Multilingual-Fix.basalt",
		Alias:    "qwen4",
	},
	{
		ID:       "cyber-nvfp4-q8ple",
		Label:    "🛡️ 逆向安全 NVFP4+Q8",
		Desc:     "Swift-Heretic Dual-Cyber v4 · NVFP4+Q8 PLE (逆向/反编译 · 可共卡)",
		HFRepo:   "CreeJee/Swift-Qwen4-35B-A3B-Heretic-Cyber-Multilingual-Fix-Basalt",
		FileName: "Swift-Qwen4-35B-A3B-Heretic-Cyber-NVFP4-Q8PLE-Multilingual-Fix.basalt",
		Alias:    "qwen4",
	},
	{
		ID:       "muse-glimmer-nvfp4",
		Label:    "💎 Muse NVFP4 原版",
		Desc:     "Meta Muse Glimmer 1.5 30B 稠密原版 · NVFP4 (DeepSWE 74.1% · 1M · 可共卡)",
		HFRepo:   "jesdga/Muse-Glimmer-1.5-Basalt",
		FileName: "Muse-Glimmer-1.5-30B-NVFP4.basalt",
		Alias:    "muse-glimmer",
	},
	{
		ID:       "muse-glimmer-unbound-nvfp4",
		Label:    "🔓 Muse NVFP4 无审查",
		Desc:     "Muse Glimmer 1.5 30B Unbound · NVFP4 (反编译/Vibe Coding · 1M · 可共卡)",
		HFRepo:   "nokeepai/Muse-Glimmer-1.5-30B-Unbound-Basalt",
		FileName: "Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt",
		Alias:    "muse-glimmer",
	},
}

// KVDtypeOption defines a selectable KV cache precision for Basalt.
type KVDtypeOption struct {
	ID    string
	Label string
}

var BuiltinKVDtypes = []KVDtypeOption{
	{ID: "int8", Label: "KV: int8"},
	{ID: "fp16", Label: "KV: fp16"},
	{ID: "nvfp4", Label: "KV: nvfp4"},
}

// IsMuseGlimmerModel reports whether the configured model weight/repo uses Meta's Muse Glimmer 1.5 dense architecture.
func IsMuseGlimmerModel(modelName, hfRepo string) bool {
	combined := strings.ToLower(modelName + " " + hfRepo)
	return strings.Contains(combined, "muse-glimmer") ||
		strings.Contains(combined, "museglimmer") ||
		strings.Contains(combined, "glimmer-1.5")
}

// IsCyberModel reports whether the preset ID, model filename, or HF repo belongs to the Dual-Cyber security/reversing track.
func IsCyberModel(presetID, modelName, hfRepo string) bool {
	combined := strings.ToLower(presetID + " " + modelName + " " + hfRepo)
	return strings.Contains(combined, "cyber")
}

// IsMXFP8Model reports whether the configured model weight/repo uses full 8-bit MXFP8.
func IsMXFP8Model(modelName, hfRepo string) bool {
	return strings.Contains(strings.ToLower(modelName), "mxfp8") ||
		strings.Contains(strings.ToLower(hfRepo), "mxfp8")
}

// IsUnboundModel reports whether the preset ID, model filename, or HF repo belongs to an uncensored/abliterated family.
func IsUnboundModel(presetID, modelName, hfRepo string) bool {
	combined := strings.ToLower(presetID + " " + modelName + " " + hfRepo)
	return strings.Contains(combined, "unbound") ||
		strings.Contains(combined, "heretic") ||
		strings.Contains(combined, "uncensored") ||
		strings.Contains(combined, "abliterated")
}

// MigrateLegacyPresetID upgrades removed legacy preset IDs to their direct replacement.
func MigrateLegacyPresetID(id string) (string, bool) {
	if strings.EqualFold(strings.TrimSpace(id), "unbound-nvfp4") {
		return "unbound-nvfp4-q8ple", true
	}
	return id, false
}

// NormalizeKVDtype validates and canonicalizes supported KV cache precision options.
func NormalizeKVDtype(raw string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "int8":
		return "int8", true
	case "fp16":
		return "fp16", true
	case "nvfp4":
		return "nvfp4", true
	default:
		return "", false
	}
}

// NormalizeRAGEnabled validates and canonicalizes companion RAG toggle options ('1' or '0').
func NormalizeRAGEnabled(raw string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "on", "yes":
		return "1", true
	case "0", "false", "off", "no":
		return "0", true
	default:
		return "", false
	}
}

// NormalizeComfyUIEnabled validates and canonicalizes companion ComfyUI toggle options ('1' or '0').
func NormalizeComfyUIEnabled(raw string) (string, bool) {
	return NormalizeRAGEnabled(raw)
}

// NormalizeAudioEnabled validates and canonicalizes companion Audio (Qwen3-ASR/TTS) toggle options ('1' or '0').
func NormalizeAudioEnabled(raw string) (string, bool) {
	return NormalizeRAGEnabled(raw)
}

// NormalizeSingleSlotBoost validates and canonicalizes single-slot wide speculative boost ('1' or '0').
func NormalizeSingleSlotBoost(raw string) (string, bool) {
	return NormalizeRAGEnabled(raw)
}

// NormalizeAudioResidency validates and canonicalizes Audio GPU residency modes ('ondemand' or 'resident').
func NormalizeAudioResidency(raw string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "ondemand", "on_demand", "lazy", "auto":
		return "ondemand", true
	case "resident", "gpu_resident", "pin", "always":
		return "resident", true
	default:
		return "", false
	}
}

// NormalizeAudioPacks validates supported Qwen3 Audio pack selectors.
func NormalizeAudioPacks(raw string) (string, bool) {
	norm := strings.ToLower(strings.TrimSpace(raw))
	switch norm {
	case "standard", "full", "asr", "tts", "tts_basic", "tts_design":
		return norm, true
	}
	if !strings.Contains(norm, ",") {
		return "", false
	}
	allowed := map[string]bool{
		"standard": true, "full": true, "asr": true, "tts": true,
		"tts_basic": true, "tts_design": true,
		"qwen3-asr": true, "qwen3-tts": true, "qwen3-tts-clone": true, "qwen3-tts-design": true,
	}
	var parts []string
	seen := map[string]bool{}
	for _, p := range strings.Split(norm, ",") {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if !allowed[p] {
			return "", false
		}
		if !seen[p] {
			seen[p] = true
			parts = append(parts, p)
		}
	}
	if len(parts) == 0 {
		return "", false
	}
	return strings.Join(parts, ","), true
}

var comfyMetaCanonicalOrder = []string{"all", "adult_omni", "omni_img", "adult", "anime", "photo"}

// ComfyMetaCanonicalOrder returns a copy of the canonical meta-pack matching priority order.
func ComfyMetaCanonicalOrder() []string {
	return append([]string(nil), comfyMetaCanonicalOrder...)
}

// ComfyMetaPackMembers returns a copy of the expanded base pack members for a ComfyUI meta-pack.
func ComfyMetaPackMembers(metaID string) []string {
	members, ok := comfyMetaPacks[strings.ToLower(strings.TrimSpace(metaID))]
	if !ok {
		return nil
	}
	return append([]string(nil), members...)
}

var comfyMetaPacks = map[string][]string{
	"all":        {"qwen_image", "ltx25_unc"},
	"adult_omni": {"qwen_image_unc", "ltx25_unc"},
	"omni_img":   {"qwen_image_unc", "noobai"},
	"adult":      {"qwen_image_unc", "noobai", "wan22_hq"},
	"adult_fp8":  {"qwen_image_unc", "noobai", "wan22_hq"},
	"adult_img":  {"qwen_image_unc", "noobai"},
	"anime":      {"noobai", "wan22_hq"},
	"photo":      {"qwen_image_unc", "wan22_hq"},
}

var comfyLegacyPackMap = map[string]string{
	"krea2":       "qwen_image",
	"zimage":      "qwen_image",
	"chroma":      "qwen_image_unc",
	"illustrious": "noobai",
	"anima":       "noobai",
	"ltx25":       "ltx25_unc",
	"wan22_fp8":   "wan22_hq",
}

var comfyValidBasePacks = map[string]bool{
	"h3_image":       true,
	"h3_video":       true,
	"h3_ref":         true,
	"qwen_image_unc": true,
	"qwen_image":     true,
	"noobai":         true,
	"wan22_hq":       true,
	"ltx25_unc":      true,
}

var comfyImagePackSet = map[string]bool{
	"h3_image":       true,
	"qwen_image_unc": true,
	"qwen_image":     true,
	"noobai":         true,
}

// ExpandComfyUIPacks expands meta-pack names and migrates legacy removed pack tokens into
// deduplicated canonical base pack tokens (empty slice for "none" or invalid input).
func ExpandComfyUIPacks(raw string) []string {
	norm := strings.ToLower(strings.TrimSpace(raw))
	if norm == "" || norm == "none" {
		return nil
	}
	seen := map[string]bool{}
	var out []string
	add := func(tok string) {
		if !comfyValidBasePacks[tok] || seen[tok] {
			return
		}
		seen[tok] = true
		out = append(out, tok)
	}
	for _, p := range strings.Split(norm, ",") {
		p = strings.TrimSpace(p)
		if p == "" || p == "none" {
			continue
		}
		if mapped, ok := comfyLegacyPackMap[p]; ok {
			p = mapped
		}
		if subs, ok := comfyMetaPacks[p]; ok {
			for _, s := range subs {
				add(s)
			}
			continue
		}
		add(p)
	}
	return out
}

// NormalizeComfyUIPacks validates and canonicalizes ComfyUI model pack selectors
// H3 video modes are alternatives, not a two-stage pipeline.
// Legacy removed pack names are migrated cleanly so existing saved state / .env keeps working.
func NormalizeComfyUIPacks(raw string) (string, bool) {
	norm := strings.ToLower(strings.TrimSpace(raw))
	if norm == "" {
		return "", false
	}
	if norm == "none" {
		return "none", true
	}
	if norm == "adult_img" {
		return "omni_img", true
	}
	if norm == "adult_fp8" {
		return "adult", true
	}
	if _, ok := comfyMetaPacks[norm]; ok {
		return norm, true
	}
	if mapped, ok := comfyLegacyPackMap[norm]; ok {
		return mapped, true
	}
	if comfyValidBasePacks[norm] {
		return norm, true
	}
	if !strings.Contains(norm, ",") {
		return "", false
	}
	var parts []string
	seen := map[string]bool{}
	for _, p := range strings.Split(norm, ",") {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if p == "none" {
			if !seen["none"] {
				seen["none"] = true
				parts = append(parts, "none")
			}
			continue
		}
		if p == "adult_img" {
			p = "omni_img"
		}
		if p == "adult_fp8" {
			p = "adult"
		}
		if mapped, ok := comfyLegacyPackMap[p]; ok {
			p = mapped
		}
		_, isMeta := comfyMetaPacks[p]
		if !isMeta && !comfyValidBasePacks[p] {
			return "", false
		}
		if !seen[p] {
			seen[p] = true
			parts = append(parts, p)
		}
	}
	if len(parts) == 0 {
		return "", false
	}
	if len(parts) == 1 {
		return parts[0], true
	}
	// Canonicalize exact meta-pack sets (mirrors cards.canonicalComfySelection).
	expanded := ExpandComfyUIPacks(strings.Join(parts, ","))
	expSet := map[string]bool{}
	for _, t := range expanded {
		expSet[t] = true
	}
	if expSet["h3_video"] && expSet["h3_ref"] {
		return "", false
	}
	for _, metaID := range comfyMetaCanonicalOrder {
		want := comfyMetaPacks[metaID]
		if len(expSet) == len(want) {
			match := true
			for _, w := range want {
				if !expSet[w] {
					match = false
					break
				}
			}
			if match {
				return metaID, true
			}
		}
	}
	return strings.Join(parts, ","), true
}

// ComfyUIPacksIsWan720 reports Plan C/D packs, which raise the Comfy VRAM slice for 720p Wan:
// wan22_hq with no other video pack and <= 1 image pack. Dual-image + Wan (`adult`) stays at 480p.
func ComfyUIPacksIsWan720(raw string) bool {
	tokens := ExpandComfyUIPacks(raw)
	hasWanHQ := false
	imgCount := 0
	for _, t := range tokens {
		switch t {
		case "wan22_hq":
			hasWanHQ = true
		case "ltx25_unc", "h3_video", "h3_ref":
			return false
		default:
			if comfyImagePackSet[t] {
				imgCount++
			}
		}
	}
	return hasWanHQ && imgCount <= 1
}

func HasH3(packs string) bool {
	for _, p := range ExpandComfyUIPacks(packs) {
		if strings.HasPrefix(p, "h3_") {
			return true
		}
	}
	return false
}

// LargeMediaReserve controls memory/KV, independently of the Wan canvas.
func LargeMediaReserve(packs string) bool { return HasH3(packs) || ComfyUIPacksIsWan720(packs) }

// H3 Image also needs the large DiT memory tier.
func ComfyUIPacksHasHeavyVideo(raw string) bool {
	for _, t := range ExpandComfyUIPacks(raw) {
		if t == "wan22_hq" || strings.HasPrefix(t, "h3_") {
			return true
		}
	}
	return false
}

// ComfyUIPacksIsAdult reports whether any selected ComfyUI pack belongs to the uncensored suite.
// Note: `ltx25_unc` is the sole LTX-2.5 video pack shared by both `all` (normal) and `adult_omni`,
// so `all` / `qwen_image` / `ltx25_unc` alone do not force an official LLM preset onto unbound weights.
func ComfyUIPacksIsAdult(raw string) bool {
	for _, t := range ExpandComfyUIPacks(raw) {
		switch t {
		case "qwen_image_unc", "noobai", "wan22_hq":
			return true
		}
	}
	return false
}

// LookupPreset returns a preset by ID if found.
func LookupPreset(id string) (ModelPreset, bool) {
	for _, p := range BuiltinModelPresets {
		if p.ID == id {
			return p, true
		}
	}
	return ModelPreset{}, false
}

// ResolveComfyModelCorrection returns the NVFP4 fallback preset when ComfyUI is enabled
// alongside an MXFP8 weight (rule #413): adult/unbound packs -> unbound-nvfp4-q8ple,
// official SFW -> official-nvfp4. Single authoritative implementation shared by
// SaveInstance, colab.Manager, and bot handlers.
func ResolveComfyModelCorrection(presetID, modelName, hfRepo, comfyPacks string, modelPresetSelected bool) (targetID, targetLabel string, needed bool) {
	if migrated, ok := MigrateLegacyPresetID(presetID); ok {
		presetID = migrated
	}
	hasCustomModel := !modelPresetSelected && (strings.TrimSpace(modelName) != "" || strings.TrimSpace(hfRepo) != "")
	var (
		preset ModelPreset
		found  bool
	)
	effPresetID := presetID
	if hasCustomModel {
		effPresetID = ""
	} else {
		preset, found = LookupPreset(presetID)
	}
	isMX8 := IsMXFP8Model(modelName, hfRepo) || (found && IsMXFP8Model(preset.FileName, preset.HFRepo))
	isMuse := IsMuseGlimmerModel(modelName, hfRepo) || (found && IsMuseGlimmerModel(preset.FileName, preset.HFRepo))
	if !isMX8 || isMuse {
		return "", "", false
	}
	if IsCyberModel(effPresetID, modelName, hfRepo) || (found && IsCyberModel(preset.ID, preset.FileName, preset.HFRepo)) {
		return "cyber-nvfp4-q8ple", "逆向安全 NVFP4+Q8 PLE", true
	}
	if ComfyUIPacksIsAdult(comfyPacks) || IsUnboundModel(effPresetID, modelName, hfRepo) || (found && IsUnboundModel(preset.ID, preset.FileName, preset.HFRepo)) {
		return "unbound-nvfp4-q8ple", "无审查 NVFP4+Q8 PLE", true
	}
	return "official-nvfp4", "Swift NVFP4", true
}

// Config holds static process configuration resolved from env and files.
type Config struct {
	BaseDir              string
	BoundAccount         string
	Overrides            map[string]string
	TGBotToken           string
	TGAPIBase            string
	TGMode               string // "polling" or "webhook"
	TGWebhookURL         string
	TGWebhookPath        string
	TGWebhookSecret      string
	TGWebhookDropPending bool
	AllowedUsers         map[int64]bool
	AllowedUsersSlice    []int64
	SkillDir             string
	WorkDir              string
	ColabPython          string
	HTTPListen           string
	APIKey               string
	PanelAdminKey        string
	PanelURL             string
	TZ                   string
	Location             *time.Location
	SendStartupCard      bool
}

// ResolvedPanelURL returns the public HTTPS URL for the embedded Web UI / Telegram Mini App.
// Uses explicit PANEL_URL when set, otherwise derives https://<host>/panel/ from TG_WEBHOOK_URL.
func (c *Config) ResolvedPanelURL() string {
	if c == nil {
		return ""
	}
	if raw := strings.TrimSpace(c.PanelURL); raw != "" {
		if u, err := url.Parse(raw); err == nil && u.Scheme == "https" && u.Host != "" {
			return u.String()
		}
	}
	if wh := strings.TrimSpace(c.TGWebhookURL); wh != "" {
		if u, err := url.Parse(wh); err == nil && u.Scheme == "https" && u.Host != "" {
			return "https://" + u.Host + "/panel/"
		}
	}
	return ""
}

// NormalizeWebhookConfig validates TG_MODE ("polling" | "webhook") and aligns
// Telegram's registered HTTPS URL with the locally mounted webhook HTTP route path.
func NormalizeWebhookConfig(modeRaw, rawURL, rawPath, rawSecret string) (mode, finalURL, path, secret string, err error) {
	mode = strings.ToLower(strings.TrimSpace(modeRaw))
	if mode == "" {
		mode = "polling"
	}
	if mode != "polling" && mode != "webhook" {
		return "", "", "", "", fmt.Errorf("invalid TG_MODE %q (expected 'polling' or 'webhook')", modeRaw)
	}

	path = strings.TrimSpace(rawPath)
	if path == "" {
		path = "/telegram/webhook"
	}
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	if path == "/healthz" || path == "/api" || strings.HasPrefix(path, "/api/") {
		return "", "", "", "", fmt.Errorf("TG_WEBHOOK_PATH %q collides with reserved HTTP route", path)
	}

	secret = strings.TrimSpace(rawSecret)
	if secret != "" && !reWebhookSecret.MatchString(secret) {
		return "", "", "", "", fmt.Errorf("invalid TG_WEBHOOK_SECRET format (allowed: [A-Za-z0-9_-]{1,256})")
	}

	if mode == "polling" {
		return mode, "", path, secret, nil
	}

	uStr := strings.TrimSpace(rawURL)
	if uStr == "" {
		return "", "", "", "", fmt.Errorf("TG_WEBHOOK_URL is required when TG_MODE=webhook")
	}
	if !strings.HasPrefix(strings.ToLower(uStr), "https://") {
		return "", "", "", "", fmt.Errorf("TG_WEBHOOK_URL must use https:// scheme, got %q", uStr)
	}
	u, err := url.Parse(uStr)
	if err != nil || u.Host == "" {
		return "", "", "", "", fmt.Errorf("invalid TG_WEBHOOK_URL %q", uStr)
	}
	if u.Path == "" || u.Path == "/" {
		u.Path = path
	} else {
		path = u.Path
		if !strings.HasPrefix(path, "/") {
			path = "/" + path
		}
		if path == "/healthz" || path == "/api" || strings.HasPrefix(path, "/api/") {
			return "", "", "", "", fmt.Errorf("TG_WEBHOOK_URL path %q collides with reserved HTTP route", path)
		}
	}
	finalURL = u.String()

	if secret == "" {
		var rnd [32]byte
		if _, err := rand.Read(rnd[:]); err != nil {
			return "", "", "", "", fmt.Errorf("generate webhook secret: %w", err)
		}
		secret = hex.EncodeToString(rnd[:])
	}
	return mode, finalURL, path, secret, nil
}

// PinnedCombo deliberately excludes accounts, session IDs and operational flags.
type PinnedCombo struct {
	Model, KV, RAG, Comfy, Packs, Precision, Audio, AudioPacks, Residency, Boost string
}

// BotStateData holds pure serializable runtime configuration persisted to bot_state.json.
type BotStateData struct {
	ActiveAccount        string      `json:"active_account"`
	SessionName          string      `json:"session_name"`
	ModelPreset          string      `json:"model_preset"`
	ModelPresetSelected  bool        `json:"model_preset_selected,omitempty"`
	KVDtype              string      `json:"kv_dtype,omitempty"`
	RAGEnabled           string      `json:"rag_enabled,omitempty"`
	ComfyUIEnabled       string      `json:"comfyui_enabled,omitempty"`
	ComfyUIPacks         string      `json:"comfyui_packs,omitempty"`
	H3Precision          string      `json:"h3_precision,omitempty"`
	Pinned               PinnedCombo `json:"pinned_combo,omitzero"`
	AudioEnabled         string      `json:"audio_enabled,omitempty"`
	AudioPacks           string      `json:"audio_packs,omitempty"`
	AudioResidency       string      `json:"audio_residency,omitempty"`
	SingleSlotBoost      string      `json:"single_slot_boost,omitempty"`
	KeepaliveEnabled     bool        `json:"keepalive_enabled"`
	KeepaliveIntervalSec int         `json:"keepalive_interval_sec"`
	AutoRegrab           bool        `json:"auto_regrab"`
	ScheduleEnabled      bool        `json:"schedule_enabled"`
	ScheduleStartHHMM    string      `json:"schedule_start_hhmm"`
	ScheduleStopHHMM     string      `json:"schedule_stop_hhmm"`
	PendingScheduleUnix  int64       `json:"pending_schedule_unix,omitempty"`
	ScheduleSinceUnix    int64       `json:"schedule_since_unix,omitempty"`
	LastStartDate        string      `json:"last_start_date,omitempty"`
	LastStopDate         string      `json:"last_stop_date,omitempty"`
	CCUAlertThreshold    float64     `json:"ccu_alert_threshold"`
}

// BotState provides thread-safe atomic persistence around BotStateData.
// writeMu serializes Update transactions so disk I/O (fsync + rename) runs outside mu,
// ensuring Snapshot readers never block on filesystem writes.
type BotState struct {
	writeMu sync.Mutex
	mu      sync.RWMutex
	path    string
	data    BotStateData
}

// DefaultState returns safe production defaults.
func DefaultState(path string) *BotState {
	cfg := Config{WorkDir: filepath.Dir(path)}
	active := envOrDefault("COLAB_ACCOUNT", cfg.EffectiveDeployment().KeepalivePeers[0])
	return &BotState{
		path: path,
		data: BotStateData{
			ActiveAccount:        active,
			SessionName:          envOrDefault("COLAB_SESSION", "g4_unbound"),
			ModelPreset:          "official-mxfp8",
			KeepaliveEnabled:     true,
			KeepaliveIntervalSec: envIntOrDefault("COLAB_KEEPALIVE_INTERVAL", 240),
			AutoRegrab:           envOrDefault("COLAB_KEEPALIVE_AUTO_REGRAB", "1") == "1",
			ScheduleEnabled:      false,
			ScheduleStartHHMM:    envOrDefault("SCHEDULE_START_HHMM", "08:50"),
			ScheduleStopHHMM:     envOrDefault("SCHEDULE_STOP_HHMM", "02:00"),
			CCUAlertThreshold:    150.0,
		},
	}
}

// LoadState reads bot_state.json if present, falling back to defaults.
func LoadState(workDir string) (*BotState, error) {
	p := filepath.Join(workDir, "bot_state.json")
	st := DefaultState(p)
	data, err := os.ReadFile(p)
	if err != nil {
		if os.IsNotExist(err) {
			return st, nil
		}
		return st, err
	}
	if err := json.Unmarshal(data, &st.data); err != nil {
		return st, err
	}
	if st.data.ActiveAccount == "" {
		st.data.ActiveAccount = DefaultState(p).data.ActiveAccount
	}
	if st.data.SessionName == "" {
		st.data.SessionName = "g4_unbound"
	}
	if st.data.KeepaliveIntervalSec < 30 {
		st.data.KeepaliveIntervalSec = 240
	}
	if st.data.ScheduleStartHHMM == "" {
		st.data.ScheduleStartHHMM = "08:50"
	}
	if st.data.ScheduleStopHHMM == "" {
		st.data.ScheduleStopHHMM = "02:00"
	}
	if migrated, ok := MigrateLegacyPresetID(st.data.ModelPreset); ok {
		st.data.ModelPreset = migrated
	}
	if _, ok := LookupPreset(st.data.ModelPreset); !ok {
		st.data.ModelPreset = BuiltinModelPresets[0].ID
	}
	if kv, ok := NormalizeKVDtype(st.data.KVDtype); ok {
		st.data.KVDtype = kv
	} else {
		st.data.KVDtype = ""
	}
	if rag, ok := NormalizeRAGEnabled(st.data.RAGEnabled); ok {
		st.data.RAGEnabled = rag
	} else {
		st.data.RAGEnabled = ""
	}
	if comfy, ok := NormalizeComfyUIEnabled(st.data.ComfyUIEnabled); ok {
		st.data.ComfyUIEnabled = comfy
	} else {
		st.data.ComfyUIEnabled = ""
	}
	if packs, ok := NormalizeComfyUIPacks(st.data.ComfyUIPacks); ok {
		st.data.ComfyUIPacks = packs
	} else {
		st.data.ComfyUIPacks = ""
	}
	if audio, ok := NormalizeAudioEnabled(st.data.AudioEnabled); ok {
		st.data.AudioEnabled = audio
	} else {
		st.data.AudioEnabled = ""
	}
	if aPacks, ok := NormalizeAudioPacks(st.data.AudioPacks); ok {
		st.data.AudioPacks = aPacks
	} else {
		st.data.AudioPacks = ""
	}
	if aRes, ok := NormalizeAudioResidency(st.data.AudioResidency); ok {
		st.data.AudioResidency = aRes
	} else {
		st.data.AudioResidency = ""
	}
	if ssb, ok := NormalizeSingleSlotBoost(st.data.SingleSlotBoost); ok {
		st.data.SingleSlotBoost = ssb
	} else {
		st.data.SingleSlotBoost = ""
	}
	return st, nil
}

// Snapshot returns a mutex-free value copy safe to read concurrently.
func (s *BotState) Snapshot() BotStateData {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.data
}

// Update mutates state atomically and persists with fsync outside the read lock.
func (s *BotState) Update(fn func(st *BotStateData)) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()

	s.mu.RLock()
	next := s.data
	path := s.path
	s.mu.RUnlock()

	fn(&next)
	if err := saveBotStateAtomic(path, next); err != nil {
		return err
	}

	s.mu.Lock()
	s.data = next
	s.mu.Unlock()
	return nil
}

func saveBotStateAtomic(path string, data BotStateData) error {
	if path == "" {
		return nil
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	tmpFile, err := os.CreateTemp(dir, filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmpFile.Name()
	cleanupTmp := true
	defer func() {
		if cleanupTmp {
			_ = os.Remove(tmpName)
		}
	}()
	if err := tmpFile.Chmod(0o600); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if _, err := tmpFile.Write(b); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if err := tmpFile.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	cleanupTmp = false
	return nil
}

// EffectiveEnv holds merged deployment settings from process env and optional WORKDIR/.env.
type EffectiveEnv struct {
	PublicHost              string
	PublicURL               string
	BasaltKey               string
	ModelSource             string
	ModelHFRepo             string
	ModelName               string
	ModelAlias              string
	KeepalivePeers          []string
	TunnelMode              string
	HasHFToken              bool
	HFUsername              string
	HFTokenSource           string
	AllowedHosts            string
	SSHTunnelHost           string
	SSHTunnelURL            string
	BasaltKVCache           string
	BasaltDrafter           string
	BasaltMaxRunning        string
	BasaltSingleSlotBoost   string
	BasaltSpec              string
	BasaltConvCacheMiB      string
	BasaltCheckpointPoolMiB string
	BasaltVision            string
	BasaltVRAMReserveMiB    string
	BasaltRAMReserveMiB     string
	BasaltKVPool            string
	LlamaRAGEnabled         string
	LlamaEmbedAlias         string
	LlamaRerankAlias        string
	ComfyUIEnabled          string
	ComfyUIPacks            string
	H3Precision             string
	AudioEnabled            string
	AudioPacks              string
	AudioResidency          string
}

func formatPoolMiB(raw, defRaw, suffix string) string {
	val := strings.TrimSpace(raw)
	if val == "" {
		val = defRaw
	}
	if mib, err := strconv.Atoi(val); err == nil && mib > 0 && mib%1024 == 0 {
		return fmt.Sprintf("%dG %s", mib/1024, suffix)
	}
	return val + " MiB " + suffix
}

// ResolveDefaultKVPool mirrors boot_g4.resolve_default_kv_pool for co-residency safety.
func ResolveDefaultKVPool(comfyOn, heavyVideo, wan720, ragOn, audioOnDemand bool, kvDtype string) string {
	if !comfyOn && !audioOnDemand {
		return "on"
	}
	kvTier := "fp16"
	lowKv := strings.ToLower(strings.TrimSpace(kvDtype))
	switch {
	case lowKv == "nvfp4" || lowKv == "q4_0":
		kvTier = "q4"
	case lowKv == "k8v4" || lowKv == "k8v5":
		kvTier = "k8v"
	case lowKv == "int8" || lowKv == "":
		kvTier = "int8"
	}
	var table map[string]int
	switch {
	case !comfyOn && audioOnDemand:
		table = map[string]int{"q4": 1048576, "k8v": 1048576, "int8": 1048576, "fp16": 524288}
	case heavyVideo && wan720 && ragOn:
		table = map[string]int{"q4": 393216, "k8v": 262144, "int8": 196608, "fp16": 131072}
	case heavyVideo && wan720:
		table = map[string]int{"q4": 524288, "k8v": 393216, "int8": 262144, "fp16": 131072}
	case heavyVideo && ragOn:
		table = map[string]int{"q4": 786432, "k8v": 524288, "int8": 393216, "fp16": 196608}
	case heavyVideo:
		table = map[string]int{"q4": 1048576, "k8v": 786432, "int8": 524288, "fp16": 262144}
	case ragOn:
		table = map[string]int{"q4": 1048576, "k8v": 1048576, "int8": 786432, "fp16": 393216}
	default:
		table = map[string]int{"q4": 1048576, "k8v": 1048576, "int8": 1048576, "fp16": 524288}
	}
	return strconv.Itoa(table[kvTier])
}

// NormalizeKVPoolValue canonicalizes BASALT_KV_POOL values (e.g. "512k" -> "524288", "1M" -> "1048576").
func NormalizeKVPoolValue(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" {
		return ""
	}
	switch s {
	case "on", "off", "full", "auto":
		return s
	}
	mult := int64(1)
	numPart := s
	switch {
	case strings.HasSuffix(s, "k"):
		mult = 1024
		numPart = s[:len(s)-1]
	case strings.HasSuffix(s, "m"):
		mult = 1024 * 1024
		numPart = s[:len(s)-1]
	}
	if numPart != "" {
		if n, err := strconv.ParseInt(numPart, 10, 64); err == nil && n > 0 {
			return strconv.FormatInt(n*mult, 10)
		}
	}
	return s
}

// EngineFeaturesSummary formats active Basalt engine tuning flags concisely for UI cards.
func (e EffectiveEnv) EngineFeaturesSummary() string {
	comfyOn := false
	if v, ok := NormalizeComfyUIEnabled(e.ComfyUIEnabled); ok && v == "1" {
		comfyOn = true
	}
	ragOn := true
	if ragVal, ok := NormalizeRAGEnabled(e.LlamaRAGEnabled); ok && ragVal == "0" {
		ragOn = false
	}
	audioOn := false
	if v, ok := NormalizeAudioEnabled(e.AudioEnabled); ok && v == "1" {
		audioOn = true
	}
	audioRes := "ondemand"
	if r, ok := NormalizeAudioResidency(e.AudioResidency); ok {
		audioRes = r
	}
	audioOnDemand := audioOn && audioRes != "resident"

	isMuse := IsMuseGlimmerModel(e.ModelName, e.ModelHFRepo)
	singleSlot := false
	if v, ok := NormalizeSingleSlotBoost(e.BasaltSingleSlotBoost); ok && v == "1" {
		singleSlot = true
	}
	kv := strings.TrimSpace(e.BasaltKVCache)
	if kv == "" {
		kv = "int8"
	}
	drafter := strings.TrimSpace(e.BasaltDrafter)
	if isMuse {
		drafter = "内置DFlash2"
	} else if drafter == "" {
		drafter = "dflash2"
	}
	heavyVideo := comfyOn && ComfyUIPacksHasHeavyVideo(e.ComfyUIPacks)
	wan720 := comfyOn && LargeMediaReserve(e.ComfyUIPacks)
	maxRun := strings.TrimSpace(e.BasaltMaxRunning)
	if maxRun == "" {
		if singleSlot || wan720 {
			maxRun = "1"
		} else if heavyVideo {
			maxRun = "2"
		} else if comfyOn {
			maxRun = "4"
		} else {
			maxRun = "16"
		}
	}
	defConv := "65536"
	defCkpt := "32768"
	defVision := "0"
	if isMuse {
		defVision = "dynamic"
	}
	if wan720 {
		defConv = "12288"
		defCkpt = "12288"
		defVision = "dynamic"
	} else if heavyVideo {
		defConv = "16384"
		defCkpt = "12288"
		defVision = "dynamic"
	} else if comfyOn {
		defConv = "24576"
		defCkpt = "16384"
		defVision = "dynamic"
	}
	convLabel := formatPoolMiB(e.BasaltConvCacheMiB, defConv, "会话缓存")
	ckptLabel := formatPoolMiB(e.BasaltCheckpointPoolMiB, defCkpt, "检查点池")
	vision := strings.TrimSpace(e.BasaltVision)
	if vision == "" || (isMuse && vision != "dynamic" && vision != "off" && vision != "cpu") {
		vision = defVision
	}
	spec := strings.TrimSpace(e.BasaltSpec)
	if spec == "" && maxRun == "1" {
		if isMuse {
			spec = "16"
		} else {
			spec = "32"
		}
	}
	ragTag := "RAG 关"
	if ragOn {
		embedAlias := strings.TrimSpace(e.LlamaEmbedAlias)
		if embedAlias == "" {
			embedAlias = "qwen3-embed"
		}
		rerankAlias := strings.TrimSpace(e.LlamaRerankAlias)
		if rerankAlias == "" {
			rerankAlias = "qwen3-rerank"
		}
		if comfyOn {
			ragTag = fmt.Sprintf("RAG 精简Q6 (%s+%s)", embedAlias, rerankAlias)
		} else {
			ragTag = fmt.Sprintf("RAG (%s+%s)", embedAlias, rerankAlias)
		}
	}
	parts := []string{
		kv + " KV",
		drafter,
		"max-running " + maxRun,
	}
	if spec != "" {
		parts = append(parts, "spec "+spec)
	}
	parts = append(parts,
		convLabel,
		ckptLabel,
		"--vision "+vision,
	)
	if comfyOn {
		vramRes := strings.TrimSpace(e.BasaltVRAMReserveMiB)
		if vramRes == "" || vramRes == "0" {
			if wan720 {
				if ragOn {
					vramRes = "43008"
				} else {
					vramRes = "53248"
				}
			} else if heavyVideo {
				if ragOn {
					vramRes = "36864"
				} else {
					vramRes = "43008"
				}
			} else if ragOn {
				vramRes = "28672"
			} else {
				vramRes = "32768"
			}
		}
		parts = append(parts, formatPoolMiB(vramRes, vramRes, "VRAM预留"))
	} else if audioOnDemand {
		vramRes := strings.TrimSpace(e.BasaltVRAMReserveMiB)
		if vramRes == "" || vramRes == "0" {
			vramRes = "6144"
		}
		parts = append(parts, formatPoolMiB(vramRes, vramRes, "VRAM预留"))
	} else if vramRes := strings.TrimSpace(e.BasaltVRAMReserveMiB); vramRes != "" && vramRes != "0" {
		parts = append(parts, formatPoolMiB(vramRes, vramRes, "VRAM预留"))
	}
	parts = append(parts, ragTag)
	if comfyOn {
		packs := strings.TrimSpace(e.ComfyUIPacks)
		if packs == "" {
			packs = "all"
		}
		parts = append(parts, fmt.Sprintf("ComfyUI(%s)", packs))
	}
	kvPool := strings.TrimSpace(e.BasaltKVPool)
	if comfyOn || audioOnDemand {
		if kvPool == "" || strings.EqualFold(kvPool, "auto") || (comfyOn && strings.EqualFold(kvPool, "full")) {
			kvPool = ResolveDefaultKVPool(comfyOn, heavyVideo, wan720, ragOn, audioOnDemand, kv)
		}
		if kvPool != "" && kvPool != "on" {
			parts = append(parts, "--kv-pool "+kvPool)
		}
	} else if kvPool != "" && !strings.EqualFold(kvPool, "auto") && !strings.EqualFold(kvPool, "on") {
		parts = append(parts, "--kv-pool "+kvPool)
	}
	if audioOn {
		aPacks := strings.TrimSpace(e.AudioPacks)
		if aPacks == "" {
			aPacks = "standard"
		}
		parts = append(parts, fmt.Sprintf("Audio(%s/%s)", aPacks, audioRes))
	}
	return strings.Join(parts, " · ")
}

// LoadFromEnv constructs Config from process environment variables (auto-loading ./.env when unset).
func LoadFromEnv() (*Config, error) {
	loadDotEnvIfUnset(".env")

	tzName := envOrDefault("TZ", "Asia/Singapore")
	loc, err := time.LoadLocation(tzName)
	if err != nil {
		log.Printf("[config] WARN: TZ=%q not found in zoneinfo (%v); falling back to UTC+8", tzName, err)
		loc = time.FixedZone("UTC+8", 8*3600)
	}

	usersMap := make(map[int64]bool)
	var usersSlice []int64
	rawUsers := strings.TrimSpace(os.Getenv("TG_ALLOWED_USERS"))
	if rawUsers != "" {
		for _, part := range strings.Split(rawUsers, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			uid, err := strconv.ParseInt(part, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid TG_ALLOWED_USERS entry %q: %w", part, err)
			}
			if uid <= 0 {
				return nil, fmt.Errorf("TG_ALLOWED_USERS must contain positive user IDs")
			}
			if !usersMap[uid] {
				usersMap[uid] = true
				usersSlice = append(usersSlice, uid)
			}
		}
	}

	skillDir := detectDir(os.Getenv("SKILL_DIR"), []string{"/app/skill", "./skill", "../colab-g4-basalt-skill"})
	workDir := strings.TrimSpace(os.Getenv("WORKDIR"))
	if workDir == "" {
		workDir = strings.TrimSpace(os.Getenv("COLAB_WORKDIR"))
	}
	if workDir == "" {
		if dirExists("/data/workdir") {
			workDir = "/data/workdir"
		} else {
			workDir = "./data/workdir"
		}
	}
	absWork, err := filepath.Abs(workDir)
	if err == nil {
		workDir = absWork
	}
	if skillDir != "" {
		if absSkill, err := filepath.Abs(skillDir); err == nil {
			skillDir = absSkill
		}
	}

	mode, webhookURL, webhookPath, webhookSecret, err := NormalizeWebhookConfig(
		os.Getenv("TG_MODE"),
		os.Getenv("TG_WEBHOOK_URL"),
		os.Getenv("TG_WEBHOOK_PATH"),
		os.Getenv("TG_WEBHOOK_SECRET"),
	)
	if err != nil {
		return nil, err
	}

	defaultListen := "127.0.0.1:18092"
	if mode == "webhook" {
		defaultListen = "0.0.0.0:18092"
	}
	httpListen := strings.TrimSpace(os.Getenv("HTTP_LISTEN"))
	if httpListen == "" {
		httpListen = strings.TrimSpace(os.Getenv("HEALTH_LISTEN"))
	}
	if httpListen == "" {
		httpListen = defaultListen
	}

	dropPendingRaw := strings.TrimSpace(os.Getenv("TG_WEBHOOK_DROP_PENDING"))
	dropPending := dropPendingRaw == "1" || strings.EqualFold(dropPendingRaw, "true")

	skillDir, err = filepath.Abs(skillDir)
	if err != nil {
		return nil, err
	}
	workDir, err = filepath.Abs(workDir)
	if err != nil {
		return nil, err
	}
	return &Config{
		TGBotToken:           strings.TrimSpace(os.Getenv("TG_BOT_TOKEN")),
		TGAPIBase:            strings.TrimRight(envOrDefault("TG_API_BASE", "https://api.telegram.org"), "/"),
		TGMode:               mode,
		TGWebhookURL:         webhookURL,
		TGWebhookPath:        webhookPath,
		TGWebhookSecret:      webhookSecret,
		TGWebhookDropPending: dropPending,
		AllowedUsers:         usersMap,
		AllowedUsersSlice:    usersSlice,
		SkillDir:             skillDir,
		WorkDir:              workDir,
		ColabPython:          detectColabPython(),
		HTTPListen:           httpListen,
		APIKey:               strings.TrimSpace(os.Getenv("BOT_API_KEY")),
		PanelAdminKey:        strings.TrimSpace(os.Getenv("PANEL_ADMIN_KEY")),
		PanelURL:             strings.TrimSpace(os.Getenv("PANEL_URL")),
		TZ:                   tzName,
		Location:             loc,
		SendStartupCard:      envOrDefault("TG_SEND_STARTUP_CARD", "") == "1" || strings.EqualFold(envOrDefault("TG_SEND_STARTUP_CARD", ""), "true"),
	}, nil
}

func loadDotEnvIfUnset(path string) {
	for k, v := range ReadEnvFile(path) {
		if k == "" || v == "" {
			continue
		}
		if _, exists := os.LookupEnv(k); !exists {
			_ = os.Setenv(k, v)
		}
	}
}

// RootDir returns the base work directory shared by global fleet state and account files.
func (c *Config) RootDir() string {
	if c != nil && c.BaseDir != "" {
		return c.BaseDir
	}
	if c != nil {
		return c.WorkDir
	}
	return ""
}

// ColabAccountMeta describes locally registered Google Colab account metadata from colab-ext accounts.json.
type ColabAccountMeta struct {
	Email        string
	Registered   bool
	AuthProvider string
	DriveAccount string
}

// ReadColabAccountMeta reads $COLAB_CLI_CONFIG_DIR/accounts.json (or ~/.config/colab-cli/accounts.json).
func ReadColabAccountMeta() map[string]ColabAccountMeta {
	out := make(map[string]ColabAccountMeta)
	base := strings.TrimSpace(os.Getenv("COLAB_CLI_CONFIG_DIR"))
	if base == "" {
		home, err := os.UserHomeDir()
		if err != nil || home == "" {
			return out
		}
		base = filepath.Join(home, ".config", "colab-cli")
	} else if strings.HasPrefix(base, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			base = filepath.Join(home, base[2:])
		}
	}
	raw, err := os.ReadFile(filepath.Join(base, "accounts.json"))
	if err != nil {
		return out
	}
	var parsed struct {
		Accounts map[string]struct {
			Email        string `json:"email"`
			AuthProvider string `json:"auth_provider"`
			DriveAccount string `json:"drive_account"`
		} `json:"accounts"`
	}
	if json.Unmarshal(raw, &parsed) != nil {
		return out
	}
	for name, meta := range parsed.Accounts {
		if name == "" {
			continue
		}
		prov := strings.ToLower(strings.TrimSpace(meta.AuthProvider))
		if prov == "" {
			prov = "oauth2"
		}
		out[name] = ColabAccountMeta{
			Email:        strings.TrimSpace(meta.Email),
			Registered:   true,
			AuthProvider: prov,
			DriveAccount: strings.TrimSpace(meta.DriveAccount),
		}
	}
	return out
}

// LoadAccountNotes reads user-defined custom labels for Colab account aliases from <baseDir>/account-notes.json.
func LoadAccountNotes(baseDir string) map[string]string {
	out := make(map[string]string)
	if strings.TrimSpace(baseDir) == "" {
		return out
	}
	raw, err := os.ReadFile(filepath.Join(baseDir, "account-notes.json"))
	if err != nil {
		return out
	}
	var rawMap map[string]string
	if json.Unmarshal(raw, &rawMap) != nil {
		return out
	}
	for k, v := range rawMap {
		k = strings.ToLower(strings.TrimSpace(k))
		v = strings.TrimSpace(v)
		if k != "" && v != "" {
			out[k] = v
		}
	}
	return out
}

// SetAccountNote atomically saves or clears a custom note for a Colab account alias (mode 0600).
func SetAccountNote(baseDir, account, note string) error {
	if !ValidAccountName(account) {
		return fmt.Errorf("账号别名格式不正确")
	}
	if strings.TrimSpace(baseDir) == "" {
		return fmt.Errorf("无效的工作目录")
	}
	accountPoolMu.Lock()
	defer accountPoolMu.Unlock()
	if err := os.MkdirAll(baseDir, 0o700); err != nil {
		return err
	}
	notes := LoadAccountNotes(baseDir)
	key := strings.ToLower(strings.TrimSpace(account))
	cleaned := strings.TrimSpace(note)
	if cleaned == "" || cleaned == "-" {
		delete(notes, key)
	} else {
		runes := []rune(cleaned)
		if len(runes) > 48 {
			cleaned = string(runes[:48])
		}
		notes[key] = cleaned
	}
	b, err := json.MarshalIndent(notes, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	path := filepath.Join(baseDir, "account-notes.json")
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// EffectiveDeployment resolves deployment settings, with optional WORKDIR/.env legacy overrides over process environment.
func (c *Config) EffectiveDeployment() EffectiveEnv {
	m := c.DeploymentVars()
	get := func(k, def string) string {
		if v, ok := m[k]; ok && strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
		return def
	}
	getFirst := func(def string, keys ...string) string {
		for _, k := range keys {
			if v := get(k, ""); v != "" {
				return v
			}
		}
		return def
	}

	host := get("PUBLIC_HOST", "your-domain.example.com")
	url := get("PUBLIC_URL", "https://"+host)
	peersRaw := get("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	registered, _ := os.ReadFile(filepath.Join(c.RootDir(), "login-accounts.txt"))
	var peers []string
	for _, name := range strings.Fields(strings.ReplaceAll(peersRaw, ",", " ") + " " + string(registered)) {
		if ValidAccountName(name) && matchAccount(peers, name) == "" {
			peers = append(peers, name)
		}
	}
	if len(peers) == 0 {
		peers = []string{"acc1", "acc2"}
	}

	if c.BoundAccount != "" {
		peers = []string{c.BoundAccount}
	} else {
		cliMeta := ReadColabAccountMeta()
		metaNames := make([]string, 0, len(cliMeta))
		for name := range cliMeta {
			metaNames = append(metaNames, name)
		}
		sort.Strings(metaNames)
		for _, name := range metaNames {
			if name == "default" {
				continue
			}
			if ValidAccountName(name) && matchAccount(peers, name) == "" {
				peers = append(peers, name)
			}
		}
	}
	tunnelMode := strings.ToLower(get("TUNNEL_MODE", "cf"))
	var sshURL string
	if tunnelMode == "ssh" || tunnelMode == "both" {
		bindAddr := strings.TrimSpace(strings.Trim(get("SSH_TUNNEL_BIND_ADDR", "127.0.0.1"), "[]"))
		if bindAddr == "" || bindAddr == "0.0.0.0" || bindAddr == "::" || bindAddr == "*" {
			bindAddr = "127.0.0.1"
		}
		sshURL = strings.TrimRight(get("SSH_TUNNEL_URL", "http://"+net.JoinHostPort(bindAddr, get("SSH_TUNNEL_REMOTE_PORT", get("BASALT_PORT", "18060")))), "/")
		if tunnelMode == "ssh" {
			url = sshURL
		}
	}
	hfTok, hfSrc := c.HFToken()
	hfMeta := ReadHFMeta(c.RootDir())
	hfUser := ""
	if hfSrc == "bot" {
		hfUser = hfMeta.Username
	}
	return EffectiveEnv{
		PublicHost:              host,
		PublicURL:               strings.TrimRight(url, "/"),
		BasaltKey:               get("BASALT_KEY", ""),
		ModelSource:             get("MODEL_SOURCE", "hf"),
		ModelHFRepo:             get("MODEL_HF_REPO", "ukisai/Swift-Qwen4-35B-A3B-Basalt"),
		ModelName:               get("MODEL_NAME", "Swift-Qwen4-35B-A3B-MXFP8.basalt"),
		ModelAlias:              get("MODEL_ALIAS", "qwen4"),
		KeepalivePeers:          peers,
		TunnelMode:              tunnelMode,
		HasHFToken:              hfTok != "",
		HFUsername:              hfUser,
		HFTokenSource:           hfSrc,
		AllowedHosts:            get("ALLOWED_HOSTS", ""),
		SSHTunnelHost:           get("SSH_TUNNEL_HOST", ""),
		SSHTunnelURL:            sshURL,
		BasaltKVCache:           getFirst("int8", "BASALT_KV_DTYPE", "BASALT_KV_CACHE"),
		BasaltDrafter:           get("BASALT_DRAFTER", "dflash2"),
		BasaltMaxRunning:        get("BASALT_MAX_RUNNING", ""),
		BasaltSingleSlotBoost:   get("BASALT_SINGLE_SLOT_BOOST", "0"),
		BasaltSpec:              get("BASALT_SPEC", ""),
		BasaltConvCacheMiB:      getFirst("", "BASALT_CONVERSATION_CACHE_MIB", "BASALT_CONV_CACHE_MIB"),
		BasaltCheckpointPoolMiB: get("BASALT_CHECKPOINT_POOL_MIB", ""),
		BasaltVision:            get("BASALT_VISION", ""),
		BasaltVRAMReserveMiB:    get("BASALT_VRAM_RESERVE_MIB", ""),
		BasaltRAMReserveMiB:     get("BASALT_RAM_RESERVE_MIB", ""),
		BasaltKVPool:            get("BASALT_KV_POOL", ""),
		LlamaRAGEnabled:         get("LLAMA_RAG_ENABLED", "1"),
		LlamaEmbedAlias:         get("LLAMA_EMBED_ALIAS", "qwen3-embed"),
		LlamaRerankAlias:        get("LLAMA_RERANK_ALIAS", "qwen3-rerank"),
		ComfyUIEnabled:          get("COMFYUI_ENABLED", "0"),
		ComfyUIPacks:            get("COMFYUI_PACKS", "all"),
		H3Precision:             get("COMFYUI_H3_PRECISION", "quality"),
		AudioEnabled:            get("AUDIO_ENABLED", "0"),
		AudioPacks:              get("AUDIO_PACKS", "standard"),
		AudioResidency:          get("AUDIO_RESIDENCY", "ondemand"),
	}
}

// RegisterAccount remembers new login aliases without changing deployment secrets.
func (c *Config) RegisterAccount(name string) error {
	if !ValidAccountName(name) {
		return fmt.Errorf("账号别名格式不正确")
	}
	accountPoolMu.Lock()
	defer accountPoolMu.Unlock()
	if matchAccount(c.EffectiveDeployment().KeepalivePeers, name) != "" {
		return nil
	}
	if err := os.MkdirAll(c.RootDir(), 0o700); err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(c.RootDir(), "login-accounts.txt"), os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0600)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(f, name)
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	return err
}

// ResolveAccount returns the registered spelling of an account alias.
func (c *Config) ResolveAccount(name string) (string, error) {
	if account := matchAccount(c.EffectiveDeployment().KeepalivePeers, name); account != "" {
		return account, nil
	}
	return "", fmt.Errorf("账号未登记，请先登录")
}

// ReadEnvFile parses key=value pairs from an optional .env file.
func ReadEnvFile(path string) map[string]string {
	res := make(map[string]string)
	b, err := os.ReadFile(path)
	if err != nil {
		return res
	}
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(strings.TrimSuffix(line, "\r"))
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "export ") || strings.HasPrefix(line, "export\t") {
			line = strings.TrimSpace(line[len("export"):])
		}
		idx := strings.IndexByte(line, '=')
		if idx <= 0 {
			continue
		}
		k := strings.TrimSpace(line[:idx])
		if !envKeyRE.MatchString(k) {
			continue
		}
		v := strings.TrimSpace(line[idx+1:])
		if len(v) >= 2 {
			if v[0] == '"' && v[len(v)-1] == '"' {
				v = v[1 : len(v)-1]
			} else if v[0] == '\'' && v[len(v)-1] == '\'' {
				v = strings.ReplaceAll(v[1:len(v)-1], `'\''`, `'`)
			}
		}
		res[k] = v
	}
	return res
}

func formatEnvValue(val string) string {
	if val == "" {
		return "''"
	}
	if !strings.ContainsAny(val, " \t\r\n\"'\\$`#&|;<>()*?[]{}~!") {
		return val
	}
	return "'" + strings.ReplaceAll(val, "'", `'\''`) + "'"
}

// UpdateWorkEnv atomically upserts keys into WORKDIR/.env (mode 0600).
// Also seeds missing core deployment keys from process env on first creation.
func UpdateWorkEnv(workDir string, updates map[string]string) error {
	return updateWorkEnv(workDir, updates, true)
}

// UpdateAllocationProject never copies unrelated process settings into an instance.
func UpdateAllocationProject(workDir, project string) error {
	backend := "public"
	if project == "" {
		backend = "auto"
	}
	return updateWorkEnv(workDir, map[string]string{"COLAB_ALLOC_PROJECT": project, "COLAB_ALLOC_BACKEND": backend}, false)
}

func updateWorkEnv(workDir string, updates map[string]string, seed bool) error {
	for k, val := range updates {
		if !envKeyRE.MatchString(k) {
			return fmt.Errorf("invalid env key %q", k)
		}
		if strings.ContainsAny(val, "\r\n") {
			return fmt.Errorf("env value for %q must not contain newlines", k)
		}
	}

	workEnvMu.Lock()
	defer workEnvMu.Unlock()

	if err := os.MkdirAll(workDir, 0o700); err != nil {
		return err
	}
	envPath := filepath.Join(workDir, ".env")
	var lines []string
	if b, err := os.ReadFile(envPath); err == nil {
		raw := strings.TrimRight(string(b), "\r\n")
		if raw != "" {
			lines = strings.Split(raw, "\n")
		}
	} else if !os.IsNotExist(err) {
		return err
	} else if seed {
		// Seed initial file from process environment when available.
		for _, k := range []string{
			"BASALT_KEY", "PUBLIC_HOST", "PUBLIC_URL", "ALLOWED_HOSTS",
			"MODEL_SOURCE", "MODEL_HF_REPO", "MODEL_NAME", "MODEL_ALIAS", "HF_TOKEN",
			"TUNNEL_MODE", "SSH_TUNNEL_HOST", "SSH_TUNNEL_USER", "SSH_TUNNEL_PORT",
			"SSH_TUNNEL_BIND_ADDR", "SSH_TUNNEL_REMOTE_PORT", "SSH_TUNNEL_URL",
		} {
			if v := strings.TrimSpace(os.Getenv(k)); v != "" && !strings.ContainsAny(v, "\r\n") {
				if _, shadowed := updates[k]; !shadowed {
					lines = append(lines, fmt.Sprintf("%s=%s", k, formatEnvValue(v)))
				}
			}
		}
	}

	seen := make(map[string]bool)
	for i, line := range lines {
		trim := strings.TrimSpace(line)
		if trim == "" || strings.HasPrefix(trim, "#") {
			continue
		}
		if strings.HasPrefix(trim, "export ") || strings.HasPrefix(trim, "export\t") {
			trim = strings.TrimSpace(trim[len("export"):])
		}
		idx := strings.IndexByte(trim, '=')
		if idx <= 0 {
			continue
		}
		k := strings.TrimSpace(trim[:idx])
		if val, ok := updates[k]; ok {
			lines[i] = fmt.Sprintf("%s=%s", k, formatEnvValue(val))
			seen[k] = true
		}
	}

	updateKeys := make([]string, 0, len(updates))
	for k := range updates {
		updateKeys = append(updateKeys, k)
	}
	sort.Strings(updateKeys)
	for _, k := range updateKeys {
		if !seen[k] {
			lines = append(lines, fmt.Sprintf("%s=%s", k, formatEnvValue(updates[k])))
		}
	}

	content := strings.Join(lines, "\n") + "\n"
	tmpFile, err := os.CreateTemp(workDir, ".env.tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmpFile.Name()
	cleanupTmp := true
	defer func() {
		if cleanupTmp {
			_ = os.Remove(tmpName)
		}
	}()
	if err := tmpFile.Chmod(0o600); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if _, err := tmpFile.WriteString(content); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		return err
	}
	if err := tmpFile.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, envPath); err != nil {
		return err
	}
	cleanupTmp = false
	return nil
}

func detectColabPython() string {
	for _, cand := range []string{
		strings.TrimSpace(os.Getenv("COLAB_PYTHON")),
		strings.TrimSpace(os.Getenv("COLAB_CLI_PYTHON")),
	} {
		if cand != "" && fileExecutable(cand) {
			return cand
		}
	}
	if home, err := os.UserHomeDir(); err == nil {
		uvPy := filepath.Join(home, ".local/share/uv/tools/google-colab-cli/bin/python")
		if fileExecutable(uvPy) {
			return uvPy
		}
	}
	return "python3"
}

func detectDir(explicit string, fallbacks []string) string {
	if strings.TrimSpace(explicit) != "" {
		return explicit
	}
	for _, cand := range fallbacks {
		if dirExists(cand) {
			return cand
		}
	}
	return "./skill"
}

func dirExists(p string) bool {
	info, err := os.Stat(p)
	return err == nil && info.IsDir()
}

func fileExecutable(p string) bool {
	info, err := os.Stat(p)
	return err == nil && !info.IsDir() && (info.Mode()&0o111 != 0)
}

func envOrDefault(k, def string) string {
	if v := strings.TrimSpace(os.Getenv(k)); v != "" {
		return v
	}
	return def
}

func envIntOrDefault(k string, def int) int {
	v := strings.TrimSpace(os.Getenv(k))
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return def
	}
	return n
}
