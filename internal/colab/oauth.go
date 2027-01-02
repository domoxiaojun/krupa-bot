package colab

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"colab-g4-tgbot/internal/config"
)

// StartOAuthLogin initiates headless OAuth2 login and returns the authorization URL.
func (m *Manager) StartOAuthLogin(ctx context.Context, account string) (string, string, error) {
	m.oauthMu.Lock()
	defer m.oauthMu.Unlock()
	if _, extErr := m.runColabNoAccount(ctx, 5*time.Second, "account", "--help"); extErr != nil {
		msg := "当前环境缺少 colab-ext 多账号扩展，无法执行无头账号登录；请通过 docker compose up -d 在容器内运行或先安装 colab-ext。"
		return "", msg, fmt.Errorf("%s", msg)
	}
	exists := false
	if jsonOut, jErr := m.runColabNoAccount(ctx, 12*time.Second, "account", "list", "--json"); jErr == nil {
		if idx := strings.Index(jsonOut, "{"); idx >= 0 {
			var parsed struct {
				Accounts []struct {
					Account string `json:"account"`
				} `json:"accounts"`
			}
			if json.Unmarshal([]byte(jsonOut[idx:]), &parsed) == nil && len(parsed.Accounts) > 0 {
				for _, row := range parsed.Accounts {
					if row.Account == account {
						exists = true
						break
					}
				}
			}
		}
	}
	if !exists {
		listOut, _ := m.runColabNoAccount(ctx, 12*time.Second, "account", "list")
		for _, line := range strings.Split(listOut, "\n") {
			if strings.Contains(line, " "+account+" ") || strings.HasPrefix(strings.TrimSpace(line), "* "+account) || strings.HasPrefix(strings.TrimSpace(line), account+" ") {
				exists = true
				break
			}
		}
	}

	var out string
	var err error
	if exists {
		out, err = m.runColabNoAccount(ctx, 20*time.Second, "account", "login", account, "--no-drive", "--url-only", "--no-browser")
	} else {
		out, err = m.runColabNoAccount(ctx, 20*time.Second, "account", "add", account, "--no-drive", "--url-only", "--no-browser")
	}
	u := reURL.FindString(out)
	return u, m.redact(out), err
}

// CompleteOAuthLogin finishes headless OAuth2 login with the user-pasted code.
func (m *Manager) CompleteOAuthLogin(ctx context.Context, account, code string) (string, error) {
	m.oauthMu.Lock()
	defer m.oauthMu.Unlock()
	trimmed := strings.TrimSpace(code)
	out, err := m.runColabNoAccount(ctx, 25*time.Second, "account", "login", account, "--code", trimmed, "--no-drive")
	if err == nil && m.acctCache != nil {
		m.acctCache.Invalidate()
		m.InvalidateSnapshotCache()
	}
	return RedactSecrets(out, m.redactSnapshot(trimmed)...), err
}

func stripEnvKeys(env []string, drop ...string) []string {
	if len(drop) == 0 {
		return env
	}
	dropSet := make(map[string]bool, len(drop))
	for _, k := range drop {
		dropSet[k] = true
	}
	out := make([]string, 0, len(env))
	for _, kv := range env {
		if k, _, ok := strings.Cut(kv, "="); ok && dropSet[k] {
			continue
		}
		out = append(out, kv)
	}
	return out
}

func (m *Manager) runColabNoAccount(ctx context.Context, timeout time.Duration, args ...string) (string, error) {
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "colab", args...)
	cmd.Stdin = nil
	cmd.Env = stripEnvKeys(m.buildSubprocessEnv(true, nil), "COLAB_ACCOUNT")
	defer configureProcessGroup(cmd, 0)()
	b, err := cmd.CombinedOutput()
	return string(b), err
}

func (m *Manager) runColabRaw(ctx context.Context, timeout time.Duration, args ...string) (string, error) {
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "colab", args...)
	// Keep Stdin nil (/dev/null) so colab CLI never hangs on interactive OAuth prompts.
	cmd.Stdin = nil
	cmd.Env = m.buildSubprocessEnv(true, nil)
	defer configureProcessGroup(cmd, 0)()
	b, err := cmd.CombinedOutput()
	return string(b), err
}

func (m *Manager) buildSubprocessEnv(stripProxy bool, extra map[string]string) []string {
	envMap := make(map[string]string)
	for _, kv := range os.Environ() {
		idx := strings.IndexByte(kv, '=')
		if idx <= 0 {
			continue
		}
		k, v := kv[:idx], kv[idx+1:]
		if stripProxy {
			low := strings.ToLower(k)
			if low == "all_proxy" || low == "http_proxy" || low == "https_proxy" {
				continue
			}
		}
		envMap[k] = v
	}

	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	envMap["COLAB_WORKDIR"] = m.cfg.WorkDir
	envMap["COLAB_ACCOUNT"] = st.ActiveAccount
	envMap["COLAB_SESSION"] = st.SessionName
	envMap["COLAB_TOKEN_STORAGE"] = "file"
	envMap["COLAB_CLI_PYTHON"] = m.cfg.ColabPython
	envMap["COLAB_SKIP_DAEMON_KEEPALIVE"] = "1"
	if stripProxy {
		envMap["COLAB_US_PROXY"] = "0"
	}
	if eff.PublicHost != "" {
		envMap["PUBLIC_HOST"] = eff.PublicHost
	}
	if eff.PublicURL != "" {
		envMap["PUBLIC_URL"] = eff.PublicURL
	}
	if eff.TunnelMode != "" {
		envMap["TUNNEL_MODE"] = eff.TunnelMode
	}
	if eff.BasaltKey != "" {
		envMap["BASALT_KEY"] = eff.BasaltKey
	}

	// Overlay optional WORKDIR/.env values for legacy standalone CLI compatibility.
	for k, v := range m.cfg.DeploymentVars() {
		// Clearing an instance project explicitly overrides a process default.
		if v != "" || k == "COLAB_ALLOC_PROJECT" {
			envMap[k] = v
		}
	}
	for k, v := range m.cfg.Overrides {
		envMap[k] = v
	}
	if strings.TrimSpace(envMap["BASALT_CONVERSATION_CACHE_MIB"]) == "" {
		if legacy := strings.TrimSpace(envMap["BASALT_CONV_CACHE_MIB"]); legacy != "" {
			envMap["BASALT_CONVERSATION_CACHE_MIB"] = legacy
		}
	}
	if hfTok, _ := m.cfg.HFToken(); hfTok != "" {
		envMap["HF_TOKEN"] = hfTok
	}
	if m.cfg.BoundAccount != "" {
		envMap["COLAB_ACCOUNT"] = m.cfg.BoundAccount
		envMap["COLAB_SESSION"] = st.SessionName
	}
	envMap["COLAB_KEEPALIVE_PEERS"] = strings.Join(eff.KeepalivePeers, " ")
	_, mSource, mRepo, mName, mAlias := m.resolveModelDeployment(st, eff)
	envMap["MODEL_SOURCE"] = mSource
	envMap["MODEL_HF_REPO"] = mRepo
	envMap["MODEL_NAME"] = mName
	envMap["MODEL_ALIAS"] = mAlias
	if st.ModelPresetSelected {
		envMap["COLAB_BOT_PRESET_HF_REPO"] = mRepo
		envMap["COLAB_BOT_PRESET_FILE"] = mName
		envMap["COLAB_BOT_PRESET_ALIAS"] = mAlias
	}
	if kv, ok := config.NormalizeKVDtype(st.KVDtype); ok {
		envMap["BASALT_KV_DTYPE"] = kv
		envMap["COLAB_BOT_KV_DTYPE"] = kv
	} else if strings.TrimSpace(envMap["BASALT_KV_DTYPE"]) == "" {
		if kv, ok := config.NormalizeKVDtype(eff.BasaltKVCache); ok {
			envMap["BASALT_KV_DTYPE"] = kv
		}
	}
	if rag, ok := config.NormalizeRAGEnabled(st.RAGEnabled); ok {
		envMap["LLAMA_RAG_ENABLED"] = rag
		envMap["COLAB_BOT_RAG_ENABLED"] = rag
	} else if strings.TrimSpace(envMap["LLAMA_RAG_ENABLED"]) == "" {
		if rag, ok := config.NormalizeRAGEnabled(eff.LlamaRAGEnabled); ok {
			envMap["LLAMA_RAG_ENABLED"] = rag
		}
	}
	if comfy, ok := config.NormalizeComfyUIEnabled(st.ComfyUIEnabled); ok {
		envMap["COMFYUI_ENABLED"] = comfy
		envMap["COLAB_BOT_COMFYUI_ENABLED"] = comfy
	} else if strings.TrimSpace(envMap["COMFYUI_ENABLED"]) == "" {
		if comfy, ok := config.NormalizeComfyUIEnabled(eff.ComfyUIEnabled); ok {
			envMap["COMFYUI_ENABLED"] = comfy
		}
	}
	if st.H3Precision != "" {
		envMap["COMFYUI_H3_PRECISION"] = st.H3Precision
		envMap["COLAB_BOT_COMFYUI_H3_PRECISION"] = st.H3Precision
	}
	if packs, ok := config.NormalizeComfyUIPacks(st.ComfyUIPacks); ok {
		envMap["COMFYUI_PACKS"] = packs
		envMap["COLAB_BOT_COMFYUI_PACKS"] = packs
	} else if strings.TrimSpace(envMap["COMFYUI_PACKS"]) == "" {
		if packs, ok := config.NormalizeComfyUIPacks(eff.ComfyUIPacks); ok {
			envMap["COMFYUI_PACKS"] = packs
		}
	}
	if audio, ok := config.NormalizeAudioEnabled(st.AudioEnabled); ok {
		envMap["AUDIO_ENABLED"] = audio
		envMap["COLAB_BOT_AUDIO_ENABLED"] = audio
	} else if strings.TrimSpace(envMap["AUDIO_ENABLED"]) == "" {
		if audio, ok := config.NormalizeAudioEnabled(eff.AudioEnabled); ok {
			envMap["AUDIO_ENABLED"] = audio
		}
	}
	if aPacks, ok := config.NormalizeAudioPacks(st.AudioPacks); ok {
		envMap["AUDIO_PACKS"] = aPacks
		envMap["COLAB_BOT_AUDIO_PACKS"] = aPacks
	} else if strings.TrimSpace(envMap["AUDIO_PACKS"]) == "" {
		if aPacks, ok := config.NormalizeAudioPacks(eff.AudioPacks); ok {
			envMap["AUDIO_PACKS"] = aPacks
		}
	}
	if aRes, ok := config.NormalizeAudioResidency(st.AudioResidency); ok {
		envMap["AUDIO_RESIDENCY"] = aRes
		envMap["COLAB_BOT_AUDIO_RESIDENCY"] = aRes
	} else if strings.TrimSpace(envMap["AUDIO_RESIDENCY"]) == "" {
		if aRes, ok := config.NormalizeAudioResidency(eff.AudioResidency); ok {
			envMap["AUDIO_RESIDENCY"] = aRes
		}
	}
	if ssb, ok := config.NormalizeSingleSlotBoost(st.SingleSlotBoost); ok {
		envMap["BASALT_SINGLE_SLOT_BOOST"] = ssb
		envMap["COLAB_BOT_SINGLE_SLOT_BOOST"] = ssb
	} else if strings.TrimSpace(envMap["BASALT_SINGLE_SLOT_BOOST"]) == "" {
		if ssb, ok := config.NormalizeSingleSlotBoost(eff.BasaltSingleSlotBoost); ok {
			envMap["BASALT_SINGLE_SLOT_BOOST"] = ssb
		}
	}
	for k, v := range extra {
		envMap[k] = v
	}

	out := make([]string, 0, len(envMap))
	for k, v := range envMap {
		out = append(out, k+"="+v)
	}
	return out
}

func (m *Manager) resolveModelDeployment(st config.BotStateData, eff config.EffectiveEnv) (preset config.ModelPreset, source, repo, fileName, alias string) {
	presetID := st.ModelPreset
	if migrated, ok := config.MigrateLegacyPresetID(presetID); ok {
		presetID = migrated
	}
	var ok bool
	preset, ok = config.LookupPreset(presetID)
	if !ok {
		preset = config.BuiltinModelPresets[0]
	}
	workEnv := m.cfg.DeploymentVars()
	hasCustom := func(k string) bool {
		return strings.TrimSpace(workEnv[k]) != "" || strings.TrimSpace(os.Getenv(k)) != ""
	}
	if st.ModelPresetSelected || (!hasCustom("MODEL_HF_REPO") && !hasCustom("MODEL_NAME")) {
		alias = preset.Alias
		if !st.ModelPresetSelected && hasCustom("MODEL_ALIAS") && strings.TrimSpace(eff.ModelAlias) != "" {
			alias = strings.TrimSpace(eff.ModelAlias)
		}
		return preset, "hf", preset.HFRepo, preset.FileName, alias
	}
	return preset, eff.ModelSource, eff.ModelHFRepo, eff.ModelName, eff.ModelAlias
}

// ModelDeployment returns the resolved preset and active model deployment details.
func (m *Manager) ModelDeployment() (config.ModelPreset, string, string, string, string) {
	return m.resolveModelDeployment(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveKVDtype(st config.BotStateData, eff config.EffectiveEnv) string {
	if kv, ok := config.NormalizeKVDtype(st.KVDtype); ok {
		return kv
	}
	if raw := strings.TrimSpace(eff.BasaltKVCache); raw != "" {
		if kv, ok := config.NormalizeKVDtype(raw); ok {
			return kv
		}
		return raw
	}
	return "int8"
}

// KVDtype returns the effective KV cache dtype resolved from bot state and deployment env.
func (m *Manager) KVDtype() string {
	return m.resolveKVDtype(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveRAGEnabled(st config.BotStateData, eff config.EffectiveEnv) bool {
	if rag, ok := config.NormalizeRAGEnabled(st.RAGEnabled); ok {
		return rag == "1"
	}
	if rag, ok := config.NormalizeRAGEnabled(eff.LlamaRAGEnabled); ok {
		return rag == "1"
	}
	return true
}

// RAGEnabled reports whether the companion llama.cpp Embedding+Reranker gateway is enabled.
func (m *Manager) RAGEnabled() bool {
	return m.resolveRAGEnabled(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveComfyUIEnabled(st config.BotStateData, eff config.EffectiveEnv) bool {
	if v, ok := config.NormalizeComfyUIEnabled(st.ComfyUIEnabled); ok {
		return v == "1"
	}
	if v, ok := config.NormalizeComfyUIEnabled(eff.ComfyUIEnabled); ok {
		return v == "1"
	}
	return false
}

// ComfyUIEnabled reports whether the companion ComfyUI co-resident service is enabled.
func (m *Manager) ComfyUIEnabled() bool {
	return m.resolveComfyUIEnabled(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveComfyUIPacks(st config.BotStateData, eff config.EffectiveEnv) string {
	if packs, ok := config.NormalizeComfyUIPacks(st.ComfyUIPacks); ok {
		return packs
	}
	if packs, ok := config.NormalizeComfyUIPacks(eff.ComfyUIPacks); ok {
		return packs
	}
	return "all"
}

// ComfyUIPacks returns the effective ComfyUI model bundle selection ('all'|'adult_omni'|'omni_img'|'adult'|'anime'|'photo'|'qwen_image'|'qwen_image_unc'|'noobai'|'none'...).
func (m *Manager) ComfyUIPacks() string {
	return m.resolveComfyUIPacks(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveAudioEnabled(st config.BotStateData, eff config.EffectiveEnv) bool {
	if v, ok := config.NormalizeAudioEnabled(st.AudioEnabled); ok {
		return v == "1"
	}
	if v, ok := config.NormalizeAudioEnabled(eff.AudioEnabled); ok {
		return v == "1"
	}
	return false
}

// AudioEnabled reports whether the companion Qwen3-ASR/TTS audio service is enabled.
func (m *Manager) AudioEnabled() bool {
	return m.resolveAudioEnabled(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveAudioPacks(st config.BotStateData, eff config.EffectiveEnv) string {
	if packs, ok := config.NormalizeAudioPacks(st.AudioPacks); ok {
		return packs
	}
	if packs, ok := config.NormalizeAudioPacks(eff.AudioPacks); ok {
		return packs
	}
	return "standard"
}

// AudioPacks returns the effective Audio pack selection ('standard'|'full'|'asr'|'tts').
func (m *Manager) AudioPacks() string {
	return m.resolveAudioPacks(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveAudioResidency(st config.BotStateData, eff config.EffectiveEnv) string {
	if r, ok := config.NormalizeAudioResidency(st.AudioResidency); ok {
		return r
	}
	if r, ok := config.NormalizeAudioResidency(eff.AudioResidency); ok {
		return r
	}
	return "ondemand"
}

// AudioResidency returns the effective Audio VRAM residency mode ('ondemand'|'resident').
func (m *Manager) AudioResidency() string {
	return m.resolveAudioResidency(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}

func (m *Manager) resolveSingleSlotBoost(st config.BotStateData, eff config.EffectiveEnv) bool {
	if v, ok := config.NormalizeSingleSlotBoost(st.SingleSlotBoost); ok {
		return v == "1"
	}
	if v, ok := config.NormalizeSingleSlotBoost(eff.BasaltSingleSlotBoost); ok {
		return v == "1"
	}
	return false
}

// SingleSlotBoost reports whether single-slot wide speculative boost is enabled.
func (m *Manager) SingleSlotBoost() bool {
	return m.resolveSingleSlotBoost(m.state.Snapshot(), m.cfg.EffectiveDeployment())
}
