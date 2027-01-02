package bot

import (
	"fmt"
	"strconv"
	"strings"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
	"colab-g4-tgbot/skill"
)

type comboSpec struct {
	ID             string
	Label          string
	ButtonText     string
	SelectedText   string
	ModelPreset    string
	KVDtype        string
	RAGEnabled     string
	ComfyUIEnabled string
	ComfyUIPacks   string
	Toast          string
}

func (c comboSpec) Apply(st *config.BotStateData) {
	st.ModelPreset = c.ModelPreset
	st.ModelPresetSelected = true
	st.KVDtype = c.KVDtype
	st.RAGEnabled = c.RAGEnabled
	st.ComfyUIEnabled = c.ComfyUIEnabled
	if c.ComfyUIEnabled == "1" {
		st.ComfyUIPacks = c.ComfyUIPacks
		// Prevent VRAM overflow when switching into a heavy Wan2.2 preset while resident audio was active.
		if config.ComfyUIPacksHasHeavyVideo(c.ComfyUIPacks) && strings.EqualFold(strings.TrimSpace(st.AudioResidency), "resident") {
			st.AudioResidency = "ondemand"
		}
	}
}

func (c comboSpec) Matches(presetID, kv string, ragOn, comfyOn bool, comfyPacks string) bool {
	wantRAG := c.RAGEnabled == "1"
	wantComfy := c.ComfyUIEnabled == "1"
	if presetID != c.ModelPreset || kv != c.KVDtype || ragOn != wantRAG || comfyOn != wantComfy {
		return false
	}
	if wantComfy && comfyPacks != c.ComfyUIPacks {
		return false
	}
	return true
}

var builtinCombos = []comboSpec{
	{ID: "plan_h3", Label: "MiniMax H3 图 + 视频", ButtonText: "🎞 H3 图 + 视频", SelectedText: "✅ H3 图 + 视频",
		ModelPreset: "muse-glimmer-nvfp4", KVDtype: "nvfp4", RAGEnabled: "0", ComfyUIEnabled: "1", ComfyUIPacks: "h3_image,h3_video",
		Toast: "Muse + H3 生图和文/图生视频，保留 H3 精度。确认授权后热重启"},
	{
		ID:             "plan_c_anime",
		Label:          "🌸 二次元拉满 · 无声极致",
		ButtonText:     "🌸 二次元拉满·无声",
		SelectedText:   "✅ 二次元拉满·无声",
		ModelPreset:    "muse-glimmer-unbound-nvfp4",
		KVDtype:        "nvfp4",
		RAGEnabled:     "0",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "anime_silent",
		Toast:          "已选二次元拉满无声（Muse无审查 + Anima/WAI v17/NoobAI + Wan2.2 FP16 720p + 二次元NSFW LoRA），点「应用配置」生效",
	},
	{
		ID:             "plan_anime_audio",
		Label:          "🎬 二次元拉满 · 有声长片",
		ButtonText:     "🎬 二次元拉满·有声",
		SelectedText:   "✅ 二次元拉满·有声",
		ModelPreset:    "muse-glimmer-unbound-nvfp4",
		KVDtype:        "nvfp4",
		RAGEnabled:     "0",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "anime_audio",
		Toast:          "已选二次元拉满有声（Muse无审查 + Anima/WAI v17/NoobAI + LTX2.5无审查音视频），点「应用配置」生效",
	},
	{
		ID:             "plan_omni_unc",
		Label:          "🔥 无审查 · 全能带声",
		ButtonText:     "🔥 无审查 · 全能带声",
		SelectedText:   "✅ 无审查 · 全能带声",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "1",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "adult_omni",
		Toast:          "已选无审查全能带声（Qwen图无审查+LTX2.5无审查+RAG，免HF），点「应用配置」生效",
	},
	{
		ID:             "plan_a",
		Label:          "⚡ 正常 · 全能带声",
		ButtonText:     "⚡ 正常 · 全能带声",
		SelectedText:   "✅ 正常 · 全能带声",
		ModelPreset:    "official-nvfp4",
		KVDtype:        "nvfp4",
		RAGEnabled:     "1",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "all",
		Toast:          "已选正常全能带声（Swift+Qwen图2.1+LTX2.5+RAG，免HF），点「应用配置」生效",
	},
	{
		ID:             "plan_d_photo",
		Label:          "📷 写实 · 720p顶配",
		ButtonText:     "📷 写实 · 720p顶配",
		SelectedText:   "✅ 写实 · 720p顶配",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "0",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "photo",
		Toast:          "已选写实 720p 顶配（Qwen图无审查+Wan2.2 FP16），点「应用配置」生效",
	},
	{
		ID:             "plan_b_adult",
		Label:          "🔞 成人经典 · 双图+Wan",
		ButtonText:     "🔞 成人经典 · 双图+Wan",
		SelectedText:   "✅ 成人经典 · 双图+Wan",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "0",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "adult",
		Toast:          "已选成人经典（Qwen图无审查+NoobAI+Wan2.2 FP16 480p），点「应用配置」生效",
	},
	{
		ID:             "plan_img_rag",
		Label:          "🎨 轻快纯生图 + RAG",
		ButtonText:     "🎨 轻快纯生图 + RAG",
		SelectedText:   "✅ 轻快纯生图 + RAG",
		ModelPreset:    "unbound-nvfp4-q8ple",
		KVDtype:        "nvfp4",
		RAGEnabled:     "1",
		ComfyUIEnabled: "1",
		ComfyUIPacks:   "omni_img",
		Toast:          "已选轻快纯生图+RAG（Qwen图无审查+NoobAI，无视频省盘），点「应用配置」生效",
	},
	{
		ID:             "pure_unbound",
		Label:          "🔓 纯对话 · 无审查 MXFP8",
		ButtonText:     "🔓 纯对话 · 无审查 MXFP8",
		SelectedText:   "✅ 纯对话 · 无审查 MXFP8",
		ModelPreset:    "unbound-mxfp8",
		KVDtype:        "int8",
		RAGEnabled:     "1",
		ComfyUIEnabled: "0",
		Toast:          "已选纯对话无审查 MXFP8 满血 + RAG，点「应用配置」生效",
	},
	{
		ID:             "pure_mxfp8",
		Label:          "⚡ 纯对话 · 正常 MXFP8",
		ButtonText:     "⚡ 纯对话 · 正常 MXFP8",
		SelectedText:   "✅ 纯对话 · 正常 MXFP8",
		ModelPreset:    "official-mxfp8",
		KVDtype:        "int8",
		RAGEnabled:     "1",
		ComfyUIEnabled: "0",
		Toast:          "已选纯对话正常 MXFP8 满血 + RAG，点「应用配置」生效",
	},
}

func lookupComboSpec(id string) (comboSpec, bool) {
	if id == "plan_anime_silent" {
		id = "plan_c_anime"
	}
	for _, c := range builtinCombos {
		if c.ID == id {
			return c, true
		}
	}
	return comboSpec{}, false
}

func resolvedModelPresetID(snap colab.Snapshot, st config.BotStateData) string {
	id := st.ModelPreset
	if id == "" {
		id = snap.Preset.ID
	}
	if migrated, ok := config.MigrateLegacyPresetID(id); ok {
		id = migrated
	}
	if id != "" {
		return id
	}
	if len(config.BuiltinModelPresets) > 0 {
		return config.BuiltinModelPresets[0].ID
	}
	return "official-mxfp8"
}

func isBuiltinModelFile(fileName string) bool {
	for _, p := range config.BuiltinModelPresets {
		if p.FileName == fileName {
			return true
		}
	}
	return false
}

func hasCustomModelOverride(snap colab.Snapshot, st config.BotStateData) bool {
	return !st.ModelPresetSelected && snap.ModelName != "" && !isBuiltinModelFile(snap.ModelName)
}

func resolvedModelDetail(snap colab.Snapshot, st config.BotStateData) (presetID, shortLabel, detailDesc, fileName string) {
	presetID = resolvedModelPresetID(snap, st)
	preset, ok := config.LookupPreset(presetID)
	if !ok && snap.Preset.ID != "" {
		preset = snap.Preset
		ok = true
	}
	if ok {
		shortLabel = preset.Label
		detailDesc = preset.Desc
		if detailDesc == "" {
			detailDesc = preset.Label
		}
		fileName = preset.FileName
	} else {
		shortLabel = presetID
		detailDesc = presetID
		fileName = snap.ModelName
	}
	if hasCustomModelOverride(snap, st) {
		shortLabel = snap.ModelName
		detailDesc = snap.ModelName + " (自定义权重)"
		fileName = snap.ModelName
	}
	return presetID, shortLabel, detailDesc, fileName
}

// resolvedModelIdentity resolves the desired (hfRepo, alias) consistently from (snap, st),
// prioritizing st.ModelPreset so UI cards and configApplyStatus reflect preset switches immediately
// while preserving custom .env MODEL_NAME / MODEL_HF_REPO / MODEL_ALIAS overrides when unselected.
func resolvedModelIdentity(snap colab.Snapshot, st config.BotStateData) (hfRepo, alias string) {
	snapRepo := strings.TrimSpace(snap.ModelHFRepo)
	if snapRepo == "" {
		snapRepo = strings.TrimSpace(snap.Env.ModelHFRepo)
	}
	snapAlias := strings.TrimSpace(snap.ModelAlias)
	if snapAlias == "" {
		snapAlias = strings.TrimSpace(snap.Env.ModelAlias)
	}
	if hasCustomModelOverride(snap, st) {
		if snapAlias == "" {
			snapAlias = displayModelAlias(snap)
		}
		return snapRepo, snapAlias
	}
	presetID := resolvedModelPresetID(snap, st)
	preset, ok := config.LookupPreset(presetID)
	if !ok && snap.Preset.ID != "" {
		preset = snap.Preset
		ok = true
	}
	if ok {
		if st.ModelPresetSelected {
			return preset.HFRepo, preset.Alias
		}
		snapMatchesPreset := (snap.Preset.ID == preset.ID && (snap.ModelName == "" || snap.ModelName == preset.FileName)) ||
			(st.ModelPreset == "" && snap.Preset.ID == "")
		if snapMatchesPreset {
			repo := preset.HFRepo
			if snapRepo != "" {
				repo = snapRepo
			}
			al := preset.Alias
			if snapAlias != "" {
				al = snapAlias
			}
			return repo, al
		}
		return preset.HFRepo, preset.Alias
	}
	if snapAlias == "" {
		snapAlias = displayModelAlias(snap)
	}
	return snapRepo, snapAlias
}

// detectActiveCombo returns the exact matching combo ID and concise Chinese label.
func detectActiveCombo(snap colab.Snapshot, st config.BotStateData) (id string, label string) {
	if hasCustomModelOverride(snap, st) {
		return "", "🧩 自定义组合"
	}
	presetID := resolvedModelPresetID(snap, st)
	kv := activeKVDtype(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)

	for _, c := range builtinCombos {
		if c.Matches(presetID, kv, ragOn, comfyOn, comfyPacks) {
			return c.ID, c.Label
		}
	}
	return "", "🧩 自定义组合"
}

func isInstanceOnline(snap colab.Snapshot) bool {
	return snap.HealthOK || snap.ModelsOK || (snap.SSHRoute != nil && snap.SSHRoute.OK) || (snap.Hardware != nil && snap.Hardware.OK)
}

// configApplyStatus compares saved configuration against live instance telemetry (.boot_ready / health)
// so users can immediately tell whether edits are offline, in sync, or waiting for a hot restart.
func configApplyStatus(snap colab.Snapshot, st config.BotStateData) (text string, hasDrift bool) {
	if snap.Task.Running {
		name := strings.TrimSpace(snap.Task.Name)
		if name == "" {
			name = "运维任务"
		}
		return fmt.Sprintf("🔄 任务执行中 (%s)，完成后生效", name), false
	}
	if !isInstanceOnline(snap) {
		return "⚪ 当前离线 · 下次「🚀 部署启动」自动生效", false
	}

	var diffs []string
	wantKV := activeKVDtype(snap, st)
	wantRAG := activeRAGEnabled(snap, st)
	wantComfy := activeComfyUIEnabled(snap, st)
	wantPacks := activeComfyUIPacks(snap, st)
	wantAudio := activeAudioEnabled(snap, st)
	wantAudioPacks := activeAudioPacks(snap, st)
	wantAudioRes := activeAudioResidency(snap, st)
	wantSingleSlot := activeSingleSlotBoost(snap, st)
	_, _, _, wantModel := resolvedModelDetail(snap, st)
	wantHFRepo, wantAlias := resolvedModelIdentity(snap, st)
	wan720Active := wantComfy && config.LargeMediaReserve(wantPacks)

	if snap.Hardware != nil && snap.Hardware.Services != nil && snap.Hardware.Services.BootReady != nil {
		br := snap.Hardware.Services.BootReady
		if brModel := strings.TrimSpace(br.Model); brModel != "" && wantModel != "" && brModel != wantModel {
			diffs = append(diffs, "对话模型")
		}
		if brKV, ok := config.NormalizeKVDtype(br.KVDtype); ok && brKV != wantKV {
			diffs = append(diffs, "KV精度")
		}
		if wantRAG != br.RAGEnabled {
			diffs = append(diffs, "RAG")
		}
		if wantComfy != br.ComfyUIEnabled {
			diffs = append(diffs, "ComfyUI")
		} else if wantComfy && br.ComfyUIEnabled {
			if config.HasH3(wantPacks) && activeH3Precision(snap, st) != br.H3Precision {
				diffs = append(diffs, "H3精度")
			}
			livePacks := strings.TrimSpace(br.ComfyUIPacks)
			if norm, ok := config.NormalizeComfyUIPacks(livePacks); ok {
				livePacks = norm
			}
			if livePacks != "" && wantPacks != livePacks {
				diffs = append(diffs, "生图视频包")
			}
		}
		if wantAudio != br.AudioEnabled {
			diffs = append(diffs, "语音")
		} else if wantAudio && br.AudioEnabled {
			liveAP := strings.TrimSpace(br.AudioPacks)
			if norm, ok := config.NormalizeAudioPacks(liveAP); ok {
				liveAP = norm
			}
			if liveAP != "" && wantAudioPacks != liveAP {
				diffs = append(diffs, "语音包")
			}
			liveAR := strings.TrimSpace(br.AudioResidency)
			if norm, ok := config.NormalizeAudioResidency(liveAR); ok {
				liveAR = norm
			} else if liveAR == "" {
				liveAR = "ondemand"
			}
			if wantAudioRes != liveAR {
				diffs = append(diffs, "语音驻留")
			}
		}
		modelSrc := strings.TrimSpace(snap.Env.ModelSource)
		if modelSrc == "" {
			modelSrc = strings.TrimSpace(snap.ModelSource)
		}
		if br.HFRepo != "" && (modelSrc == "" || strings.EqualFold(modelSrc, "hf")) && wantHFRepo != "" &&
			!strings.EqualFold(strings.TrimSpace(br.HFRepo), wantHFRepo) {
			diffs = append(diffs, "权重仓库")
		}
		if br.Alias != "" && wantAlias != "" && strings.TrimSpace(br.Alias) != wantAlias {
			diffs = append(diffs, "模型别名")
		}
		if br.MaxRunning > 0 && wantSingleSlot != br.SingleSlotBoost && !(wan720Active && br.MaxRunning == 1) {
			diffs = append(diffs, "单槽提速")
		}
		if br.TunnelMode != "" && snap.Env.TunnelMode != "" {
			wantT := strings.ToLower(strings.TrimSpace(snap.Env.TunnelMode))
			gotT := strings.ToLower(strings.TrimSpace(br.TunnelMode))
			if gotT != wantT && !(gotT == "both" && (wantT == "cf" || wantT == "ssh")) {
				diffs = append(diffs, "隧道模式")
			}
		}
		if brPool := strings.TrimSpace(br.KVPool); brPool != "" {
			wantPool := strings.TrimSpace(snap.Env.BasaltKVPool)
			isAuto := wantPool == "" || strings.EqualFold(wantPool, "auto")
			if isAuto {
				audioOnDemand := wantAudio && wantAudioRes != "resident"
				heavyVideo := wantComfy && config.ComfyUIPacksHasHeavyVideo(wantPacks)
				wantPool = config.ResolveDefaultKVPool(wantComfy, heavyVideo, wan720Active, wantRAG, audioOnDemand, wantKV)
				if snap.MaxContextTokens > 0 && br.MaxRunning > 0 {
					if targetN, err := strconv.ParseInt(wantPool, 10, 64); err == nil && targetN > 0 {
						capN := int64(br.MaxRunning) * int64(snap.MaxContextTokens)
						if capN > 0 && targetN > capN {
							aligned := (capN / 256) * 256
							if aligned < 256 {
								aligned = 256
							}
							wantPool = strconv.FormatInt(aligned, 10)
						}
					}
				}
			} else if strings.EqualFold(wantPool, "full") && wantComfy {
				audioOnDemand := wantAudio && wantAudioRes != "resident"
				heavyVideo := config.ComfyUIPacksHasHeavyVideo(wantPacks)
				wantPool = config.ResolveDefaultKVPool(wantComfy, heavyVideo, wan720Active, wantRAG, audioOnDemand, wantKV)
			}
			normBr := config.NormalizeKVPoolValue(brPool)
			normWant := config.NormalizeKVPoolValue(wantPool)
			if normWant != "" && normBr != normWant {
				diffs = append(diffs, "KV底限")
			}
		}
		if len(diffs) > 0 {
			return fmt.Sprintf("🟡 有未生效改动 (%s) · 点「🔄 应用配置」", strings.Join(diffs, "/")), true
		}
		return "🟢 运行中且配置一致", false
	}

	if wantAlias != "" && len(snap.Models) > 0 {
		found := false
		for _, m := range snap.Models {
			if m == wantAlias {
				found = true
				break
			}
		}
		if !found {
			diffs = append(diffs, "模型/别名")
		}
	}
	if snap.RAG != nil && wantRAG != snap.RAG.Enabled {
		diffs = append(diffs, "RAG")
	}
	if snap.ComfyUI != nil {
		if wantComfy != snap.ComfyUI.Enabled {
			diffs = append(diffs, "ComfyUI")
		} else if wantComfy && snap.ComfyUI.Enabled {
			if config.HasH3(wantPacks) && activeH3Precision(snap, st) != snap.ComfyUI.H3Precision {
				diffs = append(diffs, "H3精度")
			}
			livePacks := strings.TrimSpace(snap.ComfyUI.Packs)
			if norm, ok := config.NormalizeComfyUIPacks(livePacks); ok {
				livePacks = norm
			}
			if livePacks != "" && wantPacks != livePacks {
				diffs = append(diffs, "生图视频包")
			}
		}
	}
	if snap.Audio != nil {
		if wantAudio != snap.Audio.Enabled {
			diffs = append(diffs, "语音")
		} else if wantAudio && snap.Audio.Enabled {
			liveAP := strings.TrimSpace(snap.Audio.Packs)
			if norm, ok := config.NormalizeAudioPacks(liveAP); ok {
				liveAP = norm
			}
			if liveAP != "" && wantAudioPacks != liveAP {
				diffs = append(diffs, "语音包")
			}
			liveAR := strings.TrimSpace(snap.Audio.Residency)
			if norm, ok := config.NormalizeAudioResidency(liveAR); ok {
				liveAR = norm
			} else if liveAR == "" {
				liveAR = "ondemand"
			}
			if wantAudioRes != liveAR {
				diffs = append(diffs, "语音驻留")
			}
		}
	}
	if len(diffs) > 0 {
		return fmt.Sprintf("🟡 有未生效改动 (%s) · 点「🔄 应用配置」", strings.Join(diffs, "/")), true
	}
	return "🟢 实例在线 · 修改后点「🔄 应用配置」", false
}

func formatEngineQuotaLine(features, activeKV string) string {
	raw := strings.TrimSpace(features)
	if raw == "" {
		return ""
	}
	dupKV := strings.ToLower(strings.TrimSpace(activeKV)) + " kv"
	var kept []string
	for _, part := range strings.Split(raw, " · ") {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		low := strings.ToLower(p)
		if low == dupKV || strings.HasPrefix(p, "RAG ") || p == "RAG 关" || strings.HasPrefix(p, "ComfyUI(") {
			continue
		}
		kept = append(kept, p)
	}
	return strings.Join(kept, " · ")
}

func replaceLeadingIcon(label, icon string) string {
	if _, rest, ok := strings.Cut(label, " "); ok && rest != "" {
		return icon + " " + rest
	}
	return icon + " " + label
}

func modelOtherComponentsLine(snap colab.Snapshot, st config.BotStateData, skip string) string {
	_, shortModel, _, _ := resolvedModelDetail(snap, st)
	activeKV := activeKVDtype(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)

	var parts []string
	if skip != "llm" {
		parts = append(parts, fmt.Sprintf("🧠 %s · %s KV", shortModel, activeKV))
	}
	if skip != "comfy" {
		if comfyOn {
			parts = append(parts, "🎨 "+comfyPackShortLabel(comfyPacks))
		} else {
			parts = append(parts, "🎨 媒体关")
		}
	}
	if skip != "audio" {
		if audioOn {
			parts = append(parts, fmt.Sprintf("🎙 语音开(%s·%s)", audioPackShortLabel(audioPacks), audioResidencyShortLabel(audioRes)))
		} else {
			parts = append(parts, "🎙 语音关")
		}
	}
	if skip != "rag" {
		if ragOn {
			if comfyOn {
				parts = append(parts, "🔎 RAG 开(Q6)")
			} else {
				parts = append(parts, "🔎 RAG 开(Q8)")
			}
		} else {
			parts = append(parts, "🔎 RAG 关")
		}
	}
	return strings.Join(parts, " · ")
}

// RenderModelsCard builds the Layer-3 Models & Plans Hub with clean 2-column mobile-friendly layout.
func RenderModelsCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	var b strings.Builder
	b.WriteString("<b>🎛 模型与方案</b>\n\n")

	comboID, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	_, _, modelDesc, _ := resolvedModelDetail(snap, st)
	activeKV := activeKVDtype(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)
	embedAlias, rerankAlias := displayRAGAliases(snap)

	ragText := "⚪ 关闭"
	if ragOn {
		if comfyOn {
			ragText = fmt.Sprintf("🟢 开启 · 精简 Q6 (%s + %s)", embedAlias, rerankAlias)
		} else {
			ragText = fmt.Sprintf("🟢 开启 · 标准 Q8 (%s + %s)", embedAlias, rerankAlias)
		}
	}
	comfyText := "⚪ 关闭（纯文字对话）"
	if comfyOn {
		comfyText = "🟢 开启 · " + comfyPackShortLabel(comfyPacks)
		if config.HasH3(comfyPacks) {
			comfyText += "\n" + h3PrecisionLine(comfyPacks, activeH3Precision(snap, st))
		}
	}
	audioText := "⚪ 关闭"
	if audioOn {
		audioText = fmt.Sprintf("🟢 开启 · %s（%s）", audioPackShortLabel(audioPacks), audioResidencyShortLabel(audioRes))
	}
	hfStatusText := "⚪ 未登录（内置模型均默认免授权）"
	if snap.Env.HasHFToken {
		if snap.Env.HFUsername != "" {
			hfStatusText = fmt.Sprintf("🟢 已登录 (@%s)", snap.Env.HFUsername)
		} else {
			hfStatusText = "🟢 已配置 HF Token"
		}
	}

	statusLines := []string{
		"<b>📋 当前配置清单</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		fmt.Sprintf("🧠 对话: %s · <code>%s KV</code> · <code>%s</code>",
			tgapi.Escape(modelDesc), tgapi.Escape(activeKV), tgapi.Escape(displayModelAliasForState(snap, st))),
		fmt.Sprintf("🎨 媒体: %s", tgapi.Escape(comfyText)),
		fmt.Sprintf("🎙 语音: %s", tgapi.Escape(audioText)),
		fmt.Sprintf("🔎 RAG: %s", tgapi.Escape(ragText)),
		fmt.Sprintf("🤗 HF 授权: %s", tgapi.Escape(hfStatusText)),
	}
	if quota := formatEngineQuotaLine(snap.EngineFeatures, activeKV); quota != "" {
		statusLines = append(statusLines, fmt.Sprintf("⚙️ 显存配额: <code>%s</code>", tgapi.Escape(quota)))
	}
	if snap.MaxContextTokens > 0 {
		statusLines = append(statusLines, fmt.Sprintf("📏 上下文窗口: <code>%d tokens</code>", snap.MaxContextTokens))
	}
	if snap.Hardware != nil && snap.Hardware.Host != nil && len(snap.Hardware.Host.ModelFiles) > 1 {
		statusLines = append(statusLines, fmt.Sprintf("💾 磁盘权重: %d 个文件（共 <code>%s</code>，切换自动清理）",
			len(snap.Hardware.Host.ModelFiles), formatDiskG(snap.Hardware.Host.ModelBytes)))
	}
	if p := st.Pinned; p.Model != "" {
		saved := st
		if restorePin(&saved) {
			_, label, _, _ := resolvedModelDetail(snap, saved)
			summary := label + " · " + p.KV + " KV · " + modelOtherComponentsLine(snap, saved, "llm")
			if p.Comfy == "1" && config.HasH3(p.Packs) {
				summary += " · " + h3PrecisionLine(p.Packs, activeH3Precision(snap, saved))
			}
			statusLines = append(statusLines, "📌 置顶："+tgapi.Escape(summary))
		}
	}
	statusLines = append(statusLines, "")
	statusLines = append(statusLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(statusLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📚 一键整套方案 · 保存后点应用配置</b>",
		"• <b>🌸 二次元拉满·无声 / 🎬 二次元拉满·有声</b>（推荐）：Muse 无审查(20G) + 生图三件套(Anima v1.1 + WAI v17 + NoobAI) + 单选 Wan2.2 FP16 720p(含二次元NSFW LoRA) 或 LTX2.5 音视频",
		"• <b>🎞 MiniMax H3</b>：Muse + 生图编辑 + FL2VA 文/图生有声视频，关闭 RAG。另选 Ref2VA 可换成素材参考。请先核对 H3 许可。",
		"• <b>🔥 无审查·全能带声 / ⚡ 正常·全能带声</b>：Swift NVFP4 + Qwen图(无审查/正常) + LTX2.5音视频 + RAG",
		"• <b>🔞 成人经典 / 📷 写实 720p</b>：Qwen图无审查 (+ NoobAI) + Wan2.2 FP16；纯生图可在媒体页选「无审查双图」",
		"• <b>🔓/⚡ 纯对话 MXFP8</b>：MXFP8 最高精度独享显存 + 完整 Q8 RAG（关闭生图视频）",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	comboBtn := func(id string, defaultStyle string) tgapi.InlineKeyboardButton {
		spec, _ := lookupComboSpec(id)
		btn := tgapi.InlineKeyboardButton{Text: spec.ButtonText, CallbackData: "combo:" + spec.ID, Style: defaultStyle}
		if comboID == spec.ID {
			btn.Text = spec.SelectedText
			btn.Style = "success"
		}
		return btn
	}

	hfBtnLabel := "🤗 HF 授权"
	if snap.Env.HasHFToken && snap.Env.HFUsername != "" {
		hfBtnLabel = "🤗 HF 已登录"
	}

	pin := tgapi.InlineKeyboardButton{Text: "📌 置顶当前组合", CallbackData: "pin:save"}
	if st.Pinned.Model != "" {
		pin = tgapi.InlineKeyboardButton{Text: "📌 恢复置顶组合", CallbackData: "pin:load", Style: "primary"}
	}
	rows := [][]tgapi.InlineKeyboardButton{
		{pin, comboBtn("plan_h3", "")},
		{comboBtn("plan_c_anime", "primary"), comboBtn("plan_anime_audio", "")},
		{comboBtn("plan_omni_unc", ""), comboBtn("plan_a", "")},
		{comboBtn("plan_b_adult", ""), comboBtn("plan_d_photo", "")},
		{comboBtn("pure_unbound", ""), comboBtn("pure_mxfp8", "")},
		{
			{Text: "🧠 对话模型 / KV", CallbackData: "tab:models:llm"},
			{Text: "🔎 知识库检索 (RAG)", CallbackData: "tab:models:rag"},
		},
		{
			{Text: "🎙 语音合成 / 识别", CallbackData: "tab:models:audio"},
			{Text: "🎨 生图与视频 / 精度", CallbackData: "tab:models:comfy"},
		},
		{
			{Text: hfBtnLabel, CallbackData: "hf:panel"},
			{Text: "🧹 清理闲置模型", CallbackData: "act:prune_models"},
		},
		{
			{Text: "🔄 应用配置 (热重启)", CallbackData: "act:restart_basalt", Style: "primary"},
			{Text: "🔨 更新推理引擎", CallbackData: "act:rebuild_basalt"},
		},
	}
	kb := appendNav(rows)
	if st.Pinned.Model != "" {
		kb.InlineKeyboard[len(kb.InlineKeyboard)-1][1] = tgapi.InlineKeyboardButton{Text: "📌 替换 / 取消置顶", CallbackData: "pin:manage"}
	}
	return b.String(), kb
}

// RenderModelsLLMCard builds Layer-4 sub-page for selecting LLM weights & KV cache precision.
func RenderModelsLLMCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	presetID, _, modelDesc, modelFile := resolvedModelDetail(snap, st)
	activeKV := activeKVDtype(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	singleSlot := activeSingleSlotBoost(snap, st)
	wantHFRepo, wantAlias := resolvedModelIdentity(snap, st)
	isMuse := config.IsMuseGlimmerModel(modelFile, wantHFRepo)
	boostModeLabel := "关闭 (默认多槽并发)"
	if singleSlot {
		if isMuse {
			boostModeLabel = "已开启 (1槽 · --spec 16 解锁 32/64x 宽验证)"
		} else {
			boostModeLabel = "已开启 (1槽 · --spec 32 宽验证提速)"
		}
	}

	var b strings.Builder
	b.WriteString("<b>🧠 对话模型与上下文缓存 (KV)</b>\n\n")

	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		fmt.Sprintf("对话模型: %s", tgapi.Escape(modelDesc)),
		fmt.Sprintf("KV 缓存: <code>%s</code> · 别名 <code>%s</code>", tgapi.Escape(activeKV), tgapi.Escape(wantAlias)),
		fmt.Sprintf("单槽提速: <code>%s</code>", tgapi.Escape(boostModeLabel)),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "llm"))),
	}
	if comfyOn {
		infoLines = append(infoLines, "⚠️ 生图 (ComfyUI) 已开启，选 MXFP8 会自动关闭媒体，选 Muse NVFP4 可为 H3 留出更多显存。")
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📖 各模型特性对比</b>",
		"• <b>⚡ Swift 正常版</b>：中英文对话、写作、编程；🔓 Heretic 为多语言变体，🛡 Cyber 偏代码分析。",
		"• <b>💎 Muse Glimmer 1.5</b>：30B 稠密，约20 GiB 显存，H3 共卡优先。原版与 Unbound 使用相同精度。",
		"• <b>模型精度</b>：MXFP8 约58 GiB 显存，优先对话精度；NVFP4 约32 GiB（Swift），适合共卡。Q8 PLE 另用主机内存。",
		"• <b>🚀 单槽提速</b>：单请求宽验证，其他请求排队；重媒体默认收窄并发。",
		"• <b>KV 缓存</b>：只影响上下文，不改变模型权重。NVFP4 最省、INT8 均衡、FP16 占用最高；实际可用长度受共卡负载影响。",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	presetBtn := func(id string) tgapi.InlineKeyboardButton {
		p, ok := config.LookupPreset(id)
		if !ok {
			return tgapi.InlineKeyboardButton{Text: id, CallbackData: "model:set:" + id}
		}
		btn := tgapi.InlineKeyboardButton{Text: p.Label, CallbackData: "model:set:" + p.ID}
		if p.ID == presetID && !hasCustomModelOverride(snap, st) {
			btn.Text = replaceLeadingIcon(p.Label, "✅")
			btn.Style = "success"
		}
		btn.Text += fmt.Sprintf(" · %.1f GiB", gib(catalog.Size(p.FileName, 0)))
		return btn
	}

	rows := [][]tgapi.InlineKeyboardButton{
		{presetBtn("muse-glimmer-unbound-nvfp4"), presetBtn("muse-glimmer-nvfp4")},
		{presetBtn("cyber-mxfp8"), presetBtn("cyber-nvfp4-q8ple")},
		{presetBtn("unbound-mxfp8"), presetBtn("unbound-nvfp4-q8ple")},
		{presetBtn("official-mxfp8"), presetBtn("official-nvfp4")},
	}
	kvLabels := map[string]string{
		"nvfp4": "超长 nvfp4",
		"int8":  "均衡 int8",
		"fp16":  "无损 fp16",
	}
	var kvRow []tgapi.InlineKeyboardButton
	for _, opt := range config.BuiltinKVDtypes {
		lbl := kvLabels[opt.ID]
		if lbl == "" {
			lbl = opt.Label
		}
		btn := tgapi.InlineKeyboardButton{Text: lbl, CallbackData: "kv:set:" + opt.ID}
		if opt.ID == activeKV {
			btn.Text = "✅ " + lbl
			btn.Style = "success"
		}
		kvRow = append(kvRow, btn)
	}
	rows = append(rows, kvRow)
	boostBtn := tgapi.InlineKeyboardButton{
		Text:         "🚀 单槽提速: 关 (点此开启)",
		CallbackData: "single_slot:set:1",
	}
	if singleSlot {
		boostBtn = tgapi.InlineKeyboardButton{
			Text:         "✅ 单槽提速: 开 (1槽宽验证)",
			CallbackData: "single_slot:set:0",
			Style:        "success",
		}
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{boostBtn})
	return b.String(), appendModelSubNav(rows)
}

// comfySelectionView unifies common ComfyUI selection state shared by Image, Video, and Combined Comfy cards.
type comfySelectionView struct {
	comboLabel  string
	applyStatus string
	comfyOn     bool
	comfyPacks  string
	tokens      []string
	selected    map[string]bool
	imgSel      []string
	vidSel      []string
}

func buildComfySelectionView(snap colab.Snapshot, st config.BotStateData) comfySelectionView {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	tokens := comfyPackTokens(comfyPacks)
	selected := make(map[string]bool, len(tokens))
	for _, t := range tokens {
		selected[t] = true
	}
	var imgSel, vidSel []string
	for _, id := range comfyImagePackOrder {
		if selected[id] {
			imgSel = append(imgSel, comfyTokenShortLabel(id))
		}
	}
	for _, id := range comfyVideoPackOrder {
		if selected[id] {
			vidSel = append(vidSel, comfyTokenShortLabel(id))
		}
	}
	return comfySelectionView{
		comboLabel:  comboLabel,
		applyStatus: applyStatus,
		comfyOn:     comfyOn,
		comfyPacks:  comfyPacks,
		tokens:      tokens,
		selected:    selected,
		imgSel:      imgSel,
		vidSel:      vidSel,
	}
}

func formatComfySelectedList(items []string, active bool, emptyLabel string) string {
	if active && len(items) > 0 {
		return strings.Join(items, "、")
	}
	return emptyLabel
}

func renderComfyToggleRows(order []string, cbPrefix string, active bool, selected map[string]bool) [][]tgapi.InlineKeyboardButton {
	var rows [][]tgapi.InlineKeyboardButton
	for i := 0; i < len(order); i += 2 {
		var row []tgapi.InlineKeyboardButton
		for j := i; j < min(i+2, len(order)); j++ {
			id := order[j]
			btn := tgapi.InlineKeyboardButton{Text: "⬜ " + comfyTokenShortLabel(id), CallbackData: cbPrefix + id}
			if active && selected[id] {
				btn.Text = "✅ " + comfyTokenShortLabel(id)
				btn.Style = "success"
			}
			row = append(row, btn)
		}
		rows = append(rows, row)
	}
	return rows
}

func renderComfyFeatureLines(order []string, active bool, selected map[string]bool, precision string) []string {
	lines := make([]string, 0, len(order))
	for _, id := range order {
		mark := "⬜"
		if active && selected[id] {
			mark = "✅"
		}
		lines = append(lines, fmt.Sprintf("%s %s · 单包 %.1f GiB", mark, comfyTokenFeatureDesc(id), gib(catalog.MediaBytes([]string{id}, precision))))
	}
	return lines
}

func renderComfyMediaSubCard(snap colab.Snapshot, st config.BotStateData, kind string) (string, *tgapi.InlineKeyboardMarkup) {
	v := buildComfySelectionView(snap, st)
	isImage := kind == "image"

	title := "<b>🎬 视频模型自定义</b>\n\n"
	order := comfyVideoPackOrder
	cbPrefix := "comfy:toggle_vid:"
	featTitle := "<b>📖 视频模型特性对照（点下方按钮切换，建议单选省盘）</b>"
	clearCB, clearOffLbl, clearDoneLbl := "comfy:clear:video", "⚪ 关闭全部视频", "✅ 视频已关闭"
	crossBtn := tgapi.InlineKeyboardButton{Text: "🖼 去选生图模型", CallbackData: "tab:models:image"}
	extraBtn := tgapi.InlineKeyboardButton{Text: "🤗 HF 授权管理", CallbackData: "hf:panel"}
	kindEmpty := len(v.vidSel) == 0

	var infoLines []string
	if isImage {
		title = "<b>🖼 生图模型自定义</b>\n\n"
		order = comfyImagePackOrder
		cbPrefix = "comfy:toggle_img:"
		featTitle = "<b>📖 生图模型特性对照（点下方按钮可多选 / 取消）</b>"
		clearCB, clearOffLbl, clearDoneLbl = "comfy:clear:image", "⚪ 关闭全部生图", "✅ 生图已关闭"
		crossBtn = tgapi.InlineKeyboardButton{Text: "🎬 去选视频模型", CallbackData: "tab:models:video"}
		extraBtn = tgapi.InlineKeyboardButton{Text: "🧩 快捷预设", CallbackData: "tab:models:comfy"}
		kindEmpty = len(v.imgSel) == 0
		infoLines = []string{
			"<b>📋 当前配置</b>",
			fmt.Sprintf("总方案: <b>%s</b> · %s", tgapi.Escape(v.comboLabel), tgapi.Escape(v.applyStatus)),
			"🖼 生图已选: " + tgapi.Escape(formatComfySelectedList(v.imgSel, v.comfyOn, "（已关闭 / 未选）")),
			"🎬 视频已选: " + tgapi.Escape(formatComfySelectedList(v.vidSel, v.comfyOn, "（未选）")),
		}
	} else {
		infoLines = []string{
			"<b>📋 当前配置</b>",
			fmt.Sprintf("总方案: <b>%s</b> · %s", tgapi.Escape(v.comboLabel), tgapi.Escape(v.applyStatus)),
			"🎬 视频已选: " + tgapi.Escape(formatComfySelectedList(v.vidSel, v.comfyOn, "（已关闭 / 未选）")),
			"🖼 生图已选: " + tgapi.Escape(formatComfySelectedList(v.imgSel, v.comfyOn, "（未选）")),
		}
		if v.comfyOn && v.selected["ltx25_unc"] && v.selected["wan22_hq"] {
			infoLines = append(infoLines, "⚠️ 同时选 LTX-2.5 与 Wan2.2 会保留两套视频（两包约97 GiB），建议单选")
		}
		if v.comfyOn && v.selected["wan22_hq"] && !config.ComfyUIPacksIsWan720(v.comfyPacks) {
			infoLines = append(infoLines, "ℹ️ Wan2.2 FP16 混选重型生图(Qwen/H3)与其他生图或混选视频时默认 480p；仅配单图或纯二次元生图(Anima/WAI/NoobAI)且单选 Wan 时自动启用 720p")
		}
	}
	infoLines = append(infoLines, tgapi.Escape(modelOtherComponentsLine(snap, st, "comfy")), h3PrecisionLine(v.comfyPacks, activeH3Precision(snap, st)))
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	var b strings.Builder
	b.WriteString(title)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")
	featLines := append([]string{featTitle}, renderComfyFeatureLines(order, v.comfyOn, v.selected, activeH3Precision(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(featLines, "\n")))

	rows := renderComfyToggleRows(order, cbPrefix, v.comfyOn, v.selected)
	clearBtn := tgapi.InlineKeyboardButton{Text: clearOffLbl, CallbackData: clearCB}
	if !v.comfyOn || kindEmpty {
		clearBtn.Text = clearDoneLbl
		clearBtn.Style = "success"
	}
	offAllBtn := tgapi.InlineKeyboardButton{Text: "🛑 关闭生图+视频", CallbackData: "comfy:set:off"}
	if !v.comfyOn {
		offAllBtn.Text = "✅ 媒体已全关"
		offAllBtn.Style = "success"
	}
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{h3PrecisionButton(), {Text: "🎞 H3 图 + 视频", CallbackData: "combo:plan_h3"}},
		[]tgapi.InlineKeyboardButton{clearBtn, offAllBtn},
		[]tgapi.InlineKeyboardButton{crossBtn, extraBtn},
	)
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsImageCard builds a dedicated Layer-4 sub-page for selecting image models.
func RenderModelsImageCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	return renderComfyMediaSubCard(snap, st, "image")
}

// RenderModelsVideoCard builds a dedicated Layer-4 sub-page for selecting video models.
func RenderModelsVideoCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	return renderComfyMediaSubCard(snap, st, "video")
}

// RenderModelsComfyCard builds Layer-4 sub-page for selecting ComfyUI image/video model packs
// as fine-grained independent toggles, plus one-click presets for convenience.
func RenderModelsComfyCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	v := buildComfySelectionView(snap, st)

	status := "⚪ 已关闭（保留上次选择，点任意模型可重新开启）"
	if v.comfyOn {
		status = "🟢 已开启 · " + comfyPackDisplayLabel(v.comfyPacks)
	}
	hfNote := "⚪ 未登录"
	if snap.Env.HasHFToken {
		hfNote = "🟢 已授权"
	}
	budgetLine := "⚪ 未开启（不预留显存）"
	if v.comfyOn {
		if len(v.tokens) == 0 {
			budgetLine = "⚪ 仅空壳（未选模型，不拉取权重）"
		} else {
			budgetLine = fmt.Sprintf("ComfyUI 预留 %.0f GiB · 权重约 %.1f GiB", comfyReserveGiB(v.comfyPacks, activeRAGEnabled(snap, st)), comfyPackDiskGiB(v.comfyPacks, activeH3Precision(snap, st)))
		}
	}
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(v.comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(v.applyStatus)),
		"媒体包: " + tgapi.Escape(status),
		"🖼 生图已选: " + tgapi.Escape(formatComfySelectedList(v.imgSel, true, "（未选）")),
		"🎬 视频已选: " + tgapi.Escape(formatComfySelectedList(v.vidSel, true, "（未选）")),
		"预算估算: " + tgapi.Escape(budgetLine),
		h3PrecisionLine(v.comfyPacks, activeH3Precision(snap, st)),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "comfy"))),
		"HF 授权: " + tgapi.Escape(hfNote) + "<i>（公开下载不等于获准托管，H3 见精度页许可）</i>",
	}
	if v.selected["ltx25_unc"] && v.selected["wan22_hq"] {
		infoLines = append(infoLines, "⚠️ 同时选择 LTX-2.5 与 Wan2.2 会保留两套视频模型（两包约97 GiB）")
	}
	if len(v.tokens) == 0 {
		infoLines = append(infoLines, "ℹ️ 未选任何模型：仅启用 ComfyUI 空壳，不拉取权重")
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)

	var b strings.Builder
	b.WriteString("<b>🎨 生图与视频 (ComfyUI)</b>\n\n")
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	featLines := []string{"<b>🧩 细选自定义 · 模型特性速查（点击下方按钮任意组合）</b>", "<i>🖼 生图模型：</i>"}
	featLines = append(featLines, renderComfyFeatureLines(comfyImagePackOrder, v.comfyOn, v.selected, activeH3Precision(snap, st))...)
	featLines = append(featLines, "<i>🎬 视频模型：</i>")
	featLines = append(featLines, renderComfyFeatureLines(comfyVideoPackOrder, v.comfyOn, v.selected, activeH3Precision(snap, st))...)
	b.WriteString("<blockquote expandable>" + strings.Join(featLines, "\n") + "</blockquote>")

	presetBtn := func(label, packs string, aliases ...string) tgapi.InlineKeyboardButton {
		btn := tgapi.InlineKeyboardButton{Text: label, CallbackData: "comfy:set:" + packs}
		if v.comfyOn {
			matched := v.comfyPacks == packs
			for _, a := range aliases {
				if v.comfyPacks == a {
					matched = true
					break
				}
			}
			if matched {
				btn.Text = replaceLeadingIcon(label, "✅")
				btn.Style = "success"
			}
		}
		return btn
	}
	comfyOffBtn := tgapi.InlineKeyboardButton{Text: "⚪ 关闭生图视频", CallbackData: "comfy:set:off"}
	if !v.comfyOn {
		comfyOffBtn.Text = "✅ 关闭生图视频"
		comfyOffBtn.Style = "success"
	}

	rows := renderComfyToggleRows(comfyImagePackOrder, "comfy:toggle:", v.comfyOn, v.selected)
	rows = append(rows, renderComfyToggleRows(comfyVideoPackOrder, "comfy:toggle:", v.comfyOn, v.selected)...)
	rows = append(rows,
		[]tgapi.InlineKeyboardButton{presetBtn("🌸 二次元拉满·无声", "anime_silent"), presetBtn("🎬 二次元拉满·有声", "anime_audio")},
		[]tgapi.InlineKeyboardButton{presetBtn("🔞 成人满血", "adult", "adult_fp8"), presetBtn("🔥 无审查带声", "adult_omni")},
		[]tgapi.InlineKeyboardButton{presetBtn("📷 写实 720p", "photo"), presetBtn("🏛 正常全套", "all")},
		[]tgapi.InlineKeyboardButton{h3PrecisionButton(), presetBtn("🎨 无审查双图", "omni_img", "adult_img")},
		[]tgapi.InlineKeyboardButton{comfyOffBtn, {Text: "🤗 HF 授权管理", CallbackData: "hf:panel"}},
	)
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsRAGCard builds Layer-4 sub-page for toggling RAG embedding & rerank sidecars.
func RenderModelsRAGCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	embedAlias, rerankAlias := displayRAGAliases(snap)

	var b strings.Builder
	b.WriteString("<b>🔎 知识库检索 (RAG)</b>\n\n")

	status := "⚪ 已关闭（把 7.5–10.5 GiB 显存留给对话和生图）"
	if ragOn {
		if comfyOn {
			status = fmt.Sprintf("🟢 已开启 · 精简 Q6 (%s + %s, ~%.1fG)", embedAlias, rerankAlias, ragCompactVRAMGiB)
		} else {
			status = fmt.Sprintf("🟢 已开启 · 标准 Q8 (%s + %s, ~%.1fG)", embedAlias, rerankAlias, ragFullVRAMGiB)
		}
	}
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		"RAG 检索: " + tgapi.Escape(status),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "rag"))),
		"接口路径: <code>/v1/embeddings</code> · <code>/v1/rerank</code>",
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📖 什么时候开 / 关？</b>",
		"• <b>开启</b>：需要给知识库/文档搜索提供向量检索与重排时开启",
		"• <b>关闭</b>：不用知识库，或跑 Wan2.2 FP16 视频时建议关闭以省显存",
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	ragOnBtn := tgapi.InlineKeyboardButton{Text: "🟢 开启 RAG 检索", CallbackData: "rag:set:1"}
	ragOffBtn := tgapi.InlineKeyboardButton{Text: "⚪ 关闭 (省显存)", CallbackData: "rag:set:0"}
	if ragOn {
		ragOnBtn.Text = "✅ 开启 RAG 检索"
		ragOnBtn.Style = "success"
	} else {
		ragOffBtn.Text = "✅ 关闭 (省显存)"
		ragOffBtn.Style = "success"
	}

	rows := [][]tgapi.InlineKeyboardButton{{ragOnBtn, ragOffBtn}}
	return b.String(), appendModelSubNav(rows)
}

// RenderModelsAudioCard builds Layer-4 sub-page for toggling Qwen3-ASR + Qwen3-TTS audio sidecar.
func RenderModelsAudioCard(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	_, comboLabel := detectActiveCombo(snap, st)
	applyStatus, _ := configApplyStatus(snap, st)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)

	var b strings.Builder
	b.WriteString("<b>🎙 语音合成与识别 (ASR / TTS)</b>\n\n")

	status := "⚪ 已关闭（不下载语音模型）"
	if audioOn {
		status = "🟢 已开启 · " + audioPackShortLabel(audioPacks)
	}
	resLine := "⚡ 按需加载（空闲 120s 自动释放显存，共卡推荐）"
	if audioRes == "resident" {
		resLine = fmt.Sprintf("🚀 常驻显存（0s 冷启动，每模型占 ~%.1fG 显存）", audioPerModelVRAMGiB)
	}
	infoLines := []string{
		"<b>📋 当前配置</b>",
		fmt.Sprintf("总方案: <b>%s</b>", tgapi.Escape(comboLabel)),
		fmt.Sprintf("生效状态: %s", tgapi.Escape(applyStatus)),
		"语音组件: " + tgapi.Escape(status),
		"显存策略: " + tgapi.Escape(resLine),
		fmt.Sprintf("其他组件: %s", tgapi.Escape(modelOtherComponentsLine(snap, st, "audio"))),
		"API 路径: <code>/v1/audio/speech</code> · <code>/v1/audio/transcriptions</code>",
	}
	infoLines = append(infoLines, "")
	infoLines = append(infoLines, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	b.WriteString(tgapi.QuoteBlock(strings.Join(infoLines, "\n")) + "\n\n")

	guideLines := []string{
		"<b>📖 各语音模型与策略特性（全公开免 HF）</b>",
		"• <b>Qwen3-ASR 1.7B</b> (约4.1 GiB)：中英多语高精度语音识别",
		"• <b>Qwen3-TTS CustomVoice + Base</b> (约8.4 GiB)：9 预设音色 + 零样本声音克隆",
		"• <b>Qwen3-TTS VoiceDesign</b> (+约4.2 GiB)：用自然语言描述捏出任意新音色",
		"• <b>⚡ 按需加载</b>：空闲 120s 彻底释放显存，推荐与生图/视频共卡",
		fmt.Sprintf("• <b>🚀 常驻显存</b>：0s 响应，每模型占 ~%.1fG 显存（装不下时自动降级按需）", audioPerModelVRAMGiB),
	}
	b.WriteString(tgapi.QuoteBlock(strings.Join(guideLines, "\n")))

	mkBtn := func(label, cb string, selected bool) tgapi.InlineKeyboardButton {
		btn := tgapi.InlineKeyboardButton{Text: label, CallbackData: cb}
		if selected {
			btn.Text = "✅ " + label
			btn.Style = "success"
		}
		return btn
	}

	var toggleBtn tgapi.InlineKeyboardButton
	if audioOn {
		toggleBtn = tgapi.InlineKeyboardButton{Text: "🛑 关闭语音组件", CallbackData: "audio:set:off", Style: "danger"}
	} else {
		toggleBtn = tgapi.InlineKeyboardButton{Text: "🟢 开启语音组件", CallbackData: "audio:set:on", Style: "success"}
	}

	rows := [][]tgapi.InlineKeyboardButton{
		{
			mkBtn("🎙 标准 (识别+合成+克隆)", "audio:set:standard", audioOn && audioPacks == "standard"),
			mkBtn("✨ 全套 (+音色设计)", "audio:set:full", audioOn && audioPacks == "full"),
		},
		{
			mkBtn("🎧 仅语音转文字 (ASR)", "audio:set:asr", audioOn && audioPacks == "asr"),
			mkBtn("🗣 仅文字转语音 (TTS)", "audio:set:tts", audioOn && audioPacks == "tts"),
		},
		{
			mkBtn("⚡ 按需加载 (省显存)", "audio:residency:ondemand", audioRes == "ondemand"),
			mkBtn("🚀 常驻显存 (秒响应)", "audio:residency:resident", audioRes == "resident"),
		},
		{toggleBtn},
	}
	return b.String(), appendModelSubNav(rows)
}
