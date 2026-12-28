package bot

import (
	"fmt"
	"strings"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

// Single source of truth for GPU VRAM and NVMe disk budgets (mirrors boot_g4.py).
const (
	gpuTotalVRAMGiB            = 95.6
	usableDiskGiB              = 185.0 // Colab G4 /content overlay (~236G total, ~50G OS/CUDA/venvs)
	llmMuseGlimmerNVFP4VRAMGiB = 20.0
	llmMuseGlimmerNVFP4DiskGB  = 19.3
	llmNVFP4VRAMGiB            = 32.0
	llmMXFP8VRAMGiB            = 57.6
	llmMXFP8DiskGB             = 61.9
	llmNVFP4Q8PLEDiskGB        = 44.6
	llmNVFP4DiskGB             = 34.4
	ragFullVRAMGiB             = 10.5
	ragCompactVRAMGiB          = 7.5
	ragFullDiskGB              = 8.7
	ragCompactDiskGB           = 6.8
	audioPerModelVRAMGiB       = 4.3
	audioPerModelDiskGB        = 4.5
	audioOnDemandVRAMGiB       = 6.0
	audioWorkingVRAMMinGiB     = 16.0
)

var (
	comfyImagePackOrder = []string{"qwen_image_unc", "qwen_image", "noobai"}
	comfyVideoPackOrder = []string{"wan22_hq", "ltx25_unc"}
)

// Approximate download size in decimal GB for each individual ComfyUI pack (mirrors boot_g4.COMFYUI_PACK_SPECS).
var comfyPackDiskGB = map[string]float64{
	"qwen_image":     24.3,
	"qwen_image_unc": 24.9,
	"noobai":         7.1,
	"ltx25_unc":      37.7,
	"wan22_hq":       66.6,
}

func instanceOutputInfo(snap colab.Snapshot) string {
	if snap.MaxContextTokens <= 0 {
		return ""
	}
	return fmt.Sprintf("上下文窗口: <code>%d tokens</code>", snap.MaxContextTokens)
}

func activeSingleSlotBoost(snap colab.Snapshot, st config.BotStateData) bool {
	if v, ok := config.NormalizeSingleSlotBoost(st.SingleSlotBoost); ok {
		return v == "1"
	}
	if v, ok := config.NormalizeSingleSlotBoost(snap.Env.BasaltSingleSlotBoost); ok {
		return v == "1"
	}
	return false
}

func activeKVDtype(snap colab.Snapshot, st config.BotStateData) string {
	if kv, ok := config.NormalizeKVDtype(st.KVDtype); ok {
		return kv
	}
	if kv, ok := config.NormalizeKVDtype(snap.KVDtype); ok {
		return kv
	}
	return "int8"
}

func displayRAGAliases(snap colab.Snapshot) (string, string) {
	embedAlias := strings.TrimSpace(snap.EmbedAlias)
	if embedAlias == "" && snap.RAG != nil {
		embedAlias = strings.TrimSpace(snap.RAG.Embed.Alias)
	}
	if embedAlias == "" {
		embedAlias = "qwen3-embed"
	}
	rerankAlias := strings.TrimSpace(snap.RerankAlias)
	if rerankAlias == "" && snap.RAG != nil {
		rerankAlias = strings.TrimSpace(snap.RAG.Rerank.Alias)
	}
	if rerankAlias == "" {
		rerankAlias = "qwen3-rerank"
	}
	return embedAlias, rerankAlias
}

func activeRAGEnabled(snap colab.Snapshot, st config.BotStateData) bool {
	if rag, ok := config.NormalizeRAGEnabled(st.RAGEnabled); ok {
		return rag == "1"
	}
	if snap.RAG != nil {
		return snap.RAG.Enabled
	}
	if snap.EmbedAlias != "" || snap.RerankAlias != "" {
		return snap.RAGEnabled
	}
	if strings.Contains(snap.EngineFeatures, "RAG 关") {
		return false
	}
	return true
}

func ragStatusDot(ok bool) string {
	if ok {
		return "🟢"
	}
	return "🔴"
}

func ragSummaryLine(snap colab.Snapshot, st config.BotStateData) string {
	embedAlias, rerankAlias := displayRAGAliases(snap)
	if snap.RAG != nil && snap.RAG.Enabled {
		if snap.RAG.Embed.Alias != "" {
			embedAlias = snap.RAG.Embed.Alias
		}
		if snap.RAG.Rerank.Alias != "" {
			rerankAlias = snap.RAG.Rerank.Alias
		}
		return fmt.Sprintf("RAG: %s <code>%s</code> · %s <code>%s</code>",
			ragStatusDot(snap.RAG.Embed.OK), tgapi.Escape(embedAlias),
			ragStatusDot(snap.RAG.Rerank.OK), tgapi.Escape(rerankAlias))
	}
	if activeRAGEnabled(snap, st) {
		return fmt.Sprintf("RAG: ⚪ 已启用 (<code>%s</code> · <code>%s</code>)",
			tgapi.Escape(embedAlias), tgapi.Escape(rerankAlias))
	}
	return "RAG: ⚪ 关闭"
}

func activeComfyUIEnabled(snap colab.Snapshot, st config.BotStateData) bool {
	if v, ok := config.NormalizeComfyUIEnabled(st.ComfyUIEnabled); ok {
		return v == "1"
	}
	if snap.ComfyUI != nil {
		return snap.ComfyUI.Enabled
	}
	return snap.ComfyUIEnabled
}

func activeComfyUIPacks(snap colab.Snapshot, st config.BotStateData) string {
	if p, ok := config.NormalizeComfyUIPacks(st.ComfyUIPacks); ok {
		return p
	}
	if snap.ComfyUI != nil && snap.ComfyUI.Packs != "" {
		return snap.ComfyUI.Packs
	}
	if p, ok := config.NormalizeComfyUIPacks(snap.ComfyUIPacks); ok {
		return p
	}
	return "all"
}

func comfySummaryLine(snap colab.Snapshot, st config.BotStateData) string {
	packs := activeComfyUIPacks(snap, st)
	if snap.ComfyUI != nil && snap.ComfyUI.Enabled {
		if snap.ComfyUI.Packs != "" {
			packs = snap.ComfyUI.Packs
		}
		return fmt.Sprintf("ComfyUI: %s <code>%s</code> · 同域 <code>/</code>",
			ragStatusDot(snap.ComfyUI.OK), tgapi.Escape(comfyPackShortLabel(packs)))
	}
	if activeComfyUIEnabled(snap, st) {
		return fmt.Sprintf("ComfyUI: ⚪ 已启用 (<code>%s</code>)", tgapi.Escape(comfyPackShortLabel(packs)))
	}
	return ""
}

func activeAudioEnabled(snap colab.Snapshot, st config.BotStateData) bool {
	if v, ok := config.NormalizeAudioEnabled(st.AudioEnabled); ok {
		return v == "1"
	}
	if snap.Audio != nil {
		return snap.Audio.Enabled
	}
	return snap.AudioEnabled
}

func activeAudioPacks(snap colab.Snapshot, st config.BotStateData) string {
	if p, ok := config.NormalizeAudioPacks(st.AudioPacks); ok {
		return p
	}
	if snap.Audio != nil && snap.Audio.Packs != "" {
		if p, ok := config.NormalizeAudioPacks(snap.Audio.Packs); ok {
			return p
		}
	}
	if p, ok := config.NormalizeAudioPacks(snap.AudioPacks); ok {
		return p
	}
	return "standard"
}

func audioPackShortLabel(packs string) string {
	switch strings.ToLower(strings.TrimSpace(packs)) {
	case "standard", "":
		return "标准(ASR+TTS+克隆)"
	case "full":
		return "全套(+音色设计)"
	case "asr":
		return "仅STT(Qwen3-ASR)"
	case "tts":
		return "仅TTS(合成+克隆)"
	case "tts_basic":
		return "仅TTS(基础9音色)"
	default:
		return packs
	}
}

func activeAudioResidency(snap colab.Snapshot, st config.BotStateData) string {
	if r, ok := config.NormalizeAudioResidency(st.AudioResidency); ok {
		return r
	}
	if snap.Audio != nil && snap.Audio.Residency != "" {
		if r, ok := config.NormalizeAudioResidency(snap.Audio.Residency); ok {
			return r
		}
	}
	if r, ok := config.NormalizeAudioResidency(snap.AudioResidency); ok {
		return r
	}
	return "ondemand"
}

func audioResidencyShortLabel(r string) string {
	if strings.EqualFold(strings.TrimSpace(r), "resident") {
		return "常驻GPU · 不卸载"
	}
	return "按需加载 · 120s卸载"
}

type vramBreakdown struct {
	isMXFP8         bool
	isMuseGlimmer   bool
	ragOn           bool
	comfyOn         bool
	comfyPacks      string
	comfyTokens     []string
	llmVRAMGiB      float64
	ragVRAMGiB      float64
	comfyReserveGiB float64
}

func computeBaseVRAMBreakdown(snap colab.Snapshot, st config.BotStateData) vramBreakdown {
	presetID, _, _, modelFile := resolvedModelDetail(snap, st)
	hfRepo := snap.Env.ModelHFRepo
	if p, ok := config.LookupPreset(presetID); ok && p.FileName == modelFile {
		hfRepo = p.HFRepo
	}
	isMuse := config.IsMuseGlimmerModel(modelFile, hfRepo)
	isMXFP8 := !isMuse && config.IsMXFP8Model(modelFile, hfRepo)
	ragOn := activeRAGEnabled(snap, st)
	comfyOn := activeComfyUIEnabled(snap, st)
	comfyPacks := activeComfyUIPacks(snap, st)
	comfyTokens := comfyPackTokens(comfyPacks)

	bd := vramBreakdown{
		isMXFP8:       isMXFP8,
		isMuseGlimmer: isMuse,
		ragOn:         ragOn,
		comfyOn:       comfyOn,
		comfyPacks:    comfyPacks,
		comfyTokens:   comfyTokens,
		llmVRAMGiB:    llmNVFP4VRAMGiB,
	}
	if isMuse {
		bd.llmVRAMGiB = llmMuseGlimmerNVFP4VRAMGiB
	} else if isMXFP8 {
		bd.llmVRAMGiB = llmMXFP8VRAMGiB
	}
	if ragOn {
		if comfyOn {
			bd.ragVRAMGiB = ragCompactVRAMGiB
		} else {
			bd.ragVRAMGiB = ragFullVRAMGiB
		}
	}
	if comfyOn && len(comfyTokens) > 0 {
		bd.comfyReserveGiB = comfyReserveGiB(comfyPacks, ragOn)
	}
	return bd
}

// audioResidentBudgetConflict mirrors boot_g4.resolve_audio_residency using the shared VRAM constants.
func audioResidentBudgetConflict(snap colab.Snapshot, st config.BotStateData, packs string) string {
	models := audioPackModelCount(packs)
	if models <= 0 {
		return ""
	}
	audioGiB := float64(models) * audioPerModelVRAMGiB
	bd := computeBaseVRAMBreakdown(snap, st)
	remaining := gpuTotalVRAMGiB - bd.llmVRAMGiB - bd.ragVRAMGiB - bd.comfyReserveGiB - audioGiB
	if remaining >= audioWorkingVRAMMinGiB {
		return ""
	}
	var tags []string
	if bd.isMXFP8 {
		tags = append(tags, "MXFP8")
	}
	if bd.comfyOn && bd.comfyReserveGiB > 0 {
		tags = append(tags, fmt.Sprintf("ComfyUI预留%.0fG", bd.comfyReserveGiB))
	}
	prefix := ""
	if len(tags) > 0 {
		prefix = strings.Join(tags, "+") + " "
	}
	return fmt.Sprintf("%s显存预算不足：模型%.1fG + RAG%.1fG + 常驻语音%.1fG(%d模型) 仅剩%.1fG < 16G 工作区",
		prefix, bd.llmVRAMGiB, bd.ragVRAMGiB, audioGiB, models, remaining)
}

func audioResidencyConflictWarning(snap colab.Snapshot, st config.BotStateData) string {
	if !activeAudioEnabled(snap, st) || activeAudioResidency(snap, st) != "resident" {
		return ""
	}
	reason := audioResidentBudgetConflict(snap, st, activeAudioPacks(snap, st))
	if reason == "" {
		return ""
	}
	return "⚠️ " + reason + "（启动时将自动降级为按需加载；也可手动切回按需）"
}

// comfyPackDiskGiB computes deduplicated download size in GB across selected ComfyUI packs.
func comfyPackDiskGiB(packs string) float64 {
	tokens := comfyPackTokens(packs)
	has := map[string]bool{}
	total := 0.0
	for _, t := range tokens {
		has[t] = true
		total += comfyPackDiskGB[t]
	}
	// Qwen-Image 2.1 SFW & Uncensored share Qwen3-VL-8B INT8 (9.35G) + VAE (0.68G) = ~10.0G.
	if has["qwen_image"] && has["qwen_image_unc"] {
		total -= 10.0
	}
	if total < 0 {
		return 0
	}
	return total
}

// resourceEstimate summarizes predicted GPU VRAM, elastic KV room, and NVMe disk footprint for the current combo.
type resourceEstimate struct {
	TotalVRAMGiB    float64
	LLMVRAMGiB      float64
	RAGVRAMGiB      float64
	ComfyReserveGiB float64
	AudioVRAMGiB    float64
	KVFreeGiB       float64
	DiskTotalGiB    float64
	DiskLimitGiB    float64
	VRAMLevel       string // "🟢 充裕" / "🟡 偏紧" / "🔴 会挤爆"
	DiskLevel       string // "🟢 充裕" / "🟡 偏紧" / "🔴 会爆盘"
	Warnings        []string
}

func estimateComboResources(snap colab.Snapshot, st config.BotStateData) resourceEstimate {
	_, _, _, modelFile := resolvedModelDetail(snap, st)
	bd := computeBaseVRAMBreakdown(snap, st)
	audioOn := activeAudioEnabled(snap, st)
	audioPacks := activeAudioPacks(snap, st)
	audioRes := activeAudioResidency(snap, st)
	activeKV := activeKVDtype(snap, st)

	est := resourceEstimate{
		TotalVRAMGiB:    gpuTotalVRAMGiB,
		LLMVRAMGiB:      bd.llmVRAMGiB,
		RAGVRAMGiB:      bd.ragVRAMGiB,
		ComfyReserveGiB: bd.comfyReserveGiB,
		DiskLimitGiB:    usableDiskGiB,
	}

	// 1. LLM Disk
	if bd.isMuseGlimmer {
		est.DiskTotalGiB += llmMuseGlimmerNVFP4DiskGB
	} else if bd.isMXFP8 {
		est.DiskTotalGiB += llmMXFP8DiskGB
	} else {
		lowFile := strings.ToLower(modelFile)
		if strings.Contains(lowFile, "q8ple") || strings.Contains(lowFile, "q8_0") {
			est.DiskTotalGiB += llmNVFP4Q8PLEDiskGB
		} else {
			est.DiskTotalGiB += llmNVFP4DiskGB
		}
	}

	// 2. RAG Disk
	if bd.ragOn {
		if bd.comfyOn {
			est.DiskTotalGiB += ragCompactDiskGB
		} else {
			est.DiskTotalGiB += ragFullDiskGB
		}
	}

	// 3. ComfyUI Disk
	if bd.comfyOn && len(bd.comfyTokens) > 0 {
		est.DiskTotalGiB += comfyPackDiskGiB(bd.comfyPacks)
	}

	// 4. Audio VRAM & Disk
	if audioOn {
		nModels := audioPackModelCount(audioPacks)
		est.DiskTotalGiB += float64(nModels) * audioPerModelDiskGB
		if audioRes == "resident" {
			est.AudioVRAMGiB = float64(nModels) * audioPerModelVRAMGiB
		} else if !bd.comfyOn {
			// On-demand spawns temporary ~6G worker on demand (shared with ComfyUI reserve if enabled).
			est.AudioVRAMGiB = audioOnDemandVRAMGiB
		}
	}

	est.KVFreeGiB = gpuTotalVRAMGiB - est.LLMVRAMGiB - est.RAGVRAMGiB - est.ComfyReserveGiB - est.AudioVRAMGiB

	switch {
	case bd.isMXFP8 && bd.comfyOn:
		est.VRAMLevel = "🔴 显存冲突"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🔴 MXFP8 (%.1fG VRAM) 不能与生图/视频共卡，应用时会自动回切 NVFP4", llmMXFP8VRAMGiB))
	case est.KVFreeGiB < 8.0:
		est.VRAMLevel = "🔴 显存会挤爆"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🔴 剩余 KV 仅 %.1fG（&lt;8G），极易 OOM；请关闭 RAG、改语音为按需加载或减少重视频组合", est.KVFreeGiB))
	case est.KVFreeGiB < 14.0:
		est.VRAMLevel = "🟡 显存偏紧"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🟡 剩余 KV 约 %.1fG，建议 KV 用 nvfp4；若跑 Wan2.2 720p 建议关 RAG", est.KVFreeGiB))
	default:
		est.VRAMLevel = "🟢 显存充裕"
	}

	if activeKV == "fp16" && bd.comfyOn && est.KVFreeGiB < 20.0 {
		est.Warnings = append(est.Warnings, "🟡 共卡场景选 fp16 KV 会缩短上下文窗口，建议改 nvfp4 KV")
	}

	switch {
	case est.DiskTotalGiB > usableDiskGiB:
		est.DiskLevel = "🔴 磁盘会爆盘"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🔴 预计权重 %.1fG 超过 Colab 可用盘 (~%.0fG)，下载必然爆盘！请精简视频/生图多选", est.DiskTotalGiB, usableDiskGiB))
	case est.DiskTotalGiB > 145.0:
		est.DiskLevel = "🟡 磁盘偏紧"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🟡 预计权重 %.1fG（上限 ~%.0fG），下载缓存空间紧张，建议只保留 1 个视频模型", est.DiskTotalGiB, usableDiskGiB))
	default:
		est.DiskLevel = "🟢 磁盘充裕"
	}

	if warn := audioResidencyConflictWarning(snap, st); warn != "" {
		est.Warnings = append(est.Warnings, tgapi.Escape(strings.TrimSpace(warn)))
	}
	return est
}

func formatResourceBudgetBlock(est resourceEstimate) []string {
	parts := []string{fmt.Sprintf("对话 %.1fG", est.LLMVRAMGiB)}
	if est.RAGVRAMGiB > 0 {
		parts = append(parts, fmt.Sprintf("RAG %.1fG", est.RAGVRAMGiB))
	}
	if est.ComfyReserveGiB > 0 {
		parts = append(parts, fmt.Sprintf("生图视频预留 %.0fG", est.ComfyReserveGiB))
	}
	if est.AudioVRAMGiB > 0 {
		parts = append(parts, fmt.Sprintf("语音 %.1fG", est.AudioVRAMGiB))
	}
	kvDisp := est.KVFreeGiB
	if kvDisp < 0 {
		kvDisp = 0
	}
	lines := []string{
		fmt.Sprintf("📊 <b>资源预估 (G4 %.1fG VRAM / ~%.0fG 可用盘)</b>", est.TotalVRAMGiB, est.DiskLimitGiB),
		fmt.Sprintf("显存: %s · %s · 剩余KV <code>~%.1fG</code>", est.VRAMLevel, strings.Join(parts, " + "), kvDisp),
		fmt.Sprintf("磁盘: %s · 预计总权重 <code>~%.1fG / %.0fG</code>", est.DiskLevel, est.DiskTotalGiB, est.DiskLimitGiB),
	}
	lines = append(lines, est.Warnings...)
	return lines
}

func comfyTokenFeatureDesc(id string) string {
	switch id {
	case "qwen_image_unc":
		return "<b>Qwen图·无审查</b> (25G·BF16·免HF)｜全能生图+原生指令改图，中文排版强，4步加速，支持模型 LoRA"
	case "qwen_image":
		return "<b>Qwen图 2.1</b> (24G·BF16·免HF)｜正常版全能生图+原生改图，中英文文字渲染天花板，8步出图，支持模型 LoRA"
	case "noobai":
		return "<b>NoobAI 二次元</b> (7G·V-Pred·免HF)｜强角色/画师标签遵循，高质量二次元主力，支持 UNet+CLIP LoRA（禁商用）"
	case "wan22_hq":
		return "<b>Wan2.2 FP16</b> (67G·无声·免HF)｜开源画质天花板，图生视频/两段式文生视频，支持 LoRA 与 4步草稿"
	case "ltx25_unc":
		return "<b>LTX2.5 音视频</b> (38G·带同步音频·免HF)｜22B v1.1 FP8，4-8步极速出片最长20s，原生人声/音效同步"
	default:
		return tgapi.Escape(id)
	}
}

func isComfyPackToken(p string) bool {
	p = strings.TrimSpace(strings.ToLower(p))
	for _, id := range comfyImagePackOrder {
		if p == id {
			return true
		}
	}
	for _, id := range comfyVideoPackOrder {
		if p == id {
			return true
		}
	}
	return false
}

func comfySelectionMatchesMembers(selected map[string]bool, want []string) bool {
	if len(selected) != len(want) {
		return false
	}
	for _, p := range want {
		if !selected[p] {
			return false
		}
	}
	return true
}

// canonicalComfySelection turns a token selection back into a canonical pack string,
// reusing config's authoritative meta-pack table.
func canonicalComfySelection(selected map[string]bool) string {
	for _, metaID := range config.ComfyMetaCanonicalOrder() {
		if comfySelectionMatchesMembers(selected, config.ComfyMetaPackMembers(metaID)) {
			return metaID
		}
	}
	var parts []string
	for _, id := range append(append([]string{}, comfyImagePackOrder...), comfyVideoPackOrder...) {
		if selected[id] {
			parts = append(parts, id)
		}
	}
	if len(parts) == 0 {
		return "none"
	}
	return strings.Join(parts, ",")
}

func toggleComfyPack(current, target string) string {
	target = strings.TrimSpace(strings.ToLower(target))
	if !isComfyPackToken(target) {
		return current
	}
	selected := map[string]bool{}
	for _, t := range comfyPackTokens(current) {
		if t != "" && t != "none" {
			selected[t] = true
		}
	}
	if selected[target] {
		delete(selected, target)
	} else {
		selected[target] = true
	}
	return canonicalComfySelection(selected)
}

func comfyPackTokens(packs string) []string {
	return config.ExpandComfyUIPacks(packs)
}

// comfyReserveGiB mirrors boot_g4 photo/heavy/wan720 VRAM reserve selection.
func comfyReserveGiB(packs string, ragOn bool) float64 {
	heavy := config.ComfyUIPacksHasHeavyVideo(packs)
	wan720 := config.ComfyUIPacksIsWan720(packs)
	switch {
	case wan720:
		if ragOn {
			return 42.0
		}
		return 52.0
	case heavy:
		if ragOn {
			return 36.0
		}
		return 42.0
	default:
		if ragOn {
			return 28.0
		}
		return 32.0
	}
}

func comfyTokenShortLabel(id string) string {
	switch id {
	case "qwen_image_unc":
		return "Qwen图·无审查"
	case "qwen_image":
		return "Qwen图 2.1"
	case "noobai":
		return "NoobAI 二次元"
	case "wan22_hq":
		return "Wan2.2 FP16"
	case "ltx25_unc":
		return "LTX2.5 音视频"
	default:
		return id
	}
}

func comfyCustomPacksLabel(packs string) string {
	tokens := comfyPackTokens(packs)
	if len(tokens) == 0 {
		return "仅空壳 (不拉权重)"
	}
	parts := make([]string, 0, len(tokens))
	for _, t := range tokens {
		parts = append(parts, comfyTokenShortLabel(t))
	}
	return strings.Join(parts, " + ")
}

func comfyPackShortLabel(packs string) string {
	switch packs {
	case "adult", "adult_fp8":
		return "成人满血 (Qwen图无审查+NoobAI+Wan2.2 FP16)"
	case "adult_img", "omni_img":
		return "轻快无审查双图 (Qwen图无审查+NoobAI)"
	case "anime":
		return "方案C 二次元 (NoobAI-XL V-Pred + Wan 720p)"
	case "photo":
		return "方案D 写实 (Qwen图无审查 + Wan 720p)"
	case "all":
		return "正常全套 (Qwen图2.1+LTX-2.5音视频)"
	case "adult_omni":
		return "无审查全能带声 (Qwen图无审查+LTX2.5音视频)"
	case "qwen_image":
		return "Qwen-Image 2.1 (中文/改图 BF16)"
	case "qwen_image_unc":
		return "Qwen-Image 2.1 无审查 (4步全能)"
	case "ltx25", "ltx25_unc":
		return "LTX-2.5 音视频 (免HF)"
	case "none":
		return "仅空壳 (不拉权重)"
	case "noobai":
		return "NoobAI-XL V-Pred (二次元生图)"
	case "wan22_hq", "wan22_fp8":
		return "Wan2.2 14B FP16 (720p 视频)"
	default:
		return comfyCustomPacksLabel(packs)
	}
}

func comfyPackDisplayLabel(packs string) string {
	switch packs {
	case "adult", "adult_fp8":
		return "成人满血 (Qwen图无审查 + NoobAI + Wan2.2 14B FP16 480p · 99G · 免HF)"
	case "adult_img", "omni_img":
		return "轻快无审查双图 (Qwen-Image 2.1 无审查 + NoobAI 二次元 · 32G · 免HF)"
	case "anime":
		return "方案C 二次元 (NoobAI-XL V-Pred + Wan2.2 FP16 720p · 52G 预留 · 免HF)"
	case "photo":
		return "方案D 写实 (Qwen-Image 2.1 无审查 + Wan2.2 FP16 720p · 52G 预留 · 免HF)"
	case "all":
		return "正常全套 (Qwen-Image 2.1 + LTX-2.5 音视频 · 62G · 免HF)"
	case "adult_omni":
		return "无审查全能带声 (Qwen-Image 2.1 无审查 4步 + LTX-2.5 音视频 · 63G · 免HF)"
	case "qwen_image":
		return "Qwen-Image 2.1 Turbo BF16 (~24G · 中文排版/改图 · 免HF)"
	case "qwen_image_unc":
		return "Qwen-Image 2.1 无审查 Omni BF16 (~25G · 4步生图+改图 · 免HF)"
	case "ltx25", "ltx25_unc":
		return "LTX-2.5 v1.1 音视频 (FP8 · 38G · 免HF)"
	case "none":
		return "仅空壳 (仅启 ComfyUI 服务，不自动拉模型)"
	case "noobai":
		return "NoobAI-XL V-Pred 二次元生图 (~7G · 免HF)"
	case "wan22_hq", "wan22_fp8":
		return "Wan2.2 14B FP16 视频 (~66.6G · 免HF)"
	default:
		return "自定义组合 (" + comfyCustomPacksLabel(packs) + ")"
	}
}

func audioPackModelCount(packs string) int {
	groups := map[string][]string{
		"standard":   {"qwen3-asr", "qwen3-tts", "qwen3-tts-clone"},
		"full":       {"qwen3-asr", "qwen3-tts", "qwen3-tts-clone", "qwen3-tts-design"},
		"asr":        {"qwen3-asr"},
		"tts":        {"qwen3-tts", "qwen3-tts-clone"},
		"tts_basic":  {"qwen3-tts"},
		"tts_design": {"qwen3-tts-design"},
	}
	knownModels := map[string]bool{"qwen3-asr": true, "qwen3-tts": true, "qwen3-tts-clone": true, "qwen3-tts-design": true}
	seen := map[string]bool{}
	for _, part := range strings.Split(strings.TrimSpace(strings.ToLower(packs)), ",") {
		p := strings.TrimSpace(part)
		if p == "" || p == "none" {
			continue
		}
		if g, ok := groups[p]; ok {
			for _, m := range g {
				seen[m] = true
			}
		} else if knownModels[p] {
			seen[p] = true
		}
	}
	return len(seen)
}
