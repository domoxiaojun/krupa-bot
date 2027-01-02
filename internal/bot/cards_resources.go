package bot

import (
	"fmt"
	"strings"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
	"colab-g4-tgbot/skill"
)

// Single source of truth for GPU VRAM and NVMe disk budgets (mirrors boot_g4.py).
const (
	gpuTotalVRAMGiB            = 95.6
	diskSafetyGiB              = 10.0  // boot_g4.ensure_disk_headroom_for_models
	usableDiskGiB              = 185.0 // Colab G4 /content overlay (~236G total, ~50G OS/CUDA/venvs)
	llmMuseGlimmerNVFP4VRAMGiB = 20.0
	llmNVFP4VRAMGiB            = 32.0
	llmMXFP8VRAMGiB            = 57.6
	ragFullVRAMGiB             = 10.5
	ragCompactVRAMGiB          = 7.5
	audioPerModelVRAMGiB       = 4.3
	audioOnDemandVRAMGiB       = 6.0
	audioWorkingVRAMMinGiB     = 16.0
)

var (
	comfyImagePackOrder = []string{"qwen_image_unc", "qwen_image", "anima", "illustrious", "noobai", "h3_image"}
	comfyVideoPackOrder = []string{"wan22_hq", "ltx25_unc", "h3_video", "h3_ref"}
)

// Bot choice overrides the deployment environment, just like COMFYUI_PACKS.
func activeH3Precision(snap colab.Snapshot, st config.BotStateData) string {
	raw := st.H3Precision
	if raw == "" {
		raw = snap.H3Precision
	}
	p, ok := catalog.H3Precision(raw)
	if !ok {
		p, _ = catalog.H3Precision("quality")
	}
	return p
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

func gib(n int64) float64 { return float64(n) / (1 << 30) }

func comfyPackDiskGiB(packs, precision string) float64 {
	return gib(catalog.MediaBytes(comfyPackTokens(packs), precision))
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

	// Match boot's missing-byte accounting. Convert only after deduplicating and summing.
	fallback := int64(35_000_000_000)
	switch {
	case bd.isMuseGlimmer:
		fallback = 21_000_000_000
	case bd.isMXFP8:
		fallback = 62_000_000_000
	case strings.Contains(strings.ToLower(modelFile), "q8"):
		fallback = 45_000_000_000
	}
	disk := catalog.Size(modelFile, fallback)
	if bd.ragOn {
		suffix := "-Q8_0.gguf"
		if bd.comfyOn {
			suffix = "-Q6_K.gguf"
		}
		for _, name := range []string{"Qwen3-Embedding-4B", "Qwen3-Reranker-4B"} {
			disk += catalog.Size(name+suffix, 0)
		}
	}
	if bd.comfyOn {
		disk += catalog.MediaBytes(bd.comfyTokens, activeH3Precision(snap, st))
	}
	if audioOn {
		models := audioModels(audioPacks)
		nModels := len(models)
		for name := range models {
			disk += catalog.Size(name, 0)
		}
		if audioRes == "resident" {
			est.AudioVRAMGiB = float64(nModels) * audioPerModelVRAMGiB
		} else if !bd.comfyOn {
			// On-demand spawns temporary ~6G worker on demand (shared with ComfyUI reserve if enabled).
			est.AudioVRAMGiB = audioOnDemandVRAMGiB
		}
	}

	est.DiskTotalGiB = gib(disk)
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
	case est.DiskTotalGiB+diskSafetyGiB > usableDiskGiB:
		est.DiskLevel = "🔴 磁盘会爆盘"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🔴 权重 %.1f GiB + 10 GiB 下载余量超过预计可用盘 %.0f GiB，请减少模型", est.DiskTotalGiB, usableDiskGiB))
	case est.DiskTotalGiB > 145.0:
		est.DiskLevel = "🟡 磁盘偏紧"
		est.Warnings = append(est.Warnings, fmt.Sprintf("🟡 预计权重 %.1f GiB（可用约 %.0f GiB），下载缓存空间紧张，建议只保留 1 个视频模型", est.DiskTotalGiB, usableDiskGiB))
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
		fmt.Sprintf("📊 <b>资源预估 (G4 %.1fG VRAM / ~%.0f GiB 可用盘)</b>", est.TotalVRAMGiB, est.DiskLimitGiB),
		fmt.Sprintf("显存: %s · %s · 剩余KV <code>~%.1fG</code>", est.VRAMLevel, strings.Join(parts, " + "), kvDisp),
		fmt.Sprintf("磁盘: %s · 预计总权重 <code>~%.1f / %.0f GiB</code> · 下载另留 10 GiB", est.DiskLevel, est.DiskTotalGiB, est.DiskLimitGiB),
	}
	lines = append(lines, est.Warnings...)
	return lines
}

func comfyTokenFeatureDesc(id string) string {
	switch id {
	case "anima":
		return "<b>Anima 二次元</b> · BF16 / v1.1 Aesthetic / 30步｜自然语言+标签双吃、光影构图最强（非商用）"
	case "illustrious":
		return "<b>WAI v17 二次元</b> · FP16 / 28步｜二次元无审查开箱最稳、局部重绘与海量 Illustrious LoRA"
	case "qwen_image_unc":
		return "<b>Qwen图·无审查</b> · Omni BF16 + 4步 Turbo LoRA｜中文排版、指令编辑，支持模型 LoRA"
	case "qwen_image":
		return "<b>Qwen图 2.1</b> · Turbo BF16 / 8步｜中英文文字、海报、单图改写，支持模型 LoRA"
	case "noobai":
		return "<b>NoobAI 二次元</b> · FP16 / V-Pred / 30步｜动漫角色与 e621 标签最全、局部重绘、双端 LoRA（禁商用）"
	case "wan22_hq":
		return "<b>Wan2.2 FP16</b> · 双专家 / 20步｜无声图生视频，内置二次元/NSFW LoRA 预设；文生需配生图包"
	case "ltx25_unc":
		return "<b>LTX2.5 音视频</b> · 22B FP8 / 4–8步｜文生和图生，带人声与音效，最长20秒"
	case "h3_image":
		return "<b>H3 生图</b> · 6步｜文生图、最多16图参考编辑、可选16MP；不支持蒙版"
	case "h3_video":
		return "<b>H3 FL2VA</b> · 20步有声｜0图文生、1图首帧、2图首尾帧；常规视频只选它"
	case "h3_ref":
		return "<b>H3 Ref2VA</b> · 20步有声｜参考人物/动作/声音，不锁首尾帧；与 FL2VA 互斥"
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
		if target == "h3_video" {
			delete(selected, "h3_ref")
		} else if target == "h3_ref" {
			delete(selected, "h3_video")
		}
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
	wan720 := config.LargeMediaReserve(packs)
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
	case "h3_image":
		return "H3 生图"
	case "h3_video":
		return "H3 文/图生视频"
	case "h3_ref":
		return "H3 素材参考"
	case "anima":
		return "Anima 二次元"
	case "illustrious":
		return "WAI v17 二次元"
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
	case "anime_img":
		return "二次元生图拉满 (Anima + WAI v17 + NoobAI)"
	case "anime_silent":
		return "二次元拉满·无声 (Anima+WAI v17+NoobAI + Wan 720p)"
	case "anime_audio":
		return "二次元拉满·有声 (Anima+WAI v17+NoobAI + LTX2.5)"
	case "photo":
		return "方案D 写实 (Qwen图无审查 + Wan 720p)"
	case "all":
		return "正常全套 (Qwen图2.1+LTX-2.5音视频)"
	case "adult_omni":
		return "无审查全能带声 (Qwen图无审查+LTX2.5音视频)"
	case "anima":
		return "Anima Aesthetic v1.1 (二次元 DiT)"
	case "illustrious":
		return "WAI-NSFW-Illustrious v17 (二次元 SDXL)"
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

func comfyPackDisplayLabel(packs string) string { return comfyPackShortLabel(packs) }

func audioPackModelCount(packs string) int { return len(audioModels(packs)) }
func audioModels(packs string) map[string]bool {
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
	return seen
}
