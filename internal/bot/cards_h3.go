package bot

import (
	"fmt"
	"strings"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
	"colab-g4-tgbot/skill"
)

var h3Profiles = []struct{ key, name, detail string }{
	{"quality", "高质", "BF16 图/视频 + INT8 编码，保留 FP16 视频解码"},
	{"max", "高精", "图、视频和编码均 BF16，下载最大、换入压力高"},
	{"balanced", "均衡", "INT8 图 + FP8 视频，缩小主模型，细节可能变化"},
	{"compact", "轻量", "NVFP4 图和编码 + W6A8 视频 + INT8 解码，优先省盘"},
}

var h3Components = []struct {
	label   string
	options []string
}{
	{"生图", []string{"bf16", "int8", "nvfp4", "w4a8"}},
	{"视频", []string{"bf16", "fp8", "int8", "w6a8"}},
	{"编码", []string{"bf16", "int8", "nvfp4"}},
	{"视频VAE", []string{"fp16", "int8"}},
}

func h3ProfileName(p string) string {
	for _, profile := range h3Profiles {
		if value, _ := catalog.H3Precision(profile.key); value == p {
			return profile.name
		}
	}
	return "自定义"
}

func h3PrecisionLine(packs, precision string) string {
	if !config.HasH3(packs) {
		return ""
	}
	q := strings.Split(strings.ToUpper(precision), ":")
	parts := []string{"H3 · " + h3ProfileName(precision)}
	for _, pack := range comfyPackTokens(packs) {
		switch pack {
		case "h3_image":
			parts = append(parts, "图 "+q[0])
		case "h3_video", "h3_ref":
			parts = append(parts, "视频 "+q[1], "视频VAE "+q[3])
		}
	}
	return strings.Join(append(parts, "编码 "+q[2]), " · ")
}

func h3PrecisionButton() tgapi.InlineKeyboardButton {
	return tgapi.InlineKeyboardButton{Text: "🎚 H3 精度与自定义", CallbackData: "tab:models:h3"}
}

func RenderH3Card(snap colab.Snapshot, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	v := buildComfySelectionView(snap, st)
	p := activeH3Precision(snap, st)
	q := strings.Split(p, ":")
	packs := v.comfyPacks
	active := v.comfyOn && config.HasH3(packs)
	label := "已选媒体（含其他包）"
	if !active {
		packs = "h3_image,h3_video"
		label = "示例：H3 图 + FL2VA（尚未启用）"
	}
	info := []string{"<b>🎚 MiniMax H3 · " + h3ProfileName(p) + "</b>", tgapi.Escape(v.comboLabel + " · " + v.applyStatus),
		tgapi.Escape(modelOtherComponentsLine(snap, st, "comfy")), label + "：" + tgapi.Escape(comfyCustomPacksLabel(packs)),
		h3PrecisionLine(packs, p), "图片 VAE 固定 FP16，音频 VAE 固定 FP32。图/视频共用编码器。"}
	info = append(info, formatResourceBudgetBlock(estimateComboResources(snap, st))...)
	guide := []string{"<b>媒体权重对照 · 去重后，不含对话及语音</b>"}
	var buttons []tgapi.InlineKeyboardButton
	for _, profile := range h3Profiles {
		value, _ := catalog.H3Precision(profile.key)
		size := gib(catalog.MediaBytes(comfyPackTokens(packs), value))
		guide = append(guide, fmt.Sprintf("%s %.1f GiB · %s", profile.name, size, profile.detail))
		btn := tgapi.InlineKeyboardButton{Text: profile.name, CallbackData: "h3:set:" + profile.key}
		if p == value {
			btn.Text = "✅ " + btn.Text
			btn.Style = "success"
		}
		buttons = append(buttons, btn)
	}
	guide = append(guide, "<b>逐项自定义</b>：下方显示已存值，点按循环切换；未启用项只保存偏好。",
		"主模型决定画面细节；编码影响指令和参考理解；VAE 负责还原。BF16 未量化，FP8/INT8 更小，W4A8/W6A8 为 4/6 位权重 + 8 位激活。",
		"FL2VA 单独支持文生、图生和首尾帧。Ref2VA 用于多素材参考；切换会换下载文件，不叠加画质。",
		"只改精度不启用模型。更改后热重启；共卡峰值需实测。公开下载不等于获准托管，请先核对地区和授权。")
	for j, comp := range h3Components {
		buttons = append(buttons, tgapi.InlineKeyboardButton{Text: comp.label + " " + strings.ToUpper(q[j]) + " ↻", CallbackData: fmt.Sprintf("h3:next:%d", j)})
	}
	var rows [][]tgapi.InlineKeyboardButton
	for i := 0; i < len(buttons); i += 2 {
		rows = append(rows, buttons[i:i+2])
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{{Text: "🖼 选生图", CallbackData: "tab:models:image"}, {Text: "🎬 选视频", CallbackData: "tab:models:video"}},
		[]tgapi.InlineKeyboardButton{{Text: "H3 视频许可", URL: "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"}, {Text: "H3 图片许可", URL: "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE"}})
	return tgapi.QuoteBlock(strings.Join(info, "\n")) + "\n\n" + strings.Join(guide, "\n"), appendModelSubNav(rows)
}

func nextH3Precision(current, action string) (string, bool) {
	for _, profile := range h3Profiles {
		if action == "h3:set:"+profile.key {
			return catalog.H3Precision(profile.key)
		}
	}
	q := strings.Split(current, ":")
	for i, comp := range h3Components {
		if action != fmt.Sprintf("h3:next:%d", i) {
			continue
		}
		for pos, value := range comp.options {
			if q[i] == value {
				q[i] = comp.options[(pos+1)%len(comp.options)]
				return catalog.H3Precision(strings.Join(q, ":"))
			}
		}
	}
	return "", false
}

func capturePin(snap colab.Snapshot, st config.BotStateData) config.PinnedCombo {
	flag := func(on bool) string {
		if on {
			return "1"
		}
		return "0"
	}
	return config.PinnedCombo{Model: resolvedModelPresetID(snap, st), KV: activeKVDtype(snap, st), RAG: flag(activeRAGEnabled(snap, st)),
		Comfy: flag(activeComfyUIEnabled(snap, st)), Packs: activeComfyUIPacks(snap, st), Precision: activeH3Precision(snap, st),
		Audio: flag(activeAudioEnabled(snap, st)), AudioPacks: activeAudioPacks(snap, st), Residency: activeAudioResidency(snap, st), Boost: flag(activeSingleSlotBoost(snap, st))}
}

func restorePin(st *config.BotStateData) bool {
	p := st.Pinned
	_, modelOK := config.LookupPreset(p.Model)
	_, kvOK := config.NormalizeKVDtype(p.KV)
	_, packOK := config.NormalizeComfyUIPacks(p.Packs)
	_, precisionOK := catalog.H3Precision(p.Precision)
	if !modelOK || !kvOK || !packOK || !precisionOK {
		return false
	}
	st.ModelPreset, st.ModelPresetSelected, st.KVDtype = p.Model, true, p.KV
	st.RAGEnabled, st.ComfyUIEnabled, st.ComfyUIPacks, st.H3Precision = p.RAG, p.Comfy, p.Packs, p.Precision
	st.AudioEnabled, st.AudioPacks, st.AudioResidency, st.SingleSlotBoost = p.Audio, p.AudioPacks, p.Residency, p.Boost
	return true
}
