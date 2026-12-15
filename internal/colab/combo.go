package colab

import (
	"fmt"

	"colab-g4-tgbot/internal/config"
)

// EnsureValidModelComfyCombo auto-corrects MXFP8 weights when ComfyUI is enabled so
// co-residency never aborts in boot_g4.py. Context-aware per rule #413:
// adult/unbound packs -> unbound-nvfp4-q8ple, official SFW -> official-nvfp4.
func (m *Manager) EnsureValidModelComfyCombo() (string, error) {
	if m == nil || !m.ComfyUIEnabled() {
		return "", nil
	}
	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	preset, _, mRepo, mName, _ := m.ModelDeployment()
	isMX8 := config.IsMXFP8Model(mName, mRepo) ||
		(!st.ModelPresetSelected && config.IsMXFP8Model(preset.FileName, preset.HFRepo))
	if !isMX8 {
		return "", nil
	}
	packs := st.ComfyUIPacks
	if packs == "" {
		packs = eff.ComfyUIPacks
	}
	targetID, label := "official-nvfp4", "官方 NVFP4 (34.4G)"
	if config.ComfyUIPacksIsAdult(packs) || config.IsUnboundModel(preset.ID, mName, mRepo) {
		targetID, label = "unbound-nvfp4-q8ple", "无审查 NVFP4 (44.6G)"
	}
	if err := m.state.Update(func(d *config.BotStateData) {
		d.ModelPreset = targetID
		d.ModelPresetSelected = true
	}); err != nil {
		return "", err
	}
	return fmt.Sprintf("已自动切换至%s以配合 ComfyUI(%s)", label, packs), nil
}
