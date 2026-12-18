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
	packs := st.ComfyUIPacks
	if packs == "" {
		packs = eff.ComfyUIPacks
	}
	targetID, label, needed := config.ResolveComfyModelCorrection(preset.ID, mName, mRepo, packs, st.ModelPresetSelected)
	if !needed {
		return "", nil
	}
	if err := m.state.Update(func(d *config.BotStateData) {
		d.ModelPreset = targetID
		d.ModelPresetSelected = true
	}); err != nil {
		return "", err
	}
	return fmt.Sprintf("已自动切换至%s以配合 ComfyUI(%s)", label, packs), nil
}
