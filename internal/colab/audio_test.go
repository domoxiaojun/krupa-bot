package colab

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"colab-g4-tgbot/internal/config"
)

func TestAudioEnvAndQuickSnapshot(t *testing.T) {
	tmp := t.TempDir()
	for _, k := range []string{"AUDIO_ENABLED", "AUDIO_PACKS", "AUDIO_RESIDENCY", "COMFYUI_ENABLED", "COMFYUI_PACKS", "LLAMA_RAG_ENABLED"} {
		t.Setenv(k, "")
		_ = os.Unsetenv(k)
	}
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte("BASALT_KEY=k\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: tmp, SkillDir: tmp, Location: time.UTC, TZ: "UTC"}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(cfg, st)
	if mgr.AudioEnabled() || mgr.AudioResidency() != "ondemand" {
		t.Fatalf("unexpected audio defaults: enabled=%v residency=%q", mgr.AudioEnabled(), mgr.AudioResidency())
	}

	if err := st.Update(func(s *config.BotStateData) {
		s.ModelPreset = "unbound-nvfp4-q8ple"
		s.ModelPresetSelected = true
		s.AudioEnabled = "1"
		s.AudioPacks = "full"
		s.AudioResidency = "resident"
	}); err != nil {
		t.Fatal(err)
	}

	envMap := make(map[string]string)
	for _, kv := range mgr.buildSubprocessEnv(true, nil) {
		if k, v, ok := strings.Cut(kv, "="); ok {
			envMap[k] = v
		}
	}
	if envMap["AUDIO_ENABLED"] != "1" || envMap["COLAB_BOT_AUDIO_ENABLED"] != "1" {
		t.Fatalf("expected AUDIO_ENABLED=1 env override, got %q / %q", envMap["AUDIO_ENABLED"], envMap["COLAB_BOT_AUDIO_ENABLED"])
	}
	if envMap["AUDIO_PACKS"] != "full" || envMap["COLAB_BOT_AUDIO_PACKS"] != "full" {
		t.Fatalf("expected AUDIO_PACKS=full, got %q / %q", envMap["AUDIO_PACKS"], envMap["COLAB_BOT_AUDIO_PACKS"])
	}
	if envMap["AUDIO_RESIDENCY"] != "resident" || envMap["COLAB_BOT_AUDIO_RESIDENCY"] != "resident" {
		t.Fatalf("expected AUDIO_RESIDENCY=resident, got %q / %q", envMap["AUDIO_RESIDENCY"], envMap["COLAB_BOT_AUDIO_RESIDENCY"])
	}

	q := mgr.QuickSnapshot()
	if !q.AudioEnabled || q.AudioPacks != "full" || q.AudioResidency != "resident" {
		t.Fatalf("expected QuickSnapshot audio full/resident, got enabled=%v packs=%q residency=%q", q.AudioEnabled, q.AudioPacks, q.AudioResidency)
	}
}
