package bot

import (
	"strings"
	"testing"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
)

func TestAudioNormalization(t *testing.T) {
	if v, ok := config.NormalizeAudioEnabled("1"); !ok || v != "1" {
		t.Fatalf("expected 1, got %q %v", v, ok)
	}
	if v, ok := config.NormalizeAudioEnabled("off"); !ok || v != "0" {
		t.Fatalf("expected 0, got %q %v", v, ok)
	}
	for _, valid := range []string{"standard", "full", "asr", "tts", "tts_basic", "qwen3-asr,qwen3-tts"} {
		if got, ok := config.NormalizeAudioPacks(valid); !ok || got == "" {
			t.Fatalf("expected valid audio pack %q, got %q %v", valid, got, ok)
		}
	}
	if _, ok := config.NormalizeAudioPacks("invalid_pack"); ok {
		t.Fatalf("expected invalid audio pack to fail")
	}
	if got, ok := config.NormalizeAudioResidency("resident"); !ok || got != "resident" {
		t.Fatalf("expected resident, got %q %v", got, ok)
	}
	if got, ok := config.NormalizeAudioResidency("ondemand"); !ok || got != "ondemand" {
		t.Fatalf("expected ondemand, got %q %v", got, ok)
	}
	if _, ok := config.NormalizeAudioResidency("invalid"); ok {
		t.Fatalf("expected invalid residency to fail")
	}
}

func TestRenderModelsAudioCardAndDrift(t *testing.T) {
	snap := colab.Snapshot{
		HealthOK:       true,
		AudioEnabled:   true,
		AudioPacks:     "standard",
		AudioResidency: "ondemand",
		Hardware: &colab.HardwareTelemetry{
			OK: true,
			Services: &colab.ServiceMetrics{
				BootReady: &colab.BootReadyInfo{
					Model:          "Qwen4-35B-A3B-MXFP8.basalt",
					KVDtype:        "int8",
					RAGEnabled:     true,
					AudioEnabled:   true,
					AudioPacks:     "standard",
					AudioResidency: "ondemand",
				},
			},
		},
	}
	st := config.BotStateData{
		ModelPreset:    "official-mxfp8",
		KVDtype:        "int8",
		RAGEnabled:     "1",
		AudioEnabled:   "1",
		AudioPacks:     "standard",
		AudioResidency: "resident",
	}

	status, drift := configApplyStatus(snap, st)
	if !drift || !strings.Contains(status, "语音驻留") {
		t.Fatalf("expected audio residency drift, got status=%q drift=%v", status, drift)
	}

	body, kb := RenderModelsAudioCard(snap, st)
	if !strings.Contains(body, "Qwen3-ASR / TTS") || !strings.Contains(body, "常驻 GPU") {
		t.Fatalf("unexpected audio card body:\n%s", body)
	}
	if kb == nil || len(kb.InlineKeyboard) < 4 {
		t.Fatalf("expected audio pack + residency buttons in keyboard")
	}
}
