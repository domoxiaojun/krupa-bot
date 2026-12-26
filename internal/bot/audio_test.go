package bot

import (
	"strings"
	"testing"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
)

func TestAudioNormalization(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
	if !strings.Contains(body, "ASR / TTS") || !strings.Contains(body, "常驻显存") {
		t.Fatalf("unexpected audio card body:\n%s", body)
	}
	if kb == nil || len(kb.InlineKeyboard) < 4 {
		t.Fatalf("expected audio pack + residency buttons in keyboard")
	}

	// Conflict warnings for resident mode + MXFP8 or ComfyUI
	mxfp8Snap := colab.Snapshot{
		HealthOK:       true,
		AudioEnabled:   true,
		AudioPacks:     "standard",
		AudioResidency: "resident",
		Env:            colab.EnvStatus{ModelHFRepo: "jesdga/Qwen4-35B-A3B-Basalt"},
	}
	varSt := config.BotStateData{ModelPreset: "official-mxfp8", AudioEnabled: "1", AudioPacks: "standard", AudioResidency: "resident"}
	if warn := audioResidencyConflictWarning(mxfp8Snap, varSt); !strings.Contains(warn, "MXFP8") {
		t.Fatalf("expected MXFP8 conflict warning, got %q", warn)
	}
	comfySnap := colab.Snapshot{
		HealthOK:       true,
		AudioEnabled:   true,
		AudioPacks:     "standard",
		AudioResidency: "resident",
		Env:            colab.EnvStatus{ModelHFRepo: "Qwen/Qwen4-35B-A3B-NVFP4"},
	}
	comfySt := config.BotStateData{ModelPreset: "official-nvfp4", ComfyUIEnabled: "1", ComfyUIPacks: "adult", RAGEnabled: "0", AudioEnabled: "1", AudioPacks: "standard", AudioResidency: "resident"}
	if warn := audioResidencyConflictWarning(comfySnap, comfySt); !strings.Contains(warn, "ComfyUI") {
		t.Fatalf("expected ComfyUI conflict warning, got %q", warn)
	}
	// Plan B heavy video + full audio (4 models) downgrades resident; single ASR fits.
	if reason := audioResidentBudgetConflict(comfySnap, comfySt, "full"); reason == "" || !strings.Contains(reason, "42G") {
		t.Fatalf("expected Plan B full-pack budget conflict mentioning 42G reserve, got %q", reason)
	}
	if reason := audioResidentBudgetConflict(comfySnap, comfySt, "asr"); reason != "" {
		t.Fatalf("expected single ASR resident to fit Plan B reserve, got %q", reason)
	}
	// MXFP8 + RAG + standard (3 models) conflicts; full pack without RAG fits on NVFP4.
	if reason := audioResidentBudgetConflict(mxfp8Snap, varSt, "standard"); reason == "" || !strings.Contains(reason, "MXFP8") {
		t.Fatalf("expected MXFP8+RAG budget conflict, got %q", reason)
	}
	if reason := audioResidentBudgetConflict(comfySnap, comfySt, "full"); reason == "" {
		t.Fatalf("expected full pack conflict with ComfyUI adult")
	}
	// Other subpages must mention audio component state
	if others := modelOtherComponentsLine(snap, st, "llm"); !strings.Contains(others, "🎙 语音开") {
		t.Fatalf("expected LLM subpage other-components to include audio, got %q", others)
	}

	// Toggle button UX: when audio is ON, bottom button must be off (no green checkmark);
	// when audio is OFF, bottom button must be on (audio:set:on) so users can re-enable it.
	if kb.InlineKeyboard[3][0].CallbackData != "audio:set:off" || strings.Contains(kb.InlineKeyboard[3][0].Text, "✅") {
		t.Fatalf("expected uncheckmarked off button when audio is on, got %+v", kb.InlineKeyboard[3][0])
	}
	offSt := st
	offSt.AudioEnabled = "0"
	_, offKB := RenderModelsAudioCard(colab.Snapshot{}, offSt)
	if offKB.InlineKeyboard[3][0].CallbackData != "audio:set:on" || strings.Contains(offKB.InlineKeyboard[3][0].Text, "关闭语音") {
		t.Fatalf("expected audio:set:on toggle button when audio is off, got %+v", offKB.InlineKeyboard[3][0])
	}
}
