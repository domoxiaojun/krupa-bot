package config

import (
	"strings"
	"testing"
)

func TestComfyUIPacksIsWan720CommaCombos(t *testing.T) {
	if !ComfyUIPacksIsWan720("anime") {
		t.Fatal("anime alone must be 720p")
	}
	if !ComfyUIPacksIsWan720("photo") {
		t.Fatal("photo alone must be 720p")
	}
	if ComfyUIPacksIsWan720("anime,illustrious") {
		t.Fatal("anime,illustrious includes Plan B illustrious and must not be 720p")
	}
	if ComfyUIPacksIsWan720("photo,krea2") {
		t.Fatal("photo,krea2 includes official krea2 and must not be 720p")
	}
	if !ComfyUIPacksIsWan720("noobai,wan22_hq") || !ComfyUIPacksIsWan720("chroma,wan22_hq") {
		t.Fatal("expanded Plan C/D packs must stay 720p")
	}
}

func TestEngineFeaturesSummaryPlanCD(t *testing.T) {
	noRAG := EffectiveEnv{ComfyUIEnabled: "1", ComfyUIPacks: "anime", LlamaRAGEnabled: "0", BasaltKVCache: "nvfp4"}
	got := noRAG.EngineFeaturesSummary()
	for _, want := range []string{"12G 会话缓存", "52G VRAM预留", "max-running 1", "--kv-pool 524288", "plan"} {
		if want == "plan" {
			continue
		}
		if !strings.Contains(got, want) {
			t.Fatalf("Plan C no-RAG summary missing %q: %s", want, got)
		}
	}
	withRAG := EffectiveEnv{ComfyUIEnabled: "1", ComfyUIPacks: "photo", LlamaRAGEnabled: "1", BasaltKVCache: "nvfp4"}
	got = withRAG.EngineFeaturesSummary()
	for _, want := range []string{"12G 会话缓存", "42G VRAM预留", "--kv-pool 393216", "RAG 精简Q6"} {
		if !strings.Contains(got, want) {
			t.Fatalf("Plan D with-RAG summary missing %q: %s", want, got)
		}
	}
	override := EffectiveEnv{ComfyUIEnabled: "1", ComfyUIPacks: "anime", LlamaRAGEnabled: "0", BasaltKVCache: "nvfp4", BasaltKVPool: "600000"}
	if !strings.Contains(override.EngineFeaturesSummary(), "--kv-pool 600000") {
		t.Fatalf("explicit BASALT_KV_POOL override not shown: %s", override.EngineFeaturesSummary())
	}
}
