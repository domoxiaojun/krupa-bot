package config

import (
	"strings"
	"testing"
)

func TestComfyUIPacksIsWan720CommaCombos(t *testing.T) {
	t.Parallel()
	if !ComfyUIPacksIsWan720("anime") {
		t.Fatal("anime alone must be 720p")
	}
	if !ComfyUIPacksIsWan720("photo") {
		t.Fatal("photo alone must be 720p")
	}
	if !ComfyUIPacksIsWan720("wan22_hq") {
		t.Fatal("wan22_hq alone must be 720p")
	}
	if ComfyUIPacksIsWan720("anime,qwen_image_unc") {
		t.Fatal("dual image (noobai+qwen_image_unc) + wan22_hq must stay 480p")
	}
	if ComfyUIPacksIsWan720("photo,noobai") {
		t.Fatal("dual image (qwen_image_unc+noobai) + wan22_hq must stay 480p")
	}
	if ComfyUIPacksIsWan720("photo,ltx25_unc") {
		t.Fatal("mixed video (wan22_hq+ltx25_unc) must not be 720p")
	}
	if !ComfyUIPacksIsWan720("noobai,wan22_hq") || !ComfyUIPacksIsWan720("qwen_image_unc,wan22_hq") {
		t.Fatal("expanded Plan C/D packs must stay 720p")
	}
	if !ComfyUIPacksIsWan720("anime_silent") || !ComfyUIPacksIsWan720("anima,illustrious,noobai,wan22_hq") {
		t.Fatal("lightweight anime trio + wan22_hq must stay 720p")
	}
	if ComfyUIPacksIsWan720("anime_audio") || ComfyUIPacksIsWan720("anime_silent,qwen_image_unc") || ComfyUIPacksIsWan720("anime_silent,ltx25_unc") {
		t.Fatal("anime_audio or mixed heavy image/video with anime_silent must not be 720p")
	}
}

func TestEngineFeaturesSummaryPlanCD(t *testing.T) {
	t.Parallel()
	noRAG := EffectiveEnv{ComfyUIEnabled: "1", ComfyUIPacks: "anime", LlamaRAGEnabled: "0", BasaltKVCache: "nvfp4"}
	got := noRAG.EngineFeaturesSummary()
	for _, want := range []string{"12G 会话缓存", "52G VRAM预留", "max-running 1", "--kv-pool 524288"} {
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
