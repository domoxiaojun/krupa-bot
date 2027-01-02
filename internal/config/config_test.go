package config

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestLoadStateMigrationAndClamping(t *testing.T) {
	tmp := t.TempDir()
	// Older installs may retain the removed Telegram-only budget.
	raw := `{
  "active_account": "acc2",
  "session_name": "g4_unbound",
  "model_preset": "unbound-ple-q8",
  "ask_max_tokens": 2048,
  "keepalive_interval_sec": 5
}`
	if err := os.WriteFile(filepath.Join(tmp, "bot_state.json"), []byte(raw), 0o600); err != nil {
		t.Fatalf("write legacy state: %v", err)
	}

	st, err := LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	snap := st.Snapshot()
	if snap.ActiveAccount != "acc2" {
		t.Fatalf("expected migrated ActiveAccount=acc2, got %q", snap.ActiveAccount)
	}
	if snap.ModelPreset != "official-mxfp8" {
		t.Fatalf("expected legacy ModelPreset migrated to official-mxfp8, got %q", snap.ModelPreset)
	}
	if snap.KeepaliveIntervalSec != 240 {
		t.Fatalf("expected clamped KeepaliveIntervalSec=240, got %d", snap.KeepaliveIntervalSec)
	}

}

func TestEffectiveDeploymentAndUpdateWorkEnv(t *testing.T) {
	tmp := t.TempDir()
	if err := UpdateWorkEnv(tmp, map[string]string{
		"TUNNEL_MODE":     "ssh",
		"SSH_TUNNEL_HOST": "vps.example.com",
		"HF_TOKEN":        "hf_dummy_token",
		"BASALT_KEY":      "bk_dummy",
		"ALLOWED_HOSTS":   "127.0.0.1,localhost",
	}); err != nil {
		t.Fatalf("UpdateWorkEnv: %v", err)
	}
	info, err := os.Stat(filepath.Join(tmp, ".env"))
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("expected .env mode 0600, got %v err=%v", info.Mode().Perm(), err)
	}

	cfg := &Config{WorkDir: tmp}
	eff := cfg.EffectiveDeployment()
	if eff.TunnelMode != "ssh" || !eff.HasHFToken || eff.SSHTunnelHost != "vps.example.com" || eff.BasaltKey != "bk_dummy" {
		t.Fatalf("unexpected EffectiveDeployment: %+v", eff)
	}
}

func TestNormalizeWebhookConfig(t *testing.T) {
	// Default empty mode -> polling.
	m, u, p, sec, err := NormalizeWebhookConfig("", "", "", "")
	if err != nil || m != "polling" || u != "" || p != "/telegram/webhook" || sec != "" {
		t.Fatalf("unexpected default normalization: mode=%q url=%q path=%q sec=%q err=%v", m, u, p, sec, err)
	}

	// Base HTTPS URL appends path and auto-generates 64-hex secret.
	m, u, p, sec, err = NormalizeWebhookConfig("webhook", "https://bot.example.com", "", "")
	if err != nil {
		t.Fatalf("expected valid webhook base URL, got %v", err)
	}
	if m != "webhook" || u != "https://bot.example.com/telegram/webhook" || p != "/telegram/webhook" || len(sec) != 64 {
		t.Fatalf("unexpected webhook normalization: mode=%q url=%q path=%q secLen=%d", m, u, p, len(sec))
	}

	// Full URL path overrides default path so route matches Telegram's registered endpoint.
	_, u, p, sec, err = NormalizeWebhookConfig("WEBHOOK", "https://bot.example.com/hooks/tg1", "/ignored", "my_secret-123")
	if err != nil {
		t.Fatalf("expected valid webhook full URL, got %v", err)
	}
	if u != "https://bot.example.com/hooks/tg1" || p != "/hooks/tg1" || sec != "my_secret-123" {
		t.Fatalf("unexpected path override: url=%q path=%q sec=%q", u, p, sec)
	}

	// Reject non-HTTPS, invalid mode, reserved path collision, and invalid secret.
	badCases := [][4]string{
		{"grpc", "", "", ""},
		{"webhook", "http://bot.example.com", "", ""},
		{"webhook", "", "", ""},
		{"webhook", "https://bot.example.com/healthz", "", ""},
		{"webhook", "https://bot.example.com", "/api/v1/status", ""},
		{"webhook", "https://bot.example.com", "", "bad secret!"},
	}
	for _, tc := range badCases {
		if _, _, _, _, err := NormalizeWebhookConfig(tc[0], tc[1], tc[2], tc[3]); err == nil {
			t.Fatalf("expected error for %+v", tc)
		}
	}
}

func TestSlimFourKeyEnvResolution(t *testing.T) {
	tmp := t.TempDir()
	slimRoot := "TG_BOT_TOKEN=dummy-tok\nTG_ALLOWED_USERS=12345,67890,12345\nPUBLIC_HOST=your-domain.example.com\nBASALT_KEY=dummy-key\n"
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte(slimRoot), 0o600); err != nil {
		t.Fatalf("write slim .env: %v", err)
	}
	wd := filepath.Join(tmp, "workdir")
	_ = os.MkdirAll(wd, 0o755)
	// Intentionally do NOT create wd/.env — root .env alone must suffice.

	origWD, _ := os.Getwd()
	if err := os.Chdir(tmp); err != nil {
		t.Fatalf("chdir: %v", err)
	}
	defer func() { _ = os.Chdir(origWD) }()

	for _, k := range []string{"TG_BOT_TOKEN", "TG_ALLOWED_USERS", "PUBLIC_HOST", "BASALT_KEY", "PUBLIC_URL", "MODEL_SOURCE", "MODEL_ALIAS", "TG_MODE", "WORKDIR"} {
		t.Setenv(k, "")
		_ = os.Unsetenv(k)
	}
	t.Setenv("WORKDIR", wd)

	cfg, err := LoadFromEnv()
	if err != nil {
		t.Fatalf("LoadFromEnv: %v", err)
	}
	st, err := LoadState(cfg.WorkDir)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	eff := cfg.EffectiveDeployment()
	if len(cfg.AllowedUsersSlice) != 2 || !cfg.AllowedUsers[67890] || !cfg.AllowedUsers[12345] {
		t.Fatal("administrator allowlist was not loaded or deduplicated")
	}
	sd := st.Snapshot()
	if cfg.TGMode != "polling" || eff.PublicURL != "https://your-domain.example.com" || eff.ModelSource != "hf" || eff.ModelAlias != "qwen4" || sd.ActiveAccount != "acc1" || eff.BasaltKey != "dummy-key" {
		t.Fatalf("unexpected resolved slim config: mode=%q eff=%+v sd=%+v", cfg.TGMode, eff, sd)
	}
}

func TestResolveAccount(t *testing.T) {
	cfg := &Config{WorkDir: t.TempDir()}
	t.Setenv("COLAB_CLI_CONFIG_DIR", t.TempDir())
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")
	if n, err := cfg.ResolveAccount("Acc2"); err != nil || n != "acc2" {
		t.Fatalf("%s %v", n, err)
	}
	if _, err := cfg.ResolveAccount("missing"); err == nil {
		t.Fatal("unknown account accepted")
	}
}

func TestColabAccountMetaAndNotesPersistence(t *testing.T) {
	base := t.TempDir()
	cliDir := filepath.Join(base, "cli")
	if err := os.MkdirAll(cliDir, 0o700); err != nil {
		t.Fatalf("mkdir cliDir: %v", err)
	}
	accountsJSON := `{
  "active": "acc1",
  "accounts": {
    "default": {"email": "ignored@example.com"},
    "acc1": {"email": "alice@gmail.com", "auth_provider": "oauth2"},
    "work_gpu": {"email": "bob@company.io", "auth_provider": "adc", "drive_account": "acc1"}
  }
}`
	if err := os.WriteFile(filepath.Join(cliDir, "accounts.json"), []byte(accountsJSON), 0o600); err != nil {
		t.Fatalf("write accounts.json: %v", err)
	}
	t.Setenv("COLAB_CLI_CONFIG_DIR", cliDir)
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1 acc2")

	meta := ReadColabAccountMeta()
	if meta["acc1"].Email != "alice@gmail.com" || meta["work_gpu"].AuthProvider != "adc" || meta["work_gpu"].DriveAccount != "acc1" {
		t.Fatalf("unexpected ReadColabAccountMeta: %+v", meta)
	}

	cfg := &Config{WorkDir: filepath.Join(base, "work")}
	eff := cfg.EffectiveDeployment()
	foundWork := false
	for _, p := range eff.KeepalivePeers {
		if p == "default" {
			t.Fatalf("unexpected default pseudo-account merged into KeepalivePeers: %v", eff.KeepalivePeers)
		}
		if p == "work_gpu" {
			foundWork = true
		}
	}
	if !foundWork {
		t.Fatalf("expected CLI-registered work_gpu in KeepalivePeers, got %v", eff.KeepalivePeers)
	}

	if err := SetAccountNote(base, "acc1", "主力Pro号"); err != nil {
		t.Fatalf("SetAccountNote: %v", err)
	}
	notes := LoadAccountNotes(base)
	if notes["acc1"] != "主力Pro号" {
		t.Fatalf("expected persisted note, got %+v", notes)
	}
	info, err := os.Stat(filepath.Join(base, "account-notes.json"))
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("expected account-notes.json mode 0600, got %v err=%v", info.Mode().Perm(), err)
	}
	if err := SetAccountNote(base, "acc1", "-"); err != nil {
		t.Fatalf("clear note: %v", err)
	}
	if got := LoadAccountNotes(base); len(got) != 0 {
		t.Fatalf("expected cleared notes map, got %+v", got)
	}
}

func TestUpdateWorkEnvQuotingConcurrencyAndSSHBind(t *testing.T) {
	tmp := t.TempDir()
	// Verify ReadEnvFile strips export prefix and only matched quotes.
	envSample := "export PUBLIC_HOST='your-domain.example.com'\nUNMATCHED=\"unclosed\nSPECIAL='it'\\''s ok'\n"
	samplePath := filepath.Join(tmp, "sample.env")
	if err := os.WriteFile(samplePath, []byte(envSample), 0o600); err != nil {
		t.Fatal(err)
	}
	parsed := ReadEnvFile(samplePath)
	if parsed["PUBLIC_HOST"] != "your-domain.example.com" || parsed["UNMATCHED"] != "\"unclosed" || parsed["SPECIAL"] != "it's ok" {
		t.Fatalf("unexpected ReadEnvFile result: %+v", parsed)
	}

	// Reject invalid keys and newline values.
	if err := UpdateWorkEnv(tmp, map[string]string{"bad-key": "1"}); err == nil {
		t.Fatal("expected error for invalid key")
	}
	if err := UpdateWorkEnv(tmp, map[string]string{"VALID_KEY": "line1\nline2"}); err == nil {
		t.Fatal("expected error for newline in value")
	}

	// Round-trip complex value containing spaces and single quotes + bind normalization.
	if err := UpdateWorkEnv(tmp, map[string]string{
		"BASALT_EXTRA_ARGS":    "--image-url-host it's.example.com",
		"TUNNEL_MODE":          "ssh",
		"SSH_TUNNEL_BIND_ADDR": "0.0.0.0",
	}); err != nil {
		t.Fatalf("UpdateWorkEnv: %v", err)
	}
	roundTrip := ReadEnvFile(filepath.Join(tmp, ".env"))
	if roundTrip["BASALT_EXTRA_ARGS"] != "--image-url-host it's.example.com" {
		t.Fatalf("round-trip failed: %q", roundTrip["BASALT_EXTRA_ARGS"])
	}
	eff := (&Config{WorkDir: tmp}).EffectiveDeployment()
	if eff.PublicURL != "http://127.0.0.1:18060" {
		t.Fatalf("expected 0.0.0.0 normalized to http://127.0.0.1:18060, got %q", eff.PublicURL)
	}

	// Concurrent writes under -race must succeed without corruption.
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			if err := UpdateWorkEnv(tmp, map[string]string{"CONCURRENT_FLAG": string(rune('a' + idx))}); err != nil {
				t.Errorf("concurrent UpdateWorkEnv: %v", err)
			}
		}(i)
	}
	wg.Wait()
}

func TestKVDtypeNormalizationStateAndEngineDefaults(t *testing.T) {
	if got, ok := NormalizeKVDtype(" FP16 "); !ok || got != "fp16" {
		t.Fatalf("expected fp16 normalization, got %q ok=%v", got, ok)
	}
	if got, ok := NormalizeKVDtype("int8"); !ok || got != "int8" {
		t.Fatalf("expected int8 normalization, got %q ok=%v", got, ok)
	}
	if _, ok := NormalizeKVDtype("fp8"); ok {
		t.Fatal("expected unsupported kv dtype fp8 to fail")
	}

	tmp := t.TempDir()
	raw := `{
  "active_account": "acc1",
  "session_name": "g4_unbound",
  "kv_dtype": "FP16"
}`
	if err := os.WriteFile(filepath.Join(tmp, "bot_state.json"), []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	st, err := LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState valid kv_dtype: %v", err)
	}
	if st.Snapshot().KVDtype != "fp16" {
		t.Fatalf("expected canonical kv_dtype=fp16, got %q", st.Snapshot().KVDtype)
	}

	if err := os.WriteFile(filepath.Join(tmp, "bot_state.json"), []byte(`{"kv_dtype":"bogus"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	stBad, err := LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState invalid kv_dtype: %v", err)
	}
	if stBad.Snapshot().KVDtype != "" {
		t.Fatalf("expected invalid kv_dtype sanitized to empty, got %q", stBad.Snapshot().KVDtype)
	}

	t.Setenv("BASALT_KV_DTYPE", "")
	t.Setenv("BASALT_KV_CACHE", "")
	t.Setenv("BASALT_MAX_RUNNING", "")
	t.Setenv("BASALT_CONVERSATION_CACHE_MIB", "")
	t.Setenv("BASALT_CONV_CACHE_MIB", "")
	t.Setenv("BASALT_CHECKPOINT_POOL_MIB", "")
	t.Setenv("BASALT_VISION", "")
	t.Setenv("LLAMA_RAG_ENABLED", "")
	t.Setenv("LLAMA_EMBED_ALIAS", "")
	t.Setenv("LLAMA_RERANK_ALIAS", "")

	eff := (&Config{WorkDir: t.TempDir()}).EffectiveDeployment()
	summary := eff.EngineFeaturesSummary()
	for _, want := range []string{"int8 KV", "max-running 16", "64G 会话缓存", "32G 检查点池", "--vision 0", "RAG (qwen3-embed+qwen3-rerank)"} {
		if !strings.Contains(summary, want) {
			t.Fatalf("expected default EngineFeaturesSummary to contain %q, got %q", want, summary)
		}
	}

	if got, ok := NormalizeRAGEnabled("TRUE"); !ok || got != "1" {
		t.Fatalf("expected NormalizeRAGEnabled(TRUE)=1, got %q ok=%v", got, ok)
	}
	if got, ok := NormalizeRAGEnabled("off"); !ok || got != "0" {
		t.Fatalf("expected NormalizeRAGEnabled(off)=0, got %q ok=%v", got, ok)
	}
	if _, ok := NormalizeRAGEnabled("maybe"); ok {
		t.Fatal("expected unsupported NormalizeRAGEnabled(maybe) to fail")
	}
	if err := os.WriteFile(filepath.Join(tmp, "bot_state.json"), []byte(`{"rag_enabled":"0"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	stRAG, err := LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState valid rag_enabled: %v", err)
	}
	if stRAG.Snapshot().RAGEnabled != "0" {
		t.Fatalf("expected canonical rag_enabled=0, got %q", stRAG.Snapshot().RAGEnabled)
	}
	if err := os.WriteFile(filepath.Join(tmp, "bot_state.json"), []byte(`{"rag_enabled":"bogus"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	stRAGBad, err := LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState invalid rag_enabled: %v", err)
	}
	if stRAGBad.Snapshot().RAGEnabled != "" {
		t.Fatalf("expected invalid rag_enabled sanitized to empty, got %q", stRAGBad.Snapshot().RAGEnabled)
	}

	t.Setenv("BASALT_KV_CACHE", "int8")
	t.Setenv("BASALT_KV_DTYPE", "fp16")
	t.Setenv("BASALT_CONV_CACHE_MIB", "16384")
	t.Setenv("BASALT_CONVERSATION_CACHE_MIB", "49152")
	effPref := (&Config{WorkDir: t.TempDir()}).EffectiveDeployment()
	if effPref.BasaltKVCache != "fp16" || effPref.BasaltConvCacheMiB != "49152" {
		t.Fatalf("expected canonical BASALT_KV_DTYPE & BASALT_CONVERSATION_CACHE_MIB precedence, got %+v", effPref)
	}
}

func TestPlanAPresetsAndComfyUINormalization(t *testing.T) {
	if len(BuiltinModelPresets) != 8 {
		t.Fatalf("expected 8 curated presets (Swift/Heretic/Cyber/MuseGlimmer), got %d", len(BuiltinModelPresets))
	}
	for _, wantID := range []string{
		"official-mxfp8", "official-nvfp4",
		"unbound-mxfp8", "unbound-nvfp4-q8ple",
		"cyber-mxfp8", "cyber-nvfp4-q8ple",
		"muse-glimmer-nvfp4", "muse-glimmer-unbound-nvfp4",
	} {
		if _, ok := LookupPreset(wantID); !ok {
			t.Fatalf("missing expected preset %q", wantID)
		}
	}
	if !IsMuseGlimmerModel("Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt", "") || !IsMuseGlimmerModel("", "jesdga/Muse-Glimmer-1.5-Basalt") {
		t.Fatal("expected IsMuseGlimmerModel true for Muse Glimmer presets")
	}
	if IsMuseGlimmerModel("Swift-Qwen4-35B-A3B-MXFP8.basalt", "ukisai/Swift-Qwen4-35B-A3B-Basalt") {
		t.Fatal("expected IsMuseGlimmerModel false for Qwen4")
	}
	if !IsCyberModel("cyber-mxfp8", "", "") || !IsUnboundModel("cyber-mxfp8", "Swift-Qwen4-35B-A3B-Heretic-Cyber-MXFP8-Multilingual-Fix.basalt", "") {
		t.Fatal("expected Cyber preset recognized as cyber + unbound")
	}
	if tid, _, needed := ResolveComfyModelCorrection("cyber-mxfp8", "", "", "all", true); !needed || tid != "cyber-nvfp4-q8ple" {
		t.Fatalf("expected cyber-mxfp8 comfy correction -> cyber-nvfp4-q8ple, got (%q,%v)", tid, needed)
	}
	if _, _, needed := ResolveComfyModelCorrection("muse-glimmer-unbound-nvfp4", "", "", "adult_omni", true); needed {
		t.Fatal("expected Muse Glimmer NVFP4 to co-reside with ComfyUI without correction")
	}
	if got, ok := NormalizeSingleSlotBoost("yes"); !ok || got != "1" {
		t.Fatalf("expected NormalizeSingleSlotBoost(yes)=1, got %q ok=%v", got, ok)
	}
	if got, ok := NormalizeSingleSlotBoost("off"); !ok || got != "0" {
		t.Fatalf("expected NormalizeSingleSlotBoost(off)=0, got %q ok=%v", got, ok)
	}
	if _, ok := LookupPreset("unbound-nvfp4"); ok {
		t.Fatal("expected removed unbound-nvfp4 preset to be absent from LookupPreset")
	}
	if got, ok := MigrateLegacyPresetID("unbound-nvfp4"); !ok || got != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected MigrateLegacyPresetID(unbound-nvfp4)=(unbound-nvfp4-q8ple,true), got (%q,%v)", got, ok)
	}
	if !IsUnboundModel("unbound-nvfp4-q8ple", "", "") || !IsUnboundModel("", "Qwen4-35B-A3B-Unbound.basalt", "") {
		t.Fatal("expected IsUnboundModel true for Unbound preset/file")
	}
	if IsUnboundModel("official-nvfp4", "Qwen4-35B-A3B-NVFP4.basalt", "jesdga/Qwen4-35B-A3B-Basalt") {
		t.Fatal("expected IsUnboundModel false for official jesdga weights")
	}
	if IsUnboundModel("muse-glimmer-nvfp4", "Muse-Glimmer-1.5-30B-NVFP4.basalt", "jesdga/Muse-Glimmer-1.5-Basalt") {
		t.Fatal("expected IsUnboundModel false for official Muse Glimmer weights")
	}
	if !IsUnboundModel("muse-glimmer-unbound-nvfp4", "Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt", "nokeepai/Muse-Glimmer-1.5-30B-Unbound-Basalt") {
		t.Fatal("expected IsUnboundModel true for Muse Glimmer Unbound weights")
	}
	effBoost := EffectiveEnv{
		ModelName:             "Swift-Qwen4-35B-A3B-Heretic-Cyber-MXFP8-Multilingual-Fix.basalt",
		BasaltSingleSlotBoost: "1",
		LlamaRAGEnabled:       "0",
	}
	if sum := effBoost.EngineFeaturesSummary(); !strings.Contains(sum, "max-running 1") || !strings.Contains(sum, "spec 32") {
		t.Fatalf("expected qwen4 single-slot boost summary to include max-running 1 + spec 32, got %q", sum)
	}
	effMuse := EffectiveEnv{
		ModelName:             "Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt",
		BasaltSingleSlotBoost: "1",
		BasaltVision:          "0",
		LlamaRAGEnabled:       "0",
	}
	if sum := effMuse.EngineFeaturesSummary(); !strings.Contains(sum, "--vision dynamic") || !strings.Contains(sum, "max-running 1") || !strings.Contains(sum, "spec 16") {
		t.Fatalf("expected museglimmer single-slot summary to force --vision dynamic + spec 16, got %q", sum)
	}
	for _, adultPack := range []string{"adult", "adult_fp8", "adult_img", "adult_omni", "omni_img", "anime", "anime_img", "anime_silent", "anime_audio", "photo", "anima", "illustrious", "qwen_image_unc", "noobai", "wan22_hq", "wan22_fp8", "chroma", "qwen_image,qwen_image_unc"} {
		if !ComfyUIPacksIsAdult(adultPack) {
			t.Fatalf("expected ComfyUIPacksIsAdult(%q)=true", adultPack)
		}
	}
	for _, officialPack := range []string{"all", "qwen_image", "krea2", "zimage", "ltx25", "ltx25_unc", "none", ""} {
		if ComfyUIPacksIsAdult(officialPack) {
			t.Fatalf("expected ComfyUIPacksIsAdult(%q)=false", officialPack)
		}
	}
	if got, ok := NormalizeKVDtype("NVFP4"); !ok || got != "nvfp4" {
		t.Fatalf("expected NormalizeKVDtype(NVFP4)=nvfp4, got %q ok=%v", got, ok)
	}
	if got, ok := NormalizeComfyUIEnabled("yes"); !ok || got != "1" {
		t.Fatalf("expected NormalizeComfyUIEnabled(yes)=1, got %q ok=%v", got, ok)
	}
	for _, tc := range []struct {
		in   string
		want string
	}{
		{"all", "all"},
		{"qwen_image,ltx25_unc", "all"},
		{"qwen_image,ltx25", "all"},
		{"krea2,ltx25", "all"},
		{"krea2", "qwen_image"},
		{"chroma", "qwen_image_unc"},
		{"anima", "anima"},
		{"illustrious", "illustrious"},
		{"chroma,illustrious", "qwen_image_unc,illustrious"},
		{"anima,illustrious,noobai", "anime_img"},
		{"anima,illustrious,noobai,wan22_hq", "anime_silent"},
		{"anima,illustrious,noobai,ltx25_unc", "anime_audio"},
		{"ltx25", "ltx25_unc"},
		{"wan22_fp8", "wan22_hq"},
		{"adult_fp8", "adult"},
		{"none", "none"},
	} {
		got, ok := NormalizeComfyUIPacks(tc.in)
		if !ok || got != tc.want {
			t.Fatalf("NormalizeComfyUIPacks(%q)=%q,%v want %q,true", tc.in, got, ok, tc.want)
		}
	}
	if _, ok := NormalizeComfyUIPacks("invalid-pack"); ok {
		t.Fatal("expected invalid pack to fail")
	}
	if got, ok := NormalizeComfyUIPacks("noobai"); !ok || got != "noobai" {
		t.Fatalf("NormalizeComfyUIPacks(noobai)=%q,%v", got, ok)
	}
	for _, pack := range []string{"anime", "anime_silent", "anima,illustrious,noobai,wan22_hq", "photo", "wan22_hq", "noobai,wan22_hq", "anima,wan22_hq", "illustrious,wan22_hq", "qwen_image_unc,wan22_hq", "qwen_image,wan22_hq", "chroma,wan22_hq"} {
		if !ComfyUIPacksIsWan720(pack) {
			t.Fatalf("expected ComfyUIPacksIsWan720(%q)=true", pack)
		}
	}
	for _, pack := range []string{"adult", "adult_fp8", "wan22_hq", "wan22_fp8", "anime", "anime_silent", "photo"} {
		if !ComfyUIPacksHasHeavyVideo(pack) {
			t.Fatalf("expected ComfyUIPacksHasHeavyVideo(%q)=true", pack)
		}
	}
	for _, pack := range []string{"omni_img", "adult_img", "anime_img", "anime_audio", "anima", "illustrious", "qwen_image", "ltx25", "all", "none"} {
		if ComfyUIPacksHasHeavyVideo(pack) {
			t.Fatalf("expected ComfyUIPacksHasHeavyVideo(%q)=false", pack)
		}
	}
	for _, pack := range []string{"adult", "qwen_image_unc,noobai,wan22_hq", "chroma,illustrious,wan22_hq", "anime_audio", "anime_img", "qwen_image_unc", "wan22_hq,ltx25_unc", "anima,illustrious,noobai,wan22_hq,ltx25_unc", "all"} {
		if ComfyUIPacksIsWan720(pack) {
			t.Fatalf("expected ComfyUIPacksIsWan720(%q)=false", pack)
		}
	}
	if !IsMXFP8Model("nokeepai_Qwen4-35B-A3B-Unbound-MXFP8.basalt", "") {
		t.Fatal("expected MXFP8 model detection true")
	}
	if IsMXFP8Model("Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt", "nokeepai/Qwen4-35B-A3B-Unbound-Basalt") {
		t.Fatal("expected NVFP4 model detection false")
	}

	tmp := t.TempDir()
	if err := os.WriteFile(filepath.Join(tmp, "bot_state.json"), []byte(`{"model_preset":"unbound-nvfp4-q8ple","kv_dtype":"nvfp4","comfyui_enabled":"1","comfyui_packs":"ltx25"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	st, err := LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState Plan A: %v", err)
	}
	snap := st.Snapshot()
	if snap.ModelPreset != "unbound-nvfp4-q8ple" || snap.KVDtype != "nvfp4" || snap.ComfyUIEnabled != "1" || snap.ComfyUIPacks != "ltx25_unc" {
		t.Fatalf("unexpected loaded Plan A state: %+v", snap)
	}

	// Legacy unbound-nvfp4 must migrate to unbound-nvfp4-q8ple (never fall back to official-mxfp8 and collide with ComfyUI).
	legacyDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(legacyDir, "bot_state.json"), []byte(`{"model_preset":"unbound-nvfp4","kv_dtype":"nvfp4","comfyui_enabled":"1","comfyui_packs":"adult"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	legacySt, err := LoadState(legacyDir)
	if err != nil {
		t.Fatalf("LoadState legacy unbound-nvfp4: %v", err)
	}
	if got := legacySt.Snapshot().ModelPreset; got != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected legacy unbound-nvfp4 migrated to unbound-nvfp4-q8ple, got %q", got)
	}
}

func TestSaveInstanceReusesMainBasaltKey(t *testing.T) {
	t.Setenv("G4BOT_SSH_RECEIVER", "1")
	t.Setenv("SSH_TUNNEL_LISTEN_PORTS", "18090,18095,18096")

	// When main has BASALT_KEY, new instances inherit it by default.
	t.Setenv("BASALT_KEY", "shared-main-key-123456")
	root := &Config{WorkDir: t.TempDir()}
	child, _, err := root.SaveInstance(Instance{
		Name:    "acc2node",
		Account: "acc2",
		Route:   "ssh:18095",
	}, "official-mxfp8")
	if err != nil {
		t.Fatalf("SaveInstance with main BASALT_KEY: %v", err)
	}
	if got := child.Overrides["BASALT_KEY"]; got != "shared-main-key-123456" {
		t.Fatalf("expected child BASALT_KEY to reuse main key, got %q", got)
	}

	// When main has no BASALT_KEY, SaveInstance falls back to a random 64-char hex key.
	t.Setenv("BASALT_KEY", "")
	rootEmpty := &Config{WorkDir: t.TempDir()}
	childRand, _, err := rootEmpty.SaveInstance(Instance{
		Name:    "randnode",
		Account: "acc2",
		Route:   "ssh:18096",
	}, "official-mxfp8")
	if err != nil {
		t.Fatalf("SaveInstance without main BASALT_KEY: %v", err)
	}
	if got := childRand.Overrides["BASALT_KEY"]; len(got) != 64 {
		t.Fatalf("expected 64-char random hex fallback key, got len=%d (%q)", len(got), got)
	}
}

func TestResolveComfyModelCorrectionPreservesCustomNVFP4(t *testing.T) {
	t.Parallel()
	// Custom NVFP4 via .env (unselected default preset is official-mxfp8) must NOT be hijacked.
	if tid, _, needed := ResolveComfyModelCorrection("official-mxfp8", "My-Custom-NVFP4.basalt", "org/custom-nvfp4", "adult", false); needed || tid != "" {
		t.Fatalf("custom NVFP4 must not be hijacked by unselected official-mxfp8, got (%q, %v)", tid, needed)
	}
	// Custom MXFP8 via .env must NOT inherit unselected cyber-mxfp8 track when packs are official.
	if tid, _, needed := ResolveComfyModelCorrection("cyber-mxfp8", "Custom-MXFP8.basalt", "org/custom", "all", false); !needed || tid != "official-nvfp4" {
		t.Fatalf("expected custom MXFP8 + official packs -> official-nvfp4, got (%q, %v)", tid, needed)
	}
	// When no custom modelName/hfRepo is provided and unselected, fallback to preset still applies.
	if tid, _, needed := ResolveComfyModelCorrection("official-mxfp8", "", "", "all", false); !needed || tid != "official-nvfp4" {
		t.Fatalf("expected empty custom model to inspect preset official-mxfp8, got (%q, %v)", tid, needed)
	}
}

func TestSaveInstanceComfyEnvFallback(t *testing.T) {
	t.Setenv("G4BOT_SSH_RECEIVER", "1")
	t.Setenv("SSH_TUNNEL_LISTEN_PORTS", "18090,18095")
	t.Setenv("COMFYUI_ENABLED", "true")
	t.Setenv("COMFYUI_PACKS", "adult")

	root := &Config{WorkDir: t.TempDir()}
	_, st, err := root.SaveInstance(Instance{
		Name:    "envcomfy",
		Account: "acc2",
		Route:   "ssh:18095",
	}, "official-mxfp8")
	if err != nil {
		t.Fatalf("SaveInstance with Docker COMFYUI_ENABLED=true: %v", err)
	}
	if got := st.Snapshot().ModelPreset; got != "unbound-nvfp4-q8ple" {
		t.Fatalf("expected MXFP8 auto-corrected to unbound-nvfp4-q8ple under COMFYUI_ENABLED=true, got %q", got)
	}
}

func TestEngineFeaturesSummaryMuseAndAudioAndKVPoolHelpers(t *testing.T) {
	t.Parallel()

	effMuse := EffectiveEnv{
		ModelName:             "Muse-Glimmer-1.5-30B-NVFP4.basalt",
		ModelHFRepo:           "jesdga/Muse-Glimmer-1.5-Basalt",
		BasaltDrafter:         "dflash2",
		BasaltSingleSlotBoost: "1",
		LlamaRAGEnabled:       "0",
	}
	museSum := effMuse.EngineFeaturesSummary()
	if !strings.Contains(museSum, "内置DFlash2") || strings.Contains(museSum, "dflash2") {
		t.Fatalf("MuseGlimmer summary should show 内置DFlash2 without raw dflash2 flag, got %q", museSum)
	}

	effAudioOnDemand := EffectiveEnv{
		ModelName:       "Swift-Qwen4-35B-A3B-MXFP8.basalt",
		BasaltKVCache:   "int8",
		ComfyUIEnabled:  "0",
		AudioEnabled:    "1",
		AudioPacks:      "standard",
		AudioResidency:  "ondemand",
		LlamaRAGEnabled: "1",
	}
	audioSum := effAudioOnDemand.EngineFeaturesSummary()
	for _, want := range []string{"6G VRAM预留", "--kv-pool 1048576", "Audio(standard/ondemand)"} {
		if !strings.Contains(audioSum, want) {
			t.Fatalf("pure LLM + ondemand audio summary missing %q: %q", want, audioSum)
		}
	}

	effAudioFP16 := effAudioOnDemand
	effAudioFP16.BasaltKVCache = "fp16"
	if sum := effAudioFP16.EngineFeaturesSummary(); !strings.Contains(sum, "--kv-pool 524288") {
		t.Fatalf("pure LLM + ondemand audio (fp16) expected --kv-pool 524288, got %q", sum)
	}

	effAudioRes := effAudioOnDemand
	effAudioRes.AudioResidency = "resident"
	if sum := effAudioRes.EngineFeaturesSummary(); strings.Contains(sum, "6G VRAM预留") || strings.Contains(sum, "--kv-pool") {
		t.Fatalf("resident audio should not add 6G VRAM reserve or --kv-pool floor, got %q", sum)
	}

	for _, tc := range []struct{ in, want string }{
		{"512k", "524288"},
		{"512K", "524288"},
		{"1M", "1048576"},
		{"1m", "1048576"},
		{"524288", "524288"},
		{"ON", "on"},
		{"auto", "auto"},
	} {
		if got := NormalizeKVPoolValue(tc.in); got != tc.want {
			t.Fatalf("NormalizeKVPoolValue(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if got := ResolveDefaultKVPool(false, false, false, true, false, "int8"); got != "on" {
		t.Fatalf("pure LLM default kv-pool = %q, want on", got)
	}
	if got := ResolveDefaultKVPool(true, true, true, false, false, "nvfp4"); got != "524288" {
		t.Fatalf("Plan C default kv-pool = %q, want 524288", got)
	}
}
