package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHFTokenSaveReadPriorityAndClear(t *testing.T) {
	root := t.TempDir()
	t.Setenv("HF_TOKEN", "hf_env_fallback_token_12345")

	cfg := &Config{WorkDir: root}
	tok, src := cfg.HFToken()
	if tok != "hf_env_fallback_token_12345" || src != "env" {
		t.Fatalf("expected env fallback, got (%q, %q)", tok, src)
	}

	if err := UpdateWorkEnv(root, map[string]string{"HF_TOKEN": "hf_workdir_env_token_67890"}); err != nil {
		t.Fatalf("UpdateWorkEnv: %v", err)
	}
	tok, src = cfg.HFToken()
	if tok != "hf_workdir_env_token_67890" || src != "workdir_env" {
		t.Fatalf("expected workdir_env precedence, got (%q, %q)", tok, src)
	}

	botToken := "hf_bot_saved_secret_token_ABCDEF1234"
	if err := SaveHFToken(root, botToken, HFMeta{
		Username:    "alice_hf",
		LTX25Access: "granted",
	}); err != nil {
		t.Fatalf("SaveHFToken: %v", err)
	}

	// Verify 0600 permissions and no plaintext secret in hf-meta.json.
	st, err := os.Stat(filepath.Join(root, "hf.token"))
	if err != nil {
		t.Fatalf("stat hf.token: %v", err)
	}
	if perm := st.Mode().Perm(); perm != 0o600 {
		t.Fatalf("hf.token perm = %o, want 0600", perm)
	}
	metaRaw, err := os.ReadFile(filepath.Join(root, "hf-meta.json"))
	if err != nil {
		t.Fatalf("read hf-meta.json: %v", err)
	}
	if strings.Contains(string(metaRaw), botToken) {
		t.Fatalf("plaintext token leaked into hf-meta.json")
	}

	// Child instance shares RootDir/hf.token automatically.
	child := &Config{BaseDir: root, WorkDir: filepath.Join(root, "instances", "gpu2")}
	tok, src = child.HFToken()
	if tok != botToken || src != "bot" {
		t.Fatalf("child instance expected bot token, got (%q, %q)", tok, src)
	}
	eff := child.EffectiveDeployment()
	if !eff.HasHFToken || eff.HFUsername != "alice_hf" || eff.HFTokenSource != "bot" {
		t.Fatalf("unexpected child EffectiveDeployment HF fields: %+v", eff)
	}

	// Clearing reverts cleanly to workdir_env without corrupting .env.
	if err := ClearHFToken(root); err != nil {
		t.Fatalf("ClearHFToken: %v", err)
	}
	tok, src = cfg.HFToken()
	if tok != "hf_workdir_env_token_67890" || src != "workdir_env" {
		t.Fatalf("after clear expected workdir_env fallback, got (%q, %q)", tok, src)
	}
}

func TestValidateHFTokenFormat(t *testing.T) {
	t.Parallel()
	if _, err := ValidateHFTokenFormat("short"); err == nil {
		t.Fatal("expected short token to be rejected")
	}
	if _, err := ValidateHFTokenFormat("hf_token_with space_123456"); err == nil {
		t.Fatal("expected whitespace token to be rejected")
	}
	got, err := ValidateHFTokenFormat("  hf_valid_token_1234567890  ")
	if err != nil || got != "hf_valid_token_1234567890" {
		t.Fatalf("unexpected result: (%q, %v)", got, err)
	}
}
