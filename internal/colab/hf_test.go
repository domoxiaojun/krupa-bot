package colab

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"colab-g4-tgbot/internal/config"
)

func TestVerifyHFTokenLiveFlows(t *testing.T) {
	const (
		tokGranted = "hf_granted_token_1234567890"
		tokGated   = "hf_gated_token_1234567890"
		tokInvalid = "hf_invalid_token_1234567890"
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		switch r.URL.Path {
		case "/api/whoami-v2":
			switch auth {
			case "Bearer " + tokGranted:
				_, _ = w.Write([]byte(`{"name":"alice","fullname":"Alice","type":"user"}`))
			case "Bearer " + tokGated:
				_, _ = w.Write([]byte(`{"name":"bob","fullname":"Bob","type":"user"}`))
			default:
				http.Error(w, `{"error":"Invalid username or password."}`, http.StatusUnauthorized)
			}
		case ltx25ProbePath:
			if auth == "Bearer "+tokGranted {
				w.Header().Set("Location", "https://cdn-lfs.huggingface.co/fake")
				w.WriteHeader(http.StatusFound)
				return
			}
			http.Error(w, "gated", http.StatusForbidden)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	defer SetHFAPIBaseForTest(srv.URL)()

	res, err := VerifyHFToken(context.Background(), tokGranted)
	if err != nil {
		t.Fatalf("VerifyHFToken(granted): %v", err)
	}
	if res.Username != "alice" || res.LTX25Access != "granted" {
		t.Fatalf("unexpected granted result: %+v", res)
	}

	res2, err := VerifyHFToken(context.Background(), tokGated)
	if err != nil {
		t.Fatalf("VerifyHFToken(gated): %v", err)
	}
	if res2.Username != "bob" || res2.LTX25Access != "gated" {
		t.Fatalf("unexpected gated result: %+v", res2)
	}

	if _, err := VerifyHFToken(context.Background(), tokInvalid); err == nil {
		t.Fatal("expected invalid token to fail with 401")
	}
}

func TestSubprocessEnvAndRedactUseStoredHFToken(t *testing.T) {
	root := t.TempDir()
	secret := "hf_stored_secret_token_9876543210"
	if err := config.SaveHFToken(root, secret, config.HFMeta{Username: "alice"}); err != nil {
		t.Fatalf("SaveHFToken: %v", err)
	}
	cfg := &config.Config{WorkDir: root}
	st, err := config.LoadState(root)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	mgr := NewManager(cfg, st)
	env := mgr.buildSubprocessEnv(false, nil)
	found := false
	for _, kv := range env {
		if kv == "HF_TOKEN="+secret {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("expected buildSubprocessEnv to inject HF_TOKEN from RootDir/hf.token")
	}
	redacted := mgr.redact("error while downloading with token=" + secret)
	if strings.Contains(redacted, secret) {
		t.Fatalf("stored HF token leaked after redact: %q", redacted)
	}
}

func TestVerifyHFTokenContextCanceledPropagatesError(t *testing.T) {
	const tok = "hf_cancel_probe_token_1234567890"
	headEntered := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/whoami-v2":
			_, _ = w.Write([]byte(`{"name":"alice","fullname":"Alice","type":"user"}`))
		case ltx25ProbePath:
			close(headEntered)
			<-r.Context().Done()
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	defer SetHFAPIBaseForTest(srv.URL)()

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-headEntered
		cancel()
	}()
	res, err := VerifyHFToken(ctx, tok)
	if err == nil {
		t.Fatalf("expected context cancel error from probeHFLTX25Access, got result %+v", res)
	}
}
