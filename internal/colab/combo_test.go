package colab

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"colab-g4-tgbot/internal/config"
)

func TestEnsureValidModelComfyCombo(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name     string
		env      string
		preset   string
		wantID   string
		wantChgd bool
	}{
		{"adult_pack_switches_to_unbound", "COMFYUI_ENABLED=1\nCOMFYUI_PACKS=adult\n", "official-mxfp8", "unbound-nvfp4-q8ple", true},
		{"sfw_pack_switches_to_official", "COMFYUI_ENABLED=1\nCOMFYUI_PACKS=all\n", "official-mxfp8", "official-nvfp4", true},
		{"unbound_mxfp8_stays_unbound_nvfp4", "COMFYUI_ENABLED=1\nCOMFYUI_PACKS=all\n", "unbound-mxfp8", "unbound-nvfp4-q8ple", true},
		{"comfy_disabled_noop", "COMFYUI_ENABLED=0\nCOMFYUI_PACKS=adult\n", "official-mxfp8", "official-mxfp8", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, ".env"), []byte(tc.env), 0o600); err != nil {
				t.Fatal(err)
			}
			cfg := &config.Config{WorkDir: dir, Location: time.UTC}
			st, err := config.LoadState(dir)
			if err != nil {
				t.Fatal(err)
			}
			if err := st.Update(func(d *config.BotStateData) {
				d.ModelPreset = tc.preset
				d.ModelPresetSelected = true
			}); err != nil {
				t.Fatal(err)
			}
			m := NewManager(cfg, st)
			msg, err := m.EnsureValidModelComfyCombo()
			if err != nil {
				t.Fatal(err)
			}
			if got := st.Snapshot().ModelPreset; got != tc.wantID {
				t.Fatalf("preset=%q want %q (msg=%q)", got, tc.wantID, msg)
			}
			if tc.wantChgd != (msg != "") {
				t.Fatalf("msg=%q changed=%v", msg, tc.wantChgd)
			}
		})
	}
}

func TestEarlyKeepaliveOnG4AllocationLine(t *testing.T) {
	dir := t.TempDir()
	skill := filepath.Join(dir, "skill")
	if err := os.MkdirAll(filepath.Join(skill, "scripts"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "logs"), 0o700); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\necho 'G4 allocated on attempt 1'\nsleep 0.25\necho done\n"
	if err := os.WriteFile(filepath.Join(skill, "scripts", "start_g4.sh"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	manualStop := filepath.Join(dir, "logs", "manual_stop")
	if err := os.WriteFile(manualStop, []byte("stop"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{WorkDir: dir, SkillDir: skill, Location: time.UTC}
	st, err := config.LoadState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Update(func(d *config.BotStateData) { d.KeepaliveEnabled = false }); err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg, st)
	manualStopRemoved := make(chan struct{}, 1)
	m.SetTaskEventHook(func(event, account string) {
		if event == "KEEPALIVE_DUE" {
			manualStopRemoved <- struct{}{}
		}
	})
	done := make(chan error, 1)
	err = m.StartTask(context.Background(), "部署模型", "start_g4.sh", nil, nil, nil, func(taskErr error, _ []string) {
		done <- taskErr
	})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-manualStopRemoved:
		select {
		case <-done:
			t.Fatal("keepalive only fired after start_g4.sh exited, expected early wake")
		default:
		}
	case <-time.After(1 * time.Second):
		t.Fatal("keepalive was not activated while start_g4.sh was still running")
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("start_g4.sh did not finish")
	}
	if st.Snapshot().KeepaliveEnabled != true {
		t.Fatal("KeepaliveEnabled not enabled by early keepalive activation")
	}
	if _, statErr := os.Stat(manualStop); !os.IsNotExist(statErr) {
		t.Fatalf("manual_stop not removed: %v", statErr)
	}
}
