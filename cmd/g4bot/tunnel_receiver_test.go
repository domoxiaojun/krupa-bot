package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestTunnelReceiverLifecycle(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("FIXTURE_DIR", dir)
	program := filepath.Join(dir, "receiver")
	script := `#!/bin/sh
set -eu
cd "$FIXTURE_DIR"
case "$1" in
  prepare) test ! -f deny; echo prepared >> starts ;;
  serve)
    test -s starts
    if [ ! -f crashed ]; then touch crashed; exit 42; fi
    trap 'touch stopped; exit 0' TERM
    touch listening
    while :; do sleep 0.05; done ;;
esac
`
	if err := os.WriteFile(program, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done, err := startTunnelReceiver(ctx, program, 5*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	for deadline := time.Now().Add(3 * time.Second); ; {
		if _, err := os.Stat(filepath.Join(dir, "listening")); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("listener did not recover")
		}
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	select {
	case <-done:
	case <-time.After(4 * time.Second):
		t.Fatal("receiver did not exit")
	}
	if _, err := os.Stat(filepath.Join(dir, "stopped")); err != nil {
		t.Fatal("listener did not receive TERM", err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "starts"))
	if err != nil || string(data) != "prepared\n" {
		t.Fatalf("unexpected key initialization count: %q, %v", data, err)
	}
	if err := os.WriteFile(filepath.Join(dir, "deny"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	if done, err := startTunnelReceiver(context.Background(), program, time.Second); err == nil || done != nil {
		t.Fatal("started with invalid credentials")
	}
}
