package main

import (
	"context"
	"log"
	"os"
	"os/exec"
	"syscall"
	"time"
)

// Prepare the persistent keys before any instance can upload them. Keep a failed
// SSH listener independent of the Bot's scheduler and in-flight deployments.
func startTunnelReceiver(ctx context.Context, program string, retryDelay time.Duration) (<-chan struct{}, error) {
	run := func(action string) error {
		cmd := exec.CommandContext(ctx, program, action)
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
		cmd.WaitDelay = 3 * time.Second
		return cmd.Run()
	}
	if err := run("prepare"); err != nil {
		return nil, err
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for ctx.Err() == nil {
			err := run("serve")
			if ctx.Err() != nil {
				return
			}
			log.Printf("[ssh] receiver exited (%v), restarting in %v", err, retryDelay)
			select {
			case <-ctx.Done():
				return
			case <-time.After(retryDelay):
			}
		}
	}()
	return done, nil
}
