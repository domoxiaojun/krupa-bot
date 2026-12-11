package tgapi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestStreamUpdaterTrailingFlushAndFinalizeRaceFree(t *testing.T) {
	var mu sync.Mutex
	var texts []string
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/sendMessage") || strings.HasSuffix(r.URL.Path, "/editMessageText") {
			var req struct {
				Text string `json:"text"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			mu.Lock()
			texts = append(texts, req.Text)
			mu.Unlock()
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":7}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer api.Close()

	client := NewClient(api.URL, "dummy")
	up := NewStreamUpdater(client, 10, 0, false)
	up.minGapEdit = 35 * time.Millisecond

	ctx := context.Background()
	if err := up.Start(ctx, "init", nil); err != nil {
		t.Fatal(err)
	}
	// Burst updates inside throttle window: frame-3 must still arrive via trailing debounce.
	up.Push(ctx, "frame-1", nil)
	up.Push(ctx, "frame-2", nil)
	up.Push(ctx, "frame-3", nil)

	deadline := time.Now().Add(400 * time.Millisecond)
	for {
		mu.Lock()
		n := len(texts)
		last := ""
		if n > 0 {
			last = texts[n-1]
		}
		mu.Unlock()
		if last == "frame-3" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("expected trailing frame-3 flush, got %v", texts)
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Queue another frame inside window, then immediately Finalize; pending flush must never overwrite Finalize.
	up.Push(ctx, "stale-frame", nil)
	if err := up.Finalize(ctx, "final-done", nil); err != nil {
		t.Fatal(err)
	}
	time.Sleep(60 * time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	if len(texts) == 0 || texts[len(texts)-1] != "final-done" {
		t.Fatalf("final text overwritten or missing: %v", texts)
	}
	for _, txt := range texts {
		if txt == "stale-frame" {
			t.Fatalf("stale-frame leaked after Finalize: %v", texts)
		}
	}
}
