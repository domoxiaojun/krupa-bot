package tgapi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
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

func TestStreamUpdaterMarkCancellingAndFinalizeAtBottom(t *testing.T) {
	var (
		mu       sync.Mutex
		nextID   = 100
		sentIDs  []int
		edits    []string
		deleted  []int
		failSend bool
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		mu.Lock()
		defer mu.Unlock()
		switch {
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			if failSend {
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte(`{"ok":false,"description":"boom"}`))
				return
			}
			nextID++
			sentIDs = append(sentIDs, nextID)
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":` + strconv.Itoa(nextID) + `}}`))
		case strings.HasSuffix(r.URL.Path, "/editMessageText"):
			if txt, _ := payload["text"].(string); txt != "" {
				edits = append(edits, txt)
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":101}}`))
		case strings.HasSuffix(r.URL.Path, "/deleteMessage"):
			if mid, ok := payload["message_id"].(float64); ok {
				deleted = append(deleted, int(mid))
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		}
	}))
	defer srv.Close()

	cl := NewClient(srv.URL, "token")
	up := NewStreamUpdater(cl, 42, 0, true)
	up.minGapEdit = 20 * time.Millisecond
	ctx := context.Background()

	kb := &InlineKeyboardMarkup{InlineKeyboard: [][]InlineKeyboardButton{{{Text: "cancel", CallbackData: "x"}}}}
	if err := up.Start(ctx, "starting", kb); err != nil {
		t.Fatal(err)
	}
	if up.MessageID() != 101 {
		t.Fatalf("expected initial message_id 101, got %d", up.MessageID())
	}

	// Queue a trailing frame, then MarkCancelling: late Push & flush must NOT overwrite cancelling state.
	up.Push(ctx, "late-tick-1", kb)
	if !up.MarkCancelling(ctx, "cancelling-now") {
		t.Fatal("expected first MarkCancelling to succeed")
	}
	if up.MarkCancelling(ctx, "cancelling-twice") {
		t.Fatal("expected duplicate MarkCancelling to return false")
	}
	up.Push(ctx, "late-tick-2", kb)
	time.Sleep(40 * time.Millisecond)

	// Relocate finalize to bottom -> sends fresh message 102 and deletes buried 101.
	if err := up.FinalizeAtBottom(ctx, "final-cancelled", nil, true); err != nil {
		t.Fatal(err)
	}
	if up.MessageID() != 102 {
		t.Fatalf("expected relocated message_id 102, got %d", up.MessageID())
	}

	mu.Lock()
	if len(deleted) != 1 || deleted[0] != 101 {
		t.Fatalf("expected buried msg 101 deleted, got %v", deleted)
	}
	for _, txt := range edits {
		if txt == "late-tick-1" || txt == "late-tick-2" {
			t.Fatalf("late push leaked after MarkCancelling: %v", edits)
		}
	}
	if len(edits) == 0 || edits[len(edits)-1] != "cancelling-now" {
		t.Fatalf("expected cancelling-now edit, got %v", edits)
	}
	mu.Unlock()

	// Fallback test: when SendMessage fails during relocate, FinalizeAtBottom edits in place.
	up2 := NewStreamUpdater(cl, 42, 0, true)
	if err := up2.Start(ctx, "starting-2", kb); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	failSend = true
	mu.Unlock()
	if err := up2.FinalizeAtBottom(ctx, "fallback-inplace", nil, true); err != nil {
		t.Fatalf("expected in-place fallback on send error, got %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if edits[len(edits)-1] != "fallback-inplace" {
		t.Fatalf("expected fallback-inplace edit, got %v", edits)
	}
}
