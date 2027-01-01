package tgapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestStreamUpdaterTrailingFlushAndFinalizeRaceFree(t *testing.T) {
	t.Parallel()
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

func TestStreamUpdaterRecreatesDeletedMessage(t *testing.T) {
	var sends, edits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			sends.Add(1)
			id := 70 + int(sends.Load())
			_, _ = w.Write([]byte(fmt.Sprintf(`{"ok":true,"result":{"message_id":%d}}`, id)))
		case strings.HasSuffix(r.URL.Path, "/editMessageText"):
			edits.Add(1)
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"ok":false,"error_code":400,"description":"Bad Request: message to edit not found"}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		}
	}))
	defer srv.Close()
	up := NewStreamUpdater(NewClient(srv.URL, "dummy"), 10, 0, false)
	if err := up.Start(context.Background(), "initial", nil); err != nil {
		t.Fatal(err)
	}
	up.mu.Lock()
	up.lastSent = time.Time{}
	up.mu.Unlock()
	up.Push(context.Background(), "recovered", nil)
	if sends.Load() != 2 || edits.Load() != 1 {
		t.Fatalf("expected one replacement send after a missing message, sends=%d edits=%d", sends.Load(), edits.Load())
	}
}

func TestStreamUpdaterMarkCancellingAndFinalizeAtBottom(t *testing.T) {
	t.Parallel()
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

func TestStreamUpdaterDedupAndSharedChat429Cooldown(t *testing.T) {
	t.Parallel()
	var editCalls atomic.Int32
	var return429 atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":55}}`))
		case strings.HasSuffix(r.URL.Path, "/editMessageText"):
			editCalls.Add(1)
			if return429.Load() {
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 2","parameters":{"retry_after":2}}`))
				return
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":55}}`))
		default:
			_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
		}
	}))
	defer srv.Close()

	root := NewClient(srv.URL, "token")
	c1 := root.Scoped("main")
	c2 := root.Scoped("domomidoo")

	up1 := NewStreamUpdater(c1, 888, 0, false)
	up1.minGapEdit = 5 * time.Millisecond
	up2 := NewStreamUpdater(c2, 888, 0, false)
	up2.minGapEdit = 5 * time.Millisecond

	ctx := context.Background()
	if err := up1.Start(ctx, "same-text", nil); err != nil {
		t.Fatal(err)
	}
	if err := up2.Start(ctx, "same-text-2", nil); err != nil {
		t.Fatal(err)
	}
	time.Sleep(15 * time.Millisecond)

	// Identical text + markup must be deduplicated (0 edit calls).
	up1.Push(ctx, "same-text", nil)
	if got := editCalls.Load(); got != 0 {
		t.Fatalf("expected 0 edits for identical content, got %d", got)
	}

	// Trigger 429 on up1; shared cooldown must immediately block up2 from hammering the same chat.
	return429.Store(true)
	up1.Push(ctx, "trigger-429", nil)
	if got := editCalls.Load(); got != 1 {
		t.Fatalf("expected 1 edit call for 429 trigger, got %d", got)
	}
	if rem := c2.ChatCooldownRemaining(888); rem <= 0 {
		t.Fatalf("expected scoped sibling client to see shared chat cooldown, got %v", rem)
	}

	// up2 pushes immediately during cooldown -> must defer rather than firing synchronously.
	up2.Push(ctx, "should-defer", nil)
	if got := editCalls.Load(); got != 1 {
		t.Fatalf("expected sibling push to defer during shared 429 cooldown, got %d edits", got)
	}

	// Deadline shorter than retry_after must surface *APIError{Code: 429} instead of context.DeadlineExceeded.
	shortCtx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	err := c1.EditMessageText(shortCtx, EditMessageTextReq{ChatID: 888, MessageID: 55, Text: "probe-429"})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Code != 429 || apiErr.RetryAfter != 2 {
		t.Fatalf("expected 429 APIError(retry_after=2), got %v", err)
	}
}

func TestStreamUpdaterFinalizeCancelsStuckPush(t *testing.T) {
	t.Parallel()
	pushStarted := make(chan struct{})
	releaseSlow := make(chan struct{})
	defer close(releaseSlow)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		switch {
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":77}}`))
		case strings.HasSuffix(r.URL.Path, "/editMessageText"):
			txt, _ := payload["text"].(string)
			if txt == "slow-push" {
				close(pushStarted)
				select {
				case <-r.Context().Done():
					return
				case <-releaseSlow:
				}
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":77}}`))
		}
	}))
	defer srv.Close()

	cl := NewClient(srv.URL, "token")
	up := NewStreamUpdater(cl, 999, 0, false)
	up.minGapEdit = 5 * time.Millisecond

	ctx := context.Background()
	if err := up.Start(ctx, "init", nil); err != nil {
		t.Fatal(err)
	}
	time.Sleep(15 * time.Millisecond)

	pushDone := make(chan struct{})
	go func() {
		up.Push(ctx, "slow-push", nil)
		close(pushDone)
	}()

	<-pushStarted

	finCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	start := time.Now()
	if err := up.FinalizeAtBottom(finCtx, "final-ok", nil, false); err != nil {
		t.Fatalf("FinalizeAtBottom failed: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 1*time.Second {
		t.Fatalf("FinalizeAtBottom took too long (%v); stuck Push was not cancelled promptly", elapsed)
	}
	<-pushDone
}

func TestClientLong429CooldownFailFastAndRecovery(t *testing.T) {
	t.Parallel()
	var sendCalls atomic.Int32
	var return429 atomic.Bool
	return429.Store(true)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/sendMessage") || strings.HasSuffix(r.URL.Path, "/editMessageText") {
			sendCalls.Add(1)
			if return429.Load() {
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 24000","parameters":{"retry_after":24000}}`))
				return
			}
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":99}}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":true}`))
	}))
	defer srv.Close()

	cl := NewClient(srv.URL, "token")
	scoped := cl.Scoped("main")
	ctx := context.Background()

	// First call hits Telegram 429 (retry_after=24000s): must return immediately without sleeping 15s x 2.
	t0 := time.Now()
	_, err := cl.SendMessage(ctx, SendMessageReq{ChatID: 777, Text: "hello"})
	if elapsed := time.Since(t0); elapsed > 1*time.Second {
		t.Fatalf("long 429 slept unexpectedly (%v); expected immediate fail-fast", elapsed)
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Code != 429 || apiErr.RetryAfter != 24000 {
		t.Fatalf("expected 429 APIError(retry_after=24000), got %v", err)
	}
	if got := sendCalls.Load(); got != 1 {
		t.Fatalf("expected exactly 1 upstream HTTP call on long 429, got %d", got)
	}

	// Second call on a long 429 must also fail fast directly without sleeping 15s x 2.
	t1 := time.Now()
	err2 := scoped.EditMessageText(ctx, EditMessageTextReq{ChatID: 777, MessageID: 1, Text: "edit"})
	if elapsed := time.Since(t1); elapsed > 200*time.Millisecond {
		t.Fatalf("second long 429 blocked unexpectedly (%v)", elapsed)
	}
	if !errors.As(err2, &apiErr) || apiErr.Code != 429 || apiErr.RetryAfter != 24000 {
		t.Fatalf("expected 429 APIError(retry_after=24000), got %v", err2)
	}
	if got := sendCalls.Load(); got != 2 {
		t.Fatalf("expected 2 direct upstream calls (no retry sleep), got %d", got)
	}

	// Different chat_id must NOT be blocked by chat 777's cooldown.
	return429.Store(false)
	if _, err := cl.SendMessage(ctx, SendMessageReq{ChatID: 888, Text: "other-chat"}); err != nil {
		t.Fatalf("other chat should not be affected by 777 cooldown: %v", err)
	}

	// Once cooldown expires, chat 777 recovers normally.
	cl.rateMu.Lock()
	cl.chatCooldown[777] = time.Now().Add(-time.Second)
	cl.rateMu.Unlock()
	if _, err := scoped.SendMessage(ctx, SendMessageReq{ChatID: 777, Text: "recovered"}); err != nil {
		t.Fatalf("expected chat 777 to recover after cooldown expiry: %v", err)
	}
}

func TestDoJSONWithNo429RetryFailFastDuringCooldownWithoutHTTP(t *testing.T) {
	t.Parallel()
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 60","parameters":{"retry_after":60}}`))
	}))
	defer srv.Close()

	cl := NewClient(srv.URL, "token")
	if _, err := cl.SendMessage(context.Background(), SendMessageReq{ChatID: 555, Text: "seed"}); err == nil {
		t.Fatal("expected 429")
	}
	if hits.Load() != 1 {
		t.Fatalf("expected 1 seed hit, got %d", hits.Load())
	}

	err := cl.EditMessageText(WithNo429Retry(context.Background()), EditMessageTextReq{ChatID: 555, MessageID: 1, Text: "skip"})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Code != 429 || apiErr.RetryAfter <= 0 {
		t.Fatalf("expected local fail-fast 429 APIError, got %v", err)
	}
	if hits.Load() != 1 {
		t.Fatalf("expected WithNo429Retry during cooldown not to issue upstream HTTP call, got %d hits", hits.Load())
	}
}

func TestStreamUpdaterMessageIDNotBlockedDuringSlowPush(t *testing.T) {
	t.Parallel()
	pushStarted := make(chan struct{})
	release := make(chan struct{})
	defer close(release)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		if strings.HasSuffix(r.URL.Path, "/sendMessage") {
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":33}}`))
			return
		}
		if payload["text"] == "slow-edit" {
			close(pushStarted)
			select {
			case <-r.Context().Done():
			case <-release:
			}
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":33}}`))
	}))
	defer srv.Close()

	cl := NewClient(srv.URL, "token")
	up := NewStreamUpdater(cl, 123, 0, false)
	up.minGapEdit = time.Millisecond
	if err := up.Start(context.Background(), "init", nil); err != nil {
		t.Fatal(err)
	}
	time.Sleep(5 * time.Millisecond)
	done := make(chan struct{})
	go func() {
		up.Push(context.Background(), "slow-edit", nil)
		close(done)
	}()
	<-pushStarted

	t0 := time.Now()
	if got := up.MessageID(); got != 33 {
		t.Fatalf("expected MessageID 33, got %d", got)
	}
	if elapsed := time.Since(t0); elapsed > 50*time.Millisecond {
		t.Fatalf("MessageID blocked on in-flight HTTP push for %v", elapsed)
	}
	_ = up.Finalize(context.Background(), "done", nil)
	<-done
}
