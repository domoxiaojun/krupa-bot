package bot

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

func TestHFInteractiveLoginFlowAndGroupProtection(t *testing.T) {
	const (
		goodToken = "hf_test_valid_token_ABCDEF123456"
		badToken  = "hf_test_bad_token_000000000000"
		uid       = int64(4242)
	)

	// Mock HuggingFace API
	hfSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/whoami-v2" {
			if r.Header.Get("Authorization") == "Bearer "+goodToken {
				_, _ = w.Write([]byte(`{"name":"kkl_demo","fullname":"KKL","type":"user"}`))
				return
			}
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		if strings.HasPrefix(r.URL.Path, "/Lightricks/LTX-2.5/") {
			w.WriteHeader(http.StatusFound)
			return
		}
		http.NotFound(w, r)
	}))
	defer hfSrv.Close()
	defer colab.SetHFAPIBaseForTest(hfSrv.URL)()

	// Mock Telegram API capturing calls
	var mu sync.Mutex
	var deletedIDs []int
	var sentTexts []string
	var editedTexts []string
	tgSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		switch {
		case strings.HasSuffix(r.URL.Path, "/deleteMessage"):
			if id, ok := body["message_id"].(float64); ok {
				deletedIDs = append(deletedIDs, int(id))
			}
		case strings.HasSuffix(r.URL.Path, "/sendMessage"):
			if txt, ok := body["text"].(string); ok {
				sentTexts = append(sentTexts, txt)
			}
		case strings.HasSuffix(r.URL.Path, "/editMessageText"):
			if txt, ok := body["text"].(string); ok {
				editedTexts = append(editedTexts, txt)
			}
		}
		mu.Unlock()
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":99}}`))
	}))
	defer tgSrv.Close()

	root := t.TempDir()
	t.Setenv("HF_TOKEN", "")
	cfg := &config.Config{
		WorkDir:      root,
		AllowedUsers: map[int64]bool{uid: true},
	}
	st, err := config.LoadState(root)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	tg := tgapi.NewClient(tgSrv.URL, "dummy-tg-token")
	mgr := colab.NewManager(cfg, st)
	b := New(cfg, st, tg, mgr)

	// 1. Trigger hf:login callback in private chat -> puts user into pendingHFLogin
	b.handleCallback(context.Background(), &tgapi.CallbackQuery{
		ID:   "cq1",
		From: tgapi.User{ID: uid},
		Message: &tgapi.Message{
			MessageID: 10,
			Chat:      tgapi.Chat{ID: uid, Type: "private"},
		},
		Data: "hf:login",
	})
	if !b.hfLogins.hasActive(uid) {
		t.Fatal("expected pendingHFLogin to be active after hf:login")
	}

	// 2. User pastes bad token -> deleted, rejected, pendingHFLogin remains active for retry
	b.handleMessage(context.Background(), &tgapi.Message{
		MessageID: 101,
		From:      &tgapi.User{ID: uid},
		Chat:      tgapi.Chat{ID: uid, Type: "private"},
		Text:      badToken,
	})
	if !b.hfLogins.hasActive(uid) {
		t.Fatal("expected pendingHFLogin to stay open after invalid token")
	}
	if tok, _ := cfg.HFToken(); tok != "" {
		t.Fatalf("invalid token must not be saved, got %q", tok)
	}

	// 3. User pastes valid token -> deleted, verified, saved to RootDir/hf.token, pending cleared
	b.handleMessage(context.Background(), &tgapi.Message{
		MessageID: 102,
		From:      &tgapi.User{ID: uid},
		Chat:      tgapi.Chat{ID: uid, Type: "private"},
		Text:      goodToken,
	})
	if b.hfLogins.hasActive(uid) {
		t.Fatal("expected pendingHFLogin to clear after successful save")
	}
	tok, src := cfg.HFToken()
	if tok != goodToken || src != "bot" {
		t.Fatalf("expected saved bot token, got (%q, %q)", tok, src)
	}
	meta := config.ReadHFMeta(root)
	if meta.Username != "kkl_demo" || meta.LTX25Access != "granted" {
		t.Fatalf("unexpected saved HF meta: %+v", meta)
	}

	// 4. Verify plaintext token messages (101 & 102) were deleted via Telegram API
	mu.Lock()
	delCopy := append([]int(nil), deletedIDs...)
	mu.Unlock()
	if len(delCopy) < 2 || delCopy[0] != 101 || delCopy[1] != 102 {
		t.Fatalf("expected plaintext messages 101 & 102 deleted, got %v", delCopy)
	}

	// 5. Group chat `/hf <token>` MUST delete message and refuse saving!
	b.handleMessage(context.Background(), &tgapi.Message{
		MessageID: 205,
		From:      &tgapi.User{ID: uid},
		Chat:      tgapi.Chat{ID: -100999, Type: "supergroup"},
		Text:      "/hf hf_leaked_in_group_1234567890",
	})
	tokAfterGroup, _ := cfg.HFToken()
	if tokAfterGroup != goodToken {
		t.Fatalf("group chat submission must not overwrite token, got %q", tokAfterGroup)
	}

	// 6. Logout callback clears token cleanly
	b.handleCallback(context.Background(), &tgapi.CallbackQuery{
		ID:   "cq2",
		From: tgapi.User{ID: uid},
		Message: &tgapi.Message{
			MessageID: 11,
			Chat:      tgapi.Chat{ID: uid, Type: "private"},
		},
		Data: "hf:logout",
	})
	if tok, _ := cfg.HFToken(); tok != "" {
		t.Fatalf("expected empty token after hf:logout, got %q", tok)
	}
}

func TestFleetHFLoginAndCheckRouting(t *testing.T) {
	const (
		goodToken = "hf_fleet_valid_token_XYZ987654321"
		uid       = int64(5151)
	)
	var (
		whoamiCalls atomic.Int32
		phase       atomic.Int32
	)
	hfSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/whoami-v2":
			whoamiCalls.Add(1)
			if phase.Load() == 1 {
				_, _ = w.Write([]byte(`{"name":"fleet_user_checked","fullname":"Fleet Checked","type":"user"}`))
				return
			}
			_, _ = w.Write([]byte(`{"name":"fleet_user","fullname":"Fleet","type":"user"}`))
		default:
			w.WriteHeader(http.StatusFound)
		}
	}))
	defer hfSrv.Close()
	defer colab.SetHFAPIBaseForTest(hfSrv.URL)()

	var (
		tgMu        sync.Mutex
		editedTexts []string
	)
	tgSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if strings.HasSuffix(r.URL.Path, "/editMessageText") {
			if txt, ok := body["text"].(string); ok {
				tgMu.Lock()
				editedTexts = append(editedTexts, txt)
				tgMu.Unlock()
			}
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":77}}`))
	}))
	defer tgSrv.Close()

	root := t.TempDir()
	t.Setenv("HF_TOKEN", "")
	cfg := &config.Config{
		WorkDir:      root,
		AllowedUsers: map[int64]bool{uid: true},
	}
	st, err := config.LoadState(root)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	// Persist bot_state.json so EnableFleet adopts the "main" instance just like production.
	if err := st.Update(func(d *config.BotStateData) { d.ActiveAccount = "acc1" }); err != nil {
		t.Fatalf("persist state: %v", err)
	}
	tg := tgapi.NewClient(tgSrv.URL, "dummy-tg")
	mgr := colab.NewManager(cfg, st)
	rootBot := New(cfg, st, tg, mgr)
	ctx, cancel := context.WithCancel(context.Background())
	defer func() {
		cancel()
		drainCtx, drainCancel := context.WithTimeout(context.Background(), 3*time.Second)
		_ = rootBot.DrainInstances(drainCtx)
		drainCancel()
	}()
	if err := rootBot.EnableFleet(ctx); err != nil {
		t.Fatalf("EnableFleet: %v", err)
	}

	// 1. Instance-scoped callback i:main:hf:login opens pending HF login on shared store
	rootBot.handleUpdate(ctx, tgapi.Update{
		UpdateID: 1,
		CallbackQuery: &tgapi.CallbackQuery{
			ID:      "cq-fleet-1",
			From:    tgapi.User{ID: uid},
			Message: &tgapi.Message{MessageID: 20, Chat: tgapi.Chat{ID: uid, Type: "private"}},
			Data:    "i:main:hf:login",
		},
	})
	if !rootBot.hfLogins.hasActive(uid) {
		t.Fatal("expected Fleet i:main:hf:login to activate shared hfLogins store")
	}

	// 2. Plaintext token message in private chat routed through Fleet -> saved to RootDir/hf.token
	rootBot.handleUpdate(ctx, tgapi.Update{
		UpdateID: 2,
		Message: &tgapi.Message{
			MessageID: 21,
			From:      &tgapi.User{ID: uid},
			Chat:      tgapi.Chat{ID: uid, Type: "private"},
			Text:      goodToken,
		},
	})
	tok, src := cfg.HFToken()
	if tok != goodToken || src != "bot" {
		t.Fatalf("expected Fleet private reply to save bot HF token, got (%q, %q)", tok, src)
	}

	// Overwrite metadata with stale values so step 3 cannot pass by reading step 2's file.
	if err := config.SaveHFToken(root, goodToken, config.HFMeta{
		Username:    "stale_before_check",
		LTX25Access: "unknown",
	}); err != nil {
		t.Fatalf("seed stale meta: %v", err)
	}
	phase.Store(1)
	beforeCalls := whoamiCalls.Load()

	// 3. Global hf:check callback runs asynchronously and must converge cleanly.
	rootBot.handleUpdate(ctx, tgapi.Update{
		UpdateID: 3,
		CallbackQuery: &tgapi.CallbackQuery{
			ID:      "cq-fleet-2",
			From:    tgapi.User{ID: uid},
			Message: &tgapi.Message{MessageID: 22, Chat: tgapi.Chat{ID: uid, Type: "private"}},
			Data:    "hf:check",
		},
	})
	waitCtx, waitCancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer waitCancel()
	if err := rootBot.WaitBackground(waitCtx); err != nil {
		t.Fatalf("WaitBackground timed out: %v", err)
	}
	if whoamiCalls.Load() <= beforeCalls {
		t.Fatalf("expected hf:check to query /api/whoami-v2, calls stayed at %d", whoamiCalls.Load())
	}
	meta := config.ReadHFMeta(root)
	if meta.Username != "fleet_user_checked" || meta.LTX25Access != "granted" {
		t.Fatalf("unexpected Fleet HF meta after hf:check: %+v", meta)
	}
	tgMu.Lock()
	foundCheckedEdit := false
	for _, txt := range editedTexts {
		if strings.Contains(txt, "@fleet_user_checked") {
			foundCheckedEdit = true
			break
		}
	}
	tgMu.Unlock()
	if !foundCheckedEdit {
		t.Fatalf("expected hf:check background edit with @fleet_user_checked, got %v", editedTexts)
	}
}

func TestHFCheckPreservesKnownLTX25OnUnknownAndCancelsCleanly(t *testing.T) {
	const (
		tok = "hf_preserve_ltx_token_1234567890"
		uid = int64(6262)
	)
	var blockHead atomic.Bool
	headEntered := make(chan struct{}, 1)
	hfSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/whoami-v2":
			_, _ = w.Write([]byte(`{"name":"alice_ok","fullname":"Alice","type":"user"}`))
		default:
			if blockHead.Load() {
				select {
				case headEntered <- struct{}{}:
				default:
				}
				<-r.Context().Done()
				return
			}
			// Transient 503 causes probeHFLTX25Access to return "unknown".
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}))
	defer hfSrv.Close()
	defer colab.SetHFAPIBaseForTest(hfSrv.URL)()

	tgSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":88}}`))
	}))
	defer tgSrv.Close()

	root := t.TempDir()
	t.Setenv("HF_TOKEN", "")
	if err := config.SaveHFToken(root, tok, config.HFMeta{
		Username:    "old_name",
		LTX25Access: "granted",
	}); err != nil {
		t.Fatal(err)
	}

	cfg := &config.Config{WorkDir: root, AllowedUsers: map[int64]bool{uid: true}}
	st, err := config.LoadState(root)
	if err != nil {
		t.Fatal(err)
	}
	b := New(cfg, st, tgapi.NewClient(tgSrv.URL, "dummy-tg"), colab.NewManager(cfg, st))

	// Case 1: transient 503 on LTX-2.5 probe ("unknown") must NOT overwrite known "granted".
	b.handleCallback(context.Background(), &tgapi.CallbackQuery{
		ID:      "cq-keep",
		From:    tgapi.User{ID: uid},
		Message: &tgapi.Message{MessageID: 30, Chat: tgapi.Chat{ID: uid, Type: "private"}},
		Data:    "hf:check",
	})
	waitCtx, waitCancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer waitCancel()
	if err := b.WaitBackground(waitCtx); err != nil {
		t.Fatalf("WaitBackground: %v", err)
	}
	meta := config.ReadHFMeta(root)
	if meta.Username != "alice_ok" || meta.LTX25Access != "granted" {
		t.Fatalf("expected known LTX25Access=granted preserved on unknown probe, got %+v", meta)
	}

	// Case 2: cancellation during probe must not overwrite metadata and must converge cleanly.
	if err := config.SaveHFToken(root, tok, config.HFMeta{
		Username:    "before_cancel",
		LTX25Access: "granted",
	}); err != nil {
		t.Fatal(err)
	}
	blockHead.Store(true)
	ctx, cancel := context.WithCancel(context.Background())
	b.handleCallback(ctx, &tgapi.CallbackQuery{
		ID:      "cq-cancel",
		From:    tgapi.User{ID: uid},
		Message: &tgapi.Message{MessageID: 31, Chat: tgapi.Chat{ID: uid, Type: "private"}},
		Data:    "hf:check",
	})
	select {
	case <-headEntered:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for LTX-2.5 probe to start")
	}
	cancel()
	waitCtx2, waitCancel2 := context.WithTimeout(context.Background(), 3*time.Second)
	defer waitCancel2()
	if err := b.WaitBackground(waitCtx2); err != nil {
		t.Fatalf("WaitBackground after cancel: %v", err)
	}
	metaAfterCancel := config.ReadHFMeta(root)
	if metaAfterCancel.Username != "before_cancel" || metaAfterCancel.LTX25Access != "granted" {
		t.Fatalf("canceled hf:check must not overwrite saved meta, got %+v", metaAfterCancel)
	}
}
