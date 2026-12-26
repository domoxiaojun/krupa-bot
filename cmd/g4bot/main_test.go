package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"colab-g4-tgbot/internal/bot"
	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

func TestSinglePortMultiplexingWebhookHealthAndAPI(t *testing.T) {
	t.Setenv("PUBLIC_URL", "http://127.0.0.1:1")
	t.Setenv("PATH", t.TempDir())
	tmp := t.TempDir()
	cfg := &config.Config{
		TGMode:            "webhook",
		TGWebhookURL:      "https://bot.example.com/telegram/webhook",
		TGWebhookPath:     "/telegram/webhook",
		TGWebhookSecret:   "wh-secret-123",
		AllowedUsers:      map[int64]bool{123456: true},
		AllowedUsersSlice: []int64{123456},
		WorkDir:           tmp,
		APIKey:            "api-token-xyz",
		TZ:                "Asia/Singapore",
		Location:          time.UTC,
	}
	state, err := config.LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	tg := tgapi.NewClient("https://api.telegram.org", "dummy")
	mgr := colab.NewManager(cfg, state)
	tgBot := bot.New(cfg, state, tg, mgr)

	srv := httptest.NewServer(buildHTTPMux(context.Background(), cfg, state, mgr, tgBot))
	defer srv.Close()

	// 1. /healthz on multiplexed port
	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz failed: err=%v resp=%v", err, resp)
	}
	var hz map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&hz)
	resp.Body.Close()
	if hz["mode"] != "webhook" || hz["webhook_path"] != "/telegram/webhook" {
		t.Fatalf("unexpected /healthz payload: %+v", hz)
	}

	// 2. /api/v1/status unauthenticated -> 401
	respUnauth, err := http.Get(srv.URL + "/api/v1/status")
	if err != nil || respUnauth.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauth /api/v1/status, got err=%v resp=%v", err, respUnauth)
	}
	respUnauth.Body.Close()

	// 3. /api/v1/status with Bearer token -> 200 (seed cache quickly by canceling context if live probes skip, wait HTTP probes timeout quickly or use test req)
	apiReq, _ := http.NewRequest(http.MethodGet, srv.URL+"/api/v1/status", nil)
	apiReq.Header.Set("Authorization", "Bearer api-token-xyz")
	respAPI, err := http.DefaultClient.Do(apiReq)
	if err != nil || respAPI.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on auth /api/v1/status, got err=%v resp=%v", err, respAPI)
	}
	var stBody map[string]any
	_ = json.NewDecoder(respAPI.Body).Decode(&stBody)
	respAPI.Body.Close()
	if stBody["ok"] != true || stBody["mode"] != "webhook" {
		t.Fatalf("unexpected /api/v1/status body: %+v", stBody)
	}

	// 4. POST /telegram/webhook on the exact same port: bad secret -> 401, valid secret -> 200
	whBad, _ := http.NewRequest(http.MethodPost, srv.URL+"/telegram/webhook", strings.NewReader(`{"update_id":10}`))
	whBad.Header.Set("X-Telegram-Bot-Api-Secret-Token", "bad")
	rBad, err := http.DefaultClient.Do(whBad)
	if err != nil || rBad.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for bad webhook secret, got err=%v resp=%v", err, rBad)
	}
	rBad.Body.Close()

	whOK, _ := http.NewRequest(http.MethodPost, srv.URL+"/telegram/webhook", strings.NewReader(`{"update_id":11,"message":{"message_id":1,"chat":{"id":123456,"type":"private"},"date":1,"text":"ping"}}`))
	whOK.Header.Set("X-Telegram-Bot-Api-Secret-Token", "wh-secret-123")
	rOK, err := http.DefaultClient.Do(whOK)
	if err != nil || rOK.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 for valid webhook push, got err=%v resp=%v", err, rOK)
	}
	rOK.Body.Close()
}

func TestAPIStatusUnknownInstanceReturnsJSON404(t *testing.T) {
	t.Setenv("COLAB_ACCOUNT", "acc1")
	tmp := t.TempDir()
	cfg := &config.Config{
		TGMode:            "polling",
		AllowedUsers:      map[int64]bool{123456: true},
		AllowedUsersSlice: []int64{123456},
		WorkDir:           tmp,
		APIKey:            "api-token-xyz",
		TZ:                "UTC",
		Location:          time.UTC,
	}
	state, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	tg := tgapi.NewClient("https://api.telegram.org", "dummy")
	mgr := colab.NewManager(cfg, state)
	tgBot := bot.New(cfg, state, tg, mgr)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := tgBot.EnableFleet(ctx); err != nil {
		t.Fatal(err)
	}

	srv := httptest.NewServer(buildHTTPMux(ctx, cfg, state, mgr, tgBot))
	defer srv.Close()

	req, _ := http.NewRequest(http.MethodGet, srv.URL+"/api/v1/status?instance=nonexistent", nil)
	req.Header.Set("Authorization", "Bearer api-token-xyz")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404, got %d", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "application/json") {
		t.Fatalf("expected JSON Content-Type, got %q", ct)
	}
	var payload map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatalf("decode JSON 404 body: %v", err)
	}
	if payload["ok"] != false || payload["error"] != "unknown instance" {
		t.Fatalf("unexpected 404 JSON body: %+v", payload)
	}
}

func TestStatusRequiresDedicatedManagementKey(t *testing.T) {
	t.Setenv("BASALT_KEY", "inference-only")
	for _, tc := range []struct {
		adminKey string
		want     int
	}{{"", http.StatusServiceUnavailable}, {"management-only", http.StatusUnauthorized}} {
		cfg := &config.Config{APIKey: tc.adminKey, WorkDir: t.TempDir()}
		r := httptest.NewRequest(http.MethodGet, "/api/v1/status?instance=main", nil)
		r.Header.Set("Authorization", "Bearer inference-only")
		w := httptest.NewRecorder()
		buildHTTPMux(context.Background(), cfg, nil, nil, nil).ServeHTTP(w, r)
		if w.Code != tc.want {
			t.Fatalf("status = %d, want %d", w.Code, tc.want)
		}
	}
}

func TestHealthzReturns503WhileDraining(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	cfg := &config.Config{TGMode: "polling", WorkDir: tmp, Location: time.UTC}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatal(err)
	}
	mgr := colab.NewManager(cfg, st)
	var draining atomic.Bool
	mux := buildHTTPMuxWithHealth(context.Background(), cfg, st, mgr, nil, &draining)

	r1 := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	w1 := httptest.NewRecorder()
	mux.ServeHTTP(w1, r1)
	if w1.Code != http.StatusOK {
		t.Fatalf("expected 200 before draining, got %d", w1.Code)
	}

	draining.Store(true)
	r2 := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	w2 := httptest.NewRecorder()
	mux.ServeHTTP(w2, r2)
	if w2.Code != http.StatusServiceUnavailable || !strings.Contains(w2.Body.String(), `"draining":true`) {
		t.Fatalf("expected 503 draining payload, got code=%d body=%s", w2.Code, w2.Body.String())
	}
}
