package main

import (
	"context"
	"crypto/subtle"
	"encoding/json"

	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"colab-g4-tgbot/internal/bot"
	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/gateway"

	"colab-g4-tgbot/internal/tgapi"
)

func buildHTTPMux(
	ctx context.Context,
	cfg *config.Config,
	state *config.BotState,
	mgr *colab.Manager,
	tgBot *bot.Bot,
) *http.ServeMux {
	return buildHTTPMuxWithHealth(ctx, cfg, state, mgr, tgBot, nil)
}

func buildHTTPMuxWithHealth(
	ctx context.Context,
	cfg *config.Config,
	state *config.BotState,
	mgr *colab.Manager,
	tgBot *bot.Bot,
	draining *atomic.Bool,
) *http.ServeMux {
	mux, _ := buildHTTPMuxWithLifecycle(ctx, cfg, state, mgr, tgBot, draining)
	return mux
}

func buildHTTPMuxWithLifecycle(
	ctx context.Context,
	cfg *config.Config,
	state *config.BotState,
	mgr *colab.Manager,
	tgBot *bot.Bot,
	draining *atomic.Bool,
) (*http.ServeMux, func()) {
	mux := http.NewServeMux()
	cleanup := func() {}
	mode := cfg.TGMode
	if mode == "" {
		mode = "polling"
	}

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if draining != nil && draining.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"ok":false,"draining":true}`))
			return
		}
		st := state.Snapshot()
		ka := mgr.LastKeepalive()
		resp := map[string]any{
			"ok":      true,
			"mode":    mode,
			"account": st.ActiveAccount,

			"session":        st.SessionName,
			"keepalive_on":   st.KeepaliveEnabled,
			"last_keepalive": ka,
		}
		if tgBot != nil && tgBot.HasFleet() {
			resp["instances"] = tgBot.InstanceNames()
			if _, _, ok := tgBot.InstanceBackend("main"); !ok {
				delete(resp, "account")
				delete(resp, "session")
				delete(resp, "keepalive_on")
				delete(resp, "last_keepalive")
			}
		}
		if mode == "webhook" {
			resp["webhook_path"] = cfg.TGWebhookPath
		}
		_ = json.NewEncoder(w).Encode(resp)
	})

	mux.HandleFunc("/api/v1/status", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method != http.MethodGet {
			w.WriteHeader(http.StatusMethodNotAllowed)
			_, _ = w.Write([]byte(`{"ok":false,"error":"method not allowed"}`))
			return
		}

		expectedKey := strings.TrimSpace(cfg.APIKey)
		if expectedKey == "" {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"ok":false,"error":"BOT_API_KEY not configured"}`))
			return
		}

		authHdr := strings.TrimSpace(r.Header.Get("Authorization"))
		const prefix = "Bearer "
		if len(authHdr) <= len(prefix) || !strings.EqualFold(authHdr[:len(prefix)], prefix) {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"ok":false,"error":"unauthorized"}`))
			return
		}
		gotKey := strings.TrimSpace(authHdr[len(prefix):])
		if subtle.ConstantTimeCompare([]byte(gotKey), []byte(expectedKey)) != 1 {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"ok":false,"error":"unauthorized"}`))
			return
		}

		if tgBot != nil && tgBot.HasFleet() {
			name := r.URL.Query().Get("instance")
			if name == "" {
				if _, _, exists := tgBot.InstanceBackend("main"); !exists {
					_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "instances": tgBot.InstanceNames()})
					return
				}
				name = "main"
			}
			ist, im, ok := tgBot.InstanceBackend(name)
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"ok":false,"error":"unknown instance"}`))
				return
			}
			snap := im.CollectSnapshotCached(r.Context(), r.URL.Query().Get("refresh") == "1" || strings.EqualFold(r.URL.Query().Get("refresh"), "true"))
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "mode": mode, "instance": name, "instances": tgBot.InstanceNames(), "state": ist.Snapshot(), "snapshot": snap})
			return
		}
		qRefresh := r.URL.Query().Get("refresh")
		force := qRefresh == "1" || strings.EqualFold(qRefresh, "true")
		snap := mgr.CollectSnapshotCached(r.Context(), force)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"ok":       true,
			"mode":     mode,
			"state":    state.Snapshot(),
			"snapshot": snap,
		})
	})

	if mode == "webhook" && tgBot != nil {
		mux.Handle(cfg.TGWebhookPath, tgBot.WebhookHandler(ctx, cfg.TGWebhookSecret))
	}

	// Gateway multi-key metering proxy (/v1/) and embedded Web UI + TG Mini App (/panel/).
	if cfg != nil && cfg.WorkDir != "" {
		gwDir := filepath.Join(cfg.WorkDir, "gateway")
		gwStore, err := gateway.NewStore(gwDir, 90)
		if err != nil {
			log.Printf("[gateway] warn init store: %v", err)
		} else {
			gwResolver := &fleetGatewayResolver{
				rootCfg:   cfg,
				rootState: state,
				rootMgr:   mgr,
				tgBot:     tgBot,
			}
			gwProxy := gateway.NewProxy(gwStore, gwResolver)
			mux.Handle("/v1/", gwProxy)
			if gwAuth, aerr := gateway.NewPanelAuth(gateway.PanelAuthConfig{
				StoreDir:      gwDir,
				TGBotToken:    cfg.TGBotToken,
				AllowedUsers:  cfg.AllowedUsers,
				PanelAdminKey: cfg.PanelAdminKey,
				BotAPIKey:     cfg.APIKey,
			}); aerr != nil {
				log.Printf("[gateway] warn init panel auth: %v", aerr)
			} else {
				gwPanel := gateway.NewPanelHandler(gwStore, gwResolver, gwAuth)
				gwPanel.SetProxy(gwProxy)
				mux.Handle("/panel", gwPanel)
				mux.Handle("/panel/", gwPanel)
			}
			if ctx != nil {
				go gwStore.StartRetentionLoop(ctx)
				go gwProxy.RefreshModels(ctx)
			}
			cleanup = func() {
				if cerr := gwStore.Close(); cerr != nil {
					log.Printf("[gateway] warn close store: %v", cerr)
				}
			}
		}
	}
	return mux, cleanup
}

func main() {
	cfg, err := config.LoadFromEnv()
	if err != nil {
		log.Fatalf("load config: %v", err)
	}
	if cfg.TGBotToken == "" {
		log.Fatal("TG_BOT_TOKEN is required")
	}
	if len(cfg.AllowedUsers) == 0 {
		log.Fatal("TG_ALLOWED_USERS is required (comma-separated Telegram numeric user IDs)")
	}
	if err := os.MkdirAll(filepath.Join(cfg.WorkDir, "logs"), 0o700); err != nil {
		log.Fatalf("prepare workdir %s: %v", cfg.WorkDir, err)
	}

	state, err := config.LoadState(cfg.WorkDir)
	if err != nil {
		log.Fatalf("[main] cannot adopt saved instance: %v", err)
	}

	tg := tgapi.NewClient(cfg.TGAPIBase, cfg.TGBotToken)
	mgr := colab.NewManager(cfg, state)
	tgBot := bot.New(cfg, state, tg, mgr)
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	var (
		sshCancel context.CancelFunc
		sshDone   <-chan struct{}
	)
	if os.Getenv("G4BOT_SSH_RECEIVER") == "1" {
		var sshCtx context.Context
		sshCtx, sshCancel = context.WithCancel(context.Background())
		done, err := startTunnelReceiver(sshCtx, "/app/tunnel-receiver", 3*time.Second)
		if err != nil {
			log.Fatalf("[ssh] prepare receiver: %v", err)
		}
		sshDone = done
	}
	if err := tgBot.EnableFleet(ctx); err != nil {
		log.Fatalf("load instances: %v", err)
	}
	if legacy, manager, ok := tgBot.InstanceBackend("main"); ok {
		state, mgr = legacy, manager
	}
	var draining atomic.Bool
	// Unified HTTP server multiplexing /healthz, /api/v1/status, and (in webhook mode) TGWebhookPath.
	mux, gwCleanup := buildHTTPMuxWithLifecycle(ctx, cfg, state, mgr, tgBot, &draining)
	defer gwCleanup()
	httpSrv := &http.Server{
		Addr:              cfg.HTTPListen,
		Handler:           mux,
		BaseContext:       func(net.Listener) context.Context { return ctx },
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	go func() {
		if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("[http] server failed on %s: %v", cfg.HTTPListen, err)
		}
	}()

	tgBot.RegisterCommands(ctx)

	var bgWG sync.WaitGroup
	if cfg.TGMode == "webhook" {
		if err := tg.SetWebhook(ctx, tgapi.SetWebhookReq{
			URL:                cfg.TGWebhookURL,
			SecretToken:        cfg.TGWebhookSecret,
			AllowedUpdates:     tgapi.DefaultAllowedUpdates,
			DropPendingUpdates: cfg.TGWebhookDropPending,
		}); err != nil {
			log.Fatalf("[main] setWebhook failed: %v", err)
		}
		log.Printf("[main] mode=webhook listen=%s path=%s url=%s workdir=%s skill=%s users=%v tz=%s",
			cfg.HTTPListen, cfg.TGWebhookPath, cfg.TGWebhookURL, cfg.WorkDir, cfg.SkillDir, cfg.AllowedUsersSlice, cfg.TZ)
	} else {
		if err := tg.DeleteWebhook(ctx, cfg.TGWebhookDropPending); err != nil {
			log.Printf("[main] deleteWebhook note: %v", err)
		}
		bgWG.Add(1)
		go func() {
			defer bgWG.Done()
			tgBot.RunPolling(ctx)
		}()
		log.Printf("[main] mode=polling listen=%s workdir=%s skill=%s users=%v tz=%s",
			cfg.HTTPListen, cfg.WorkDir, cfg.SkillDir, cfg.AllowedUsersSlice, cfg.TZ)
	}

	// Pre-warm shared account pool, snapshots, and online hardware telemetry asynchronously for instant first clicks.
	bgWG.Add(1)
	go func() {
		defer bgWG.Done()
		tgBot.WarmupCaches(ctx)
	}()

	if cfg.SendStartupCard {
		bgWG.Add(1)
		go func() {
			defer bgWG.Done()
			snapCtx, snapCancel := context.WithTimeout(ctx, 25*time.Second)
			defer snapCancel()
			tgBot.BroadcastDirectory(snapCtx)
		}()
	}

	<-ctx.Done()
	log.Println("[main] shutting down gracefully...")
	draining.Store(true)
	shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = httpSrv.Shutdown(shutCtx)

	drainCtx, drainCancel := context.WithTimeout(context.Background(), 4*time.Minute+5*time.Second)
	defer drainCancel()
	if err := tgBot.DrainInstances(drainCtx); err != nil {
		log.Printf("[main] task cleanup unconfirmed: %v", err)
	}
	waitMainDone := make(chan struct{})
	go func() {
		bgWG.Wait()
		close(waitMainDone)
	}()
	select {
	case <-waitMainDone:
	case <-drainCtx.Done():
		log.Printf("[main] background workers did not exit before deadline: %v", drainCtx.Err())
	}
	if sshCancel != nil {
		sshCancel()
		<-sshDone
	}
}
