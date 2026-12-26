package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"colab-g4-tgbot/internal/bot"
	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

func TestFleetGatewayResolverSingleInstanceAndCacheInvalidation(t *testing.T) {
	t.Setenv("BASALT_KEY", "")
	t.Setenv("SSH_TUNNEL_REMOTE_PORT", "")
	t.Setenv("BASALT_PORT", "")

	tmp := t.TempDir()
	envPath := filepath.Join(tmp, ".env")
	if err := os.WriteFile(envPath, []byte("BASALT_KEY=single-main-key\nSSH_TUNNEL_REMOTE_PORT=18091\nTUNNEL_MODE=both\n"), 0o600); err != nil {
		t.Fatalf("write .env: %v", err)
	}

	cfg := &config.Config{
		WorkDir:  tmp,
		TZ:       "UTC",
		Location: time.UTC,
	}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}
	if err := st.Update(func(d *config.BotStateData) {
		d.ActiveAccount = "acc-primary"
	}); err != nil {
		t.Fatalf("Update state: %v", err)
	}
	mgr := colab.NewManager(cfg, st)
	resolver := &fleetGatewayResolver{
		rootCfg:   cfg,
		rootState: st,
		rootMgr:   mgr,
	}

	// Empty name defaults to main.
	target, ok := resolver.ResolveInstance("")
	if !ok {
		t.Fatalf("expected ResolveInstance(\"\") to succeed")
	}
	if target.Name != "main" || target.BasaltKey != "single-main-key" {
		t.Fatalf("unexpected main target: %+v", target)
	}
	if target.UpstreamURL != "http://127.0.0.1:18091" {
		t.Fatalf("unexpected UpstreamURL: %q", target.UpstreamURL)
	}
	if target.ParsedURL == nil || target.ParsedURL.Host != "127.0.0.1:18091" {
		t.Fatalf("expected pre-parsed URL, got %+v", target.ParsedURL)
	}
	if target.Route != "both" || target.Account != "acc-primary" {
		t.Fatalf("unexpected route/account: %+v", target)
	}
	// Proxy hot path does not probe/populate Online status via CachedSnapshotStatus.
	if target.Online {
		t.Fatalf("expected hot-path ResolveInstance to leave Online=false")
	}

	// Unknown instance returns false in single-instance mode.
	if _, ok := resolver.ResolveInstance("beta"); ok {
		t.Fatalf("expected unknown instance to return false")
	}

	// MatchMasterKey works for main and rejects empty/wrong keys.
	if _, ok := resolver.MatchMasterKey(""); ok {
		t.Fatalf("expected empty master key to fail")
	}
	if _, ok := resolver.MatchMasterKey("wrong-key"); ok {
		t.Fatalf("expected wrong master key to fail")
	}
	matched, ok := resolver.MatchMasterKey("single-main-key")
	if !ok || matched.Name != "main" {
		t.Fatalf("expected MatchMasterKey to match main, got ok=%v target=%+v", ok, matched)
	}

	// DefaultInstance returns main.
	def, ok := resolver.DefaultInstance()
	if !ok || def.Name != "main" {
		t.Fatalf("expected DefaultInstance main, got ok=%v target=%+v", ok, def)
	}

	// Dynamic .env update invalidates cache immediately without stale reads.
	if err := config.UpdateWorkEnv(tmp, map[string]string{
		"BASALT_KEY":     "rotated-main-key-v2",
		"SSH_TUNNEL_URL": "http://127.0.0.1:19999",
		"TUNNEL_MODE":    "ssh",
	}); err != nil {
		t.Fatalf("UpdateWorkEnv: %v", err)
	}
	if err := st.Update(func(d *config.BotStateData) {
		d.ActiveAccount = "acc-rotated"
	}); err != nil {
		t.Fatalf("Update state account: %v", err)
	}

	updated, ok := resolver.ResolveInstance("main")
	if !ok {
		t.Fatalf("ResolveInstance after update failed")
	}
	if updated.BasaltKey != "rotated-main-key-v2" || updated.UpstreamURL != "http://127.0.0.1:19999" || updated.Route != "ssh" || updated.Account != "acc-rotated" {
		t.Fatalf("cache returned stale data after .env/state update: %+v", updated)
	}
	if updated.ParsedURL == nil || updated.ParsedURL.Host != "127.0.0.1:19999" {
		t.Fatalf("expected updated ParsedURL, got %+v", updated.ParsedURL)
	}
	if _, ok := resolver.MatchMasterKey("single-main-key"); ok {
		t.Fatalf("old master key should no longer match after rotation")
	}
	if m2, ok := resolver.MatchMasterKey("rotated-main-key-v2"); !ok || m2.Name != "main" {
		t.Fatalf("new master key should match main, got ok=%v target=%+v", ok, m2)
	}

	// Dynamic process env fallback invalidation when .env omits BASALT_KEY.
	if err := os.Remove(envPath); err != nil {
		t.Fatalf("remove .env: %v", err)
	}
	t.Setenv("BASALT_KEY", "proc-env-key")
	t.Setenv("SSH_TUNNEL_REMOTE_PORT", "18123")
	fromEnv, ok := resolver.ResolveInstance("main")
	if !ok || fromEnv.BasaltKey != "proc-env-key" || fromEnv.UpstreamURL != "http://127.0.0.1:18123" {
		t.Fatalf("expected process env fallback after .env removal, got %+v", fromEnv)
	}
}

func TestFleetGatewayResolverMultiInstancePriorityAndFallback(t *testing.T) {
	t.Setenv("COLAB_ACCOUNT", "acc-main")
	t.Setenv("BASALT_KEY", "shared-key")
	t.Setenv("SSH_TUNNEL_REMOTE_PORT", "18060")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	tmp := t.TempDir()
	cfg := &config.Config{
		TGMode:            "polling",
		AllowedUsers:      map[int64]bool{1001: true},
		AllowedUsersSlice: []int64{1001},
		WorkDir:           tmp,
		TZ:                "UTC",
		Location:          time.UTC,
	}
	if err := os.WriteFile(filepath.Join(tmp, ".env"), []byte("BASALT_KEY=shared-key\nSSH_TUNNEL_REMOTE_PORT=18060\nTUNNEL_MODE=ssh\n"), 0o600); err != nil {
		t.Fatalf("write root .env: %v", err)
	}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}

	// Save two fleet instances: beta shares main's key, gamma has a unique key.
	if _, _, err := cfg.SaveInstance(config.Instance{
		Name:    "beta",
		Account: "acc-beta",
		Route:   "ssh:18061",
		Key:     "shared-key",
	}, "official-mxfp8"); err != nil {
		t.Fatalf("SaveInstance beta: %v", err)
	}
	if _, _, err := cfg.SaveInstance(config.Instance{
		Name:    "gamma",
		Account: "acc-gamma",
		Route:   "ssh:18062",
		Key:     "gamma-only-key",
	}, "official-mxfp8"); err != nil {
		t.Fatalf("SaveInstance gamma: %v", err)
	}

	tg := tgapi.NewClient("https://api.telegram.org", "dummy")
	mgr := colab.NewManager(cfg, st)
	tgBot := bot.New(cfg, st, tg, mgr)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := tgBot.EnableFleet(ctx); err != nil {
		t.Fatalf("EnableFleet: %v", err)
	}

	resolver := &fleetGatewayResolver{
		rootCfg:   cfg,
		rootState: st,
		rootMgr:   mgr,
		tgBot:     tgBot,
	}

	// ListInstances should return all 3 instances with pre-parsed URLs.
	list := resolver.ListInstances()
	if len(list) != 3 {
		t.Fatalf("expected 3 fleet instances, got %d: %+v", len(list), list)
	}
	// ListInstancesWithStatus should return the same instances cleanly.
	withStatus := resolver.ListInstancesWithStatus()
	if len(withStatus) != 3 {
		t.Fatalf("expected 3 instances from ListInstancesWithStatus, got %d", len(withStatus))
	}

	// ResolveInstance resolves each instance accurately.
	beta, ok := resolver.ResolveInstance("beta")
	if !ok || beta.Name != "beta" || beta.UpstreamURL != "http://127.0.0.1:18061" || beta.Account != "acc-beta" {
		t.Fatalf("unexpected beta target: ok=%v target=%+v", ok, beta)
	}
	gamma, ok := resolver.ResolveInstance("gamma")
	if !ok || gamma.Name != "gamma" || gamma.UpstreamURL != "http://127.0.0.1:18062" || gamma.BasaltKey != "gamma-only-key" {
		t.Fatalf("unexpected gamma target: ok=%v target=%+v", ok, gamma)
	}
	if _, ok := resolver.ResolveInstance("ghost"); ok {
		t.Fatalf("expected ghost instance to fail")
	}

	// DefaultInstance prefers main when present.
	def, ok := resolver.DefaultInstance()
	if !ok || def.Name != "main" {
		t.Fatalf("expected main as DefaultInstance, got ok=%v target=%+v", ok, def)
	}

	// MatchMasterKey gives main priority on shared key, and routes unique key to gamma.
	mShared, ok := resolver.MatchMasterKey("shared-key")
	if !ok || mShared.Name != "main" {
		t.Fatalf("expected shared key to prioritize main, got ok=%v target=%+v", ok, mShared)
	}
	mGamma, ok := resolver.MatchMasterKey("gamma-only-key")
	if !ok || mGamma.Name != "gamma" {
		t.Fatalf("expected gamma-only-key to match gamma, got ok=%v target=%+v", ok, mGamma)
	}
	if _, ok := resolver.MatchMasterKey("nonexistent-key"); ok {
		t.Fatalf("expected nonexistent key to fail")
	}
}

func TestFleetGatewayResolverDefaultFallbackWithoutMain(t *testing.T) {
	t.Setenv("COLAB_ACCOUNT", "")
	t.Setenv("BASALT_KEY", "")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")

	tmp := t.TempDir()
	cfg := &config.Config{
		TGMode:            "polling",
		AllowedUsers:      map[int64]bool{1001: true},
		AllowedUsersSlice: []int64{1001},
		WorkDir:           tmp,
		TZ:                "UTC",
		Location:          time.UTC,
	}
	st, err := config.LoadState(tmp)
	if err != nil {
		t.Fatalf("LoadState: %v", err)
	}

	// Only create non-main fleet instances (no bot_state.json, no logs/, no COLAB_ACCOUNT -> main is not attached).
	if _, _, err := cfg.SaveInstance(config.Instance{
		Name:    "alpha",
		Account: "acc-alpha",
		Route:   "ssh:18071",
		Key:     "alpha-key",
	}, "official-mxfp8"); err != nil {
		t.Fatalf("SaveInstance alpha: %v", err)
	}
	if _, _, err := cfg.SaveInstance(config.Instance{
		Name:    "beta",
		Account: "acc-beta",
		Route:   "ssh:18072",
		Key:     "beta-key",
	}, "official-mxfp8"); err != nil {
		t.Fatalf("SaveInstance beta: %v", err)
	}

	tg := tgapi.NewClient("https://api.telegram.org", "dummy")
	mgr := colab.NewManager(cfg, st)
	tgBot := bot.New(cfg, st, tg, mgr)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := tgBot.EnableFleet(ctx); err != nil {
		t.Fatalf("EnableFleet: %v", err)
	}

	resolver := &fleetGatewayResolver{
		rootCfg:   cfg,
		rootState: st,
		rootMgr:   mgr,
		tgBot:     tgBot,
	}

	if _, ok := resolver.ResolveInstance("main"); ok {
		t.Fatalf("expected main not to exist in fleet without main instance")
	}

	// DefaultInstance should fall back to the first available fleet instance (alpha).
	def, ok := resolver.DefaultInstance()
	if !ok || def.Name != "alpha" {
		t.Fatalf("expected DefaultInstance fallback to alpha, got ok=%v target=%+v", ok, def)
	}

	// MatchMasterKey works without main present.
	mb, ok := resolver.MatchMasterKey("beta-key")
	if !ok || mb.Name != "beta" {
		t.Fatalf("expected MatchMasterKey to match beta, got ok=%v target=%+v", ok, mb)
	}

	// Empty resolver returns false cleanly.
	empty := &fleetGatewayResolver{}
	if _, ok := empty.DefaultInstance(); ok {
		t.Fatalf("expected empty resolver DefaultInstance to return false")
	}
	if list := empty.ListInstances(); len(list) != 0 {
		t.Fatalf("expected empty resolver ListInstances to be empty, got %+v", list)
	}
}
