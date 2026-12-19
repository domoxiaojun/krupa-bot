package main

import (
	"crypto/subtle"
	"net"
	"net/url"
	"strings"

	"colab-g4-tgbot/internal/bot"
	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/gateway"
)

type fleetGatewayResolver struct {
	rootCfg   *config.Config
	rootState *config.BotState
	rootMgr   *colab.Manager
	tgBot     *bot.Bot
}

func resolveInstanceTarget(name string, cfg *config.Config, st *config.BotState, mgr *colab.Manager) gateway.InstanceTarget {
	if name == "" {
		name = "main"
	}
	target := gateway.InstanceTarget{
		Name: name,
	}
	if cfg != nil {
		vars := cfg.DeploymentVars()
		target.BasaltKey = strings.TrimSpace(vars["BASALT_KEY"])
		if target.BasaltKey == "" {
			target.BasaltKey = strings.TrimSpace(cfg.RootValue("BASALT_KEY", ""))
		}
		upstream := strings.TrimSpace(vars["SSH_TUNNEL_URL"])
		if upstream == "" {
			port := strings.TrimSpace(cfg.SSHRemotePort())
			if port != "" {
				u := url.URL{Scheme: "http", Host: net.JoinHostPort("127.0.0.1", port)}
				upstream = u.String()
			}
		}
		target.UpstreamURL = upstream
		target.Route = strings.TrimSpace(vars["TUNNEL_MODE"])
		if target.Route == "" {
			target.Route = "ssh"
		}
	}
	if st != nil {
		target.Account = st.Snapshot().ActiveAccount
	}
	if mgr != nil {
		snap, hasCache, _ := mgr.CachedSnapshotStatus()
		if hasCache && (snap.HealthOK || snap.ModelsOK || (snap.SSHRoute != nil && snap.SSHRoute.OK)) {
			target.Online = true
		}
	}
	return target
}

func (r *fleetGatewayResolver) ResolveInstance(name string) (gateway.InstanceTarget, bool) {
	if name == "" {
		name = "main"
	}
	if r.tgBot != nil && r.tgBot.HasFleet() {
		if icfg, ist, imgr, ok := r.tgBot.InstanceConfig(name); ok {
			return resolveInstanceTarget(name, icfg, ist, imgr), true
		}
		return gateway.InstanceTarget{}, false
	}
	if name == "main" && r.rootCfg != nil {
		return resolveInstanceTarget("main", r.rootCfg, r.rootState, r.rootMgr), true
	}
	return gateway.InstanceTarget{}, false
}

func (r *fleetGatewayResolver) DefaultInstance() (gateway.InstanceTarget, bool) {
	if t, ok := r.ResolveInstance("main"); ok {
		return t, true
	}
	if r.tgBot != nil && r.tgBot.HasFleet() {
		for _, name := range r.tgBot.InstanceNames() {
			if t, ok := r.ResolveInstance(name); ok {
				return t, true
			}
		}
	}
	return gateway.InstanceTarget{}, false
}

func (r *fleetGatewayResolver) ListInstances() []gateway.InstanceTarget {
	if r.tgBot != nil && r.tgBot.HasFleet() {
		names := r.tgBot.InstanceNames()
		out := make([]gateway.InstanceTarget, 0, len(names))
		for _, name := range names {
			if t, ok := r.ResolveInstance(name); ok {
				out = append(out, t)
			}
		}
		return out
	}
	if r.rootCfg != nil {
		return []gateway.InstanceTarget{resolveInstanceTarget("main", r.rootCfg, r.rootState, r.rootMgr)}
	}
	return nil
}

// MatchMasterKey matches a real BASALT_KEY strictly to its owning instance ("main" takes priority).
func (r *fleetGatewayResolver) MatchMasterKey(token string) (gateway.InstanceTarget, bool) {
	if token == "" {
		return gateway.InstanceTarget{}, false
	}
	if mainTarget, ok := r.ResolveInstance("main"); ok && mainTarget.BasaltKey != "" {
		if subtle.ConstantTimeCompare([]byte(token), []byte(mainTarget.BasaltKey)) == 1 {
			return mainTarget, true
		}
	}
	for _, t := range r.ListInstances() {
		if t.Name == "main" || t.BasaltKey == "" {
			continue
		}
		if subtle.ConstantTimeCompare([]byte(token), []byte(t.BasaltKey)) == 1 {
			return t, true
		}
	}
	return gateway.InstanceTarget{}, false
}
