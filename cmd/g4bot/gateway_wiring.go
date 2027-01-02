package main

import (
	"crypto/subtle"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"colab-g4-tgbot/internal/bot"
	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/gateway"
)

type envFileStamp struct {
	exists  bool
	modNano int64
	size    int64
}

func statEnvFile(dir string) envFileStamp {
	if dir == "" {
		return envFileStamp{}
	}
	info, err := os.Stat(filepath.Join(dir, ".env"))
	if err != nil {
		return envFileStamp{}
	}
	return envFileStamp{
		exists:  true,
		modNano: info.ModTime().UnixNano(),
		size:    info.Size(),
	}
}

type envFallbackSnapshot struct {
	basaltKey  string
	sshPort    string
	basaltPort string
}

func readEnvFallbackSnapshot() envFallbackSnapshot {
	return envFallbackSnapshot{
		basaltKey:  os.Getenv("BASALT_KEY"),
		sshPort:    os.Getenv("SSH_TUNNEL_REMOTE_PORT"),
		basaltPort: os.Getenv("BASALT_PORT"),
	}
}

type overrideSnapshot struct {
	basaltKey  string
	sshURL     string
	sshPort    string
	basaltPort string
	tunnelMode string
}

func readOverrideSnapshot(ov map[string]string) overrideSnapshot {
	if len(ov) == 0 {
		return overrideSnapshot{}
	}
	return overrideSnapshot{
		basaltKey:  ov["BASALT_KEY"],
		sshURL:     ov["SSH_TUNNEL_URL"],
		sshPort:    ov["SSH_TUNNEL_REMOTE_PORT"],
		basaltPort: ov["BASALT_PORT"],
		tunnelMode: ov["TUNNEL_MODE"],
	}
}

type cachedInstanceConfig struct {
	cfg       *config.Config
	baseDir   string
	workDir   string
	baseStamp envFileStamp
	workStamp envFileStamp
	envSnap   envFallbackSnapshot
	ovSnap    overrideSnapshot
	basaltKey string
	upstream  string
	parsedURL *url.URL
	route     string
}

type fleetGatewayResolver struct {
	rootCfg   *config.Config
	rootState *config.BotState
	rootMgr   *colab.Manager
	tgBot     *bot.Bot

	cacheMu sync.RWMutex
	cache   map[string]cachedInstanceConfig
}

func lookupConfigVar(vars map[string]string, key, envFallback, defFallback string) string {
	if v := strings.TrimSpace(vars[key]); v != "" {
		return v
	}
	if v := strings.TrimSpace(envFallback); v != "" {
		return v
	}
	return defFallback
}

func (r *fleetGatewayResolver) resolveConfigCached(name string, cfg *config.Config) (basaltKey, upstream string, parsed *url.URL, route string) {
	if cfg == nil {
		return "", "", nil, ""
	}
	baseDir := cfg.WorkDir
	if cfg.BaseDir != "" {
		baseDir = cfg.BaseDir
	}
	workDir := ""
	if cfg.BaseDir != "" && cfg.WorkDir != "" && cfg.WorkDir != cfg.BaseDir {
		workDir = cfg.WorkDir
	}
	baseStamp := statEnvFile(baseDir)
	workStamp := statEnvFile(workDir)
	envSnap := readEnvFallbackSnapshot()
	ovSnap := readOverrideSnapshot(cfg.Overrides)

	r.cacheMu.RLock()
	if r.cache != nil {
		if entry, ok := r.cache[name]; ok &&
			entry.cfg == cfg &&
			entry.baseDir == baseDir &&
			entry.workDir == workDir &&
			entry.baseStamp == baseStamp &&
			entry.workStamp == workStamp &&
			entry.envSnap == envSnap &&
			entry.ovSnap == ovSnap {
			r.cacheMu.RUnlock()
			return entry.basaltKey, entry.upstream, entry.parsedURL, entry.route
		}
	}
	r.cacheMu.RUnlock()

	vars := cfg.DeploymentVars()
	basaltKey = lookupConfigVar(vars, "BASALT_KEY", envSnap.basaltKey, "")
	upstream = strings.TrimSpace(vars["SSH_TUNNEL_URL"])
	if upstream == "" {
		port := lookupConfigVar(vars, "SSH_TUNNEL_REMOTE_PORT", envSnap.sshPort,
			lookupConfigVar(vars, "BASALT_PORT", envSnap.basaltPort, "18060"))
		if port != "" {
			u := url.URL{Scheme: "http", Host: net.JoinHostPort("127.0.0.1", port)}
			upstream = u.String()
		}
	}
	if upstream != "" {
		if u, err := url.Parse(upstream); err == nil && u.Host != "" {
			parsed = u
		}
	}
	route = strings.TrimSpace(vars["TUNNEL_MODE"])
	if route == "" {
		route = "ssh"
	}

	r.cacheMu.Lock()
	if r.cache == nil {
		r.cache = make(map[string]cachedInstanceConfig)
	}
	r.cache[name] = cachedInstanceConfig{
		cfg:       cfg,
		baseDir:   baseDir,
		workDir:   workDir,
		baseStamp: baseStamp,
		workStamp: workStamp,
		envSnap:   envSnap,
		ovSnap:    ovSnap,
		basaltKey: basaltKey,
		upstream:  upstream,
		parsedURL: parsed,
		route:     route,
	}
	r.cacheMu.Unlock()
	return basaltKey, upstream, parsed, route
}

func (r *fleetGatewayResolver) resolveInstanceTarget(name string, cfg *config.Config, st *config.BotState, mgr *colab.Manager, includeStatus bool) gateway.InstanceTarget {
	if name == "" {
		name = "main"
	}
	target := gateway.InstanceTarget{
		Name: name,
	}
	if cfg != nil {
		target.BasaltKey, target.UpstreamURL, target.ParsedURL, target.Route = r.resolveConfigCached(name, cfg)
	}
	if st != nil {
		target.Account = st.Snapshot().ActiveAccount
	}
	if mgr != nil {
		target.Catalog = &mgr.ModelCatalog
	}
	if includeStatus && mgr != nil {
		snap, hasCache, _ := mgr.CachedSnapshotStatus()
		if hasCache {
			if snap.HealthOK || snap.ModelsOK || (snap.SSHRoute != nil && snap.SSHRoute.OK) {
				target.Online = true
			}
			target.PublicURL = snap.PublicURL
			target.HealthLatencyMs = snap.HealthLatencyMS
			target.ObservedPreset = snap.ObservedPreset
			if snap.ModelsOK && len(snap.Models) > 0 {
				target.ModelAlias = snap.Models[0]
			} else if snap.ModelAlias != "" {
				target.ModelAlias = snap.ModelAlias
			} else if snap.Preset.Alias != "" {
				target.ModelAlias = snap.Preset.Alias
			}
			if snap.Preset.Label != "" {
				target.ModelLabel = snap.Preset.Label
			}
			for _, acc := range snap.Accounts {
				if strings.EqualFold(acc.Account, target.Account) {
					if acc.HasBalance {
						bal := acc.Balance
						target.CCUBalance = &bal
					}
					if acc.HasRate {
						rate := acc.RatePerHr
						target.CCURatePerHr = &rate
					}
					break
				}
			}
			if hw := snap.Hardware; hw != nil && hw.OK {
				if g := hw.GPU; g != nil && g.Name != "" {
					target.GPU = &gateway.InstanceGPUInfo{
						Name:        g.Name,
						MemUsedMiB:  g.MemUsedMiB,
						MemTotalMiB: g.MemTotalMiB,
						TempC:       g.TempC,
						UtilGPUPct:  g.UtilGPUPct,
						PowerW:      g.PowerW,
						PowerLimitW: g.PowerLimitW,
					}
				}
				if h := hw.Host; h != nil && h.MemTotalBytes > 0 {
					target.Host = &gateway.InstanceHostInfo{
						MemUsedBytes:   h.MemUsedBytes,
						MemTotalBytes:  h.MemTotalBytes,
						DiskUsedBytes:  h.DiskUsedBytes,
						DiskTotalBytes: h.DiskTotalBytes,
						DiskUsedPct:    h.DiskUsedPct,
						CPUCores:       h.CPUCores,
						Load1m:         h.Load1m,
						UptimeSec:      int64(h.UptimeSec),
					}
				}
			}
		}
	}
	if includeStatus && target.Catalog != nil {
		if rows, fresh := target.Catalog.Current(target.UpstreamURL, target.BasaltKey, false); fresh {
			target.Online = len(rows) > 0
			target.ObservedPreset = ""
			for _, row := range rows {
				if row.Task == "chat" {
					target.ModelAlias = row.ID
					target.ObservedPreset = row.Exact
					break
				}
			}
		}
	}
	return target
}

func (r *fleetGatewayResolver) resolveInstance(name string, includeStatus bool) (gateway.InstanceTarget, bool) {
	if name == "" {
		name = "main"
	}
	if r.tgBot != nil && r.tgBot.HasFleet() {
		if icfg, ist, imgr, ok := r.tgBot.InstanceConfig(name); ok {
			return r.resolveInstanceTarget(name, icfg, ist, imgr, includeStatus), true
		}
		return gateway.InstanceTarget{}, false
	}
	if name == "main" && r.rootCfg != nil {
		return r.resolveInstanceTarget("main", r.rootCfg, r.rootState, r.rootMgr, includeStatus), true
	}
	return gateway.InstanceTarget{}, false
}

func (r *fleetGatewayResolver) ResolveInstance(name string) (gateway.InstanceTarget, bool) {
	return r.resolveInstance(name, false)
}

func (r *fleetGatewayResolver) DefaultInstance() (gateway.InstanceTarget, bool) {
	if t, ok := r.resolveInstance("main", false); ok {
		return t, true
	}
	if r.tgBot != nil && r.tgBot.HasFleet() {
		for _, name := range r.tgBot.InstanceNames() {
			if name == "main" {
				continue
			}
			if t, ok := r.resolveInstance(name, false); ok {
				return t, true
			}
		}
	}
	return gateway.InstanceTarget{}, false
}

func (r *fleetGatewayResolver) listInstances(includeStatus bool) []gateway.InstanceTarget {
	if r.tgBot != nil && r.tgBot.HasFleet() {
		names := r.tgBot.InstanceNames()
		out := make([]gateway.InstanceTarget, 0, len(names))
		for _, name := range names {
			if t, ok := r.resolveInstance(name, includeStatus); ok {
				out = append(out, t)
			}
		}
		return out
	}
	if r.rootCfg != nil {
		return []gateway.InstanceTarget{r.resolveInstanceTarget("main", r.rootCfg, r.rootState, r.rootMgr, includeStatus)}
	}
	return nil
}

func (r *fleetGatewayResolver) ListInstances() []gateway.InstanceTarget {
	return r.listInstances(false)
}

// ListInstancesWithStatus populates live Online flags for the panel API while
// keeping proxy hot-path calls free of snapshot disk/overlay overhead.
func (r *fleetGatewayResolver) ListInstancesWithStatus() []gateway.InstanceTarget {
	return r.listInstances(true)
}

// MatchMasterKey matches a real BASALT_KEY strictly to its owning instance ("main" takes priority).
func (r *fleetGatewayResolver) MatchMasterKey(token string) (gateway.InstanceTarget, bool) {
	if token == "" {
		return gateway.InstanceTarget{}, false
	}
	if mainTarget, ok := r.resolveInstance("main", false); ok && mainTarget.BasaltKey != "" {
		if subtle.ConstantTimeCompare([]byte(token), []byte(mainTarget.BasaltKey)) == 1 {
			return mainTarget, true
		}
	}
	if r.tgBot == nil || !r.tgBot.HasFleet() {
		return gateway.InstanceTarget{}, false
	}
	for _, name := range r.tgBot.InstanceNames() {
		if name == "main" {
			continue
		}
		t, ok := r.resolveInstance(name, false)
		if !ok || t.BasaltKey == "" {
			continue
		}
		if subtle.ConstantTimeCompare([]byte(token), []byte(t.BasaltKey)) == 1 {
			return t, true
		}
	}
	return gateway.InstanceTarget{}, false
}
