package colab

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/config"
)

type cachedAccountEntry struct {
	usage AccountUsage
	at    time.Time
}

type acctFlight struct {
	done     chan struct{}
	accounts map[string]bool
	hasExt   bool
	results  []AccountUsage
	ok       bool
}

// AccountProbeCache shares recent per-account colab usage/session probes across managers
// and coalesces overlapping multi-account probes via superset singleflight.
type AccountProbeCache struct {
	mu       sync.Mutex
	ttl      time.Duration
	hasExt   bool
	extKnown bool
	items    map[string]cachedAccountEntry
	flights  []*acctFlight
}

// NewAccountProbeCache creates a shared account probe cache with the given TTL (default 45s).
func NewAccountProbeCache(ttl time.Duration) *AccountProbeCache {
	if ttl <= 0 {
		ttl = 45 * time.Second
	}
	return &AccountProbeCache{
		ttl:   ttl,
		items: make(map[string]cachedAccountEntry),
	}
}

// Invalidate clears cached account entries so the next lookup performs a fresh probe.
func (c *AccountProbeCache) Invalidate() {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.items = make(map[string]cachedAccountEntry)
	c.extKnown = false
	c.mu.Unlock()
}

func (c *AccountProbeCache) snapshotIfCachedLocked(peers []string, session string) (accounts []AccountUsage, hasExt, hit, stale bool) {
	if !c.extKnown {
		return nil, false, false, true
	}
	now := time.Now()
	out := make([]AccountUsage, len(peers))
	for i, acc := range peers {
		entry, ok := c.items[strings.ToLower(acc)]
		if !ok {
			return nil, false, false, true
		}
		if now.Sub(entry.at) >= c.ttl {
			stale = true
		}
		out[i] = applySessionScope(entry.usage, session)
	}
	return out, c.hasExt, true, stale
}

func (c *AccountProbeCache) snapshotIfCached(peers []string, session string) (accounts []AccountUsage, hasExt, hit, stale bool) {
	if c == nil || len(peers) == 0 {
		return nil, false, false, true
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.snapshotIfCachedLocked(peers, session)
}

func flightCoversPeers(fl *acctFlight, peers []string) bool {
	if fl == nil {
		return false
	}
	for _, p := range peers {
		if !fl.accounts[strings.ToLower(p)] {
			return false
		}
	}
	return true
}

func (c *AccountProbeCache) findMatchingFlightLocked(peers []string) *acctFlight {
	for _, fl := range c.flights {
		if flightCoversPeers(fl, peers) {
			return fl
		}
	}
	return nil
}

func (c *AccountProbeCache) removeFlightLocked(fl *acctFlight) {
	for i, existing := range c.flights {
		if existing == fl {
			c.flights = append(c.flights[:i], c.flights[i+1:]...)
			return
		}
	}
}

func (c *AccountProbeCache) storeResults(hasExt bool, res []AccountUsage) {
	now := time.Now()
	c.mu.Lock()
	c.hasExt = hasExt
	c.extKnown = true
	for _, au := range res {
		key := strings.ToLower(au.Account)
		c.items[key] = cachedAccountEntry{usage: au, at: now}
	}
	c.mu.Unlock()
}

func (c *AccountProbeCache) selectFromCacheOrFlight(peers []string, session string, fl *acctFlight) (bool, []AccountUsage, bool) {
	byKey := make(map[string]AccountUsage, len(fl.results))
	for _, au := range fl.results {
		byKey[strings.ToLower(au.Account)] = au
	}
	out := make([]AccountUsage, len(peers))
	for i, p := range peers {
		au, ok := byKey[strings.ToLower(p)]
		if !ok {
			return fl.hasExt, nil, false
		}
		out[i] = applySessionScope(au, session)
	}
	return fl.hasExt, out, fl.ok
}

// StartFlight registers or joins a multi-account probe flight before launching execution.
func (c *AccountProbeCache) StartFlight(
	peers []string,
	session string,
	force bool,
	execFn func() (hasExt bool, accounts []AccountUsage, ok bool),
) (wait func(context.Context) (bool, []AccountUsage, bool)) {
	c.mu.Lock()
	if !force {
		if cached, hasExt, hit, stale := c.snapshotIfCachedLocked(peers, session); hit && !stale {
			c.mu.Unlock()
			return func(context.Context) (bool, []AccountUsage, bool) {
				return hasExt, cached, true
			}
		}
	}
	if fl := c.findMatchingFlightLocked(peers); fl != nil {
		c.mu.Unlock()
		return func(ctx context.Context) (bool, []AccountUsage, bool) {
			select {
			case <-fl.done:
				return c.selectFromCacheOrFlight(peers, session, fl)
			case <-ctx.Done():
				return false, nil, false
			}
		}
	}
	accSet := make(map[string]bool, len(peers))
	for _, p := range peers {
		accSet[strings.ToLower(p)] = true
	}
	fl := &acctFlight{done: make(chan struct{}), accounts: accSet}
	c.flights = append(c.flights, fl)
	c.mu.Unlock()

	go func() {
		defer func() {
			c.mu.Lock()
			c.removeFlightLocked(fl)
			c.mu.Unlock()
			close(fl.done)
		}()
		hasExt, res, ok := execFn()
		fl.hasExt = hasExt
		fl.results = res
		fl.ok = ok
		if ok {
			c.storeResults(hasExt, res)
		}
	}()

	return func(ctx context.Context) (bool, []AccountUsage, bool) {
		select {
		case <-fl.done:
			return c.selectFromCacheOrFlight(peers, session, fl)
		case <-ctx.Done():
			return false, nil, false
		}
	}
}

func applySessionScope(au AccountUsage, sessionName string) AccountUsage {
	out := au
	if len(au.Sessions) > 0 {
		out.Sessions = append([]string(nil), au.Sessions...)
	}
	if sessionName == "" {
		return out
	}
	if au.SessionsRaw != "" && au.SessionsRaw != "unauthenticated" && au.SessionsRaw != "No active sessions" {
		out.ActiveG4 = false
		firstLine := ""
		for _, line := range strings.Split(au.SessionsRaw, "\n") {
			fields := strings.Fields(line)
			_, hw, ok := strings.Cut(line, "Hardware:")
			if !ok || len(fields) == 0 {
				continue
			}
			if firstLine == "" {
				firstLine = strings.TrimSpace(line)
			}
			hardware := strings.Fields(hw)
			hwName := strings.TrimSpace(hw)
			if len(hardware) > 0 {
				hwName = hardware[0]
			}
			if fields[0] == "["+sessionName+"]" && strings.EqualFold(hwName, "G4") {
				out.ActiveG4 = true
				out.ActiveHW = strings.TrimSpace(line)
			}
		}
		if !out.ActiveG4 && firstLine != "" {
			out.ActiveHW = firstLine
		}
		return out
	}
	prefix := sessionName + " ("
	for _, s := range au.Sessions {
		if strings.HasPrefix(s, prefix) && strings.Contains(strings.ToUpper(s), "(G4)") {
			out.ActiveG4 = true
			return out
		}
	}
	return out
}

func (m *Manager) loc() *time.Location {
	if m != nil && m.cfg != nil && m.cfg.Location != nil {
		return m.cfg.Location
	}
	return time.UTC
}

func (m *Manager) withLocalOverlay(snap Snapshot) Snapshot {
	if m == nil || m.cfg == nil || m.state == nil {
		return snap
	}
	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	preset, modelSource, modelHFRepo, modelName, modelAlias := m.resolveModelDeployment(st, eff)
	kvDtype := m.resolveKVDtype(st, eff)
	eff.BasaltKVCache = kvDtype
	ragEnabled := m.resolveRAGEnabled(st, eff)
	if ragEnabled {
		eff.LlamaRAGEnabled = "1"
	} else {
		eff.LlamaRAGEnabled = "0"
	}
	comfyEnabled := m.resolveComfyUIEnabled(st, eff)
	comfyPacks := m.resolveComfyUIPacks(st, eff)
	if comfyEnabled {
		eff.ComfyUIEnabled = "1"
	} else {
		eff.ComfyUIEnabled = "0"
	}
	eff.ComfyUIPacks = comfyPacks
	audioEnabled := m.resolveAudioEnabled(st, eff)
	audioPacks := m.resolveAudioPacks(st, eff)
	audioResidency := m.resolveAudioResidency(st, eff)
	if audioEnabled {
		eff.AudioEnabled = "1"
	} else {
		eff.AudioEnabled = "0"
	}
	eff.AudioPacks = audioPacks
	eff.AudioResidency = audioResidency

	if snap.CollectedAt.IsZero() {
		snap.CollectedAt = time.Now().In(m.loc())
	}
	snap.TZ = m.cfg.TZ
	snap.PublicURL = eff.PublicURL
	snap.Preset = preset
	snap.ModelSource = modelSource
	snap.ModelHFRepo = modelHFRepo
	snap.ModelName = modelName
	snap.ModelAlias = modelAlias
	snap.KVDtype = kvDtype
	snap.RAGEnabled = ragEnabled
	snap.EmbedAlias = eff.LlamaEmbedAlias
	snap.RerankAlias = eff.LlamaRerankAlias
	snap.ComfyUIEnabled = comfyEnabled
	snap.ComfyUIPacks = comfyPacks
	snap.AudioEnabled = audioEnabled
	snap.AudioPacks = audioPacks
	snap.AudioResidency = audioResidency
	snap.EngineFeatures = eff.EngineFeaturesSummary()
	snap.Task = m.TaskState()
	snap.Keepalive = m.LastKeepalive()
	snap.Bench = LoadBenchSummary(m.cfg.WorkDir)
	snap.Env.TunnelMode = eff.TunnelMode
	snap.Env.HasBasaltKey = eff.BasaltKey != ""
	snap.Env.HasHFToken = eff.HasHFToken
	snap.Env.HFUsername = eff.HFUsername
	snap.Env.HFTokenSource = eff.HFTokenSource
	snap.Env.ModelSource = modelSource
	snap.Env.ModelHFRepo = modelHFRepo
	snap.Env.ModelAlias = modelAlias
	snap.Env.BasaltKVPool = eff.BasaltKVPool
	snap.Env.BotUptime = time.Since(m.startedAt)
	_, manualStopErr := os.Stat(filepath.Join(m.cfg.WorkDir, "logs", "manual_stop"))
	snap.Env.ManualStopLocked = manualStopErr == nil

	if len(snap.Accounts) > 0 {
		copied := make([]AccountUsage, len(snap.Accounts))
		copy(copied, snap.Accounts)
		enrichAccountsMetadata(copied, m.cfg.RootDir())
		snap.Accounts = copied
	}
	if hw := m.CachedHardware(st.ActiveAccount, st.SessionName); hw != nil {
		snap.Hardware = hw
	}
	return snap
}

// QuickSnapshot returns the latest cached snapshot overlaid with live local config, task, and keepalive state (<1ms).
func (m *Manager) QuickSnapshot() Snapshot {
	m.snapMu.Lock()
	base := m.snapCache
	has := !m.snapCachedAt.IsZero()
	m.snapMu.Unlock()
	if !has {
		base = Snapshot{
			CollectedAt: time.Now().In(m.loc()),
			Env: EnvStatus{
				RuntimeLabel: fmt.Sprintf("%s/%s", runtime.GOOS, runtime.GOARCH),
			},
		}
	}
	return m.withLocalOverlay(base)
}

// CachedSnapshotStatus returns the cached snapshot without blocking (<1ms),
// reporting whether a remote snapshot has been collected and whether it is stale.
func (m *Manager) CachedSnapshotStatus() (snap Snapshot, hasCache bool, stale bool) {
	ttl := m.snapTTL
	if ttl <= 0 {
		ttl = 45 * time.Second
	}
	m.snapMu.Lock()
	if !m.snapCachedAt.IsZero() {
		cached := m.snapCache
		isStale := time.Since(m.snapCachedAt) >= ttl
		m.snapMu.Unlock()
		return m.withLocalOverlay(cached), true, isStale
	}
	m.snapMu.Unlock()
	return m.QuickSnapshot(), false, true
}

// CollectSnapshotSWR returns cached data immediately when available, indicating whether a background refresh is needed.
// On a cold start (empty cache), it performs a synchronous probe.
func (m *Manager) CollectSnapshotSWR(ctx context.Context) (Snapshot, bool) {
	ttl := m.snapTTL
	if ttl <= 0 {
		ttl = 45 * time.Second
	}
	m.snapMu.Lock()
	if !m.snapCachedAt.IsZero() {
		snap := m.snapCache
		stale := time.Since(m.snapCachedAt) >= ttl
		m.snapMu.Unlock()
		return m.withLocalOverlay(snap), stale
	}
	m.snapMu.Unlock()
	return m.CollectSnapshotCached(ctx, false), false
}

// CollectSnapshotCached returns a cached Snapshot within 45s TTL unless forceRefresh is true,
// coalescing concurrent callers via singleflight.
func (m *Manager) CollectSnapshotCached(ctx context.Context, forceRefresh bool) Snapshot {
	ttl := m.snapTTL
	if ttl <= 0 {
		ttl = 45 * time.Second
	}

	m.snapMu.Lock()
	if !forceRefresh && !m.snapCachedAt.IsZero() && time.Since(m.snapCachedAt) < ttl {
		snap := m.snapCache
		m.snapMu.Unlock()
		return m.withLocalOverlay(snap)
	}
	if fl := m.snapFlight; fl != nil && (!forceRefresh || fl.forced) {
		m.snapMu.Unlock()
		select {
		case <-fl.done:
			return m.withLocalOverlay(fl.snap)
		case <-ctx.Done():
			m.snapMu.Lock()
			cached := m.snapCache
			hasCache := !m.snapCachedAt.IsZero()
			m.snapMu.Unlock()
			if hasCache {
				return m.withLocalOverlay(cached)
			}
			return Snapshot{CollectedAt: time.Now()}
		}
	}
	fl := &snapCall{done: make(chan struct{}), forced: forceRefresh}
	m.snapFlight = fl
	m.snapMu.Unlock()

	bgCtx, bgCancel := context.WithTimeout(context.Background(), 45*time.Second)
	go func() {
		defer bgCancel()
		snap := m.collectLiveWithForce(bgCtx, forceRefresh)

		m.snapMu.Lock()
		if bgCtx.Err() == nil {
			m.snapCache = snap
			m.snapCachedAt = time.Now()
		}
		fl.snap = snap
		if m.snapFlight == fl {
			m.snapFlight = nil
		}
		close(fl.done)
		m.snapMu.Unlock()
	}()

	select {
	case <-fl.done:
		return m.withLocalOverlay(fl.snap)
	case <-ctx.Done():
		m.snapMu.Lock()
		cached := m.snapCache
		hasCache := !m.snapCachedAt.IsZero()
		m.snapMu.Unlock()
		if hasCache {
			return m.withLocalOverlay(cached)
		}
		return Snapshot{CollectedAt: time.Now()}
	}
}

// CollectSnapshot always gathers fresh public endpoint health, environment readiness, and Colab account info.
func (m *Manager) CollectSnapshot(ctx context.Context) Snapshot {
	return m.CollectSnapshotCached(ctx, true)
}

func (m *Manager) collectLiveWithForce(ctx context.Context, forceRefresh bool) Snapshot {
	if m.collectFn != nil {
		return m.collectFn(ctx)
	}
	return m.collectSnapshotLive(ctx, forceRefresh)
}

// StartAccountPoolProbe initiates or joins a shared account pool probe and returns a wait helper.
func (m *Manager) StartAccountPoolProbe(ctx context.Context, forceRefresh bool) func(context.Context) ([]AccountUsage, bool) {
	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	cliPath, _ := exec.LookPath("colab")
	if cliPath == "" {
		return func(context.Context) ([]AccountUsage, bool) {
			accounts := make([]AccountUsage, len(eff.KeepalivePeers))
			for i, acc := range eff.KeepalivePeers {
				accounts[i] = AccountUsage{
					Account:   acc,
					AuthState: "cli_missing",
					AuthNote:  "未安装 colab CLI",
					UsageRaw:  "(未找到 colab 可执行文件)",
				}
			}
			enrichAccountsMetadata(accounts, m.cfg.RootDir())
			return accounts, false
		}
	}
	if m.acctCache == nil {
		var (
			wg       sync.WaitGroup
			accounts []AccountUsage
			hasExt   bool
		)
		wg.Add(1)
		go func() {
			defer wg.Done()
			accounts, hasExt, _ = m.probeAccountsUncached(ctx, eff.KeepalivePeers, st.SessionName, st.ActiveAccount)
			enrichAccountsMetadata(accounts, m.cfg.RootDir())
		}()
		return func(waitCtx context.Context) ([]AccountUsage, bool) {
			done := make(chan struct{})
			go func() {
				wg.Wait()
				close(done)
			}()
			select {
			case <-done:
				return accounts, hasExt
			case <-waitCtx.Done():
				return nil, false
			}
		}
	}
	wait := m.acctCache.StartFlight(eff.KeepalivePeers, st.SessionName, forceRefresh, func() (bool, []AccountUsage, bool) {
		pCtx, pCancel := context.WithTimeout(ctx, 22*time.Second)
		defer pCancel()
		accs, ext, errFail := m.probeAccountsUncached(pCtx, eff.KeepalivePeers, st.SessionName, st.ActiveAccount)
		return ext, accs, !errFail && len(accs) == len(eff.KeepalivePeers)
	})
	return func(waitCtx context.Context) ([]AccountUsage, bool) {
		ext, accs, _ := wait(waitCtx)
		if len(accs) > 0 {
			enrichAccountsMetadata(accs, m.cfg.RootDir())
		}
		return accs, ext
	}
}

// ProbeAccounts probes all configured accounts using the shared AccountProbeCache when available.
func (m *Manager) ProbeAccounts(ctx context.Context, forceRefresh bool) ([]AccountUsage, bool) {
	wait := m.StartAccountPoolProbe(ctx, forceRefresh)
	return wait(ctx)
}

// LocalAccountsSnapshot builds an instant (<1ms) local-only account list with
// saved emails and notes, without invoking external colab CLI commands.
func (m *Manager) LocalAccountsSnapshot() []AccountUsage {
	if m == nil || m.cfg == nil {
		return nil
	}
	eff := m.cfg.EffectiveDeployment()
	accounts := make([]AccountUsage, len(eff.KeepalivePeers))
	for i, acc := range eff.KeepalivePeers {
		accounts[i] = AccountUsage{Account: acc}
	}
	enrichAccountsMetadata(accounts, m.cfg.RootDir())
	return accounts
}

// CachedAccountsStatus returns cached account pool entries without blocking (<1ms),
// reporting whether a live probe cache exists and whether it is stale.
func (m *Manager) CachedAccountsStatus() (accounts []AccountUsage, hasCache bool, stale bool) {
	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	if m.acctCache != nil {
		if cached, _, hit, isStale := m.acctCache.snapshotIfCached(eff.KeepalivePeers, st.SessionName); hit {
			enrichAccountsMetadata(cached, m.cfg.RootDir())
			return cached, true, isStale
		}
	}
	return nil, false, true
}

// ProbeAccountsSWR returns cached pool accounts immediately if present (marking stale if expired),
// or performs a synchronous probe on cold start.
func (m *Manager) ProbeAccountsSWR(ctx context.Context) (accounts []AccountUsage, stale bool) {
	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	if m.acctCache != nil {
		if cached, _, hit, isStale := m.acctCache.snapshotIfCached(eff.KeepalivePeers, st.SessionName); hit {
			enrichAccountsMetadata(cached, m.cfg.RootDir())
			return cached, isStale
		}
	}
	accs, _ := m.ProbeAccounts(ctx, false)
	return accs, false
}

func (m *Manager) probeAccountsUncached(ctx context.Context, peers []string, session, active string) (accounts []AccountUsage, hasExt bool, failed bool) {
	accounts = make([]AccountUsage, len(peers))
	if ext, probedAccounts, ok := m.probeAccountsSingleProc(ctx, peers, session, active); ok {
		return probedAccounts, ext, false
	}

	extOutput, extErr := m.runColabNoAccount(ctx, 5*time.Second, "account", "--help")
	if extErr != nil {
		status, _ := ClassifyAccountOutput("", extOutput, nil, extErr)
		if status != "no_colab_ext" {
			for i, acc := range peers {
				accounts[i] = AccountUsage{Account: acc, AuthState: "error", AuthNote: "多账号支持检测失败"}
			}
			return accounts, false, true
		}
	}
	hasExt = extErr == nil

	if !hasExt {
		uOut, uErr := m.runColabRaw(ctx, 15*time.Second, "usage")
		sOut, sErr := m.runColabRaw(ctx, 15*time.Second, "sessions")
		defState, defNote := ClassifyAccountOutput(uOut, sOut, uErr, sErr)
		primaryIdx := 0
		for i, acc := range peers {
			if acc == active {
				primaryIdx = i
				break
			}
		}
		for i, acc := range peers {
			au := AccountUsage{Account: acc}
			if i == primaryIdx {
				applyUsageAndSessions(&au, session, uOut, sOut, m.redact)
				au.AuthState = defState
				au.AuthNote = defNote
			} else {
				au.AuthState = "no_colab_ext"
				au.AuthNote = "需安装 colab-ext"
				au.UsageRaw = "(缺少 colab-ext，无法查询独立账号)"
			}
			accounts[i] = au
		}
		return accounts, false, false
	}

	var accWG sync.WaitGroup
	for i, acc := range peers {
		accWG.Add(1)
		go func(idx int, account string) {
			defer accWG.Done()
			au := AccountUsage{Account: account}
			uOut, uErr := m.runColabRaw(ctx, 18*time.Second, "-a", account, "usage")
			sOut, sErr := m.runColabRaw(ctx, 18*time.Second, "-a", account, "sessions")
			applyUsageAndSessions(&au, session, uOut, sOut, m.redact)
			au.AuthState, au.AuthNote = ClassifyAccountOutput(uOut, sOut, uErr, sErr)
			accounts[idx] = au
		}(i, acc)
	}
	accWG.Wait()
	return accounts, true, false
}

func (m *Manager) probeEndpoint(ctx context.Context, base, path, key string) ([]byte, int, string) {
	ctx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(base, "/")+path, nil)
	if err != nil {
		return nil, 0, "入口地址无效"
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil, 0, shortNetErr(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 65536))
	if resp.StatusCode != http.StatusOK {
		return nil, resp.StatusCode, modelHTTPFailure(resp, body, key)
	}
	if err != nil {
		return nil, resp.StatusCode, "HTTP 200，响应读取失败"
	}
	return body, resp.StatusCode, ""
}

func (m *Manager) probeModels(ctx context.Context, base, key, expected string) ([]string, int, string) {
	if key == "" {
		return nil, 0, "未配置 BASALT_KEY"
	}
	body, status, detail := m.probeEndpoint(ctx, base, "/v1/models", key)
	if detail != "" {
		return nil, status, detail
	}
	var parsed struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.Unmarshal(body, &parsed) != nil || parsed.Data == nil {
		return nil, status, "HTTP 200，模型列表格式异常"
	}
	var models []string
	for _, item := range parsed.Data {
		if item.ID != "" {
			models = append(models, item.ID)
		}
	}
	if len(models) == 0 {
		return nil, status, "HTTP 200，模型列表为空"
	}
	if expected != "" && !slices.Contains(models, expected) {
		return models, status, "HTTP 200，未找到此实例的模型 " + expected
	}
	return models, status, ""
}

func (m *Manager) collectSnapshotLive(ctx context.Context, forceRefresh bool) Snapshot {
	st := m.state.Snapshot()
	eff := m.cfg.EffectiveDeployment()
	preset, modelSource, modelHFRepo, modelName, modelAlias := m.resolveModelDeployment(st, eff)
	kvDtype := m.resolveKVDtype(st, eff)
	eff.BasaltKVCache = kvDtype
	ragEnabled := m.resolveRAGEnabled(st, eff)
	if ragEnabled {
		eff.LlamaRAGEnabled = "1"
	} else {
		eff.LlamaRAGEnabled = "0"
	}
	comfyEnabled := m.resolveComfyUIEnabled(st, eff)
	comfyPacks := m.resolveComfyUIPacks(st, eff)
	if comfyEnabled {
		eff.ComfyUIEnabled = "1"
	} else {
		eff.ComfyUIEnabled = "0"
	}
	eff.ComfyUIPacks = comfyPacks
	audioEnabled := m.resolveAudioEnabled(st, eff)
	audioPacks := m.resolveAudioPacks(st, eff)
	audioResidency := m.resolveAudioResidency(st, eff)
	if audioEnabled {
		eff.AudioEnabled = "1"
	} else {
		eff.AudioEnabled = "0"
	}
	eff.AudioPacks = audioPacks
	eff.AudioResidency = audioResidency

	_, dockerErr := os.Stat("/.dockerenv")
	inDocker := dockerErr == nil
	rtLabel := fmt.Sprintf("本机 (%s/%s)", runtime.GOOS, runtime.GOARCH)
	if inDocker {
		rtLabel = fmt.Sprintf("Docker (%s/%s)", runtime.GOOS, runtime.GOARCH)
	}
	cliPath, _ := exec.LookPath("colab")
	cfTokenPath := m.cfg.RootValue("CF_TUNNEL_TOKEN_FILE", filepath.Join(m.cfg.WorkDir, "cf-tunnel.token"))
	hasCFToken := nonEmptyFile(cfTokenPath)
	hasTunnelToken := hasCFToken
	if eff.TunnelMode == "ssh" || eff.TunnelMode == "both" {
		sshKey := m.cfg.RootValue("SSH_TUNNEL_KEY_FILE", filepath.Join(m.cfg.WorkDir, "ssh-tunnel.key"))
		targetUser, targetHost, hasTarget := strings.Cut(m.cfg.RootValue("SSH_TUNNEL_TARGET", ""), "@")
		if !hasTarget {
			targetUser = ""
		}
		hasDestination := (eff.SSHTunnelHost != "" || targetHost != "") && m.cfg.RootValue("SSH_TUNNEL_USER", targetUser) != ""
		hasTunnelToken = hasDestination && nonEmptyFile(sshKey) && (eff.TunnelMode == "ssh" || hasCFToken)
		if m.cfg.RootValue("SSH_TUNNEL_STRICT_HOST_KEY", "") == "yes" {
			knownHosts := m.cfg.RootValue("SSH_TUNNEL_KNOWN_HOSTS_FILE", filepath.Join(m.cfg.WorkDir, "ssh-tunnel.known_hosts"))
			hasTunnelToken = hasTunnelToken && nonEmptyFile(knownHosts)
		}
	}

	_, manualStopErr := os.Stat(filepath.Join(m.cfg.WorkDir, "logs", "manual_stop"))

	botMode := m.cfg.TGMode
	if botMode == "" {
		botMode = "polling"
	}

	snap := Snapshot{
		CollectedAt:    time.Now().In(m.cfg.Location),
		TZ:             m.cfg.TZ,
		PublicURL:      eff.PublicURL,
		Keepalive:      m.LastKeepalive(),
		Task:           m.TaskState(),
		Preset:         preset,
		ModelSource:    modelSource,
		ModelHFRepo:    modelHFRepo,
		ModelName:      modelName,
		ModelAlias:     modelAlias,
		KVDtype:        kvDtype,
		RAGEnabled:     ragEnabled,
		EmbedAlias:     eff.LlamaEmbedAlias,
		RerankAlias:    eff.LlamaRerankAlias,
		ComfyUIEnabled: comfyEnabled,
		ComfyUIPacks:   comfyPacks,
		AudioEnabled:   audioEnabled,
		AudioPacks:     audioPacks,
		AudioResidency: audioResidency,
		EngineFeatures: eff.EngineFeaturesSummary(),
		Env: EnvStatus{
			InDocker:         inDocker,
			RuntimeLabel:     rtLabel,
			BotMode:          botMode,
			BotUptime:        time.Since(m.startedAt),
			ColabCLIPath:     cliPath,
			TunnelMode:       eff.TunnelMode,
			HasTunnelToken:   hasTunnelToken,
			HasBasaltKey:     eff.BasaltKey != "",
			HasHFToken:       eff.HasHFToken,
			HFUsername:       eff.HFUsername,
			HFTokenSource:    eff.HFTokenSource,
			ManualStopLocked: manualStopErr == nil,
			WorkEnvExists:    nonEmptyFile(filepath.Join(m.cfg.WorkDir, ".env")),
			ModelSource:      modelSource,
			ModelHFRepo:      modelHFRepo,
			ModelAlias:       modelAlias,
			BasaltKVPool:     eff.BasaltKVPool,
		},
	}

	var wg sync.WaitGroup

	// These probes verify metadata only. Inference is requested explicitly by an admin.
	wg.Add(2)
	go func() {
		defer wg.Done()
		t0 := time.Now()
		body, status, detail := m.probeEndpoint(ctx, eff.PublicURL, "/health", "")
		snap.HealthLatencyMS = time.Since(t0).Milliseconds()
		snap.HealthStatus, snap.HealthErr = status, detail
		if detail != "" {
			return
		}
		snap.HealthBody = strings.TrimSpace(string(body))
		var health struct {
			Status     string             `json:"status"`
			MaxContext int                `json:"max_context"`
			RAG        *RAGHealthInfo     `json:"rag"`
			ComfyUI    *ComfyUIHealthInfo `json:"comfyui"`
			Audio      *AudioHealthInfo   `json:"audio"`
		}
		if json.Unmarshal(body, &health) != nil || health.Status == "" {
			snap.HealthErr = "HTTP 200，健康响应格式异常"
			return
		}
		snap.HealthOK = health.Status == "ok"
		if snap.HealthOK && health.MaxContext > 0 {
			snap.MaxContextTokens = health.MaxContext
		}
		if health.RAG != nil {
			snap.RAG = health.RAG
		}
		if health.ComfyUI != nil {
			snap.ComfyUI = health.ComfyUI
		}
		if health.Audio != nil {
			snap.Audio = health.Audio
		}
		if !snap.HealthOK {
			snap.HealthErr = "HTTP 200，健康状态异常"
		}
	}()
	var expected string
	if eff.TunnelMode == "both" {
		expected = modelAlias
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, status, detail := m.probeModels(ctx, eff.SSHTunnelURL, eff.BasaltKey, expected)
			snap.SSHRoute = &ModelRoute{URL: eff.SSHTunnelURL, Status: status, OK: detail == "", Err: detail}
		}()
	}
	go func() {
		defer wg.Done()
		snap.Models, snap.ModelsStatus, snap.ModelsErr = m.probeModels(ctx, eff.PublicURL, eff.BasaltKey, expected)
		snap.ModelsOK = snap.ModelsErr == ""
	}()

	// 3. Colab CLI plugin check + accounts usage/sessions (shared cache across fleet instances)
	accounts := make([]AccountUsage, len(eff.KeepalivePeers))
	wg.Add(1)
	go func() {
		defer wg.Done()
		if cliPath == "" {
			for i, acc := range eff.KeepalivePeers {
				accounts[i] = AccountUsage{
					Account:   acc,
					AuthState: "cli_missing",
					AuthNote:  "未安装 colab CLI",
					UsageRaw:  "(未找到 colab 可执行文件)",
				}
			}
			return
		}

		if m.acctCache != nil {
			wait := m.acctCache.StartFlight(eff.KeepalivePeers, st.SessionName, forceRefresh, func() (bool, []AccountUsage, bool) {
				accs, ext, failed := m.probeAccountsUncached(ctx, eff.KeepalivePeers, st.SessionName, st.ActiveAccount)
				return ext, accs, !failed && len(accs) == len(eff.KeepalivePeers)
			})
			hasExt, probed, ok := wait(ctx)
			snap.Env.HasColabExt = hasExt
			if !ok && len(probed) == 0 {
				snap.Env.ColabExtCheckFailed = !hasExt
			}
			if len(probed) == len(accounts) {
				copy(accounts, probed)
			}
			return
		}

		accs, hasExt, failed := m.probeAccountsUncached(ctx, eff.KeepalivePeers, st.SessionName, st.ActiveAccount)
		snap.Env.HasColabExt = hasExt
		snap.Env.ColabExtCheckFailed = failed
		if len(accs) == len(accounts) {
			copy(accounts, accs)
		}
	}()

	wg.Wait()
	enrichAccountsMetadata(accounts, m.cfg.RootDir())
	snap.Accounts = accounts
	snap.Bench = LoadBenchSummary(m.cfg.WorkDir)

	// Attach cached hardware telemetry without blocking snapshot probes; heavy `colab exec` runs decoupled via EnsureHardware.
	hwAccount := ""
	for _, acc := range snap.Accounts {
		if acc.ActiveG4 && acc.Account == st.ActiveAccount {
			hwAccount = acc.Account
			break
		}
	}
	if hwAccount == "" && m.cfg.BoundAccount == "" {
		for _, acc := range snap.Accounts {
			if acc.ActiveG4 {
				hwAccount = acc.Account
				break
			}
		}
	}
	if hwAccount != "" {
		snap.Hardware = m.CachedHardware(hwAccount, st.SessionName)
	} else if !snap.HealthOK && !snap.Task.Running {
		m.clearOnlineHardwareCache()
	}
	return snap
}

func (m *Manager) clearOnlineHardwareCache() {
	m.hwMu.Lock()
	if m.hwCache != nil && m.hwCache.OK {
		m.hwCache = nil
		m.hwCachedAt = time.Time{}
	}
	m.hwMu.Unlock()
}

// CachedHardware returns the cached HardwareTelemetry matching (account, session), if present.
func (m *Manager) CachedHardware(account, session string) *HardwareTelemetry {
	m.hwMu.Lock()
	defer m.hwMu.Unlock()
	if m.hwCache == nil {
		return nil
	}
	if account != "" && m.hwCache.Account != "" && !strings.EqualFold(m.hwCache.Account, account) {
		return nil
	}
	if session != "" && m.hwCache.Session != "" && m.hwCache.Session != session {
		return nil
	}
	cp := *m.hwCache
	return &cp
}

// HardwareCacheStatus returns the cached hardware telemetry (if matching current instance) and whether it is missing or expired.
func (m *Manager) HardwareCacheStatus() (cached *HardwareTelemetry, missing, stale bool) {
	st := m.state.Snapshot()
	ttl := m.hwTTL
	if ttl <= 0 {
		ttl = 60 * time.Second
	}
	m.hwMu.Lock()
	defer m.hwMu.Unlock()
	if m.hwCache == nil || (st.ActiveAccount != "" && m.hwCache.Account != "" && !strings.EqualFold(m.hwCache.Account, st.ActiveAccount)) ||
		(st.SessionName != "" && m.hwCache.Session != "" && m.hwCache.Session != st.SessionName) {
		return nil, true, true
	}
	cp := *m.hwCache
	return &cp, false, m.hwCachedAt.IsZero() || time.Since(m.hwCachedAt) >= ttl
}

// EnsureHardware returns hardware telemetry within 60s TTL (or fetches via singleflight if stale/forced).
func (m *Manager) EnsureHardware(ctx context.Context, forceRefresh bool) *HardwareTelemetry {
	ttl := m.hwTTL
	if ttl <= 0 {
		ttl = 60 * time.Second
	}
	st := m.state.Snapshot()
	targetAcc, targetSess := st.ActiveAccount, st.SessionName
	skipPreflight := false

	m.snapMu.Lock()
	if !m.snapCachedAt.IsZero() {
		for _, a := range m.snapCache.Accounts {
			if strings.EqualFold(a.Account, targetAcc) && a.ActiveG4 {
				skipPreflight = true
				break
			}
		}
		if !skipPreflight && m.cfg.BoundAccount == "" {
			for _, a := range m.snapCache.Accounts {
				if a.ActiveG4 {
					targetAcc = a.Account
					skipPreflight = true
					break
				}
			}
		}
	}
	m.snapMu.Unlock()

	m.hwMu.Lock()
	if !forceRefresh && m.hwCache != nil && !m.hwCachedAt.IsZero() && time.Since(m.hwCachedAt) < ttl &&
		(targetAcc == "" || strings.EqualFold(m.hwCache.Account, targetAcc)) &&
		(targetSess == "" || m.hwCache.Session == targetSess) {
		cp := *m.hwCache
		m.hwMu.Unlock()
		return &cp
	}
	if fl := m.hwFlight; fl != nil && (!forceRefresh || fl.forced) {
		m.hwMu.Unlock()
		select {
		case <-fl.done:
			if fl.hw == nil {
				return nil
			}
			cp := *fl.hw
			return &cp
		case <-ctx.Done():
			return m.CachedHardware(targetAcc, targetSess)
		}
	}
	fl := &hwCall{done: make(chan struct{}), forced: forceRefresh}
	m.hwFlight = fl
	m.hwMu.Unlock()

	bgCtx, bgCancel := context.WithTimeout(ctx, 25*time.Second)
	go func() {
		defer bgCancel()
		ht := m.FetchHardwareFast(bgCtx, targetAcc, targetSess, skipPreflight)
		m.hwMu.Lock()
		if bgCtx.Err() == nil && ht != nil {
			m.hwCache = ht
			m.hwCachedAt = time.Now()
		}
		fl.hw = ht
		if m.hwFlight == fl {
			m.hwFlight = nil
		}
		close(fl.done)
		m.hwMu.Unlock()
	}()

	select {
	case <-fl.done:
		if fl.hw == nil {
			return nil
		}
		cp := *fl.hw
		return &cp
	case <-ctx.Done():
		return m.CachedHardware(targetAcc, targetSess)
	}
}

// PrefetchHardwareAsync warms the hardware cache in the background when the instance appears active.
func (m *Manager) PrefetchHardwareAsync(ctx context.Context) {
	if m == nil || m.cfg == nil || !nonEmptyFile(filepath.Join(m.cfg.SkillDir, "scripts", "ctl_g4.sh")) {
		return
	}
	if _, missing, stale := m.HardwareCacheStatus(); !missing && !stale {
		return
	}
	m.snapMu.Lock()
	active := !m.snapCachedAt.IsZero() && (m.snapCache.HealthOK || m.snapCache.ModelsOK)
	if !active && !m.snapCachedAt.IsZero() {
		for _, a := range m.snapCache.Accounts {
			if a.ActiveG4 {
				active = true
				break
			}
		}
	}
	m.snapMu.Unlock()
	if !active {
		return
	}
	m.hwMu.Lock()
	inFlight := m.hwFlight != nil
	m.hwMu.Unlock()
	if inFlight {
		return
	}
	go func() {
		bgCtx, cancel := context.WithTimeout(ctx, 22*time.Second)
		defer cancel()
		_ = m.EnsureHardware(bgCtx, false)
	}()
}

// CollectHardwareSnapshot collects snapshot state and remote hardware telemetry concurrently.
func (m *Manager) CollectHardwareSnapshot(ctx context.Context, forceRefresh bool) Snapshot {
	var wg sync.WaitGroup
	var snap Snapshot
	var hw *HardwareTelemetry
	wg.Add(2)
	go func() {
		defer wg.Done()
		snap = m.CollectSnapshotCached(ctx, forceRefresh)
	}()
	go func() {
		defer wg.Done()
		hw = m.EnsureHardware(ctx, forceRefresh)
	}()
	wg.Wait()
	if hw != nil {
		snap.Hardware = hw
	}
	return snap
}

func (m *Manager) probeAccountsSingleProc(ctx context.Context, peers []string, session, active string) (bool, []AccountUsage, bool) {
	probePy := filepath.Join(m.cfg.SkillDir, "scripts", "colab_probe.py")
	if !nonEmptyFile(probePy) || m.cfg.ColabPython == "" {
		return false, nil, false
	}
	runCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, m.cfg.ColabPython, "-B", probePy, "--accounts", strings.Join(peers, ","), "--session", session, "--default-account", active)
	cmd.Stdin = nil
	cmd.Env = m.buildSubprocessEnv(true, nil)
	defer configureProcessGroup(cmd, 0)()
	outBytes, err := cmd.Output()
	if err != nil {
		return false, nil, false
	}
	var parsed struct {
		HasExt   bool `json:"has_ext"`
		Accounts []struct {
			Account      string   `json:"account"`
			Email        string   `json:"email"`
			Registered   bool     `json:"registered"`
			AuthProvider string   `json:"auth_provider"`
			AuthStorage  string   `json:"auth_storage"`
			DriveLabel   string   `json:"drive_label"`
			Sessions     []string `json:"sessions"`
			AuthState    string   `json:"auth_state"`
			AuthNote     string   `json:"auth_note"`
			Balance      float64  `json:"balance"`
			HasBalance   bool     `json:"has_balance"`
			RatePerHr    float64  `json:"rate_per_hr"`
			HasRate      bool     `json:"has_rate"`
			ActiveG4     bool     `json:"active_g4"`
			AnyActiveG4  bool     `json:"any_active_g4"`
			ActiveHW     string   `json:"active_hw"`
			UsageRaw     string   `json:"usage_raw"`
			SessionsRaw  string   `json:"sessions_raw"`
		} `json:"accounts"`
	}
	if err := json.Unmarshal(outBytes, &parsed); err != nil || len(parsed.Accounts) != len(peers) || len(peers) == 0 {
		return false, nil, false
	}
	res := make([]AccountUsage, len(parsed.Accounts))
	for i, a := range parsed.Accounts {
		if a.Account != peers[i] || a.AuthState == "" {
			return false, nil, false
		}
		res[i] = AccountUsage{
			Account:      a.Account,
			Email:        strings.TrimSpace(a.Email),
			Registered:   a.Registered,
			AuthProvider: strings.TrimSpace(a.AuthProvider),
			AuthStorage:  strings.TrimSpace(a.AuthStorage),
			DriveLabel:   strings.TrimSpace(a.DriveLabel),
			Sessions:     a.Sessions,
			AuthState:    a.AuthState,
			AuthNote:     a.AuthNote,
			Balance:      a.Balance,
			HasBalance:   a.HasBalance,
			RatePerHr:    a.RatePerHr,
			HasRate:      a.HasRate,
			ActiveG4:     a.ActiveG4,
			AnyActiveG4:  a.AnyActiveG4 || a.ActiveG4,
			ActiveHW:     a.ActiveHW,
			UsageRaw:     m.redact(a.UsageRaw),
			SessionsRaw:  m.redact(a.SessionsRaw),
		}
	}
	return parsed.HasExt, res, true
}

func enrichAccountsMetadata(accounts []AccountUsage, rootDir string) {
	cliMeta := config.ReadColabAccountMeta()
	notes := config.LoadAccountNotes(rootDir)
	for i := range accounts {
		acc := accounts[i].Account
		if meta, ok := cliMeta[acc]; ok {
			if !accounts[i].Registered {
				accounts[i].Registered = meta.Registered
			}
			if accounts[i].Email == "" && meta.Email != "" {
				accounts[i].Email = meta.Email
			}
			if accounts[i].AuthProvider == "" && meta.AuthProvider != "" {
				accounts[i].AuthProvider = meta.AuthProvider
			}
			if accounts[i].DriveLabel == "" && meta.DriveAccount != "" {
				accounts[i].DriveLabel = "->" + meta.DriveAccount
			}
		}
		if note := notes[strings.ToLower(strings.TrimSpace(acc))]; note != "" {
			accounts[i].Note = note
		}
	}
}

// ParseHardwareTelemetry extracts and decodes the JSON object produced by `ctl_g4.sh hw --json`.
func ParseHardwareTelemetry(raw string) *HardwareTelemetry {
	lines := strings.Split(strings.TrimSpace(raw), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		s := strings.TrimSpace(lines[i])
		if strings.HasPrefix(s, "{") && strings.HasSuffix(s, "}") {
			var ht HardwareTelemetry
			if err := json.Unmarshal([]byte(s), &ht); err == nil && (ht.Status != "" || ht.GPU != nil || ht.Host != nil) {
				ht.CollectedAt = time.Now()
				return &ht
			}
		}
	}
	if start, end := strings.Index(raw, "{"), strings.LastIndex(raw, "}"); start >= 0 && end > start {
		var ht HardwareTelemetry
		if err := json.Unmarshal([]byte(raw[start:end+1]), &ht); err == nil && (ht.Status != "" || ht.GPU != nil || ht.Host != nil) {
			ht.CollectedAt = time.Now()
			return &ht
		}
	}
	return nil
}

// FetchHardware queries remote GPU, RAM, disk, and service processes via `ctl_g4.sh hw --json`.
func (m *Manager) FetchHardware(ctx context.Context, account, session string) *HardwareTelemetry {
	return m.FetchHardwareFast(ctx, account, session, false)
}

const sysUnsupportedTTL = 5 * time.Minute

func (m *Manager) sysEndpointBase() (base, key string) {
	if m == nil || m.cfg == nil {
		return "", ""
	}
	eff := m.cfg.EffectiveDeployment()
	if eff.BasaltKey == "" {
		return "", ""
	}
	// Prefer local SSH reverse tunnel (loopback, ~100ms, never traverses public internet).
	if (eff.TunnelMode == "ssh" || eff.TunnelMode == "both") && eff.SSHTunnelURL != "" {
		u, err := url.Parse(eff.SSHTunnelURL)
		if err == nil {
			h := strings.ToLower(u.Hostname())
			if h == "127.0.0.1" || h == "localhost" || h == "::1" {
				return strings.TrimRight(eff.SSHTunnelURL, "/"), eff.BasaltKey
			}
		}
	}
	return "", ""
}

func (m *Manager) isSysRouteSuppressed(key string) bool {
	m.sysCapMu.Lock()
	defer m.sysCapMu.Unlock()
	if m.sysUnsupportedUntil == nil {
		return false
	}
	until, ok := m.sysUnsupportedUntil[key]
	if !ok {
		return false
	}
	if time.Now().After(until) {
		delete(m.sysUnsupportedUntil, key)
		return false
	}
	return true
}

func (m *Manager) suppressSysRoute(key string) {
	m.sysCapMu.Lock()
	if m.sysUnsupportedUntil == nil {
		m.sysUnsupportedUntil = make(map[string]time.Time)
	}
	m.sysUnsupportedUntil[key] = time.Now().Add(sysUnsupportedTTL)
	m.sysCapMu.Unlock()
}

func (m *Manager) fetchHardwareViaGateway(ctx context.Context, account, session string) *HardwareTelemetry {
	base, key := m.sysEndpointBase()
	if base == "" || key == "" {
		return nil
	}
	capKey := base + "|hw"
	if m.isSysRouteSuppressed(capKey) {
		return nil
	}
	reqCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, base+"/v1/sys/hw", nil)
	if err != nil {
		return nil
	}
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusForbidden || resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusNotImplemented {
		m.suppressSysRoute(capKey)
		return nil
	}
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
	if err != nil {
		return nil
	}
	parsed := ParseHardwareTelemetry(m.redact(string(body)))
	if parsed == nil || !parsed.OK {
		return nil
	}
	if parsed.Account == "" {
		parsed.Account = account
	}
	if parsed.Session == "" {
		parsed.Session = session
	}
	if parsed.Host != nil && len(parsed.Host.ModelFiles) > 1 {
		sort.Slice(parsed.Host.ModelFiles, func(i, j int) bool {
			return parsed.Host.ModelFiles[i].Bytes > parsed.Host.ModelFiles[j].Bytes
		})
	}
	return parsed
}

func (m *Manager) fetchLogsViaGateway(ctx context.Context, target string, lines int) (string, bool) {
	if target == "keepalive" || target == "task" {
		return "", false
	}
	base, key := m.sysEndpointBase()
	if base == "" || key == "" {
		return "", false
	}
	// Restrict log fast-path to local loopback SSH tunnels so internal logs never traverse public edges.
	u, parseErr := url.Parse(base)
	if parseErr != nil {
		return "", false
	}
	host := strings.ToLower(u.Hostname())
	if host != "127.0.0.1" && host != "localhost" && host != "::1" {
		return "", false
	}
	capKey := base + "|logs"
	if m.isSysRouteSuppressed(capKey) {
		return "", false
	}
	reqCtx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()
	q := url.Values{}
	q.Set("target", target)
	q.Set("lines", strconv.Itoa(lines))
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, base+"/v1/sys/logs?"+q.Encode(), nil)
	if err != nil {
		return "", false
	}
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := m.httpClient.Do(req)
	if err != nil {
		return "", false
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusForbidden || resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusNotImplemented {
		m.suppressSysRoute(capKey)
		return "", false
	}
	if resp.StatusCode != http.StatusOK {
		return "", false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
	if err != nil {
		return "", false
	}
	return m.redact(string(body)), true
}

// FetchHardwareFast queries remote hardware telemetry, preferring the live gateway fast-path (~150ms)
// before falling back to `ctl_g4.sh hw --json` over Colab kernel execution.
func (m *Manager) FetchHardwareFast(ctx context.Context, account, session string, skipPreflight bool) *HardwareTelemetry {
	totalCtx, totalCancel := context.WithTimeout(ctx, 25*time.Second)
	defer totalCancel()
	if gw := m.fetchHardwareViaGateway(totalCtx, account, session); gw != nil {
		return gw
	}
	ctlPath := filepath.Join(m.cfg.SkillDir, "scripts", "ctl_g4.sh")
	args := []string{"hw", "--json"}
	if skipPreflight {
		args = append(args, "--skip-preflight")
	}
	args = append(args, account, session)
	cmd := exec.CommandContext(totalCtx, ctlPath, args...)
	cmd.Stdin = nil
	cmd.Dir = m.cfg.WorkDir
	cmd.Env = m.buildSubprocessEnv(true, nil)
	defer configureProcessGroup(cmd, 0)()
	out, err := cmd.CombinedOutput()
	redacted := m.redact(string(out))
	if parsed := ParseHardwareTelemetry(redacted); parsed != nil {
		if parsed.Account == "" {
			parsed.Account = account
		}
		if parsed.Session == "" {
			parsed.Session = session
		}
		if parsed.Host != nil && len(parsed.Host.ModelFiles) > 1 {
			sort.Slice(parsed.Host.ModelFiles, func(i, j int) bool {
				return parsed.Host.ModelFiles[i].Bytes > parsed.Host.ModelFiles[j].Bytes
			})
		}
		return parsed
	}
	errMsg := strings.TrimSpace(redacted)
	if errMsg == "" && err != nil {
		errMsg = err.Error()
	}
	if len([]rune(errMsg)) > 160 {
		errMsg = string([]rune(errMsg)[:157]) + "..."
	}
	return &HardwareTelemetry{
		OK:          false,
		Status:      "error",
		Error:       errMsg,
		Account:     account,
		Session:     session,
		CollectedAt: time.Now(),
	}
}

// ErrNoActiveSession indicates the target Colab session does not exist server-side
// (not yet allocated or already released), so remote log/exec operations cannot run.
var ErrNoActiveSession = errors.New("no active Colab session")

// IsNoActiveSessionLog reports whether command output says the target Colab
// session is absent (never allocated, released, or reaped by the backend).
func IsNoActiveSessionLog(text string) bool {
	low := strings.ToLower(text)
	if strings.Contains(low, "no_active_session") || strings.Contains(low, "no active sessions") {
		return true
	}
	return strings.Contains(low, "session '") && strings.Contains(low, "not found")
}

// FetchLogs retrieves remote/local logs via ctl_g4.sh.
// fetchLogsCacheTTL briefly serves repeated log-card clicks from memory instead of spawning another remote colab exec.
const fetchLogsCacheTTL = 8 * time.Second

func (m *Manager) FetchLogs(ctx context.Context, target string, lines int) (string, error) {
	return m.fetchLogsUncached(ctx, target, lines)
}

func (m *Manager) fetchLogsUncached(ctx context.Context, target string, lines int) (string, error) {
	runCtx, cancel := context.WithTimeout(ctx, 35*time.Second)
	defer cancel()
	if text, ok := m.fetchLogsViaGateway(runCtx, target, lines); ok {
		return text, nil
	}
	st := m.state.Snapshot()
	ctlPath := filepath.Join(m.cfg.SkillDir, "scripts", "ctl_g4.sh")
	cmd := exec.CommandContext(runCtx, ctlPath, "logs", target, strconv.Itoa(lines), st.ActiveAccount, st.SessionName)
	cmd.Dir = m.cfg.WorkDir
	cmd.Env = m.buildSubprocessEnv(true, nil)
	defer configureProcessGroup(cmd, 0)()
	out, err := cmd.CombinedOutput()
	text := m.redact(string(out))
	if err != nil && IsNoActiveSessionLog(text) {
		return text, fmt.Errorf("%w: %v", ErrNoActiveSession, err)
	}
	return text, err
}

// HasCachedLogs reports whether a target/lines entry is already available locally for instant rendering.
func (m *Manager) HasCachedLogs(target string, lines int) bool {
	key := target + "|" + strconv.Itoa(lines)
	m.logMu.Lock()
	defer m.logMu.Unlock()
	_, ok := m.logCache[key]
	return ok
}

// FetchLogsSWR returns cached logs immediately when present (with stale=true past TTL)
// and only performs a blocking remote fetch on a cold cache.
func (m *Manager) FetchLogsSWR(ctx context.Context, target string, lines int) (string, time.Time, bool, error) {
	key := target + "|" + strconv.Itoa(lines)
	m.logMu.Lock()
	if e, ok := m.logCache[key]; ok {
		at := e.at
		m.logMu.Unlock()
		if at.IsZero() {
			at = time.Now()
		}
		stale := time.Since(at) >= fetchLogsCacheTTL || e.err != nil
		return e.text, at, stale, e.err
	}
	m.logMu.Unlock()
	text, err := m.FetchLogsForce(ctx, target, lines)
	return text, time.Now(), err != nil, err
}

// FetchLogsForce coalesces concurrent remote log fetches for the same target/line count.
func (m *Manager) FetchLogsForce(ctx context.Context, target string, lines int) (string, error) {
	key := target + "|" + strconv.Itoa(lines)
	m.logMu.Lock()
	if fl := m.logFlights[key]; fl != nil {
		m.logMu.Unlock()
		select {
		case <-fl.done:
			return fl.text, fl.err
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
	if m.logFlights == nil {
		m.logFlights = make(map[string]*logFlight)
	}
	fl := &logFlight{done: make(chan struct{})}
	m.logFlights[key] = fl
	m.logMu.Unlock()

	// Independent timeout in a background goroutine so the leader also respects ctx.Done()
	// without aborting a shared fetch for other waiters.
	go func() {
		bgCtx, cancel := context.WithTimeout(context.Background(), 35*time.Second)
		text, err := m.fetchLogsUncached(bgCtx, target, lines)
		cancel()

		m.logMu.Lock()
		fl.text, fl.err = text, err
		if err == nil || errors.Is(err, ErrNoActiveSession) {
			if m.logCache == nil {
				m.logCache = make(map[string]logCacheEntry)
			}
			m.logCache[key] = logCacheEntry{text: text, at: time.Now(), err: err}
		}
		close(fl.done)
		if m.logFlights[key] == fl {
			delete(m.logFlights, key)
		}
		m.logMu.Unlock()
	}()

	select {
	case <-fl.done:
		return fl.text, fl.err
	case <-ctx.Done():
		return "", ctx.Err()
	}
}

func nonEmptyFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir() && info.Size() > 0
}

func shortNetErr(err error) string {
	if err == nil {
		return ""
	}
	low := strings.ToLower(err.Error())
	switch {
	case errors.Is(err, context.DeadlineExceeded) || strings.Contains(low, "timeout") || strings.Contains(low, "deadline exceeded"):
		return "超时"
	case strings.Contains(low, "connection refused"):
		return "连接拒绝"
	case strings.Contains(low, "no such host"):
		return "DNS 解析失败"
	case errors.Is(err, context.Canceled) || strings.Contains(low, "context canceled"):
		return "已取消"
	default:
		msg := strings.TrimSpace(err.Error())
		if len([]rune(msg)) > 40 {
			msg = string([]rune(msg)[:37]) + "..."
		}
		return msg
	}
}
