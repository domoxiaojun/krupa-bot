package bot

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
	"testing"
	"time"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

var (
	tgAllowedTags = map[string]bool{
		"b": true, "strong": true,
		"i": true, "em": true,
		"u": true, "ins": true,
		"s": true, "strike": true, "del": true,
		"span": true, "tg-spoiler": true,
		"a": true, "code": true, "pre": true,
		"blockquote": true, "tg-emoji": true,
	}
	reHTMLEntity = regexp.MustCompile(`^&(lt|gt|amp|quot|#34|#39|#[0-9]{1,7}|#x[0-9a-fA-F]{1,6});`)
	reTagName    = regexp.MustCompile(`^[a-zA-Z][a-zA-Z0-9-]*$`)
)

// validateTelegramHTML strictly verifies Telegram Bot API HTML parse_mode compliance:
// - UTF-16 length <= 4096
// - Only whitelisted Telegram tags & attributes
// - Strict balanced LIFO tag nesting
// - No raw unescaped '<', '>', or invalid '&' outside valid HTML entities
func validateTelegramHTML(s string) error {
	if n := tgapi.UTF16Len(s); n > tgapi.MaxMessageUTF16 {
		return fmt.Errorf("UTF-16 length %d exceeds Telegram limit %d", n, tgapi.MaxMessageUTF16)
	}
	var stack []string
	i := 0
	for i < len(s) {
		switch s[i] {
		case '>':
			return fmt.Errorf("unescaped '>' at offset %d (context: %q)", i, snippetAround(s, i))
		case '&':
			m := reHTMLEntity.FindString(s[i:])
			if m == "" {
				return fmt.Errorf("unescaped or invalid '&' entity at offset %d (context: %q)", i, snippetAround(s, i))
			}
			i += len(m)
		case '<':
			closeIdx := strings.IndexByte(s[i+1:], '>')
			if closeIdx < 0 {
				return fmt.Errorf("unclosed '<' at offset %d (context: %q)", i, snippetAround(s, i))
			}
			rawTag := s[i+1 : i+1+closeIdx]
			if strings.Contains(rawTag, "<") {
				return fmt.Errorf("unescaped '<' before '>' at offset %d (context: %q)", i, snippetAround(s, i))
			}
			trimmed := strings.TrimSpace(rawTag)
			if trimmed == "" {
				return fmt.Errorf("empty tag '<>' at offset %d", i)
			}
			if strings.HasPrefix(trimmed, "/") {
				name := strings.TrimSpace(trimmed[1:])
				if !reTagName.MatchString(name) || !tgAllowedTags[name] {
					return fmt.Errorf("disallowed closing tag </%s> at offset %d", name, i)
				}
				if len(stack) == 0 || stack[len(stack)-1] != name {
					return fmt.Errorf("mismatched closing tag </%s> at offset %d (open stack: %v)", name, i, stack)
				}
				stack = stack[:len(stack)-1]
			} else {
				name, attrs, _ := strings.Cut(trimmed, " ")
				if !reTagName.MatchString(name) || !tgAllowedTags[name] {
					return fmt.Errorf("disallowed opening tag <%s> at offset %d (context: %q)", rawTag, i, snippetAround(s, i))
				}
				if err := validateTelegramTagAttrs(name, strings.TrimSpace(attrs)); err != nil {
					return fmt.Errorf("tag <%s> at offset %d: %w", rawTag, i, err)
				}
				stack = append(stack, name)
			}
			i += closeIdx + 2
		default:
			i++
		}
	}
	if len(stack) > 0 {
		return fmt.Errorf("unclosed HTML tags at end of message: %v", stack)
	}
	return nil
}

func validateTelegramTagAttrs(tag, attrs string) error {
	if attrs == "" {
		return nil
	}
	switch tag {
	case "blockquote":
		if attrs == "expandable" {
			return nil
		}
	case "a":
		if strings.HasPrefix(attrs, `href="`) && strings.HasSuffix(attrs, `"`) && len(attrs) > 7 {
			return nil
		}
	case "code":
		if strings.HasPrefix(attrs, `class="language-`) && strings.HasSuffix(attrs, `"`) {
			return nil
		}
	case "span":
		if attrs == `class="tg-spoiler"` {
			return nil
		}
	case "tg-emoji":
		if strings.HasPrefix(attrs, `emoji-id="`) && strings.HasSuffix(attrs, `"`) {
			return nil
		}
	}
	return fmt.Errorf("unsupported attributes %q", attrs)
}

func snippetAround(s string, pos int) string {
	lo := max(0, pos-20)
	hi := min(len(s), pos+30)
	return s[lo:hi]
}

func assertValidTelegramHTML(t *testing.T, label, htmlText string) {
	t.Helper()
	if err := validateTelegramHTML(htmlText); err != nil {
		t.Fatalf("[%s] invalid Telegram HTML: %v\n--- payload ---\n%s", label, err, htmlText)
	}
}

func TestValidateTelegramHTMLRejectsBadInputs(t *testing.T) {
	t.Parallel()
	badCases := []struct {
		name string
		html string
	}{
		{"bare_lt_comparison", "剩余显存 <8G 会 OOM"},
		{"bare_gt_comparison", "磁盘 >185G 会爆盘"},
		{"script_tag", "<script>alert(1)</script>"},
		{"unclosed_bold", "<b>hello"},
		{"crossed_tags", "<b><i>oops</b></i>"},
		{"raw_ampersand", "A & B"},
		{"unknown_div", "<div>nope</div>"},
		{"bad_attr", `<b onclick="x">nope</b>`},
	}
	for _, tc := range badCases {
		if err := validateTelegramHTML(tc.html); err == nil {
			t.Errorf("expected validateTelegramHTML to reject %s (%q)", tc.name, tc.html)
		}
	}
	good := `<b>标题</b> · <code>&lt;8G &amp; &gt;185G</code> <blockquote expandable><pre>a &lt; b</pre></blockquote> <a href="https://example.com">link</a>`
	assertValidTelegramHTML(t, "valid_sample", good)
}

func TestAllRenderedCardsProduceStrictValidTelegramHTML(t *testing.T) {
	t.Parallel()
	now := time.Date(2026, 12, 26, 12, 34, 56, 0, time.UTC)
	nasty := `acc<script>&>185G`
	evilSnap := colab.Snapshot{
		CollectedAt:      now,
		TZ:               "UTC",
		PublicURL:        "https://g4.example.com?a=1&b=2",
		HealthOK:         true,
		HealthStatus:     200,
		HealthLatencyMS:  42,
		HealthErr:        "err <8G & >185G",
		ModelsOK:         true,
		Models:           []string{"qwen4"},
		MaxContextTokens: 131072,
		ModelAlias:       "qwen4<test>&v1",
		Preset:           config.BuiltinModelPresets[3],
		KVDtype:          "nvfp4",
		RAGEnabled:       true,
		ComfyUIEnabled:   true,
		ComfyUIPacks:     "qwen_image_unc,qwen_image,noobai,wan22_hq,ltx25_unc",
		AudioEnabled:     true,
		AudioPacks:       "full",
		AudioResidency:   "resident",
		EngineFeatures:   "nvfp4 KV · --kv-pool 524288 · a&b <8G",
		SSHRoute:         &colab.ModelRoute{URL: "http://127.0.0.1:18060", OK: false, Status: 503, Err: "bad <gateway> & >10s"},
		Keepalive:        &colab.KeepaliveResult{OK: false, ExitCode: 1, Status: "err<x>", Error: "fail <script> & >100", Timestamp: now},
		Task: colab.TaskStatus{
			Running:       true,
			Name:          "部署 <script> & >185G",
			StartedAt:     now.Add(-2 * time.Minute),
			RecentLines:   []string{"stage <redacted> <script> & >185G"},
			G4Allocated:   true,
			G4GPUName:     "NVIDIA RTX PRO 6000 <Blackwell>",
			AllocAttempts: 3,
		},
		Env: colab.EnvStatus{
			RuntimeLabel:     "Docker <linux/amd64>",
			ColabCLIPath:     "/usr/bin/colab",
			HasColabExt:      false,
			HasBasaltKey:     false,
			HasTunnelToken:   false,
			ManualStopLocked: true,
			TunnelMode:       "both",
			HasHFToken:       true,
			HFUsername:       "u<script>&1",
		},
		Accounts: []colab.AccountUsage{
			{
				Account:      nasty,
				Email:        "user+<tag>@example.com",
				Note:         "主力 <8G & >185G <script>",
				Registered:   true,
				AuthProvider: "oauth2",
				AuthStorage:  "file",
				DriveLabel:   "->drv<1>",
				Sessions:     []string{"g4_main (G4)"},
				AuthState:    "ok",
				Balance:      12.3,
				HasBalance:   true,
				RatePerHr:    20.0,
				HasRate:      true,
				ActiveG4:     true,
				UsageRaw:     "balance <8G & >185G\n<script>alert(1)</script>",
				SessionsRaw:  "[g4_main] Hardware: G4 <ok>",
			},
		},
		Hardware: &colab.HardwareTelemetry{
			OK:          true,
			Status:      "online",
			Account:     nasty,
			Session:     "g4_<test>",
			CollectedAt: now,
			GPU: &colab.GPUInfo{
				Name:          "NVIDIA RTX PRO 6000 <Blackwell> & Co",
				DriverVersion: "570.124",
				CUDAVersion:   "12.8",
				MemUsedMiB:    80000,
				MemTotalMiB:   97887,
				MemFreeMiB:    17887,
				TempC:         62,
				PState:        "P0",
				UtilGPUPct:    95,
				UtilMemPct:    80,
				PowerW:        320.5,
				PowerLimitW:   600.0,
				ClockSMMHz:    2500,
			},
			Host: &colab.HostMetrics{
				CPUCores:        32,
				Load1m:          1.5,
				Load5m:          1.2,
				Load15m:         0.9,
				UptimeSec:       7200,
				MemTotalBytes:   188 << 30,
				MemUsedBytes:    40 << 30,
				MemCacheBytes:   50 << 30,
				MemAvailBytes:   148 << 30,
				DiskMount:       "/content",
				DiskTotalBytes:  236 << 30,
				DiskUsedBytes:   190 << 30,
				DiskFreeBytes:   46 << 30,
				DiskUsedPct:     80.5,
				ModelBytes:      44 << 30,
				ComfyModelBytes: 120 << 30,
				ModelFiles: []colab.ModelFileInfo{
					{Name: "a<1>.basalt", Bytes: 34 << 30},
					{Name: "b&2.basalt", Bytes: 44 << 30},
				},
			},
			Services: &colab.ServiceMetrics{
				TmuxSessions:  []string{"basalt-server", "comfyui"},
				Port18060Open: true,
				BootReady: &colab.BootReadyInfo{
					Alias:          "qwen4",
					Model:          "Swift<test>.basalt",
					KVDtype:        "nvfp4",
					TunnelMode:     "both",
					RAGEnabled:     true,
					ComfyUIEnabled: true,
					ComfyUIPacks:   "adult",
				},
				Processes: []colab.ProcInfo{{PID: 42, Name: "basalt<1>", RSSMiB: 2048, CPUPct: 12.3, Elapsed: "01:00"}},
			},
		},
		Bench: &colab.BenchSummary{
			Model:               "qwen4<test>&v1",
			TimestampUTC:        "2026-12-26T00:00:00Z",
			HasQuality:          true,
			GatePassed:          false,
			QualityPassed:       4,
			QualityTotal:        5,
			FailedChecks:        []string{"custom<check>&1"},
			HasPrefix:           true,
			ContextTokens:       32768,
			ColdTTFTMS:          1200,
			WarmTTFTMS:          90,
			HasWarmCachedRatio:  true,
			WarmCachedRatio:     0.98,
			WarmDecodeTPS:       180.5,
			HasTrajectory:       true,
			TrajectoryAvgTTFT:   110,
			TrajectoryDecodeTPS: 175.2,
			HasBurst:            true,
			BurstPeakTPS:        900.1,
			BurstTotal:          16,
			BurstErrors:         1,
			Levels:              []colab.BenchLevel{{Concurrency: 4, OK: 4, Total: 4, TPS: 500, DecodeTPSP50: 125}},
		},
	}

	st := config.BotStateData{
		ActiveAccount:        nasty,
		SessionName:          "g4_<test>&1",
		ModelPreset:          "unbound-nvfp4-q8ple",
		ModelPresetSelected:  true,
		KVDtype:              "nvfp4",
		RAGEnabled:           "1",
		ComfyUIEnabled:       "1",
		ComfyUIPacks:         "qwen_image_unc,qwen_image,noobai,wan22_hq,ltx25_unc",
		AudioEnabled:         "1",
		AudioPacks:           "full",
		AudioResidency:       "resident",
		KeepaliveEnabled:     true,
		KeepaliveIntervalSec: 240,
		AutoRegrab:           true,
		ScheduleEnabled:      true,
		ScheduleStartHHMM:    "08:50",
		ScheduleStopHHMM:     "02:00",
		CCUAlertThreshold:    150.5,
	}

	entry := GlobalAccountEntry{Usage: evilSnap.Accounts[0], BoundInstance: "inst<1>", SessionName: st.SessionName}
	cfg := &config.Config{WorkDir: t.TempDir(), TZ: "UTC", Location: time.UTC}

	check := func(name, body string, _ *tgapi.InlineKeyboardMarkup) {
		assertValidTelegramHTML(t, name, body)
	}

	b, kb := RenderFleetCard([]FleetInstanceSummary{{Name: "inst<1>", Config: cfg, State: st, Snap: evilSnap, HasSnap: true}}, evilSnap.Accounts, 0, "webhook", now)
	check("RenderFleetCard", b, kb)
	b, kb = RenderFleetCard(nil, nil, 0, "polling", now)
	check("RenderFleetCard(empty)", b, kb)
	b, kb = RenderGlobalAccountsCard([]GlobalAccountEntry{entry}, 0, now)
	check("RenderGlobalAccountsCard", b, kb)
	b, kb = RenderAccountDetailCard(entry, now)
	check("RenderAccountDetailCard", b, kb)
	b, kb = RenderAddAccountGuideCard([]string{nasty}, "acc3")
	check("RenderAddAccountGuideCard", b, kb)
	b, kb = RenderAddInstanceGuideCard([]GlobalAccountEntry{entry}, true, "18061", 0)
	check("RenderAddInstanceGuideCard", b, kb)
	b, kb = RenderHomeCardForInstance(evilSnap, st, "alpha")
	check("RenderHomeCardForInstance", b, kb)
	b, kb = renderManageCard(evilSnap, "qwen4<test>&v1", st)
	check("renderManageCard", b, kb)
	b, kb = RenderHardwareCard(evilSnap, st)
	check("RenderHardwareCard(online)", b, kb)
	offlineSnap := evilSnap
	offlineSnap.Hardware = &colab.HardwareTelemetry{OK: false, Error: "err <8G & >185G <script>"}
	offlineSnap.Task = colab.TaskStatus{}
	offlineSnap.Accounts = nil
	b, kb = RenderHardwareCard(offlineSnap, st)
	check("RenderHardwareCard(offline)", b, kb)
	b, kb = RenderHardwareLoadingCard(st)
	check("RenderHardwareLoadingCard", b, kb)
	b, kb = RenderAccountsCard(evilSnap, st)
	check("RenderAccountsCard", b, kb)
	b, kb = RenderModelsCard(evilSnap, st)
	check("RenderModelsCard(overflow)", b, kb)
	b, kb = RenderH3Card(evilSnap, st)
	check("RenderH3Card", b, kb)
	b, kb = RenderModelsLLMCard(evilSnap, st)
	check("RenderModelsLLMCard", b, kb)
	b, kb = RenderModelsImageCard(evilSnap, st)
	check("RenderModelsImageCard", b, kb)
	b, kb = RenderModelsVideoCard(evilSnap, st)
	check("RenderModelsVideoCard", b, kb)
	b, kb = RenderModelsComfyCard(evilSnap, st)
	check("RenderModelsComfyCard", b, kb)
	b, kb = RenderModelsRAGCard(evilSnap, st)
	check("RenderModelsRAGCard", b, kb)
	b, kb = RenderModelsAudioCard(evilSnap, st)
	check("RenderModelsAudioCard", b, kb)
	b, kb = RenderLogsCard("basalt", 50, "2026-12-26T00:00:00Z ERR <script> & <8G >185G\n")
	check("RenderLogsCard(summary)", b, kb)
	b, kb = renderLogsView("basalt", 50, "ERR <script> & <8G >185G", true, errors.New("boom <tag>&1"), now)
	check("renderLogsView(raw+err)", b, kb)
	b, kb = renderNoSessionLogsView("basalt", 50, false, st, now)
	check("renderNoSessionLogsView", b, kb)
	b, kb = RenderScheduleCard(evilSnap, st, "UTC<+8>")
	check("RenderScheduleCard", b, kb)
	b, kb = RenderBenchCard(evilSnap)
	check("RenderBenchCard", b, kb)
	b, kb = RenderStopConfirmCard(st)
	check("RenderStopConfirmCard", b, kb)
	b, kb = RenderHFStatusCard(cfg, &colab.HFVerifyResult{Username: "u<1>&2", TokenPreview: "hf_12••••34", LTX25Access: "gated"})
	check("RenderHFStatusCard", b, kb)
	b, kb = RenderLoadingCard("标题 <1>&2", "提示 <8G >185G", "refresh:home", "fleet:list", "‹ 返回")
	check("RenderLoadingCard", b, kb)
	b, kb = renderSettingsCard(st)
	check("renderSettingsCard", b, kb)
	b, kb = renderDutyEditor(dutyHours{"08:50", "02:00"}, dutyHours{"09:00", "01:30"}, "edit", "UTC<+8>")
	check("renderDutyEditor", b, kb)
	b, kb = renderNumericSetting("ccu", st)
	check("renderNumericSetting", b, kb)
}

func TestUnifiedVRAMConstantsAcrossEstimatorAndAudioConflict(t *testing.T) {
	t.Parallel()
	snapNV := colab.Snapshot{Preset: config.BuiltinModelPresets[1]}
	stNV := config.BotStateData{
		ModelPreset:         "official-nvfp4",
		ModelPresetSelected: true,
		RAGEnabled:          "0",
		ComfyUIEnabled:      "0",
		AudioEnabled:        "1",
		AudioPacks:          "standard",
		AudioResidency:      "resident",
	}
	estNV := estimateComboResources(snapNV, stNV)
	if estNV.LLMVRAMGiB != llmNVFP4VRAMGiB {
		t.Fatalf("expected NVFP4 LLM VRAM %.1fG, got %.1fG", llmNVFP4VRAMGiB, estNV.LLMVRAMGiB)
	}

	snapMX := colab.Snapshot{Preset: config.BuiltinModelPresets[0]}
	stMX := stNV
	stMX.ModelPreset = "official-mxfp8"
	stMX.RAGEnabled = "1"
	estMX := estimateComboResources(snapMX, stMX)
	if estMX.LLMVRAMGiB != llmMXFP8VRAMGiB {
		t.Fatalf("expected MXFP8 LLM VRAM %.1fG, got %.1fG", llmMXFP8VRAMGiB, estMX.LLMVRAMGiB)
	}
	conflict := audioResidentBudgetConflict(snapMX, stMX, "standard")
	wantLLM := fmt.Sprintf("模型%.1fG", llmMXFP8VRAMGiB)
	if !strings.Contains(conflict, wantLLM) {
		t.Fatalf("audioResidentBudgetConflict must use same MXFP8 constant (%s), got %q", wantLLM, conflict)
	}
}
