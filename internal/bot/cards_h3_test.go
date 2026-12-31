package bot

import (
	"encoding/json"
	"strings"
	"testing"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
	"colab-g4-tgbot/skill"
)

func TestH3ProfileDiskAndQuota(t *testing.T) {
	t.Parallel()
	st := config.BotStateData{AudioEnabled: "0"}
	plan, ok := lookupComboSpec("plan_h3")
	if !ok {
		t.Fatal("missing H3 combo")
	}
	plan.Apply(&st)
	snap := colab.Snapshot{}
	for name, n := range map[string]int64{"quality": 114583292106, "balanced": 76060431178, "compact": 48793309741, "max": 138948245210} {
		st.H3Precision = name
		est := estimateComboResources(snap, st)
		if est.DiskTotalGiB != gib(n+19307681408) || est.ComfyReserveGiB != 52 {
			t.Fatalf("%s: %+v", name, est)
		}
		body, kb := RenderH3Card(snap, st)
		if !strings.Contains(body, "FL2VA") || !strings.Contains(body, "GiB") || tgapi.UTF16Len(body) > 4096 || len(kb.InlineKeyboard) > 10 {
			t.Fatalf("bad card: %s", body)
		}
		for _, row := range kb.InlineKeyboard {
			if len(row) > 2 {
				t.Fatal("too many columns")
			}
			for _, btn := range row {
				if len("i:prod-gpu-1:"+btn.CallbackData) > 64 {
					t.Fatal("oversize callback")
				}
			}
		}
	}
	if _, ok := config.NormalizeComfyUIPacks("h3_ref,h3_video"); ok {
		t.Error("two H3 video packs accepted")
	}
	if config.ComfyUIPacksIsWan720("h3_ref,wan22_hq") || !config.ComfyUIPacksIsWan720("h3_image,wan22_hq") {
		t.Error("Wan resolution drift")
	}
	if _, ok := catalog.H3Precision("fp4:int8:int8:fp16"); ok {
		t.Error("invalid image precision accepted")
	}
	if got := catalog.MediaBytes([]string{"qwen_image", "qwen_image_unc"}, ""); got != 24256588664+24927741048-9350798360-675509688 {
		t.Fatalf("Qwen shared file dedup: %d", got)
	}
	st.H3Precision = "quality"
	snap.HealthOK = true
	snap.ComfyUI = &colab.ComfyUIHealthInfo{Enabled: true, Packs: st.ComfyUIPacks, H3Precision: "int8:fp8:int8:fp16"}
	if msg, drift := configApplyStatus(snap, st); !drift || !strings.Contains(msg, "H3精度") {
		t.Fatalf("precision drift not visible: %s", msg)
	}
}

func TestH3CallbacksAndInstancePin(t *testing.T) {
	t.Setenv("COLAB_KEEPALIVE_PEERS", "acc1")
	t.Setenv("COLAB_ACCOUNT", "acc1")
	t.Setenv("G4BOT_SSH_RECEIVER", "0")
	f, cards := settingsFixture(t, t.TempDir())
	b := f.get("main")
	click := func(data string) { cards.click(10, 7, "i:main:"+data) }
	click("combo:plan_h3")
	click("tab:models:h3")
	click("h3:set:balanced")
	click("h3:next:0")
	if !strings.Contains(cards.lastText(), "自定义") || b.state.Snapshot().H3Precision != "nvfp4:fp8:int8:fp16" {
		t.Fatal(cards.lastText())
	}
	click("comfy:toggle_vid:h3_ref")
	if b.state.Snapshot().ComfyUIPacks != "h3_image,h3_ref" {
		t.Fatal("Ref2VA did not replace FL2VA")
	}
	click("comfy:toggle_vid:h3_video")
	click("pin:save")
	saved := b.state.Snapshot().Pinned
	if saved.Packs != "h3_image,h3_video" || saved.Model != "muse-glimmer-nvfp4" {
		t.Fatalf("pin: %+v", saved)
	}
	raw, _ := json.Marshal(saved)
	var copy config.PinnedCombo
	if err := json.Unmarshal(raw, &copy); err != nil || copy != saved {
		t.Error("pin must survive JSON")
	}
	click("combo:pure_mxfp8")
	click("h3:set:max")
	click("pin:load")
	st := b.state.Snapshot()
	if capturePin(b.mgr.QuickSnapshot(), st) != saved || st.ActiveAccount != "acc1" {
		t.Fatalf("restore drift: %+v", capturePin(b.mgr.QuickSnapshot(), st))
	}
	_, kb := RenderModelsCard(b.mgr.QuickSnapshot(), st)
	if len(kb.InlineKeyboard) > 10 || kb.InlineKeyboard[0][0].CallbackData != "pin:load" {
		t.Fatal("pinned card layout")
	}
	click("pin:manage")
	click("pin:clear")
	if b.state.Snapshot().Pinned.Model != "" || b.state.Snapshot().ComfyUIPacks != saved.Packs {
		t.Fatal("unpin changed active models")
	}
}
