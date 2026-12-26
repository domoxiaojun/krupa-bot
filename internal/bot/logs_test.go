package bot

import (
	"strings"
	"testing"
)

func TestLogLayoutVideoAllAndRefreshCallback(t *testing.T) {
	t.Parallel()
	layout := logsSourceLayoutFor("video", 50)
	var row1Video, row2All bool
	for _, btn := range layout.row1 {
		if btn.CallbackData == "tab:logs:video:50" && btn.Style == "primary" {
			row1Video = true
		}
	}
	for _, btn := range layout.row2 {
		if btn.CallbackData == "tab:logs:all:50" {
			row2All = true
		}
	}
	if !row1Video || !row2All {
		t.Fatalf("expected video in row1 and all in row2, layout=%+v", layout)
	}
	if hdr := logsHeader(layout, 50); !strings.Contains(hdr, "视频=视频任务") {
		t.Fatalf("logs header missing video description: %q", hdr)
	}
	allLayout := logsSourceLayoutFor("all", 50)
	if hdr := logsHeader(allLayout, 50); !strings.Contains(hdr, "每项最近 50 行") {
		t.Fatalf("all logs header missing per-source scope: %q", hdr)
	}

	_, kb := RenderLogsCard("video", 50, "2026-12-16T17:00:00Z [video] completed job=vid_x elapsed_s=10.0s")
	ctl := kb.InlineKeyboard[2]
	if len(ctl) < 3 || ctl[2].CallbackData != "logs:refresh:video:50" {
		t.Fatalf("expected refresh button to force fresh logs, got %+v", ctl)
	}

	target, lines, expanded, ok := parseLogsRefreshCallback("logs:refresh:video:50")
	if !ok || target != "video" || lines != 50 || expanded {
		t.Fatalf("parse refresh failed: target=%q lines=%d raw=%v ok=%v", target, lines, expanded, ok)
	}
	target, lines, expanded, ok = parseLogsRefreshCallback("logs:refresh:all:120:raw")
	if !ok || target != "all" || lines != 120 || !expanded {
		t.Fatalf("parse raw refresh failed: target=%q lines=%d raw=%v ok=%v", target, lines, expanded, ok)
	}
	if _, _, _, ok := parseLogsRefreshCallback("logs:refresh:video"); ok {
		t.Fatal("expected invalid refresh callback to be rejected")
	}
}
