package bot

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"

	"colab-g4-tgbot/internal/colab"
	"colab-g4-tgbot/internal/tgapi"
)

func projectRevision(p colab.AllocationProject) string {
	sum := sha256.Sum256([]byte(fmt.Sprintf("%q", p)))
	return fmt.Sprintf("%x", sum[:8])
}

func projectCard(p colab.AllocationProject, notice string, confirm bool) (string, *tgapi.InlineKeyboardMarkup) {
	project := "未填写"
	edit := "✏️ 填写项目 ID"
	if p.ID != "" {
		project = tgapi.Code(p.ID)
		edit = "✏️ 修改项目 ID"
	}
	mode := map[string]string{"auto": "自动选择", "public": "公开 API", "tunnel": "兼容接口", "cli": "旧版 CLI"}[p.Backend]
	if mode == "" {
		mode = "未知"
	}
	body := "☁️ <b>Colab 项目 ID</b>\n\n账号：" + tgapi.Code(p.Account) + "\n项目：" + project + "\n申请方式：" + mode
	if notice != "" {
		body += "\n\n" + tgapi.Escape(notice)
	}
	if confirm {
		body += "\n\n清除后，本实例下次申请将自动选择接口。不会删除 Google Cloud 项目或停止机器。"
		return body, settingsMarkup([]tgapi.InlineKeyboardButton{{Text: "确认清除", CallbackData: "gcp:reset:" + projectRevision(p), Style: "danger"}, settingsButton("取消", "gcp:open")})
	}
	body += "\n\n填写已启用 Colab API 的 Google Cloud 项目 ID。验证只查询标准 G4 资格，不申请机器，也不保证有库存。"
	buttons := []tgapi.InlineKeyboardButton{settingsButton(edit, "gcp:edit")}
	rows := [][]tgapi.InlineKeyboardButton{buttons}
	if p.ID != "" {
		rows[0] = append(rows[0], settingsButton("🔍 验证权限", "gcp:verify"))
		rows = append(rows, []tgapi.InlineKeyboardButton{settingsButton("清除项目 ID", "gcp:clear")})
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{settingsButton("‹ 实例设置", "tab:settings"), settingsButton("🏠 主控面板", "tab:home")})
	return body, settingsMarkup(rows...)
}

func (b *Bot) saveProject(p colab.AllocationProject, id string) error {
	if f := b.fleet; f != nil {
		f.opMu.Lock()
		defer f.opMu.Unlock()
		if f.get(b.instanceName) != b {
			return errors.New("实例已删除或改名，请返回实例控制台。")
		}
	}
	return b.mgr.SaveAllocationProject(p, id)
}

func (b *Bot) handleProject(ctx context.Context, cq *tgapi.CallbackQuery) {
	if !cq.Message.Chat.IsPrivate() || cq.Message.Chat.ID != cq.From.ID {
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "请私聊机器人，在 /settings 中配置项目。", true)
		return
	}
	actor := actorOf(cq.Message, cq.From.ID)
	p := b.mgr.AllocationProject()
	notice := ""
	confirm := false
	if cq.Data == "gcp:edit" {
		_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "请回复项目 ID", false)
		prompt := "请回复账号 " + tgapi.Code(p.Account) + " 的 Google Cloud <b>项目 ID</b>（例如 <code>my-colab-123</code>），不是项目名称或编号。\n请勿发送密钥或密码。验证通过后自动保存，15 分钟内有效。发送 /cancel 取消。"
		err := b.askCardInput(ctx, actor, prompt, func(replyCtx context.Context, id string) {
			err := b.mgr.ProbeAllocationProject(replyCtx, p, id)
			if err == nil {
				err = b.saveProject(p, id)
			}
			msg := "✅ 验证通过并已保存。下次申请将使用公开 API，无需重启。"
			if err != nil {
				msg = "⚠️ 未保存。" + err.Error()
			}
			body, kb := projectCard(b.mgr.AllocationProject(), msg, false)
			b.sendSettingsCard(replyCtx, actor, body, kb)
		})
		if err != nil {
			b.sendSettingsCard(ctx, actor, "输入提示发送失败，请从设置重试。", nil)
		}
		return
	}
	toast := ""
	if cq.Data == "gcp:verify" {
		toast = "正在查询 G4 资格…"
	}
	_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, toast, false)
	switch {
	case cq.Data == "gcp:open":
	case cq.Data == "gcp:verify" && p.ID != "":
		if err := b.mgr.ProbeAllocationProject(ctx, p, p.ID); err != nil {
			notice = "⚠️ " + err.Error()
		} else {
			notice = "✅ 公开 API 可访问，账号具有标准 G4 申请资格。"
		}
		if b.mgr.AllocationProject() != p {
			notice = "项目已变更，请重新验证。"
		}
	case cq.Data == "gcp:clear" && p.ID != "":
		confirm = true
	case strings.HasPrefix(cq.Data, "gcp:reset:") && p.ID != "" && cq.Data == "gcp:reset:"+projectRevision(p):
		if err := b.saveProject(p, ""); err != nil {
			notice = "⚠️ " + err.Error()
		} else {
			notice = "✅ 已清除本实例的项目设置。"
		}
	default:
		notice = "设置已变化，请重新操作。"
	}
	body, kb := projectCard(b.mgr.AllocationProject(), notice, confirm)
	b.ackAndEditCard(ctx, cq, true, "", body, kb)
}
