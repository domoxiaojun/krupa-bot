package bot

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

type instanceSetup struct {
	id, name, account, preset, mode, host, port string
	expires                                     time.Time
	creating                                    bool
}

func (d instanceSetup) route() string {
	switch d.mode {
	case "ssh":
		return "ssh:" + d.port
	case "cf":
		return "cf:" + d.host
	case "both":
		return "both:" + d.host + ":" + d.port
	}
	return ""
}

func (d instanceSetup) stage() string {
	switch {
	case d.preset == "":
		return "model"
	case d.mode == "":
		return "mode"
	case d.mode != "cf" && d.port == "":
		return "port"
	case d.mode != "ssh" && d.host == "":
		return "host"
	default:
		return "review"
	}
}

func (f *Fleet) setupCallback(ctx context.Context, cq *tgapi.CallbackQuery, toast, body string, kb *tgapi.InlineKeyboardMarkup) {
	_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, toast, false)
	_ = f.root.tg.EditMessageText(ctx, tgapi.EditMessageTextReq{ChatID: cq.Message.Chat.ID, MessageID: cq.Message.MessageID, Text: body, ReplyMarkup: kb})
}

func (f *Fleet) startInstanceSetup(ctx context.Context, cq *tgapi.CallbackQuery, account string) {
	for _, entry := range f.gatherAccountEntries(ctx, false) {
		if strings.EqualFold(entry.Usage.Account, account) && accountCanDeploy(entry) {
			var id [8]byte
			if _, err := rand.Read(id[:]); err != nil {
				break
			}
			draft := instanceSetup{id: hex.EncodeToString(id[:]), account: entry.Usage.Account, expires: time.Now().Add(settingsTTL)}
			for n := 1; ; n++ {
				draft.name = fmt.Sprintf("model-%d", n)
				if !f.hasInstanceName(draft.name) {
					break
				}
			}
			actor := actorOf(cq.Message, cq.From.ID)
			f.setupMu.Lock()
			for owner, old := range f.setups {
				if !time.Now().Before(old.expires) && !old.creating {
					delete(f.setups, owner)
				}
			}
			if f.setups[actor].creating {
				f.setupMu.Unlock()
				_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "正在创建实例，请稍候", true)
				return
			}
			f.setups[actor] = draft
			f.setupMu.Unlock()
			body, kb := f.renderInstanceSetup(draft)
			if cq.Message.Chat.IsPrivate() {
				f.setupCallback(ctx, cq, "", body, kb)
			} else {
				_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "已打开实例设置卡片", false)
				f.root.sendSettingsCard(ctx, actor, body, kb)
			}
			return
		}
	}
	_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "该账号目前不可用于新实例，请刷新账号池", true)
}

func (f *Fleet) renderInstanceSetup(d instanceSetup) (string, *tgapi.InlineKeyboardMarkup) {
	button := func(label, action string) tgapi.InlineKeyboardButton {
		return settingsButton(label, "fleet:setup:"+d.id+":"+action)
	}
	body := "<b>新建 Colab 实例</b>\n\n账号 " + tgapi.Code(d.account)
	if preset, ok := config.LookupPreset(d.preset); ok {
		body += "\n模型 " + tgapi.Escape(preset.Label)
	}
	var rows [][]tgapi.InlineKeyboardButton
	switch d.stage() {
	case "model":
		body += "\n\n选择要部署的模型。"
		for _, preset := range config.BuiltinModelPresets {
			rows = append(rows, []tgapi.InlineKeyboardButton{button(preset.Label, "model:"+preset.ID)})
		}
	case "mode":
		body += "\n\n选择模型入口。"
		if f.exampleSSHPort() != "" {
			rows = append(rows, []tgapi.InlineKeyboardButton{button("反向 SSH", "mode:ssh"), button("CF + SSH", "mode:both")})
		} else {
			body += "\n当前没有可用的内置 SSH 转发端口。"
		}
		rows = append(rows, []tgapi.InlineKeyboardButton{button("Cloudflare Tunnel", "mode:cf")})
	case "port":
		body += "\n\n选择模型的 SSH 回源端口。"
		ports, bundled := f.availableSSHPorts()
		if len(ports) == 0 {
			body += "\n当前没有空闲端口。"
		}
		for i, port := range ports {
			if i >= 30 {
				break
			}
			if i%3 == 0 {
				rows = append(rows, nil)
			}
			rows[len(rows)-1] = append(rows[len(rows)-1], button(port, "port:"+port))
		}
		if !bundled || len(ports) > 30 {
			rows = append(rows, []tgapi.InlineKeyboardButton{button("输入端口", "input:port")})
		}
	case "host":
		body += "\n\n填写这个实例的独立 Cloudflare 模型域名。"
		rows = append(rows, []tgapi.InlineKeyboardButton{button("填写 CF 域名", "input:host")})
	case "review":
		body += "\n实例名 " + tgapi.Code(d.name) + "\n入口 " + tgapi.Code(d.route()) + "\n\n保存后会打开实例面板。点击部署才会申请 GPU。"
		if d.mode != "ssh" {
			body += "\n部署前在实例工作目录配置专用 cf-tunnel.token。"
		}
		rows = append(rows, []tgapi.InlineKeyboardButton{button("确认创建", "save"), button("修改实例名", "input:name")})
	}
	if d.stage() != "model" {
		rows = append(rows, []tgapi.InlineKeyboardButton{button("上一步", "back:"+d.stage())})
	}
	rows = append(rows, []tgapi.InlineKeyboardButton{button("取消创建", "cancel")})
	return body, settingsMarkup(rows...)
}

func (f *Fleet) handleInstanceSetup(ctx context.Context, cq *tgapi.CallbackQuery, payload string) {
	id, action, _ := strings.Cut(payload, ":")
	verb, value, _ := strings.Cut(action, ":")
	actor := actorOf(cq.Message, cq.From.ID)
	answer := func(text string) { _ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, text, true) }
	f.setupMu.Lock()
	d, ok := f.setups[actor]
	if !ok || d.id != id || d.creating || !time.Now().Before(d.expires) {
		f.setupMu.Unlock()
		answer("此设置卡片已失效或属于其他管理员")
		return
	}
	stage := d.stage()
	switch {
	case verb == "cancel":
		delete(f.setups, actor)
		f.setupMu.Unlock()
		f.setupCallback(ctx, cq, "已取消", "已取消新建实例。", settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("返回实例管理", "fleet:list")}))
		return
	case verb == "model" && stage == "model":
		if _, ok := config.LookupPreset(value); ok {
			d.preset = value
		}
	case verb == "mode" && stage == "mode":
		if value == "cf" || value == "ssh" || value == "both" {
			d.mode = value
		}
	case verb == "port" && stage == "port":
		ports, _ := f.availableSSHPorts()
		for _, port := range ports {
			if port == value {
				d.port = port
				break
			}
		}
	case verb == "back" && value == stage:
		switch stage {
		case "mode":
			d.preset = ""
		case "port":
			d.mode = ""
		case "host":
			if d.mode == "both" {
				d.port = ""
			} else {
				d.mode = ""
			}
		case "review":
			if d.mode == "ssh" {
				d.port = ""
			} else {
				d.host = ""
			}
		}
	case verb == "input" && (value == stage && (stage == "host" || stage == "port") || stage == "review" && value == "name"):
		f.setupMu.Unlock()
		f.askSetupValue(ctx, cq, actor, d, value)
		return
	case verb == "save" && stage == "review":
		d.creating = true
		f.setups[actor] = d
		f.setupMu.Unlock()
		f.saveInstanceSetup(ctx, cq, actor, d)
		return
	default:
		f.setupMu.Unlock()
		answer("设置步骤已变更，请使用当前卡片")
		return
	}
	f.setups[actor] = d
	f.setupMu.Unlock()
	body, kb := f.renderInstanceSetup(d)
	f.setupCallback(ctx, cq, "", body, kb)
}

func (f *Fleet) askSetupValue(ctx context.Context, cq *tgapi.CallbackQuery, actor cardActor, original instanceSetup, field string) {
	prompt := map[string]string{
		"name": "输入实例名，1–12 位字母、数字、下划线或连字符，以字母开头（main 保留）。",
		"host": "输入独立 Cloudflare 域名，例如 <code>model-b.example.com</code>。",
		"port": "输入 SSH 模型回源端口，范围 1–65535。",
	}[field]
	originMsgID := 0
	if cq.Message != nil {
		originMsgID = cq.Message.MessageID
	}
	_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "请回复输入卡片", false)
	err := f.root.askCardInput(ctx, actor, prompt, func(ctx context.Context, input string) {
		f.setupMu.Lock()
		current, ok := f.setups[actor]
		if !ok || current != original || !time.Now().Before(current.expires) {
			f.setupMu.Unlock()
			f.root.sendSettingsCard(ctx, actor, "此输入已失效，请回到当前设置卡片。", nil)
			return
		}
		var validation error
		switch field {
		case "name":
			current.name = input
			if !config.ValidInstanceName(input) || f.hasInstanceName(input) {
				validation = fmt.Errorf("实例名无效或已被使用")
			}
		case "host":
			current.host = strings.ToLower(input)
			inst := config.Instance{Name: current.name, Account: current.account, Route: current.route(), Key: "pending"}
			var boundCfg *config.Config
			boundCfg, validation = f.root.cfg.Bind(inst)
			if validation == nil {
				f.mu.RLock()
				validation = f.checkAvailable(inst, boundCfg)
				f.mu.RUnlock()
			}
		case "port":
			port, err := strconv.ParseUint(input, 10, 16)
			if err != nil || port == 0 {
				validation = fmt.Errorf("SSH 回源端口无效（范围 1–65535）")
			} else {
				portStr := strconv.FormatUint(port, 10)
				current.port = portStr
				routeForCheck := current.route()
				if current.mode == "both" && current.host == "" {
					routeForCheck = "ssh:" + portStr
				}
				if ports, bundled := f.availableSSHPorts(); bundled && !slices.Contains(ports, portStr) {
					validation = fmt.Errorf("端口 %s 已被占用或未在 SSH_TUNNEL_LISTEN_PORTS 中开放", portStr)
				} else if boundCfg, bindErr := f.root.cfg.Bind(config.Instance{Name: current.name, Account: current.account, Route: routeForCheck, Key: "pending"}); bindErr != nil {
					validation = bindErr
				} else {
					f.mu.RLock()
					for existingName, existingBot := range f.bots {
						em := existingBot.cfg.EffectiveDeployment().TunnelMode
						if (em == "ssh" || em == "both") && existingBot.cfg.SSHRemotePort() == boundCfg.SSHRemotePort() {
							validation = fmt.Errorf("入口端口 %s 已由实例 %s 使用", portStr, existingName)
							break
						}
					}
					f.mu.RUnlock()
				}
			}
		}
		if validation == nil {
			f.setups[actor] = current
		} else {
			current = original
		}
		f.setupMu.Unlock()
		body, kb := f.renderInstanceSetup(current)
		if validation != nil {
			body = "⚠️ " + tgapi.Escape(validation.Error()) + "\n\n" + body
		}
		if originMsgID > 0 {
			if editErr := f.root.tg.EditMessageText(ctx, tgapi.EditMessageTextReq{
				ChatID:      actor.chat,
				MessageID:   originMsgID,
				Text:        body,
				ReplyMarkup: kb,
			}); editErr == nil {
				return
			}
		}
		f.root.sendSettingsCard(ctx, actor, body, kb)
	})
	if err != nil {
		f.root.sendSettingsCard(ctx, actor, "输入提示发送失败，请从设置卡片重试。", nil)
	}
}

func (f *Fleet) saveInstanceSetup(ctx context.Context, cq *tgapi.CallbackQuery, actor cardActor, d instanceSetup) {
	_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "正在核对账号并保存", false)
	var err error = fmt.Errorf("账号当前不可用，请返回账号池刷新")
	for _, entry := range f.gatherAccountEntries(ctx, true) {
		if strings.EqualFold(entry.Usage.Account, d.account) && accountCanDeploy(entry) {
			err = f.add([]string{d.name, d.account, d.preset, d.route()})
			break
		}
	}
	f.setupMu.Lock()
	if err == nil {
		delete(f.setups, actor)
	} else {
		d.creating = false
		f.setups[actor] = d
	}
	f.setupMu.Unlock()
	var body string
	var kb *tgapi.InlineKeyboardMarkup
	if err == nil {
		f.selectInstance(actor.user, d.name)
		body, kb = f.panel(ctx, d.name)
		if actor.chat > 0 && cq.Message != nil {
			if delID := f.root.panels.replaceActive(actor.chat, actor.thread, cq.Message.MessageID); delID != 0 {
				_ = f.root.tg.DeleteMessage(ctx, actor.chat, delID)
			}
		}
		body = "✅ 实例配置已保存\n<i>ℹ️ 新实例默认关闭「定时值班」与「自动重抢」，请按需在保活/值班设置中开启。</i>\n\n" + body
	} else {
		body, kb = f.renderInstanceSetup(d)
		body = "⚠️ " + tgapi.Escape(err.Error()) + "\n\n" + body
	}
	_ = f.root.tg.EditMessageText(ctx, tgapi.EditMessageTextReq{ChatID: actor.chat, MessageID: cq.Message.MessageID, Text: body, ReplyMarkup: kb})
}

func (f *Fleet) openAccountInput(ctx context.Context, cq *tgapi.CallbackQuery, field, account string) {
	actor := actorOf(cq.Message, cq.From.ID)
	if field == "alias" && !cq.Message.Chat.IsPrivate() {
		_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "请在私聊中打开添加账号卡片", true)
		return
	}
	prompt := map[string]string{
		"search": "输入账号别名、邮箱或备注关键词。",
		"alias":  "输入自定义账号别名。可用字母、数字、点、下划线、@ 和连字符，以字母或数字开头。",
		"note":   "输入账号 " + tgapi.Code(account) + " 的新备注，最多 48 个字。",
	}[field]
	_ = f.root.tg.AnswerCallbackQuery(ctx, cq.ID, "请回复输入卡片", false)
	err := f.root.askCardInput(ctx, actor, prompt, func(ctx context.Context, text string) {
		var body string
		var kb *tgapi.InlineKeyboardMarkup
		switch field {
		case "alias":
			if config.ValidAccountName(text) {
				f.root.startLoginFlow(ctx, actor.chat, actor.thread, actor.user, text)
				return
			}
			body, kb = "别名格式无效，请重试。", settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("重新输入别名", "fleet:alias")})
		case "note":
			body, kb = f.saveAccountNote(account, text)
		case "search":
			body, kb = f.searchAccounts(ctx, text)
		}
		f.root.sendSettingsCard(ctx, actor, body, kb)
	})
	if err != nil {
		f.root.sendSettingsCard(ctx, actor, "输入提示发送失败，请从账号卡片重试。", nil)
	}
}
