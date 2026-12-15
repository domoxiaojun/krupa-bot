package bot

import (
	"context"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"colab-g4-tgbot/internal/config"
	"colab-g4-tgbot/internal/tgapi"
)

const (
	settingsTTL        = 15 * time.Minute
	maxIntervalSeconds = int64(math.MaxInt64) / int64(time.Second)
)

var ccuAmount = regexp.MustCompile(`^\d+(\.\d{1,2})?$`)

type cardActor struct{ chat, thread, user int64 }

func actorOf(msg *tgapi.Message, user int64) cardActor {
	return cardActor{msg.Chat.ID, msg.MessageThreadID, user}
}

type cardInputKey struct {
	cardActor
	message int
}

type cardInput struct {
	expires time.Time
	apply   func(context.Context, string)
}

type cardInputs struct {
	mu      sync.Mutex
	pending map[cardInputKey]cardInput
}

func (b *Bot) askCardInput(ctx context.Context, actor cardActor, prompt string, apply func(context.Context, string)) error {
	msg, err := b.tg.AskForReply(ctx, actor.chat, actor.thread, actor.user, prompt)
	if err != nil {
		return err
	}
	b.inputs.mu.Lock()
	defer b.inputs.mu.Unlock()
	now := time.Now()
	for key, input := range b.inputs.pending {
		if !now.Before(input.expires) {
			delete(b.inputs.pending, key)
		}
	}
	b.inputs.pending[cardInputKey{actor, msg.MessageID}] = cardInput{now.Add(settingsTTL), apply}
	return nil
}

func (b *Bot) handleCardReply(ctx context.Context, msg *tgapi.Message) bool {
	if msg.From == nil || !b.IsAllowed(msg.From.ID) || msg.ReplyToMessage == nil || strings.TrimSpace(msg.Text) == "" {
		return false
	}
	actor := actorOf(msg, msg.From.ID)
	key := cardInputKey{actor, msg.ReplyToMessage.MessageID}
	b.inputs.mu.Lock()
	input, ok := b.inputs.pending[key]
	otherOwner := false
	if !ok {
		for pending := range b.inputs.pending {
			if pending.chat == key.chat && pending.thread == key.thread && pending.message == key.message {
				otherOwner = true
				break
			}
		}
	}
	if ok {
		b.inputs.pending[key] = cardInput{expires: input.expires}
	}
	b.inputs.mu.Unlock()
	if otherOwner {
		return true
	}
	if !ok {
		return false
	}
	if !time.Now().Before(input.expires) {
		b.sendSettingsCard(ctx, actor, "输入已过期，请从设置卡片重新打开。", nil)
		return true
	}
	if input.apply != nil && strings.TrimSpace(msg.Text) != "/cancel" {
		input.apply(ctx, strings.TrimSpace(msg.Text))
	}
	return true
}

func (b *Bot) sendSettingsCard(ctx context.Context, actor cardActor, body string, markup *tgapi.InlineKeyboardMarkup) {
	_, _ = b.tg.SendMessage(ctx, tgapi.SendMessageReq{ChatID: actor.chat, MessageThreadID: actor.thread, Text: body, ReplyMarkup: markup})
}

func settingsButton(label, data string) tgapi.InlineKeyboardButton {
	return tgapi.InlineKeyboardButton{Text: label, CallbackData: data}
}

func settingsMarkup(rows ...[]tgapi.InlineKeyboardButton) *tgapi.InlineKeyboardMarkup {
	return &tgapi.InlineKeyboardMarkup{InlineKeyboard: rows}
}

type dutyHours struct{ start, stop string }

func currentDuty(st config.BotStateData) dutyHours {
	d := dutyHours{st.ScheduleStartHHMM, st.ScheduleStopHHMM}
	if !reHHMM.MatchString(d.start) {
		d.start = "08:50"
	}
	if !reHHMM.MatchString(d.stop) {
		d.stop = "02:00"
	}
	return d
}

func (b *Bot) saveDuty(hours dutyHours, expected *dutyHours, enable bool) error {
	if !reHHMM.MatchString(hours.start) || !reHHMM.MatchString(hours.stop) || hours.start == hours.stop {
		return fmt.Errorf("启停时间须使用 HH:MM，且不能相同")
	}
	var stale bool
	err := b.updateSettings(func(st *config.BotStateData) {
		if expected != nil && currentDuty(*st) != *expected {
			stale = true
			return
		}
		if currentDuty(*st) != hours || enable && !st.ScheduleEnabled {
			resetDuty(st)
		}
		st.ScheduleStartHHMM, st.ScheduleStopHHMM = hours.start, hours.stop
		if enable {
			st.ScheduleEnabled = true
		}
	})
	if stale {
		return fmt.Errorf("其他操作已修改时段，请返回值班卡片重新编辑")
	}
	return err
}

func resetDuty(st *config.BotStateData) {
	st.ScheduleSinceUnix = time.Now().Truncate(time.Minute).Unix()
	st.PendingScheduleUnix = 0
	st.LastStartDate, st.LastStopDate = "", ""
}

func dutyTimeLabel(hours dutyHours) string {
	day := ""
	if hours.stop < hours.start {
		day = "次日 "
	}
	return hours.start + " 启动 → " + day + hours.stop + " 停机"
}

func (d dutyHours) packed() string {
	return strings.ReplaceAll(d.start+d.stop, ":", "")
}

func unpackDuty(raw string) (dutyHours, bool) {
	if len(raw) != 8 {
		return dutyHours{}, false
	}
	d := dutyHours{raw[:2] + ":" + raw[2:4], raw[4:6] + ":" + raw[6:]}
	return d, reHHMM.MatchString(d.start) && reHHMM.MatchString(d.stop)
}

// Both times travel together so one save can also swap the start and stop times.
func renderDutyEditor(original, draft dutyHours, view, tz string) (string, *tgapi.InlineKeyboardMarkup) {
	callback := func(action string) string { return "duty:" + original.packed() + ":" + draft.packed() + ":" + action }
	body := "<b>🗂 控制台 › ⏰ 保活重抢 › 编辑每日值班时段</b> · " + tgapi.Escape(tz) + "\n\n" + tgapi.Code(dutyTimeLabel(draft)) + "\n分别设置启动/停机的时分，完成后点「保存时段」。"
	var rows [][]tgapi.InlineKeyboardButton
	if view == "edit" {
		rows = append(rows,
			[]tgapi.InlineKeyboardButton{settingsButton("启动小时", callback("h0")), settingsButton("启动分钟", callback("m0"))},
			[]tgapi.InlineKeyboardButton{settingsButton("停机小时", callback("h1")), settingsButton("停机分钟", callback("m1"))},
			[]tgapi.InlineKeyboardButton{settingsButton("保存时段", callback("save")), settingsButton("取消", "tab:schedule")},
		)
	} else {
		count := 24
		if view[0] == 'm' {
			count = 60
		}
		start := view[1] == '0'
		selected := draft.stop
		if start {
			selected = draft.start
		}
		body = "<b>选择停机时间</b>"
		if start {
			body = "<b>选择启动时间</b>"
		}
		body += " · " + tgapi.Code(selected)
		for i := 0; i < count; i++ {
			if i%6 == 0 {
				rows = append(rows, nil)
			}
			number := fmt.Sprintf("%02d", i)
			choice := number + selected[2:]
			if count == 60 {
				choice = selected[:3] + number
			}
			next := draft
			if start {
				next.start = choice
			} else {
				next.stop = choice
			}
			if choice == selected {
				number = "✓ " + number
			}
			rows[len(rows)-1] = append(rows[len(rows)-1], settingsButton(number, "duty:"+original.packed()+":"+next.packed()+":edit"))
		}
		rows = append(rows, []tgapi.InlineKeyboardButton{settingsButton("返回时段", callback("edit"))})
	}
	return body, settingsMarkup(rows...)
}

func (b *Bot) handleSchedulerSetting(ctx context.Context, cq *tgapi.CallbackQuery, data string, edit func(string, string, *tgapi.InlineKeyboardMarkup)) {
	answer := func(text string) { _ = b.tg.AnswerCallbackQuery(ctx, cq.ID, text, true) }
	if data == "duty:edit" {
		hours := currentDuty(b.state.Snapshot())
		body, kb := renderDutyEditor(hours, hours, "edit", b.cfg.TZ)
		edit("", body, kb)
		return
	}
	if strings.HasPrefix(data, "duty:") {
		parts := strings.Split(data, ":")
		if len(parts) != 4 {
			answer("无效的时段操作")
			return
		}
		original, oldOK := unpackDuty(parts[1])
		draft, newOK := unpackDuty(parts[2])
		if !oldOK || !newOK {
			answer("无效的时段")
			return
		}
		switch parts[3] {
		case "edit", "h0", "h1", "m0", "m1":
			body, kb := renderDutyEditor(original, draft, parts[3], b.cfg.TZ)
			edit("", body, kb)
		case "save":
			if err := b.saveDuty(draft, &original, false); err != nil {
				answer(err.Error())
				return
			}
			body, kb := b.schedulerCard(ctx)
			edit("时段已保存", body, kb)
		default:
			answer("无效的时段操作")
		}
		return
	}
	field, value, _ := strings.Cut(strings.TrimPrefix(data, "setting:"), ":")
	if field != "interval" && field != "ccu" {
		answer("无效的设置")
		return
	}
	if value == "" {
		body, kb := renderNumericSetting(field, b.state.Snapshot())
		edit("", body, kb)
		return
	}
	if value != "custom" {
		if err := b.saveNumericSetting(field, value); err != nil {
			answer(err.Error())
			return
		}
		body, kb := b.schedulerCard(ctx)
		edit("设置已保存", body, kb)
		return
	}
	actor := actorOf(cq.Message, cq.From.ID)
	prompt := "输入保活周期，单位为秒，至少 30 秒。"
	if field == "ccu" {
		prompt = "输入 CCU 预警阈值。输入 0 关闭预警，支持两位小数。"
	}
	_ = b.tg.AnswerCallbackQuery(ctx, cq.ID, "请回复输入卡片", false)
	if err := b.askCardInput(ctx, actor, prompt, func(ctx context.Context, value string) {
		err := b.saveNumericSetting(field, value)
		returnRow := []tgapi.InlineKeyboardButton{settingsButton("重试输入", data), settingsButton("返回值班", "tab:schedule")}
		if err != nil {
			b.sendSettingsCard(ctx, actor, tgapi.Escape(err.Error()), settingsMarkup(returnRow))
			return
		}
		body, kb := b.schedulerCard(ctx)
		b.sendSettingsCard(ctx, actor, "✅ 设置已保存\n\n"+body, kb)
	}); err != nil {
		b.sendSettingsCard(ctx, actor, "输入卡片发送失败，请重试。", settingsMarkup([]tgapi.InlineKeyboardButton{settingsButton("重试输入", data)}))
	}
}

func renderNumericSetting(field string, st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	title, unit := "保活周期", " 秒"
	selected := strconv.Itoa(st.KeepaliveIntervalSec)
	values := []string{"120", "240", "300", "600"}
	if field == "ccu" {
		title, unit = "CCU 预警", " CCU"
		selected = strconv.FormatFloat(st.CCUAlertThreshold, 'f', -1, 64)
		values = []string{"0", "50", "150", "300"}
	}
	label := func(value string) string {
		if field == "ccu" && value == "0" {
			return "关闭"
		}
		return value + unit
	}
	desc := "定时心跳间隔，防止 Colab 闲置断连（推荐 240 秒）。"
	if field == "ccu" {
		desc = "账号算力余额低于该值时自动发 Telegram 提醒（0 为关闭）。"
	}
	body := "<b>🗂 控制台 › ⏰ 保活重抢 › " + title + "</b>\n\n当前 " + tgapi.Code(label(selected)) + "\n<i>" + desc + "</i>"
	var choices []tgapi.InlineKeyboardButton
	prefix := "setting:" + field + ":"
	for _, value := range values {
		text := label(value)
		if value == selected {
			text = "✓ " + text
		}
		choices = append(choices, settingsButton(text, prefix+value))
	}
	return body, settingsMarkup(choices[:2], choices[2:], []tgapi.InlineKeyboardButton{
		settingsButton("自定义数值", prefix+"custom"), settingsButton("返回值班", "tab:schedule"),
	})
}

func (b *Bot) schedulerCard(ctx context.Context) (string, *tgapi.InlineKeyboardMarkup) {
	return RenderScheduleCard(b.mgr.QuickSnapshot(), b.state.Snapshot(), b.cfg.TZ)
}

func (b *Bot) saveNumericSetting(field, raw string) error {
	if field == "interval" {
		seconds, err := strconv.Atoi(raw)
		if err != nil || seconds < 30 || int64(seconds) > maxIntervalSeconds {
			return fmt.Errorf("请输入至少 30 秒的有效整数")
		}
		return b.updateSettings(func(st *config.BotStateData) { st.KeepaliveIntervalSec = seconds })
	}
	balance, err := strconv.ParseFloat(raw, 64)
	if err != nil || !ccuAmount.MatchString(raw) {
		return fmt.Errorf("请输入非负 CCU，最多两位小数")
	}
	return b.updateSettings(func(st *config.BotStateData) { st.CCUAlertThreshold = balance })
}

func renderSettingsCard(st config.BotStateData) (string, *tgapi.InlineKeyboardMarkup) {
	lines := []string{
		"绑定账号: " + tgapi.Code(st.ActiveAccount) + " · 会话 " + tgapi.Code(st.SessionName),
		"• <b>🎛 模型方案</b>：一键切方案B/C/D（成人/二次元/写实）或方案A官方/纯推理，或分级微调模型/KV/生图/RAG",
		"• <b>⏰ 保活重抢</b>：配置三层保活、20h 自动重抢、每日定时启停与 CCU 预警",
		"• <b>🔗 连接接入</b>：复制 API 入口地址，执行部署/热重启/重编/停机",
	}
	body := "<b>🗂 控制台 › 🖥 总览 › ⚙️ 实例设置导航</b>\n\n" + tgapi.QuoteBlock(strings.Join(lines, "\n"))
	return body, appendNav([][]tgapi.InlineKeyboardButton{
		{settingsButton("🎛 模型方案", "tab:models"), settingsButton("⏰ 保活重抢", "tab:schedule")},
		{settingsButton("🔗 连接接入", "tab:manage"), settingsButton("💳 绑定账号", config.AccountCallback("fleet:acc:", st.ActiveAccount))},
	})
}
