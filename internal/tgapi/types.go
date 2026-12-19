package tgapi

import "encoding/json"

// Update mirrors relevant Telegram Bot API Update fields (including Bot API 9.x/10.x).
type Update struct {
	UpdateID                 int64                     `json:"update_id"`
	Message                  *Message                  `json:"message,omitempty"`
	CallbackQuery            *CallbackQuery            `json:"callback_query,omitempty"`
	StoppedMessageGeneration *StoppedMessageGeneration `json:"stopped_message_generation,omitempty"`
}

// User represents a Telegram user.
type User struct {
	ID        int64  `json:"id"`
	IsBot     bool   `json:"is_bot,omitempty"`
	FirstName string `json:"first_name,omitempty"`
	Username  string `json:"username,omitempty"`
}

// Chat represents a Telegram chat.
type Chat struct {
	ID   int64  `json:"id"`
	Type string `json:"type"`
}

// IsPrivate reports whether the chat is a direct private conversation.
func (c Chat) IsPrivate() bool {
	return c.Type == "private"
}

// ResponseParameters captures Bot API 429 retry_after hints.
type ResponseParameters struct {
	RetryAfter int `json:"retry_after,omitempty"`
}

// Message represents a Telegram message.
type Message struct {
	MessageID       int      `json:"message_id"`
	MessageThreadID int64    `json:"message_thread_id,omitempty"`
	From            *User    `json:"from,omitempty"`
	Chat            Chat     `json:"chat"`
	Date            int64    `json:"date"`
	Text            string   `json:"text,omitempty"`
	ReplyToMessage  *Message `json:"reply_to_message,omitempty"`
}

// CallbackQuery represents an inline keyboard button press.
type CallbackQuery struct {
	ID      string   `json:"id"`
	From    User     `json:"from"`
	Message *Message `json:"message,omitempty"`
	Data    string   `json:"data,omitempty"`
}

// StoppedMessageGeneration is received when a user taps Stop on a sendMessageDraft bubble.
type StoppedMessageGeneration struct {
	ChatID          int64 `json:"chat_id"`
	Chat            *Chat `json:"chat,omitempty"`
	From            *User `json:"from,omitempty"`
	MessageThreadID int64 `json:"message_thread_id,omitempty"`
	DraftID         int64 `json:"draft_id"`
}

// ResolvedChatID returns the target chat ID across possible Bot API shapes.
func (s StoppedMessageGeneration) ResolvedChatID() int64 {
	if s.ChatID != 0 {
		return s.ChatID
	}
	if s.Chat != nil {
		return s.Chat.ID
	}
	if s.From != nil {
		return s.From.ID
	}
	return 0
}

// CopyTextButton implements Bot API 7.11+ native clipboard copy buttons (1..256 chars).
type CopyTextButton struct {
	Text string `json:"text"`
}

// WebAppInfo describes a Telegram Mini App URL opened from an inline button.
type WebAppInfo struct {
	URL string `json:"url"`
}

// InlineKeyboardButton implements Bot API inline buttons including `style`, `copy_text`, and `web_app`.
type InlineKeyboardButton struct {
	Text         string          `json:"text"`
	CallbackData string          `json:"callback_data,omitempty"`
	URL          string          `json:"url,omitempty"`
	WebApp       *WebAppInfo     `json:"web_app,omitempty"`
	CopyText     *CopyTextButton `json:"copy_text,omitempty"`
	Style        string          `json:"style,omitempty"` // "primary", "success", "danger"
}

// InlineKeyboardMarkup holds rows of inline buttons.
type InlineKeyboardMarkup struct {
	InlineKeyboard [][]InlineKeyboardButton `json:"inline_keyboard"`
}

// LinkPreviewOptions replaces legacy disable_web_page_preview.
type LinkPreviewOptions struct {
	IsDisabled bool `json:"is_disabled"`
}

// SendMessageReq is the request payload for sendMessage.
type SendMessageReq struct {
	ChatID             int64                 `json:"chat_id"`
	MessageThreadID    int64                 `json:"message_thread_id,omitempty"`
	Text               string                `json:"text"`
	ParseMode          string                `json:"parse_mode,omitempty"`
	LinkPreviewOptions *LinkPreviewOptions   `json:"link_preview_options,omitempty"`
	ReplyMarkup        *InlineKeyboardMarkup `json:"reply_markup,omitempty"`
}

// EditMessageTextReq is the request payload for editMessageText.
type EditMessageTextReq struct {
	ChatID             int64                 `json:"chat_id"`
	MessageID          int                   `json:"message_id"`
	Text               string                `json:"text"`
	ParseMode          string                `json:"parse_mode,omitempty"`
	LinkPreviewOptions *LinkPreviewOptions   `json:"link_preview_options,omitempty"`
	ReplyMarkup        *InlineKeyboardMarkup `json:"reply_markup,omitempty"`
}

// SendMessageDraftReq implements Bot API live streaming draft bubbles.
type SendMessageDraftReq struct {
	ChatID          int64  `json:"chat_id"`
	MessageThreadID int64  `json:"message_thread_id,omitempty"`
	DraftID         int64  `json:"draft_id"`
	Text            string `json:"text,omitempty"`
	ParseMode       string `json:"parse_mode,omitempty"`
	CanStop         bool   `json:"can_stop,omitempty"`
	KeepOnStop      bool   `json:"keep_on_stop,omitempty"`
}

// BotCommand registers slash command shortcuts via setMyCommands.
type BotCommand struct {
	Command     string `json:"command"`
	Description string `json:"description"`
}

// DefaultAllowedUpdates restricts updates to message, callback_query, and stopped_message_generation.
var DefaultAllowedUpdates = []string{"message", "callback_query", "stopped_message_generation"}

// SetWebhookReq registers an HTTPS push webhook endpoint with Telegram.
type SetWebhookReq struct {
	URL                string   `json:"url"`
	SecretToken        string   `json:"secret_token,omitempty"`
	AllowedUpdates     []string `json:"allowed_updates,omitempty"`
	DropPendingUpdates bool     `json:"drop_pending_updates,omitempty"`
	MaxConnections     int      `json:"max_connections,omitempty"`
}

// WebhookInfo mirrors Telegram's getWebhookInfo response object.
type WebhookInfo struct {
	URL                  string `json:"url"`
	HasCustomCertificate bool   `json:"has_custom_certificate"`
	PendingUpdateCount   int    `json:"pending_update_count"`
	LastErrorMessage     string `json:"last_error_message,omitempty"`
	LastErrorDate        int64  `json:"last_error_date,omitempty"`
}

// ReactionTypeEmoji represents a standard emoji reaction.
type ReactionTypeEmoji struct {
	Type  string `json:"type"`
	Emoji string `json:"emoji"`
}

// apiResponse wraps standard Bot API JSON responses.
type apiResponse struct {
	OK          bool                `json:"ok"`
	Result      json.RawMessage     `json:"result,omitempty"`
	ErrorCode   int                 `json:"error_code,omitempty"`
	Description string              `json:"description,omitempty"`
	Parameters  *ResponseParameters `json:"parameters,omitempty"`
}

// APIError represents an error returned by the Telegram Bot API.
type APIError struct {
	Method      string
	Code        int
	Description string
	RetryAfter  int
}

func (e *APIError) Error() string {
	return e.Method + ": telegram API error (" + itoa(e.Code) + "): " + e.Description
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}
