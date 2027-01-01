package tgapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Client wraps Telegram Bot API HTTP calls with graceful downgrade for newer UI fields.
type Client struct {
	parent     *Client
	scope      string
	baseURL    string
	token      string
	httpClient *http.Client

	draftUnsupported atomic.Bool

	draftMu      sync.Mutex
	activeDrafts map[string]context.CancelFunc
	nextDraftSeq atomic.Int64

	rateMu       sync.Mutex
	chatCooldown map[int64]time.Time

	sleepFn func(context.Context, time.Duration) error
}

type no429RetryKey struct{}

// WithNo429Retry disables automatic 429 sleep-and-retry inside doJSON so callers
// (such as intermediate StreamUpdater pushes) can fail fast and honor the shared chat cooldown.
func WithNo429Retry(ctx context.Context) context.Context {
	return context.WithValue(ctx, no429RetryKey{}, true)
}

func messageEditNeedsReplacement(err error) bool {
	if err == nil {
		return false
	}
	low := strings.ToLower(err.Error())
	return strings.Contains(low, "message to edit not found") ||
		strings.Contains(low, "message can't be edited") ||
		strings.Contains(low, "message identifier is not specified")
}

func isNo429Retry(ctx context.Context) bool {
	v, _ := ctx.Value(no429RetryKey{}).(bool)
	return v
}

// NewClient creates a new Telegram Bot API client.
func NewClient(baseURL, token string) *Client {
	c := &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		token:   token,
		httpClient: &http.Client{
			Timeout: 65 * time.Second,
			Transport: &http.Transport{
				Proxy:                 http.ProxyFromEnvironment,
				MaxIdleConns:          32,
				MaxIdleConnsPerHost:   16,
				IdleConnTimeout:       90 * time.Second,
				TLSHandshakeTimeout:   10 * time.Second,
				ExpectContinueTimeout: 1 * time.Second,
				ForceAttemptHTTP2:     true,
			},
		},
		activeDrafts: make(map[string]context.CancelFunc),
		chatCooldown: make(map[int64]time.Time),
	}
	c.nextDraftSeq.Store(time.Now().UnixMicro())
	return c
}

func (c *Client) rootClient() *Client {
	if c.parent != nil {
		return c.parent.rootClient()
	}
	return c
}

func (c *Client) recordChatCooldown(chatID int64, wait time.Duration) {
	if chatID == 0 || wait <= 0 {
		return
	}
	root := c.rootClient()
	until := time.Now().Add(wait)
	root.rateMu.Lock()
	if root.chatCooldown == nil {
		root.chatCooldown = make(map[int64]time.Time)
	}
	if prev, ok := root.chatCooldown[chatID]; !ok || until.After(prev) {
		root.chatCooldown[chatID] = until
	}
	root.rateMu.Unlock()
}

// ChatCooldownRemaining returns the remaining 429 flood-wait cooldown for chatID across all scoped clients.
func (c *Client) ChatCooldownRemaining(chatID int64) time.Duration {
	if chatID == 0 {
		return 0
	}
	root := c.rootClient()
	root.rateMu.Lock()
	until := root.chatCooldown[chatID]
	root.rateMu.Unlock()
	if until.IsZero() {
		return 0
	}
	rem := time.Until(until)
	if rem <= 0 {
		return 0
	}
	return rem
}

func extractChatIDFromJSON(raw []byte) int64 {
	if len(raw) == 0 {
		return 0
	}
	var probe struct {
		ChatID int64 `json:"chat_id"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return 0
	}
	return probe.ChatID
}

// Scoped clients share the transport and draft registry. Buttons retain their originating instance.
func (c *Client) Scoped(name string) *Client {
	return &Client{parent: c, scope: name, baseURL: c.baseURL, token: c.token, httpClient: c.httpClient}
}

// ScopeMarkup prefixes non-fleet callback data with this client's instance scope.
func (c *Client) ScopeMarkup(k *InlineKeyboardMarkup) *InlineKeyboardMarkup {
	return c.scopeMarkup(k)
}

// ScopeText prepends this client's instance header to card text when scoped.
func (c *Client) ScopeText(text string) string {
	return c.scopeText(text)
}

func (c *Client) scopeMarkup(k *InlineKeyboardMarkup) *InlineKeyboardMarkup {
	if c.scope == "" || k == nil {
		return k
	}
	out := &InlineKeyboardMarkup{}
	for _, row := range k.InlineKeyboard {
		buttons := append([]InlineKeyboardButton(nil), row...)
		for i := range buttons {
			s := buttons[i].CallbackData
			if s != "" && !strings.HasPrefix(s, "fleet:") && !strings.HasPrefix(s, "i:") {
				buttons[i].CallbackData = "i:" + c.scope + ":" + s
			}
		}
		out.InlineKeyboard = append(out.InlineKeyboard, buttons)
	}
	return out
}
func (c *Client) scopeText(text string) string {
	if c.scope == "" || text == "" {
		return text
	}
	prefix := "<b>实例 · " + Escape(c.scope) + "</b>\n"
	if strings.HasPrefix(text, prefix) {
		return text
	}
	return prefix + text
}

func (c *Client) isDraftUnsupported() bool {
	if c.parent != nil {
		return c.parent.isDraftUnsupported()
	}
	return c.draftUnsupported.Load()
}

func (c *Client) markDraftUnsupported() {
	if c.parent != nil {
		c.parent.markDraftUnsupported()
		return
	}
	c.draftUnsupported.Store(true)
}

// NextDraftID generates a strictly non-zero positive draft identifier.
func (c *Client) NextDraftID() int64 {
	if c.parent != nil {
		return c.parent.NextDraftID()
	}
	return c.nextDraftSeq.Add(1)
}

// RegisterDraftCancel tracks an active streaming task so stopped_message_generation can abort it.
func (c *Client) RegisterDraftCancel(chatID, draftID int64, cancel context.CancelFunc) {
	if c.parent != nil {
		c.parent.RegisterDraftCancel(chatID, draftID, cancel)
		return
	}
	if cancel == nil || draftID == 0 {
		return
	}
	key := fmt.Sprintf("%d:%d", chatID, draftID)
	c.draftMu.Lock()
	c.activeDrafts[key] = cancel
	c.draftMu.Unlock()
}

// UnregisterDraftCancel removes a finished streaming cancel callback.
func (c *Client) UnregisterDraftCancel(chatID, draftID int64) {
	if c.parent != nil {
		c.parent.UnregisterDraftCancel(chatID, draftID)
		return
	}
	key := fmt.Sprintf("%d:%d", chatID, draftID)
	c.draftMu.Lock()
	delete(c.activeDrafts, key)
	c.draftMu.Unlock()
}

// StopDraft cancels the task associated with (chatID, draftID) if still running.
func (c *Client) StopDraft(chatID, draftID int64) bool {
	if c.parent != nil {
		return c.parent.StopDraft(chatID, draftID)
	}
	key := fmt.Sprintf("%d:%d", chatID, draftID)
	c.draftMu.Lock()
	cancel, ok := c.activeDrafts[key]
	if ok {
		delete(c.activeDrafts, key)
	}
	c.draftMu.Unlock()
	if ok && cancel != nil {
		cancel()
		return true
	}
	return false
}

// HTTP transport and URL parsing errors can include the credential-bearing URL.
func telegramRequestError(ctx context.Context, method string, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) && urlErr.Timeout() {
		return fmt.Errorf("Telegram %s: request timed out", method)
	}
	return fmt.Errorf("Telegram %s: request failed", method)
}

func (c *Client) sleep(ctx context.Context, d time.Duration) error {
	root := c.rootClient()
	if root.sleepFn != nil {
		return root.sleepFn(ctx, d)
	}
	timer := time.NewTimer(d)
	select {
	case <-ctx.Done():
		timer.Stop()
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func (c *Client) doJSON(ctx context.Context, method string, payload any, out any) error {
	var raw []byte
	if payload != nil {
		var err error
		raw, err = json.Marshal(payload)
		if err != nil {
			return err
		}
	}

	endpoint := fmt.Sprintf("%s/bot%s/%s", c.baseURL, c.token, method)
	chatID := extractChatIDFromJSON(raw)
	if isNo429Retry(ctx) && chatID != 0 {
		if rem := c.ChatCooldownRemaining(chatID); rem > 0 {
			return &APIError{
				Method:      method,
				Code:        429,
				Description: "local chat 429 cooldown active",
				RetryAfter:  max(1, int(math.Ceil(rem.Seconds()))),
			}
		}
	}
	for attempt := 0; attempt < 3; attempt++ {
		var body io.Reader
		if raw != nil {
			body = bytes.NewReader(raw)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, body)
		if err != nil {
			return telegramRequestError(ctx, method, err)
		}
		req.Header.Set("Content-Type", "application/json")

		resp, err := c.httpClient.Do(req)
		if err != nil {
			return telegramRequestError(ctx, method, err)
		}
		respBytes, readErr := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		resp.Body.Close()
		if readErr != nil {
			return readErr
		}

		var envelope apiResponse
		if err := json.Unmarshal(respBytes, &envelope); err != nil {
			return fmt.Errorf("%s: invalid json (%d): %w", method, resp.StatusCode, err)
		}
		if envelope.OK {
			if out != nil && len(envelope.Result) > 0 {
				if err := json.Unmarshal(envelope.Result, out); err != nil {
					return fmt.Errorf("%s: decode result: %w", method, err)
				}
			}
			return nil
		}

		retryAfter := 0
		if envelope.Parameters != nil {
			retryAfter = envelope.Parameters.RetryAfter
		}
		if envelope.ErrorCode == 429 && retryAfter > 0 {
			c.recordChatCooldown(chatID, time.Duration(retryAfter)*time.Second)
			// Only sleep-and-retry short transient flood-waits (<= 15s).
			// For longer bans (e.g. multi-minute or 24h chat quotas), sleeping 15s and retrying
			// is guaranteed to fail, blocks UX for 30s, and aggravates Telegram rate limits.
			if !isNo429Retry(ctx) && attempt < 2 && retryAfter <= 15 {
				waitDur := time.Duration(retryAfter) * time.Second
				// If sleeping would outlive ctx's deadline, surface the real 429 APIError
				// immediately instead of burning the deadline into an opaque context.DeadlineExceeded.
				if deadline, hasDeadline := ctx.Deadline(); !hasDeadline || time.Until(deadline) > waitDur+time.Second {
					if err := c.sleep(ctx, waitDur); err != nil {
						return err
					}
					continue
				}
			}
		}

		return &APIError{
			Method:      method,
			Code:        envelope.ErrorCode,
			Description: envelope.Description,
			RetryAfter:  retryAfter,
		}
	}
	return fmt.Errorf("%s: exhausted retries", method)
}

// GetUpdates polls Telegram using long polling.
func (c *Client) GetUpdates(ctx context.Context, offset int64, timeoutSec int) ([]Update, error) {
	req := struct {
		Offset         int64    `json:"offset,omitempty"`
		Timeout        int      `json:"timeout"`
		AllowedUpdates []string `json:"allowed_updates"`
	}{
		Offset:         offset,
		Timeout:        timeoutSec,
		AllowedUpdates: DefaultAllowedUpdates,
	}
	var updates []Update
	if err := c.doJSON(ctx, "getUpdates", req, &updates); err != nil {
		return nil, err
	}
	return updates, nil
}

// SetWebhook registers an HTTPS webhook receiver with Telegram.
func (c *Client) SetWebhook(ctx context.Context, req SetWebhookReq) error {
	if len(req.AllowedUpdates) == 0 {
		req.AllowedUpdates = DefaultAllowedUpdates
	}
	return c.doJSON(ctx, "setWebhook", req, nil)
}

// DeleteWebhook clears any active Telegram webhook so getUpdates polling can run.
func (c *Client) DeleteWebhook(ctx context.Context, dropPending bool) error {
	req := struct {
		DropPendingUpdates bool `json:"drop_pending_updates,omitempty"`
	}{DropPendingUpdates: dropPending}
	return c.doJSON(ctx, "deleteWebhook", req, nil)
}

// GetWebhookInfo retrieves current webhook configuration and error status from Telegram.
func (c *Client) GetWebhookInfo(ctx context.Context) (*WebhookInfo, error) {
	var info WebhookInfo
	if err := c.doJSON(ctx, "getWebhookInfo", nil, &info); err != nil {
		return nil, err
	}
	return &info, nil
}

// SetMyCommands configures Telegram's slash command menu.
func (c *Client) SetMyCommands(ctx context.Context, cmds []BotCommand) error {
	req := struct {
		Commands []BotCommand `json:"commands"`
	}{Commands: cmds}
	return c.doJSON(ctx, "setMyCommands", req, nil)
}

// SetCommandsMenu puts the registered commands behind the private-chat Menu button.
func (c *Client) SetCommandsMenu(ctx context.Context) error {
	return c.doJSON(ctx, "setChatMenuButton", map[string]any{"menu_button": map[string]string{"type": "commands"}}, nil)
}

// SendPersistentKeyboard sends native text buttons in the chat input area.
func (c *Client) SendPersistentKeyboard(ctx context.Context, chatID, threadID int64, text string, rows [][]string) error {
	type button struct {
		Text string `json:"text"`
	}
	keyboard := make([][]button, len(rows))
	for i, row := range rows {
		for _, label := range row {
			keyboard[i] = append(keyboard[i], button{label})
		}
	}
	payload := map[string]any{"chat_id": chatID, "text": text, "reply_markup": map[string]any{"keyboard": keyboard, "is_persistent": true, "resize_keyboard": true}}
	if threadID != 0 {
		payload["message_thread_id"] = threadID
	}
	return c.doJSON(ctx, "sendMessage", payload, nil)
}

// AnswerCallbackQuery acknowledges an inline button press with optional toast text.
func (c *Client) AnswerCallbackQuery(ctx context.Context, callbackID, text string, showAlert bool) error {
	req := struct {
		CallbackQueryID string `json:"callback_query_id"`
		Text            string `json:"text,omitempty"`
		ShowAlert       bool   `json:"show_alert,omitempty"`
	}{
		CallbackQueryID: callbackID,
		Text:            text,
		ShowAlert:       showAlert,
	}
	return c.doJSON(ctx, "answerCallbackQuery", req, nil)
}

// SetReaction sets a lightweight emoji reaction on a message (best-effort).
func (c *Client) SetReaction(ctx context.Context, chatID int64, messageID int, emoji string) {
	if chatID == 0 || messageID == 0 || emoji == "" {
		return
	}
	req := struct {
		ChatID   int64               `json:"chat_id"`
		MsgID    int                 `json:"message_id"`
		Reaction []ReactionTypeEmoji `json:"reaction"`
	}{
		ChatID:   chatID,
		MsgID:    messageID,
		Reaction: []ReactionTypeEmoji{{Type: "emoji", Emoji: emoji}},
	}
	_ = c.doJSON(WithNo429Retry(ctx), "setMessageReaction", req, nil)
}

// SendMessage sends an HTML message, downgrading unsupported button fields if needed.
func (c *Client) SendMessage(ctx context.Context, req SendMessageReq) (*Message, error) {
	req.Text = c.scopeText(req.Text)
	req.ReplyMarkup = c.scopeMarkup(req.ReplyMarkup)
	if req.ParseMode == "" {
		req.ParseMode = "HTML"
	}
	if req.LinkPreviewOptions == nil {
		req.LinkPreviewOptions = &LinkPreviewOptions{IsDisabled: true}
	}
	var msg Message
	err := c.doJSON(ctx, "sendMessage", req, &msg)
	if err == nil {
		return &msg, nil
	}
	if downgraded, ok := maybeDowngradeMarkup(req.ReplyMarkup, err); ok {
		req.ReplyMarkup = downgraded
		if err2 := c.doJSON(ctx, "sendMessage", req, &msg); err2 == nil {
			return &msg, nil
		}
	}
	return nil, err
}

// EditMessageText edits an HTML message in place, treating "not modified" as success
// and downgrading unsupported button fields if needed.
func (c *Client) EditMessageText(ctx context.Context, req EditMessageTextReq) error {
	req.Text = c.scopeText(req.Text)
	req.ReplyMarkup = c.scopeMarkup(req.ReplyMarkup)
	if req.ParseMode == "" {
		req.ParseMode = "HTML"
	}
	if req.LinkPreviewOptions == nil {
		req.LinkPreviewOptions = &LinkPreviewOptions{IsDisabled: true}
	}
	err := c.doJSON(ctx, "editMessageText", req, nil)
	if err == nil {
		return nil
	}
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		low := strings.ToLower(apiErr.Description)
		if strings.Contains(low, "message is not modified") {
			return nil
		}
		if downgraded, ok := maybeDowngradeMarkup(req.ReplyMarkup, err); ok {
			req.ReplyMarkup = downgraded
			err2 := c.doJSON(ctx, "editMessageText", req, nil)
			if err2 == nil {
				return nil
			}
			var apiErr2 *APIError
			if errors.As(err2, &apiErr2) && strings.Contains(strings.ToLower(apiErr2.Description), "message is not modified") {
				return nil
			}
			return err2
		}
	}
	return err
}

// SendMessageDraft pushes an ephemeral live-streaming bubble in private chats.
func (c *Client) SendMessageDraft(ctx context.Context, req SendMessageDraftReq) error {
	req.Text = c.scopeText(req.Text)
	if req.ParseMode == "" && req.Text != "" {
		req.ParseMode = "HTML"
	}
	err := c.doJSON(ctx, "sendMessageDraft", req, nil)
	if err == nil {
		return nil
	}
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		low := strings.ToLower(apiErr.Description)
		if apiErr.Code == 404 || strings.Contains(low, "method not found") || strings.Contains(low, "unknown method") {
			c.markDraftUnsupported()
		}
	}
	return err
}

func maybeDowngradeMarkup(kb *InlineKeyboardMarkup, err error) (*InlineKeyboardMarkup, bool) {
	if kb == nil {
		return nil, false
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Code != 400 {
		return nil, false
	}
	low := strings.ToLower(apiErr.Description)
	stripStyle := strings.Contains(low, "style")
	stripCopy := strings.Contains(low, "copy_text")
	if !stripStyle && !stripCopy {
		return nil, false
	}
	return StripButtonFields(kb, stripStyle, stripCopy), true
}

// StreamUpdater delivers live updates via Bot API `sendMessageDraft` (private chats)
// and automatically falls back to throttled `editMessageText` if unavailable.
type StreamUpdater struct {
	client         *Client
	chatID         int64
	threadID       int64
	draftID        int64
	useDraft       bool
	msgID          int
	editCount      int
	lastSent       time.Time
	lastText       string
	lastKBSig      string
	mu             sync.Mutex
	finalized      bool
	cancelling     bool
	pushing        bool
	pushDone       chan struct{}
	pendingText    string
	pendingKB      *InlineKeyboardMarkup
	hasPending     bool
	flushTimer     *time.Timer
	minGapEdit     time.Duration
	minGapDraft    time.Duration
	cancelMu       sync.Mutex
	inFlightCancel context.CancelFunc
}

func markupSignature(kb *InlineKeyboardMarkup) string {
	if kb == nil {
		return ""
	}
	b, err := json.Marshal(kb)
	if err != nil {
		return ""
	}
	return string(b)
}

func (s *StreamUpdater) setInFlightCancel(cancel context.CancelFunc) {
	s.cancelMu.Lock()
	s.inFlightCancel = cancel
	s.cancelMu.Unlock()
}

func (s *StreamUpdater) cancelInFlight() {
	s.cancelMu.Lock()
	cancel := s.inFlightCancel
	s.inFlightCancel = nil
	s.cancelMu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// NewStreamUpdater initializes a streaming updater.
func NewStreamUpdater(client *Client, chatID, threadID int64, isPrivate bool) *StreamUpdater {
	useDraft := isPrivate && !client.isDraftUnsupported()
	return &StreamUpdater{
		client:   client,
		chatID:   chatID,
		threadID: threadID,
		draftID:  client.NextDraftID(),
		useDraft: useDraft,
	}
}

// DraftID returns the assigned draft_id (non-zero).
func (s *StreamUpdater) DraftID() int64 {
	return s.draftID
}

// MessageID returns the editable Telegram message_id backing this stream, or 0 if draft-only / unsent.
func (s *StreamUpdater) MessageID() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.msgID
}

// SetMinGapForTest overrides edit/draft throttling gaps for deterministic fast tests.
func (s *StreamUpdater) SetMinGapForTest(d time.Duration) {
	s.mu.Lock()
	s.minGapEdit = d
	s.minGapDraft = d
	s.mu.Unlock()
}

func (s *StreamUpdater) minGapLocked() time.Duration {
	if s.useDraft {
		if s.minGapDraft > 0 {
			return s.minGapDraft
		}
		return 350 * time.Millisecond
	}
	if s.minGapEdit > 0 {
		return s.minGapEdit
	}
	// Progressive edit backoff prevents multi-hour tasks from exhausting Telegram's
	// 24-hour per-chat edit quota (which causes multi-hour 429 bans).
	switch {
	case s.editCount == 0:
		return 1200 * time.Millisecond
	case s.editCount < 10:
		return 3 * time.Second
	case s.editCount < 30:
		return 10 * time.Second
	case s.editCount < 60:
		return 30 * time.Second
	default:
		return 60 * time.Second
	}
}

// MarkCancelling transitions the live task card into a frozen cancelling state so late progress ticks
// cannot overwrite the notice or restore the cancel button before Finalize runs.
func (s *StreamUpdater) MarkCancelling(ctx context.Context, htmlText string) bool {
	s.cancelInFlight()
	s.mu.Lock()
	if s.finalized || s.cancelling {
		s.mu.Unlock()
		return false
	}
	s.cancelling = true
	s.hasPending = false
	s.pendingText, s.pendingKB = "", nil
	if s.flushTimer != nil {
		s.flushTimer.Stop()
		s.flushTimer = nil
	}
	waitPush := s.pushDone
	s.mu.Unlock()

	if waitPush != nil {
		select {
		case <-waitPush:
		case <-ctx.Done():
		}
	}

	s.mu.Lock()
	if s.finalized {
		s.mu.Unlock()
		return true
	}
	msgID := s.msgID
	var cancelDone chan struct{}
	if msgID != 0 {
		cancelDone = make(chan struct{})
		s.pushDone = cancelDone
	}
	s.mu.Unlock()

	if msgID != 0 {
		reqCtx, cancel := context.WithTimeout(WithNo429Retry(ctx), 5*time.Second)
		s.setInFlightCancel(cancel)
		_ = s.client.EditMessageText(reqCtx, EditMessageTextReq{
			ChatID:    s.chatID,
			MessageID: msgID,
			Text:      htmlText,
		})
		s.setInFlightCancel(nil)
		cancel()
		s.mu.Lock()
		if s.pushDone == cancelDone {
			s.pushDone = nil
		}
		s.mu.Unlock()
		close(cancelDone)
	}
	return true
}

// Start sends the initial streaming indicator ("Thinking..." draft or initial card).
// When an inline keyboard is supplied (e.g. task card with Cancel button), it opens an editable message card
// so the buttons stay visible throughout streaming.
func (s *StreamUpdater) Start(ctx context.Context, initialHTML string, kb *InlineKeyboardMarkup) error {
	s.mu.Lock()
	if kb != nil {
		s.useDraft = false
	}
	useDraft := s.useDraft
	s.mu.Unlock()

	if useDraft {
		err := s.client.SendMessageDraft(ctx, SendMessageDraftReq{
			ChatID:          s.chatID,
			MessageThreadID: s.threadID,
			DraftID:         s.draftID,
			Text:            initialHTML,
			ParseMode:       "HTML",
			CanStop:         true,
			KeepOnStop:      true,
		})
		if err == nil {
			s.mu.Lock()
			s.lastSent = time.Now()
			s.mu.Unlock()
			return nil
		}
		// Seamless fallback to editable card.
		s.mu.Lock()
		s.useDraft = false
		s.mu.Unlock()
	}

	sendText := initialHTML
	if strings.TrimSpace(sendText) == "" {
		sendText = "⏳ <i>思考中...</i>"
	}
	msg, err := s.client.SendMessage(ctx, SendMessageReq{
		ChatID:          s.chatID,
		MessageThreadID: s.threadID,
		Text:            sendText,
		ReplyMarkup:     kb,
	})
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.msgID = msg.MessageID
	s.lastSent = time.Now()
	s.lastText = sendText
	s.lastKBSig = markupSignature(kb)
	s.mu.Unlock()
	return nil
}

// Push throttles intermediate updates with trailing-edge coalescing so the final intermediate frame is never dropped.
func (s *StreamUpdater) Push(ctx context.Context, htmlText string, kb *InlineKeyboardMarkup) {
	kbSig := markupSignature(kb)

	s.mu.Lock()
	if s.finalized || s.cancelling {
		s.mu.Unlock()
		return
	}
	if !s.hasPending && s.msgID != 0 && htmlText == s.lastText && kbSig == s.lastKBSig {
		s.mu.Unlock()
		return
	}
	if s.pushing {
		s.pendingText = htmlText
		s.pendingKB = kb
		s.hasPending = true
		s.mu.Unlock()
		return
	}

	rem := s.minGapLocked() - time.Since(s.lastSent)
	if cd := s.client.ChatCooldownRemaining(s.chatID); cd > 0 {
		if cdWait := cd + 500*time.Millisecond; cdWait > rem {
			rem = cdWait
		}
	}
	if rem > 0 {
		s.pendingText = htmlText
		s.pendingKB = kb
		s.hasPending = true
		if s.flushTimer == nil {
			flushCtx := ctx
			s.flushTimer = time.AfterFunc(rem, func() {
				s.flushPending(flushCtx)
			})
		}
		s.mu.Unlock()
		return
	}

	s.hasPending = false
	s.pendingText, s.pendingKB = "", nil
	if s.flushTimer != nil {
		s.flushTimer.Stop()
		s.flushTimer = nil
	}
	useDraft, msgID := s.useDraft, s.msgID
	pushDone := make(chan struct{})
	s.pushing = true
	s.pushDone = pushDone
	s.mu.Unlock()

	s.sendFrameUnlocked(ctx, useDraft, msgID, htmlText, kb, kbSig, pushDone)
}

func (s *StreamUpdater) flushPending(parentCtx context.Context) {
	s.mu.Lock()
	s.flushTimer = nil
	if s.finalized || s.cancelling || !s.hasPending || parentCtx.Err() != nil {
		s.hasPending = false
		s.pendingText, s.pendingKB = "", nil
		s.mu.Unlock()
		return
	}
	if s.pushing {
		s.mu.Unlock()
		return
	}
	if cd := s.client.ChatCooldownRemaining(s.chatID); cd > 0 {
		s.flushTimer = time.AfterFunc(cd+500*time.Millisecond, func() {
			s.flushPending(parentCtx)
		})
		s.mu.Unlock()
		return
	}
	text, kb := s.pendingText, s.pendingKB
	s.pendingText, s.pendingKB = "", nil
	s.hasPending = false
	kbSig := markupSignature(kb)
	if s.msgID != 0 && text == s.lastText && kbSig == s.lastKBSig {
		s.mu.Unlock()
		return
	}
	useDraft, msgID := s.useDraft, s.msgID
	pushDone := make(chan struct{})
	s.pushing = true
	s.pushDone = pushDone
	s.mu.Unlock()

	s.sendFrameUnlocked(parentCtx, useDraft, msgID, text, kb, kbSig, pushDone)
}

// sendFrameUnlocked performs the network I/O completely outside s.mu and reconciles state afterward.
func (s *StreamUpdater) sendFrameUnlocked(
	parentCtx context.Context,
	useDraft bool,
	msgID int,
	htmlText string,
	kb *InlineKeyboardMarkup,
	kbSig string,
	pushDone chan struct{},
) {
	reqCtx, cancel := context.WithTimeout(WithNo429Retry(parentCtx), 8*time.Second)
	s.setInFlightCancel(cancel)
	defer func() {
		s.setInFlightCancel(nil)
		cancel()
	}()

	var (
		nextUseDraft = useDraft
		nextMsgID    = msgID
		didEdit      bool
		sentOK       bool
	)

	if nextUseDraft {
		err := s.client.SendMessageDraft(reqCtx, SendMessageDraftReq{
			ChatID:          s.chatID,
			MessageThreadID: s.threadID,
			DraftID:         s.draftID,
			Text:            htmlText,
			ParseMode:       "HTML",
			CanStop:         true,
			KeepOnStop:      true,
		})
		if err == nil {
			sentOK = true
		} else {
			nextUseDraft = false
		}
	}

	if !sentOK {
		if nextMsgID == 0 {
			msg, err := s.client.SendMessage(reqCtx, SendMessageReq{
				ChatID:          s.chatID,
				MessageThreadID: s.threadID,
				Text:            htmlText,
				ReplyMarkup:     kb,
			})
			if err == nil && msg != nil {
				nextMsgID = msg.MessageID
				sentOK = true
			}
		} else {
			err := s.client.EditMessageText(reqCtx, EditMessageTextReq{
				ChatID:      s.chatID,
				MessageID:   nextMsgID,
				Text:        htmlText,
				ReplyMarkup: kb,
			})
			didEdit = true
			if err == nil {
				sentOK = true
			} else if messageEditNeedsReplacement(err) {
				// Telegram can delete or expire the live message while a long task
				// is running. Recover the stream by creating a fresh message.
				msg, sendErr := s.client.SendMessage(reqCtx, SendMessageReq{
					ChatID: s.chatID, MessageThreadID: s.threadID,
					Text: htmlText, ReplyMarkup: kb,
				})
				if sendErr == nil && msg != nil {
					nextMsgID = msg.MessageID
					sentOK = true
					didEdit = false
				}
			}
		}
	}

	s.mu.Lock()
	s.lastSent = time.Now()
	if !nextUseDraft {
		s.useDraft = false
	}
	if nextMsgID != 0 && (s.msgID == 0 || !didEdit) {
		s.msgID = nextMsgID
	}
	if didEdit {
		s.editCount++
	}
	if sentOK {
		s.lastText = htmlText
		s.lastKBSig = kbSig
	}
	s.pushing = false
	if s.pushDone == pushDone {
		s.pushDone = nil
	}
	if !s.finalized && !s.cancelling && s.hasPending && s.flushTimer == nil && parentCtx.Err() == nil {
		rem := s.minGapLocked()
		if cd := s.client.ChatCooldownRemaining(s.chatID); cd > 0 {
			if cdWait := cd + 500*time.Millisecond; cdWait > rem {
				rem = cdWait
			}
		}
		if rem < 0 {
			rem = 0
		}
		flushCtx := parentCtx
		s.flushTimer = time.AfterFunc(rem, func() {
			s.flushPending(flushCtx)
		})
	}
	s.mu.Unlock()
	close(pushDone)
}

// Finalize persists the final result message in place with inline keyboard controls.
func (s *StreamUpdater) Finalize(ctx context.Context, htmlText string, kb *InlineKeyboardMarkup) error {
	return s.FinalizeAtBottom(ctx, htmlText, kb, false)
}

// FinalizeAtBottom persists the final result message. When relocate is true and an older message
// already exists (e.g. buried above newer cards), it posts a fresh result card at the bottom first
// and best-effort deletes the buried running card; if sending fails, it falls back to editing in place.
func (s *StreamUpdater) FinalizeAtBottom(ctx context.Context, htmlText string, kb *InlineKeyboardMarkup, relocate bool) error {
	s.cancelInFlight()
	s.mu.Lock()
	s.finalized = true
	s.hasPending = false
	s.pendingText, s.pendingKB = "", nil
	if s.flushTimer != nil {
		s.flushTimer.Stop()
		s.flushTimer = nil
	}
	waitPush := s.pushDone
	s.mu.Unlock()

	if waitPush != nil {
		select {
		case <-waitPush:
		case <-ctx.Done():
		}
	}

	s.mu.Lock()
	msgID := s.msgID
	s.mu.Unlock()

	if msgID == 0 {
		msg, err := s.client.SendMessage(ctx, SendMessageReq{
			ChatID:          s.chatID,
			MessageThreadID: s.threadID,
			Text:            htmlText,
			ReplyMarkup:     kb,
		})
		if err == nil && msg != nil {
			s.mu.Lock()
			s.msgID = msg.MessageID
			s.mu.Unlock()
		}
		return err
	}

	if relocate {
		msg, err := s.client.SendMessage(ctx, SendMessageReq{
			ChatID:          s.chatID,
			MessageThreadID: s.threadID,
			Text:            htmlText,
			ReplyMarkup:     kb,
		})
		if err == nil && msg != nil {
			s.mu.Lock()
			oldID := s.msgID
			s.msgID = msg.MessageID
			s.mu.Unlock()
			if oldID != 0 && oldID != msg.MessageID {
				_ = s.client.DeleteMessage(ctx, s.chatID, oldID)
			}
			return nil
		}
	}

	return s.client.EditMessageText(ctx, EditMessageTextReq{
		ChatID:      s.chatID,
		MessageID:   msgID,
		Text:        htmlText,
		ReplyMarkup: kb,
	})
}

// AskForReply opens Telegram's reply composer for the administrator who requested a field.
func (c *Client) AskForReply(ctx context.Context, chatID, threadID, userID int64, prompt string) (*Message, error) {
	if chatID != userID {
		prompt = fmt.Sprintf("<a href=\"tg://user?id=%d\">设置发起人</a>，请回复此消息。\n", userID) + prompt
	}
	payload := struct {
		SendMessageReq
		ReplyMarkup struct {
			ForceReply bool `json:"force_reply"`
			Selective  bool `json:"selective,omitempty"`
		} `json:"reply_markup"`
	}{SendMessageReq: SendMessageReq{ChatID: chatID, MessageThreadID: threadID, Text: c.scopeText(prompt), ParseMode: "HTML"}}
	payload.ReplyMarkup.ForceReply = true
	payload.ReplyMarkup.Selective = chatID != userID
	var msg Message
	if err := c.doJSON(ctx, "sendMessage", payload, &msg); err != nil {
		return nil, err
	}
	if msg.MessageID <= 0 {
		return nil, fmt.Errorf("sendMessage: 无法定位输入提示")
	}
	return &msg, nil
}

// DeleteMessage removes a message (best-effort, e.g. deleting a pasted secret token in private chat).
func (c *Client) DeleteMessage(ctx context.Context, chatID int64, messageID int) error {
	if chatID == 0 || messageID <= 0 {
		return nil
	}
	return c.doJSON(ctx, "deleteMessage", map[string]any{
		"chat_id":    chatID,
		"message_id": messageID,
	}, nil)
}
