package colab

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
)

// modelHTTPFailure turns an API or gateway failure into a short, safe diagnostic.
func modelHTTPFailure(resp *http.Response, body []byte, apiKey string) string {
	status := fmt.Sprintf("HTTP %d", resp.StatusCode)
	var payload struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	_ = json.Unmarshal(body, &payload)
	detail := strings.TrimSpace(payload.Error.Message)
	switch {
	case resp.StatusCode == http.StatusForbidden && strings.EqualFold(resp.Header.Get("Server"), "cloudflare") && (bytes.Contains(body, []byte("error code: 1010")) || bytes.Contains(body, []byte(">1010<"))):
		detail = "Cloudflare 1010 拦截了此客户端，请查看域名的安全事件"
	case resp.StatusCode == http.StatusUnauthorized:
		detail = "鉴权失败，请核对当前实例的 API Key"
	case detail != "": // Keep the model server's explanation of invalid inputs.
	case resp.StatusCode == http.StatusForbidden:
		detail = "入口拒绝访问"
	case resp.StatusCode == http.StatusNotFound:
		detail = "请求路径不存在"
	case resp.StatusCode == http.StatusBadGateway:
		detail = "网关无法连接上游服务"
	default:
		detail = http.StatusText(resp.StatusCode)
	}
	if apiKey != "" {
		detail = strings.ReplaceAll(detail, apiKey, "<redacted>")
	}
	detail = strings.Join(strings.Fields(RedactSecrets(detail)), " ")
	if rs := []rune(detail); len(rs) > 160 {
		detail = string(rs[:159]) + "…"
	}
	return strings.TrimSpace(status + " " + detail)
}
