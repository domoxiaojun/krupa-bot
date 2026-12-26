package colab

import (
	"net/http/httptest"
	"strings"
	"testing"
)

func TestEndpointFailureDiagnostics(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, body, hint string
		status           int
	}{
		{"missing key", `{"error":{"type":"authentication_error"}}`, "API Key", 401},
		{"edge denial", "error code: 1010", "Cloudflare 1010", 403},
		{"invalid model", `{"error":{"message":"unknown model invalid-alias"}}`, "unknown model invalid-alias", 400},
		{"echoed secret", `{"error":{"message":"bad input fixture-key"}}`, "<redacted>", 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRecorder()
			r.Header().Set("Server", "cloudflare")
			r.WriteHeader(tc.status)
			resp := r.Result()
			defer resp.Body.Close()
			msg := modelHTTPFailure(resp, []byte(tc.body), "fixture-key")
			if !strings.Contains(msg, tc.hint) || strings.Contains(msg, "fixture-key") {
				t.Fatalf("unexpected diagnosis: %s", msg)
			}
		})
	}
}
