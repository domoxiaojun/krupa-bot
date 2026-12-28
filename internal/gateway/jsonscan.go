package gateway

import (
	"bytes"
	"encoding/json"
	"strings"
)

type scannedChatMeta struct {
	model              string
	stream             bool
	hasStreamOptions   bool
	includeUsageTrue   bool
	streamOptionsCount int
	streamOptionsStart int // byte start of "stream_options" value in buf, or -1
	streamOptionsEnd   int // byte end (exclusive) of "stream_options" value in buf, or -1
	fieldCount         int
	closingBraceIdx    int // index of top-level closing '}' in buf, or -1 if invalid
}

// scanTopLevelJSONMeta scans a top-level JSON object in-place without allocating
// a map[string]json.RawMessage or copying large nested arrays like messages/tools.
// It extracts "model", "stream", and "stream_options" (including whether
// "include_usage": true is set), plus the index of the matching top-level
// closing '}' for zero-copy in-place patching.
func scanTopLevelJSONMeta(buf []byte) (scannedChatMeta, bool) {
	res := scannedChatMeta{
		closingBraceIdx:    -1,
		streamOptionsStart: -1,
		streamOptionsEnd:   -1,
	}
	n := len(buf)
	i := skipJSONWS(buf, 0)
	if i >= n || buf[i] != '{' {
		return res, false
	}
	i++
	i = skipJSONWS(buf, i)
	if i < n && buf[i] == '}' {
		tail := skipJSONWS(buf, i+1)
		if tail != n {
			return res, false
		}
		res.closingBraceIdx = i
		return res, true
	}

	for i < n {
		if buf[i] != '"' {
			return res, false
		}
		keyStart := i
		keyEnd, hasEsc, ok := scanJSONStringEnd(buf, i)
		if !ok {
			return res, false
		}
		rawKey := buf[keyStart+1 : keyEnd]
		i = skipJSONWS(buf, keyEnd+1)
		if i >= n || buf[i] != ':' {
			return res, false
		}
		i = skipJSONWS(buf, i+1)
		if i >= n {
			return res, false
		}

		// Determine if this top-level key is one of the 3 keys we care about.
		var keyKind uint8
		const (
			keyOther         uint8 = 0
			keyModel         uint8 = 1
			keyStream        uint8 = 2
			keyStreamOptions uint8 = 3
		)
		if !hasEsc {
			switch len(rawKey) {
			case 5:
				if string(rawKey) == "model" {
					keyKind = keyModel
				}
			case 6:
				if string(rawKey) == "stream" {
					keyKind = keyStream
				}
			case 14:
				if string(rawKey) == "stream_options" {
					keyKind = keyStreamOptions
				}
			}
		} else {
			var decodedKey string
			if json.Unmarshal(buf[keyStart:keyEnd+1], &decodedKey) == nil {
				switch decodedKey {
				case "model":
					keyKind = keyModel
				case "stream":
					keyKind = keyStream
				case "stream_options":
					keyKind = keyStreamOptions
				}
			}
		}

		valStart := i
		valEnd, ok := skipJSONValue(buf, i)
		if !ok {
			return res, false
		}
		res.fieldCount++

		switch keyKind {
		case keyModel:
			if buf[valStart] == '"' && valEnd > valStart+1 {
				inner := buf[valStart+1 : valEnd-1]
				if bytes.IndexByte(inner, '\\') < 0 {
					res.model = strings.TrimSpace(string(inner))
				} else {
					var m string
					if json.Unmarshal(buf[valStart:valEnd], &m) == nil {
						res.model = strings.TrimSpace(m)
					}
				}
			}
		case keyStream:
			val := buf[valStart:valEnd]
			if bytes.Equal(val, []byte("true")) {
				res.stream = true
			} else if bytes.Equal(val, []byte("false")) {
				res.stream = false
			}
		case keyStreamOptions:
			res.hasStreamOptions = true
			res.streamOptionsCount++
			res.streamOptionsStart = valStart
			res.streamOptionsEnd = valEnd
			res.includeUsageTrue = streamOptionsHasIncludeUsageTrue(buf[valStart:valEnd])
		}

		i = skipJSONWS(buf, valEnd)
		if i >= n {
			return res, false
		}
		if buf[i] == ',' {
			i = skipJSONWS(buf, i+1)
			continue
		}
		if buf[i] == '}' {
			tail := skipJSONWS(buf, i+1)
			if tail != n {
				return res, false
			}
			res.closingBraceIdx = i
			return res, true
		}
		return res, false
	}
	return res, false
}

// scanTopLevelJSONPrefix extracts top-level "model", "stream", and "stream_options"
// from a possibly truncated prefix (e.g., first 64 KiB of a >2 MiB 1M-context payload).
// It stops gracefully if a value crosses the prefix boundary without losing fields
// already parsed at the top level.
func scanTopLevelJSONPrefix(buf []byte) scannedChatMeta {
	res := scannedChatMeta{
		closingBraceIdx:    -1,
		streamOptionsStart: -1,
		streamOptionsEnd:   -1,
	}
	n := len(buf)
	i := skipJSONWS(buf, 0)
	if i >= n || buf[i] != '{' {
		return res
	}
	i = skipJSONWS(buf, i+1)
	if i >= n || buf[i] == '}' {
		return res
	}

	for i < n {
		if buf[i] != '"' {
			return res
		}
		keyStart := i
		keyEnd, hasEsc, ok := scanJSONStringEnd(buf, i)
		if !ok {
			return res
		}
		rawKey := buf[keyStart+1 : keyEnd]
		i = skipJSONWS(buf, keyEnd+1)
		if i >= n || buf[i] != ':' {
			return res
		}
		i = skipJSONWS(buf, i+1)
		if i >= n {
			return res
		}

		var keyKind uint8
		const (
			keyOther         uint8 = 0
			keyModel         uint8 = 1
			keyStream        uint8 = 2
			keyStreamOptions uint8 = 3
		)
		if !hasEsc {
			switch len(rawKey) {
			case 5:
				if string(rawKey) == "model" {
					keyKind = keyModel
				}
			case 6:
				if string(rawKey) == "stream" {
					keyKind = keyStream
				}
			case 14:
				if string(rawKey) == "stream_options" {
					keyKind = keyStreamOptions
				}
			}
		} else {
			var decodedKey string
			if json.Unmarshal(buf[keyStart:keyEnd+1], &decodedKey) == nil {
				switch decodedKey {
				case "model":
					keyKind = keyModel
				case "stream":
					keyKind = keyStream
				case "stream_options":
					keyKind = keyStreamOptions
				}
			}
		}

		valStart := i
		valEnd, ok := skipJSONValue(buf, i)
		if !ok {
			return res
		}
		res.fieldCount++

		switch keyKind {
		case keyModel:
			if buf[valStart] == '"' && valEnd > valStart+1 {
				inner := buf[valStart+1 : valEnd-1]
				if bytes.IndexByte(inner, '\\') < 0 {
					res.model = strings.TrimSpace(string(inner))
				} else {
					var m string
					if json.Unmarshal(buf[valStart:valEnd], &m) == nil {
						res.model = strings.TrimSpace(m)
					}
				}
			}
		case keyStream:
			val := buf[valStart:valEnd]
			if bytes.Equal(val, []byte("true")) {
				res.stream = true
			} else if bytes.Equal(val, []byte("false")) {
				res.stream = false
			}
		case keyStreamOptions:
			res.hasStreamOptions = true
			res.streamOptionsCount++
			res.streamOptionsStart = valStart
			res.streamOptionsEnd = valEnd
			res.includeUsageTrue = streamOptionsHasIncludeUsageTrue(buf[valStart:valEnd])
		}

		i = skipJSONWS(buf, valEnd)
		if i >= n {
			return res
		}
		if buf[i] == ',' {
			i = skipJSONWS(buf, i+1)
			continue
		}
		if buf[i] == '}' {
			res.closingBraceIdx = i
			return res
		}
		return res
	}
	return res
}

// streamOptionsHasIncludeUsageTrue returns true iff buf is a valid JSON object
// containing a single top-level "include_usage" key whose value is literal true.
func streamOptionsHasIncludeUsageTrue(buf []byte) bool {
	n := len(buf)
	i := skipJSONWS(buf, 0)
	if i >= n || buf[i] != '{' {
		return false
	}
	i = skipJSONWS(buf, i+1)
	if i < n && buf[i] == '}' {
		return false
	}
	seen := 0
	isTrue := false
	for i < n {
		if buf[i] != '"' {
			return false
		}
		keyStart := i
		keyEnd, hasEsc, ok := scanJSONStringEnd(buf, i)
		if !ok {
			return false
		}
		i = skipJSONWS(buf, keyEnd+1)
		if i >= n || buf[i] != ':' {
			return false
		}
		i = skipJSONWS(buf, i+1)
		if i >= n {
			return false
		}
		valStart := i
		valEnd, ok := skipJSONValue(buf, i)
		if !ok {
			return false
		}
		match := false
		if !hasEsc {
			match = string(buf[keyStart+1:keyEnd]) == "include_usage"
		} else {
			var k string
			if json.Unmarshal(buf[keyStart:keyEnd+1], &k) == nil && k == "include_usage" {
				match = true
			}
		}
		if match {
			seen++
			isTrue = bytes.Equal(buf[valStart:valEnd], []byte("true"))
		}
		i = skipJSONWS(buf, valEnd)
		if i >= n {
			return false
		}
		if buf[i] == ',' {
			i = skipJSONWS(buf, i+1)
			continue
		}
		if buf[i] == '}' {
			tail := skipJSONWS(buf, i+1)
			return tail == n && seen == 1 && isTrue
		}
		return false
	}
	return false
}

func skipJSONWS(buf []byte, i int) int {
	for i < len(buf) {
		switch buf[i] {
		case ' ', '\t', '\r', '\n':
			i++
		default:
			return i
		}
	}
	return i
}

// scanJSONStringEnd starts at buf[start] == '"' and returns the index of the
// matching closing '"', whether any backslash escape was seen, and ok.
func scanJSONStringEnd(buf []byte, start int) (endIdx int, hasEscape bool, ok bool) {
	n := len(buf)
	i := start + 1
	for i < n {
		// Fast inner scan using bytes.IndexByte for '"' or '\\'?
		// Simple loop is already well-optimized and handles escapes accurately.
		c := buf[i]
		if c == '"' {
			return i, hasEscape, true
		}
		if c == '\\' {
			hasEscape = true
			i += 2
			continue
		}
		if c < 0x20 {
			return 0, false, false
		}
		i++
	}
	return 0, false, false
}

// skipJSONValue skips one JSON value starting at buf[start] and returns the index
// immediately after the value.
func skipJSONValue(buf []byte, start int) (int, bool) {
	n := len(buf)
	if start >= n {
		return 0, false
	}
	switch buf[start] {
	case '"':
		end, _, ok := scanJSONStringEnd(buf, start)
		if !ok {
			return 0, false
		}
		return end + 1, true
	case '{', '[':
		depth := 1
		i := start + 1
		for i < n && depth > 0 {
			c := buf[i]
			switch c {
			case '"':
				// Fast-skip string contents using SIMD-accelerated IndexByte when unescaped.
				i++
				for i < n {
					q := bytes.IndexByte(buf[i:], '"')
					if q < 0 {
						return 0, false
					}
					pos := i + q
					// Count consecutive backslashes immediately before '"'.
					bs := 0
					for k := pos - 1; k >= i && buf[k] == '\\'; k-- {
						bs++
					}
					i = pos + 1
					if bs%2 == 0 {
						break
					}
				}
			case '{', '[':
				depth++
				i++
			case '}', ']':
				depth--
				i++
			default:
				i++
			}
		}
		if depth != 0 {
			return 0, false
		}
		return i, true
	case 't':
		if start+4 <= n && bytes.Equal(buf[start:start+4], []byte("true")) {
			return start + 4, true
		}
		return 0, false
	case 'f':
		if start+5 <= n && bytes.Equal(buf[start:start+5], []byte("false")) {
			return start + 5, true
		}
		return 0, false
	case 'n':
		if start+4 <= n && bytes.Equal(buf[start:start+4], []byte("null")) {
			return start + 4, true
		}
		return 0, false
	default:
		// JSON number: [-0-9...eE+.]
		if buf[start] != '-' && (buf[start] < '0' || buf[start] > '9') {
			return 0, false
		}
		i := start + 1
		for i < n {
			c := buf[i]
			if (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-' {
				i++
				continue
			}
			break
		}
		return i, true
	}
}
