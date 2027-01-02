package gateway

import (
	"bytes"
	"io"
	"net/http"
	"os"
	"syscall"
)

// A model after a multi-MiB messages array is just as authoritative as one at
// byte zero. Spool once, unlink immediately, scan file-backed pages in place,
// then replay via independent section readers. No full heap copy or guessing
// from a truncated prefix. Same hard limit as the Colab HTTP gateway.
func inspectSpilledJSON(r *http.Request, prefix []byte, meta *inspectedReq) (*inspectedReq, io.ReadCloser) {
	const maxSize = 512 << 20
	defer r.Body.Close()
	fail := func(status int, msg string) (*inspectedReq, io.ReadCloser) {
		meta.errStatus = status
		meta.errMsg = msg
		return meta, http.NoBody
	}
	if r.ContentLength > maxSize {
		return fail(413, "JSON request exceeds 512 MiB")
	}
	f, err := os.CreateTemp("", "g4-request-*")
	if err != nil {
		return fail(503, "request spool unavailable")
	}
	if os.Remove(f.Name()) != nil {
		f.Close()
		return fail(503, "request spool unavailable")
	}
	defer func() {
		if meta.file == nil {
			f.Close()
		}
	}()
	n, err := io.Copy(f, io.LimitReader(io.MultiReader(bytes.NewReader(prefix), r.Body), maxSize+1))
	if err != nil {
		if os.IsTimeout(err) {
			return fail(408, "request body timeout")
		}
		return fail(400, "failed reading request body")
	}
	if n > maxSize {
		return fail(413, "JSON request exceeds 512 MiB")
	}
	if n == 0 {
		return fail(400, "empty JSON body")
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(n), syscall.PROT_READ, syscall.MAP_PRIVATE)
	if err != nil {
		return fail(503, "request mapping unavailable")
	}
	defer syscall.Munmap(data)
	m, ok := scanTopLevelJSONMeta(data)
	if !ok || m.modelCount > 1 || m.invalidModel {
		return fail(400, "invalid JSON or ambiguous model")
	}
	meta.model, meta.cacheKey, meta.stream = m.model, m.cacheKey, m.stream
	meta.includeUsageOK = m.includeUsageTrue && m.streamOptionsCount == 1
	meta.file, meta.fixedSize = f, n
	return meta, &spoolFileReadCloser{r: io.NewSectionReader(f, 0, n), f: f}
}
