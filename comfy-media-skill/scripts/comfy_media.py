#!/usr/bin/env python3
"""Universal zero-dependency ComfyUI media client: CLI + MCP stdio server.

Talks to the unified G4 gateway (`rag_gateway.py`) over your shared CF or SSH tunnel domain:
  - GET  /v1/models & /v1/models/{id}  (Live enriched Basalt LLM, RAG & ComfyUI model metadata)
  - GET  /v1/loras                     (Installed .safetensors LoRAs in ComfyUI/models/loras)
  - POST /v1/images/generations        (qwen-image-2.1-uncensored BF16, qwen-image-2.1 BF16, noobai-xl FP16)
  - POST /v1/images/edits              (Native Edit / Img2Img / Masked Inpainting across active image models)
  - POST /v1/videos/generations        (wan2.2-hq 14B FP16 / ltx-2.5-uncensored; async polling)
  - Multi-segment last-frame chaining  (CLI `extend` / MCP `comfy_extend_video` for 15s–30s+ seamless videos)
  - Native ComfyUI /upload/image + /prompt + /history + /view (arbitrary custom API workflows)

Works identically across Pi, Claude Code, Codex, Cursor, Windsurf, Cline, OpenCode, and shell scripts.
Requires ONLY Python 3.9+ standard library (zero pip installs; optional local `ffmpeg` for multi-segment `extend`).

Configuration (checked in priority order):
  1. CLI flags: --base-url, --api-key, --env-file
  2. Env vars: COMFY_API_BASE (or PUBLIC_URL / PUBLIC_HOST), COMFY_API_KEY (or BASALT_KEY)
  3. Env file: $COMFY_ENV_FILE, ./.env, ~/.config/comfy-media/.env
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import http.client
import io
import json
import mimetypes
import os
import secrets
import shutil
import signal
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

SERVER_NAME = "comfy-media"
SERVER_VERSION = "2.3.0"
DEFAULT_OUTPUT_DIR = "comfy_outputs"

DEFAULT_MCP_MAX_IMAGE_BYTES = 524288
DEFAULT_MCP_MAX_TOTAL_IMAGE_BYTES = 524288
DEFAULT_MCP_MAX_INLINE_IMAGES = 1
DEFAULT_MCP_MAX_STT_CHARS = 16000
_MAX_VIDEO_LIST_LIMIT = 50
_VIDEO_ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})
_STATUS_INCLUDE_CHOICES = frozenset({"models", "loras", "voices", "videos", "active_videos"})

_MODEL_SUMMARY_KEYS = (
    "id",
    "description",
    "owned_by",
    "task",
    "default_for",
    "aliases",
    "max_model_len",
    "context_length",
    "dimensions",
    "architecture",
    "capabilities",
    "parameters",
    "weights",
    "basalt",
    "llamacpp",
    "comfyui",
    "runtime",
    "endpoints",
)

_COMPACT_PARAM_KEYS = (
    "default_size",
    "default_steps",
    "precision", "encoder_precision", "vae_precision", "max_images", "max_videos", "max_audios", "max_references",
    "default_cfg",
    "default_fps",
    "default_duration_sec",
    "frame_rule",
    "fast_steps",
    "fast_cfg",
    "default_first_frame_model",
    "max_loras",
    "lora_presets",
    "bundled_loras",
)


def _compact_json(obj: Any) -> str:
    """Serialize JSON compactly without indentation/extra spaces to save MCP context tokens."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _summarize_model_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Keep rich non-secret metadata fields returned by gateway /v1/models."""
    summary: dict[str, Any] = {}
    for k in _MODEL_SUMMARY_KEYS:
        if k in entry and entry[k] is not None:
            summary[k] = entry[k]
    return summary


def _is_media_model(entry: dict[str, Any]) -> bool:
    """Return True if a /v1/models row represents a ComfyUI image/video or audio media model."""
    if entry.get("comfyui") is not None:
        return True
    eps = entry.get("endpoints")
    if isinstance(eps, list):
        for ep in eps:
            if str(ep).startswith(("/v1/images/", "/v1/videos/", "/v1/audio/")):
                return True
    task = str(entry.get("task") or "").lower()
    if any(tok in task for tok in ("image", "video", "audio", "tts", "stt", "speech", "asr")):
        return True
    rt = entry.get("runtime")
    return isinstance(rt, dict) and "audio" in str(rt.get("backend") or "").lower()


def _summarize_model_compact(entry: dict[str, Any]) -> dict[str, Any]:
    """Compact media-focused model summary for MCP comfy_status(compact=true)."""
    out: dict[str, Any] = {}
    if entry.get("id") is not None:
        out["id"] = entry["id"]
    if entry.get("task"):
        out["task"] = entry["task"]
    default_for = entry.get("default_for")
    if isinstance(default_for, list) and default_for:
        out["default_for"] = default_for
    if isinstance(entry.get("endpoints"), list) and entry["endpoints"]:
        out["endpoints"] = entry["endpoints"]

    comfy = entry.get("comfyui")
    if isinstance(comfy, dict):
        if "assets_ready" in comfy and comfy["assets_ready"] is not None:
            out["assets_ready"] = bool(comfy["assets_ready"])
        missing = comfy.get("missing_assets")
        if isinstance(missing, list) and missing:
            out["missing_assets"] = missing

    rt = entry.get("runtime")
    if isinstance(rt, dict):
        if rt.get("state"):
            out["state"] = rt["state"]
        fmts = rt.get("supported_formats")
        if isinstance(fmts, list) and fmts:
            out["supported_formats"] = fmts

    caps = entry.get("capabilities")
    if isinstance(caps, dict) and caps:
        out["capabilities"] = {k: v for k, v in caps.items() if v is not None}

    params = entry.get("parameters")
    if isinstance(params, dict) and params:
        trimmed = {k: params[k] for k in _COMPACT_PARAM_KEYS if k in params and params[k] is not None}
        if trimmed:
            out["parameters"] = trimmed

    desc = str(entry.get("description") or "").strip()
    if desc:
        out["description"] = desc if len(desc) <= 180 else (desc[:177] + "...")
    return out


def _probe_image_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Zero-dependency header parser for PNG, JPEG, and WEBP image dimensions."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
        return None
    if len(raw) >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk = raw[12:16]
        if chunk == b"VP8X":
            w = 1 + int.from_bytes(raw[24:27], "little")
            h = 1 + int.from_bytes(raw[27:30], "little")
            return w, h
        if chunk == b"VP8 " and raw[23:26] == b"\x9d\x01\x2a":
            w = struct.unpack("<H", raw[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", raw[28:30])[0] & 0x3FFF
            if w > 0 and h > 0:
                return w, h
        if chunk == b"VP8L" and len(raw) >= 25 and raw[20] == 0x2F:
            bits = int.from_bytes(raw[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        return None
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        i = 2
        n = len(raw)
        while i + 3 < n:
            if raw[i] != 0xFF:
                i += 1
                continue
            while i < n and raw[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = raw[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if i + 7 <= n:
                    h, w = struct.unpack(">HH", raw[i + 3 : i + 7])
                    if w > 0 and h > 0:
                        return int(w), int(h)
                break
            i += seg_len
    return None


_ENV_FILE_CACHE_LOCK = threading.Lock()
_ENV_FILE_CACHE: dict[str, tuple[int, int, dict[str, str]]] = {}
_ENV_FILE_DISK_READS = 0


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a dotenv file with thread-safe (path, mtime_ns, size) caching."""
    global _ENV_FILE_DISK_READS
    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError:
        return {}
    if not resolved.is_file():
        return {}

    cache_key = str(resolved)
    sig = (st.st_mtime_ns, st.st_size)
    with _ENV_FILE_CACHE_LOCK:
        cached = _ENV_FILE_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return dict(cached[2])

    out: dict[str, str] = {}
    for raw_line in resolved.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        if k:
            out[k] = v

    with _ENV_FILE_CACHE_LOCK:
        _ENV_FILE_DISK_READS += 1
        _ENV_FILE_CACHE[cache_key] = (sig[0], sig[1], dict(out))
    return out


def resolve_connection(
    *,
    base_url: str = "",
    api_key: str = "",
    comfy_key: str = "",
    env_file: str = "",
) -> tuple[str, str, str]:
    """Resolve (base_url, api_key, comfy_key) from CLI args, environment, or dotenv files."""
    candidates: list[Path] = []
    if env_file:
        candidates.append(Path(env_file).expanduser())
    elif os.environ.get("COMFY_ENV_FILE"):
        candidates.append(Path(os.environ["COMFY_ENV_FILE"]).expanduser())
    else:
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path.home() / ".config" / "comfy-media" / ".env")

    file_env: dict[str, str] = {}
    for p in candidates:
        if p.is_file():
            file_env = parse_env_file(p)
            break

    def _get(*keys: str) -> str:
        for k in keys:
            val = os.environ.get(k, "").strip()
            if val:
                return val
        for k in keys:
            val = file_env.get(k, "").strip()
            if val:
                return val
        return ""

    resolved_url = base_url.strip() or _get("COMFY_API_BASE", "BASALT_PUBLIC_URL", "PUBLIC_URL")
    if not resolved_url:
        host = _get("PUBLIC_HOST")
        if host:
            resolved_url = host if host.startswith(("http://", "https://")) else f"https://{host}"
    resolved_url = resolved_url.removesuffix("/v1").rstrip("/")

    resolved_key = api_key.strip() or _get("COMFY_API_KEY", "BASALT_KEY")
    resolved_comfy_key = comfy_key.strip() or _get("COMFYUI_KEY") or resolved_key
    return resolved_url, resolved_key, resolved_comfy_key


def _require_connection(base_url: str, api_key: str) -> tuple[str, str]:
    if not base_url:
        raise ValueError(
            "Missing server URL. Set COMFY_API_BASE (or PUBLIC_URL / PUBLIC_HOST), "
            "or pass --base-url / --env-file."
        )
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"Unsupported base URL scheme: {base_url!r} (expected http:// or https://)")
    if not api_key:
        raise ValueError("Missing API key. Set COMFY_API_KEY (or BASALT_KEY), or pass --api-key / --env-file.")
    return base_url, api_key


class _HTTPErrorResponse(RuntimeError):
    """HTTP error preserving status code and optional parsed JSON payload."""

    def __init__(self, status: int, url: str, body: bytes) -> None:
        self.status = int(status)
        self.url = url
        self.body = body
        self.json_body: dict[str, Any] | None = None
        try:
            parsed = json.loads(body.decode("utf-8", "replace"))
            if isinstance(parsed, dict):
                self.json_body = parsed
        except ValueError:
            pass
        msg = body.decode("utf-8", "replace")[:600]
        super().__init__(f"HTTP {self.status} from {url}: {msg}")


class _SignalInterrupted(BaseException):
    """Raised cleanly from main-thread SIGTERM/SIGINT handler so cleanup runs outside signal frame."""

    def __init__(self, signum: int) -> None:
        self.signum = int(signum)
        super().__init__(f"interrupted by signal {signum}")


@contextlib.contextmanager
def _install_interrupt_signals(enabled: bool) -> Iterator[None]:
    """Install main-thread SIGTERM/SIGINT handlers that raise _SignalInterrupted without doing I/O."""
    if not enabled or threading.current_thread() is not threading.main_thread():
        yield
        return
    sigs = [s for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGINT", None)) if s is not None]
    prev: dict[Any, Any] = {}

    def _handler(signum: int, _frame: Any) -> None:
        raise _SignalInterrupted(signum)

    for s in sigs:
        try:
            prev[s] = signal.getsignal(s)
            signal.signal(s, _handler)
        except (ValueError, OSError):
            pass
    try:
        yield
    finally:
        for s, old_h in prev.items():
            try:
                signal.signal(s, old_h)
            except (ValueError, OSError):
                pass


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(dst: Path, obj: Any) -> None:
    _atomic_write_bytes(dst, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())


def _normalize_media_download_url(base_url: str, raw_url: str) -> str:
    """Resolve gateway /view URLs safely against base_url (never trusting internal loopback hosts)."""
    u = str(raw_url or "").strip()
    if not u:
        return ""
    base_clean = base_url.rstrip("/")
    if u.startswith("/"):
        return f"{base_clean}{u}"
    parsed = urllib.parse.urlsplit(u)
    base_parsed = urllib.parse.urlsplit(base_clean)
    host = (parsed.hostname or "").lower()
    if (parsed.path.startswith("/view") or parsed.path.startswith("/v1/media/view")) and (
        host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")
        or parsed.netloc != base_parsed.netloc
        or parsed.scheme != base_parsed.scheme
    ):
        qs = f"?{parsed.query}" if parsed.query else ""
        return f"{base_clean}{parsed.path}{qs}"
    return u


_SENSITIVE_REDIRECT_HEADERS = frozenset({"authorization", "proxy-authorization", "x-comfy-key"})


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip authorization headers when redirecting to a different scheme/host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and (old.scheme.lower(), old.netloc.lower()) != (new.scheme.lower(), new.netloc.lower()):
            for hdr in list(new_req.headers):
                if hdr.lower() in _SENSITIVE_REDIRECT_HEADERS:
                    del new_req.headers[hdr]
            for hdr in list(new_req.unredirected_hdrs):
                if hdr.lower() in _SENSITIVE_REDIRECT_HEADERS:
                    del new_req.unredirected_hdrs[hdr]
        return new_req


def _should_use_proxy(scheme: str, host: str) -> bool:
    if host.lower() in ("127.0.0.1", "localhost", "::1"):
        return False
    proxies = urllib.request.getproxies()
    if not proxies or not (proxies.get(scheme) or proxies.get("all")):
        return False
    with contextlib.suppress(Exception):
        if urllib.request.proxy_bypass(host):
            return False
    return True


class _HTTPConnectionPool:
    """Thread-safe keep-alive http.client connection pool keyed by (scheme, host, port)."""

    def __init__(self, *, max_per_host: int = 4, idle_ttl: float = 60.0) -> None:
        self._max_per_host = max(1, int(max_per_host))
        self._idle_ttl = float(idle_ttl)
        self._lock = threading.Lock()
        self._pool: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
        self._ssl_ctx: ssl.SSLContext | None = None

    def _get_ssl_context(self) -> ssl.SSLContext:
        with self._lock:
            if self._ssl_ctx is None:
                self._ssl_ctx = ssl.create_default_context()
            return self._ssl_ctx

    def _make_conn(self, scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=timeout, context=self._get_ssl_context())
        return http.client.HTTPConnection(host, port, timeout=timeout)

    def _acquire(self, scheme: str, host: str, port: int, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        stale: list[http.client.HTTPConnection] = []
        chosen: http.client.HTTPConnection | None = None
        with self._lock:
            bucket = self._pool.get(key)
            while bucket:
                cand, last_used = bucket.pop()
                if (now - last_used) <= self._idle_ttl and cand.sock is not None:
                    chosen = cand
                    break
                stale.append(cand)
            if bucket is not None and not bucket:
                self._pool.pop(key, None)
        for conn in stale:
            with contextlib.suppress(Exception):
                conn.close()
        if chosen is not None:
            chosen.timeout = timeout
            try:
                if chosen.sock is not None:
                    chosen.sock.settimeout(timeout)
                return chosen, True
            except OSError:
                with contextlib.suppress(Exception):
                    chosen.close()
        return self._make_conn(scheme, host, port, timeout), False

    def _release(self, key: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        if conn.sock is None:
            with contextlib.suppress(Exception):
                conn.close()
            return
        now = time.monotonic()
        evicted: http.client.HTTPConnection | None = None
        with self._lock:
            bucket = self._pool.setdefault(key, [])
            if len(bucket) >= self._max_per_host:
                evicted = conn
            else:
                bucket.append((conn, now))
        if evicted is not None:
            with contextlib.suppress(Exception):
                evicted.close()

    def close_all(self) -> None:
        with self._lock:
            all_conns = [c for bucket in self._pool.values() for c, _ in bucket]
            self._pool.clear()
        for conn in all_conns:
            with contextlib.suppress(Exception):
                conn.close()

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: float = 300.0,
    ) -> tuple[int, bytes, str]:
        cur_method = method.upper()
        cur_url = url
        cur_body = body
        cur_headers: dict[str, str] = {"User-Agent": f"{SERVER_NAME}/{SERVER_VERSION}", "Connection": "keep-alive"}
        for k, v in (headers or {}).items():
            cur_headers[k] = v

        for _hop in range(6):
            parsed = urllib.parse.urlsplit(cur_url)
            scheme = parsed.scheme.lower()
            host = parsed.hostname or ""
            if scheme not in ("http", "https") or not parsed.netloc or not host:
                raise ValueError(f"unsupported URL scheme for media request: {cur_url!r}")
            if _should_use_proxy(scheme, host):
                return _http_request_urllib(cur_method, cur_url, headers=cur_headers, body=cur_body, timeout=timeout)

            port = parsed.port or (443 if scheme == "https" else 80)
            key = (scheme, host.lower(), port)
            target = parsed.path or "/"
            if parsed.query:
                target = f"{target}?{parsed.query}"

            send_headers = dict(cur_headers)
            send_body = cur_body
            if send_body is None and cur_method in ("POST", "PUT", "PATCH"):
                send_body = b""

            status = 0
            raw = b""
            ctype = ""
            location = ""
            for attempt in range(2):
                conn, reused = self._acquire(scheme, host, port, timeout)
                try:
                    conn.request(cur_method, target, body=send_body, headers=send_headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    status = int(resp.status)
                    ctype = resp.getheader("Content-Type", "") or ""
                    location = resp.getheader("Location", "") or ""
                    keep_alive = (
                        not resp.will_close
                        and (resp.getheader("Connection") or "").lower() != "close"
                        and conn.sock is not None
                    )
                    if keep_alive:
                        self._release(key, conn)
                    else:
                        with contextlib.suppress(Exception):
                            conn.close()
                    break
                except (
                    http.client.RemoteDisconnected,
                    http.client.BadStatusLine,
                    http.client.CannotSendRequest,
                    ConnectionResetError,
                    BrokenPipeError,
                    EOFError,
                ) as exc:
                    with contextlib.suppress(Exception):
                        conn.close()
                    if reused and attempt == 0:
                        continue
                    raise RuntimeError(f"Network error contacting {cur_url}: {exc}") from exc
                except (http.client.HTTPException, OSError) as exc:
                    with contextlib.suppress(Exception):
                        conn.close()
                    raise RuntimeError(f"Network error contacting {cur_url}: {exc}") from exc

            if status in (301, 302, 303, 307, 308) and location:
                next_url = urllib.parse.urljoin(cur_url, location)
                next_parsed = urllib.parse.urlsplit(next_url)
                if next_parsed.scheme.lower() not in ("http", "https") or not next_parsed.netloc:
                    raise ValueError(f"unsupported redirect URL scheme: {next_url!r}")
                if (parsed.scheme.lower(), parsed.netloc.lower()) != (
                    next_parsed.scheme.lower(),
                    next_parsed.netloc.lower(),
                ):
                    cur_headers = {
                        k: v for k, v in cur_headers.items() if k.lower() not in _SENSITIVE_REDIRECT_HEADERS
                    }
                if status in (301, 302, 303) and cur_method not in ("GET", "HEAD"):
                    cur_method = "GET"
                    cur_body = None
                    cur_headers = {
                        k: v
                        for k, v in cur_headers.items()
                        if k.lower() not in ("content-length", "content-type")
                    }
                cur_url = next_url
                continue

            if status >= 400:
                raise _HTTPErrorResponse(status, cur_url, raw)
            return status, raw, ctype

        raise RuntimeError(f"Too many redirects contacting {url}")


_HTTP_POOL = _HTTPConnectionPool()


def _http_request_urllib(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 300.0,
) -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, data=body, method=method.upper())
    has_ua = any(k.lower() == "user-agent" for k in (headers or {}))
    if not has_ua:
        req.add_header("User-Agent", f"{SERVER_NAME}/{SERVER_VERSION}")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, resp.read(), ctype
    except urllib.error.HTTPError as exc:
        err_body = exc.read()
        raise _HTTPErrorResponse(exc.code, url, err_body) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error contacting {url}: {exc.reason}") from exc


def _http_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 300.0,
) -> tuple[int, bytes, str]:
    parsed = urllib.parse.urlsplit(str(url or ""))
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"unsupported URL scheme for media request: {url!r}")
    return _HTTP_POOL.request(method, url, headers=headers, body=body, timeout=timeout)


def _http_json(
    method: str,
    url: str,
    *,
    api_key: str = "",
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode()
    _status, raw, _ctype = _http_request(method, url, headers=headers, body=body, timeout=timeout)
    try:
        parsed = json.loads(raw.decode("utf-8", "replace"))
    except ValueError as exc:
        raise RuntimeError(f"Invalid JSON from {url}: {raw[:300]!r}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected non-object JSON from {url}")  # noqa: TRY004
    return parsed


def _build_multipart_body(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = f"----ComfyMedia{secrets.token_hex(12)}"
    buf = io.BytesIO()
    for name, val in fields.items():
        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        buf.write(val.encode())
        buf.write(b"\r\n")
    for name, (fname, data, ctype) in files.items():
        safe_fname = Path(fname).name.replace('"', "_")
        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(f'Content-Disposition: form-data; name="{name}"; filename="{safe_fname}"\r\n'.encode())
        buf.write(f"Content-Type: {ctype}\r\n\r\n".encode("ascii"))
        buf.write(data)
        buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode("ascii"))
    return buf.getvalue(), f"multipart/form-data; boundary={boundary}"


def _resolve_output_path(
    output_path: str | None,
    *,
    prefix: str,
    ext: str,
    index: int = 0,
    total: int = 1,
) -> Path:
    if output_path:
        p = Path(output_path).expanduser()
        if p.is_dir() or str(output_path).endswith(("/", os.sep)):
            p.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            suffix = f"_{index + 1}" if total > 1 else ""
            return p / f"{prefix}_{ts}{suffix}.{ext}"
        p.parent.mkdir(parents=True, exist_ok=True)
        if total > 1:
            return p.with_name(f"{p.stem}_{index + 1}{p.suffix or '.' + ext}")
        return p
    out_dir = Path(os.environ.get("COMFY_OUTPUT_DIR") or DEFAULT_OUTPUT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    suffix = f"_{index + 1}" if total > 1 else ""
    return out_dir / f"{prefix}_{ts}_{secrets.token_hex(3)}{suffix}.{ext}"


def _encode_file_b64(path_str: str) -> str:
    p = Path(path_str).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _extract_history_outputs(entry: dict[str, Any]) -> list[dict[str, str]]:
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return []
    found: list[dict[str, str]] = []
    for node_id in sorted(outputs.keys()):
        node_out = outputs[node_id]
        if not isinstance(node_out, dict):
            continue
        for kind in ("videos", "gifs", "images", "audio"):
            items = node_out.get(kind)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and item.get("filename"):
                    found.append(
                        {
                            "kind": kind,
                            "filename": str(item["filename"]),
                            "subfolder": str(item.get("subfolder") or ""),
                            "type": str(item.get("type") or "output"),
                        }
                    )
    return found


_TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504, 520, 521, 522, 523, 524})
_POLL_MAX_CONSECUTIVE_TRANSIENT_ERRORS = 8
_POLL_MAX_CONSECUTIVE_TRANSIENT_SEC = 60.0


def _is_transient_poll_error(exc: Exception) -> bool:
    if isinstance(exc, _HTTPErrorResponse):
        return exc.status in _TRANSIENT_HTTP_STATUSES
    if isinstance(exc, (TimeoutError, OSError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        return msg.startswith("Network error contacting ") or msg.startswith("Invalid JSON from ")
    return False


def _substitute_workflow_placeholders(obj: Any, mapping: dict[str, str]) -> Any:
    """Recursively replace exact placeholder strings in workflow dicts/lists without raw JSON text replace."""
    if not mapping:
        return obj
    if isinstance(obj, str):
        return mapping.get(obj, obj)
    if isinstance(obj, list):
        return [_substitute_workflow_placeholders(v, mapping) for v in obj]
    if isinstance(obj, dict):
        return {k: _substitute_workflow_placeholders(v, mapping) for k, v in obj.items()}
    return obj


def _parse_fps_value(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = float(raw)
        return v if 0.0 < v <= 240.0 else None
    s = str(raw or "").strip()
    if not s:
        return None
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0 and num > 0:
                v = num / den
                return v if 0.0 < v <= 240.0 else None
        except ValueError:
            return None
    try:
        v = float(s)
        return v if 0.0 < v <= 240.0 else None
    except ValueError:
        return None


def _compact_video_item(item: dict[str, Any]) -> dict[str, Any]:
    out = dict(item)
    prompt = out.get("prompt")
    if isinstance(prompt, str) and len(prompt) > 300:
        out["prompt"] = prompt[:297] + "..."
    return out


def _compact_queue_info(queue: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in queue.items():
        if isinstance(v, list) and not v and k.endswith("_prompt_ids"):
            continue
        out[k] = v
    return out


class ComfyMediaClient:
    """High-level client shared by CLI commands and MCP server tools."""

    def __init__(self, base_url: str, api_key: str, comfy_key: str = "") -> None:
        self.base_url, self.api_key = _require_connection(base_url, api_key)
        self.comfy_key = comfy_key or self.api_key

    def status(
        self,
        *,
        model_id: str | None = None,
        include: list[str] | None = None,
        compact: bool = True,
    ) -> dict[str, Any]:
        sections: list[str] = []
        if include:
            seen: set[str] = set()
            for raw_sec in include:
                sec = str(raw_sec or "").strip().lower()
                if sec not in _STATUS_INCLUDE_CHOICES:
                    raise ValueError(
                        f"Invalid status include section: {raw_sec!r} "
                        "(expected any of: models, loras, voices, videos)"
                    )
                if sec not in seen:
                    seen.add(sec)
                    sections.append(sec)

        if model_id and model_id.strip():
            out = self.get_model(model_id.strip())
            extra = [s for s in sections if s != "models"]
            if extra:
                self._append_status_sections(out, extra, compact=compact)
            return out

        if not sections:
            sections = ["models", "active_videos"]

        out = {"base_url": self.base_url}
        if "models" in sections:
            if not compact:
                health: dict[str, Any] | None = None
                for ep in ("/health", "/v1/health"):
                    try:
                        health = _http_json("GET", f"{self.base_url}{ep}", timeout=15.0)
                        break
                    except RuntimeError:
                        continue
                out["health"] = health or {"note": "health endpoint not proxied on this host; /v1/models reachable"}

            models = _http_json("GET", f"{self.base_url}/v1/models", api_key=self.api_key, timeout=15.0)
            raw_items = [m for m in (models.get("data") or []) if isinstance(m, dict)]
            if compact:
                media_models = [_summarize_model_compact(m) for m in raw_items if _is_media_model(m)]
                other_models = [str(m["id"]) for m in raw_items if not _is_media_model(m) and m.get("id")]
                out["models"] = media_models
                if other_models:
                    out["other_models"] = other_models
            else:
                out["models"] = [m.get("id") for m in raw_items if m.get("id")]
                out["model_details"] = [_summarize_model_entry(m) for m in raw_items]

        self._append_status_sections(out, [s for s in sections if s != "models"], compact=compact)
        return out

    def _append_status_sections(self, out: dict[str, Any], sections: list[str], *, compact: bool) -> None:
        if "videos" in sections:
            try:
                v_res = self.list_videos(active_only=False, limit=10)
                if compact:
                    v_res = {k: v for k, v in v_res.items() if k not in ("base_url", "object")}
                    if isinstance(v_res.get("queue"), dict):
                        v_res["queue"] = _compact_queue_info(v_res["queue"])
                out["videos"] = v_res
            except Exception as exc:  # noqa: BLE001
                out["videos_error"] = str(exc)
        elif "active_videos" in sections:
            try:
                vids = _http_json("GET", f"{self.base_url}/v1/videos/generations", api_key=self.api_key, timeout=5.0)
                active = [
                    _compact_video_item(j)
                    for j in (vids.get("data") or [])
                    if isinstance(j, dict) and str(j.get("status") or "").lower() in _VIDEO_ACTIVE_STATUSES
                ][:10]
                q = vids.get("queue") if isinstance(vids.get("queue"), dict) else None
                if active or (q and (q.get("running_count") or q.get("pending_count"))):
                    out["active_videos"] = active
                    if q is not None:
                        out["video_queue"] = _compact_queue_info(q) if compact else q
            except RuntimeError:
                pass

        if "loras" in sections:
            try:
                out["loras"] = self.list_loras().get("loras", [])
            except Exception as exc:  # noqa: BLE001
                out["loras_error"] = str(exc)

        if "voices" in sections:
            try:
                v_res = self.list_voices()
                if compact and isinstance(v_res, dict):
                    v_res = {k: v for k, v in v_res.items() if k != "object"}
                out["voices"] = v_res
            except Exception as exc:  # noqa: BLE001
                out["voices_error"] = str(exc)

    def list_videos(
        self,
        *,
        active_only: bool = True,
        limit: int = 10,
        media: str = "video",
    ) -> dict[str, Any]:
        """List active (or recent) gateway video jobs plus live ComfyUI /queue status."""
        if media not in ("image", "video"):
            raise ValueError("Expected image or video")
        eff_limit = max(1, min(int(limit), _MAX_VIDEO_LIST_LIMIT))
        try:
            res = _http_json("GET", f"{self.base_url}/v1/{media}s/generations", api_key=self.api_key, timeout=15.0)
            raw_items = [j for j in (res.get("data") or []) if isinstance(j, dict)]
            if active_only:
                filtered = [
                    j for j in raw_items if str(j.get("status") or "").lower() in _VIDEO_ACTIVE_STATUSES
                ]
            else:
                filtered = raw_items
            sliced = [_compact_video_item(j) for j in filtered[:eff_limit]]
            out = dict(res)
            out.setdefault("base_url", self.base_url)
            out["active_only"] = bool(active_only)
            out["limit"] = eff_limit
            out["data"] = sliced
            if len(filtered) > len(sliced) or (active_only and len(raw_items) > len(filtered)):
                out["total_available"] = len(raw_items)
                if len(filtered) > len(sliced):
                    out["truncated"] = True
            return out
        except _HTTPErrorResponse as exc:
            if exc.status in (404, 405, 501):
                # Graceful fallback for pre-upgrade gateways (which proxy unknown /v1/* to Basalt -> 501).
                q_info: dict[str, Any] = {"running_count": 0, "pending_count": 0}
                try:
                    q = _http_json("GET", f"{self.base_url}/queue", api_key=self.comfy_key, timeout=10.0)
                    q_info = {
                        "running_count": len(q.get("queue_running") or []),
                        "pending_count": len(q.get("queue_pending") or []),
                    }
                except RuntimeError:
                    pass
                return {
                    "base_url": self.base_url,
                    "object": "list",
                    "active_only": bool(active_only),
                    "limit": eff_limit,
                    "active_count": q_info.get("running_count", 0) + q_info.get("pending_count", 0),
                    "data": [],
                    "queue": q_info,
                    "note": "gateway predates GET /v1/videos/generations; showing raw ComfyUI /queue counts",
                }
            raise

    def get_model(self, model_id: str) -> dict[str, Any]:
        encoded = urllib.parse.quote(model_id, safe="")
        res = _http_json("GET", f"{self.base_url}/v1/models/{encoded}", api_key=self.api_key, timeout=15.0)
        return {"base_url": self.base_url, "model": res}

    def list_loras(self) -> dict[str, Any]:
        res = _http_json("GET", f"{self.base_url}/v1/loras", api_key=self.api_key, timeout=15.0)
        return {"base_url": self.base_url, "loras": list(res.get("data") or [])}

    def generate_image(
        self,
        prompt: str,
        *,
        model: str = "auto",
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        n: int = 1,
        negative_prompt: str = "",
        loras: list[Any] | None = None,
        raw_prompt: bool = False,
        output_path: str | None = None,
        free_vram: bool = False,
        detach: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "auto",
            "prompt": prompt,
            "n": n,
            "response_format": "b64_json",
            "free_vram": free_vram,
        }
        if size:
            payload["size"] = size
        if width is not None:
            payload["width"] = width
        if height is not None:
            payload["height"] = height
        if steps is not None:
            payload["steps"] = steps
        if cfg is not None:
            payload["cfg"] = cfg
        if seed is not None and seed >= 0:
            payload["seed"] = seed
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
        if loras:
            payload["loras"] = loras
        if raw_prompt:
            payload["raw_prompt"] = True

        return self._submit_image("generations", payload, output_path, detach, force)

    def _submit_image(self, endpoint, payload, output_path, detach, force):
        payload.update({"async": True, "force": force})
        try:
            res = _http_json("POST", f"{self.base_url}/v1/images/{endpoint}", api_key=self.api_key,
                             payload=payload, timeout=390.0)
        except _HTTPErrorResponse as exc:
            if exc.status != 409 or not isinstance(exc.json_body, dict) or not exc.json_body.get("id"):
                raise
            res = {**exc.json_body, "attached": True}
        # Older gateways ignore async and return the finished response directly.
        if res.get("data"):
            return self._save_images(res, output_path)
        jid = str(res.get("id") or "")
        if not jid.startswith("img_") or "/" in jid:
            raise RuntimeError("Image response missing data or job ID")
        print(f"[comfy-media] image job: {jid}", file=sys.stderr, flush=True)
        if detach:
            return res
        return self.watch_video(jid, output_path=output_path, poll_interval=1.0)

    @staticmethod
    def _save_images(res, output_path):
        items = res.get("data") or []
        used_model = str(res.get("model") or "image")
        prefix = used_model.replace(".", "_").replace("-", "_")
        saved: list[dict[str, Any]] = []
        top_w = res.get("width")
        top_h = res.get("height")
        for idx, item in enumerate(items):
            b64 = str(item.get("b64_json") or "")
            if not b64:
                raise RuntimeError("Image result missing b64_json; resume with the original job ID")
            raw = base64.b64decode(b64)
            dst = _resolve_output_path(output_path, prefix=prefix, ext="png", index=idx, total=len(items))
            _atomic_write_bytes(dst, raw)
            dims = _probe_image_dimensions(raw)
            fw = dims[0] if dims else top_w
            fh = dims[1] if dims else top_h
            rec: dict[str, Any] = {
                "path": str(dst.resolve()),
                "bytes": len(raw),
                "url": item.get("url", ""),
                "seed": item.get("seed", res.get("seed")),
                "b64_json": b64,
                "mime_type": "image/png",
            }
            if "denoise" in item:
                rec["denoise"] = item["denoise"]
            if fw is not None:
                rec["width"] = fw
            if fh is not None:
                rec["height"] = fh
            saved.append(rec)
        return {
            "id": res.get("id"),
            "denoise": res.get("denoise"),
            "model": used_model,
            "width": top_w if top_w is not None else (saved[0].get("width") if saved else None),
            "height": top_h if top_h is not None else (saved[0].get("height") if saved else None),
            "seed": res.get("seed"),
            "files": saved,
        }

    def edit_image(
        self,
        image_path: str,
        prompt: str,
        *,
        model: str = "auto",
        reference_images: list[str] | None = None,
        size: str | None = None,
        mask_path: str | None = None,
        mask_channel: str = "",
        denoise: float | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int | None = None,
        negative_prompt: str = "",
        loras: list[Any] | None = None,
        raw_prompt: bool = False,
        output_path: str | None = None,
        free_vram: bool = False,
        detach: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "auto",
            "prompt": prompt,
            "image_b64": _encode_file_b64(image_path),
            "response_format": "b64_json",
            "free_vram": free_vram,
        }
        if reference_images:
            payload["reference_images_b64"] = [_encode_file_b64(p) for p in reference_images]
        if size:
            payload["size"] = size
        if mask_path:
            payload["mask_b64"] = _encode_file_b64(mask_path)
        if mask_channel:
            payload["mask_channel"] = mask_channel
        if denoise is not None:
            payload["denoise"] = denoise
        if steps is not None:
            payload["steps"] = steps
        if cfg is not None:
            payload["cfg"] = cfg
        if seed is not None and seed >= 0:
            payload["seed"] = seed
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
        if loras:
            payload["loras"] = loras
        if raw_prompt:
            payload["raw_prompt"] = True

        result = self._submit_image("edits", payload, output_path, detach, force)
        result["source_image"] = str(Path(image_path).expanduser().resolve())
        return result

    def _download_video_outputs(
        self,
        res: dict[str, Any],
        *,
        output_path: str | None,
        model_hint: str = "video",
        poll_path: str = "",
    ) -> list[dict[str, Any]]:
        items = res.get("data") or []
        used_model = str(res.get("model") or model_hint or "video")
        prefix = used_model.replace(".", "_").replace("-", "_")
        saved: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            raw: bytes | None = None
            b64 = str(item.get("b64_json") or "")
            if b64:
                raw = base64.b64decode(b64)
            else:
                dl_url = _normalize_media_download_url(self.base_url, str(item.get("url") or ""))
                if dl_url:
                    base_p = urllib.parse.urlsplit(self.base_url)
                    dl_p = urllib.parse.urlsplit(dl_url)
                    same_origin = (base_p.scheme.lower(), base_p.netloc.lower()) == (dl_p.scheme.lower(), dl_p.netloc.lower())
                    hdrs = {"Authorization": f"Bearer {self.api_key}"} if same_origin else {}
                    if same_origin and self.comfy_key and self.comfy_key != self.api_key:
                        hdrs["X-Comfy-Key"] = self.comfy_key
                    try:
                        _st, raw, _ct = _http_request("GET", dl_url, headers=hdrs, timeout=300.0)
                    except _HTTPErrorResponse as exc:
                        if exc.status in (401, 403) and same_origin and self.comfy_key and self.comfy_key != self.api_key:
                            try:
                                _st, raw, _ct = _http_request(
                                    "GET", dl_url, headers={"Authorization": f"Bearer {self.comfy_key}"}, timeout=300.0
                                )
                            except _HTTPErrorResponse:
                                raw = None
                        elif exc.status in (401, 403):
                            raw = None
                        else:
                            raise
            if raw is None and poll_path:
                # Backwards-compat fallback for pre-upgrade gateways that only return b64_json.
                polled_b64 = _http_json(
                    "GET",
                    f"{self.base_url}{poll_path}?response_format=b64_json",
                    api_key=self.api_key,
                    timeout=180.0,
                )
                fb_items = polled_b64.get("data") or []
                if idx < len(fb_items) and isinstance(fb_items[idx], dict) and fb_items[idx].get("b64_json"):
                    raw = base64.b64decode(str(fb_items[idx]["b64_json"]))
            if not raw:
                continue
            ext = Path(str(item.get("filename") or "out.mp4")).suffix.lstrip(".") or "mp4"
            dst = _resolve_output_path(output_path, prefix=prefix, ext=ext, index=idx, total=len(items))
            _atomic_write_bytes(dst, raw)
            saved.append(
                {
                    "path": str(dst.resolve()),
                    "bytes": len(raw),
                    "url": item.get("url", ""),
                    "seed": item.get("seed", res.get("seed")),
                    "mime_type": item.get("mime_type", "video/mp4"),
                }
            )
        return saved

    def watch_video(
        self,
        job_id: str,
        *,
        output_path: str | None = None,
        timeout_sec: float | None = None,
        poll_interval: float = 2.0,
        cancel_on_interrupt: bool = False,
        model_hint: str = "video",
        attached: bool = False,
    ) -> dict[str, Any]:
        """Poll an existing async video job (lightweight response_format=url) and download MP4 on completion."""
        jid = str(job_id or "").strip()
        if not jid or "/" in jid:
            raise ValueError(f"invalid video job id: {job_id!r}")
        if timeout_sec is None:
            timeout_sec = int(os.environ.get("COMFY_MEDIA_VIDEO_POLL_SEC") or "3900")
        if not 0 < timeout_sec <= 86400:
            raise ValueError("Video polling timeout must be positive and at most 86400 seconds")
        poll_sec = float(poll_interval)
        if not 0.1 <= poll_sec <= 60.0:
            raise ValueError("Video poll_interval must be between 0.1 and 60.0 seconds")
        encoded = urllib.parse.quote(jid, safe="")
        is_image = jid.startswith("img_")
        media = "images" if is_image else "videos"
        poll_path = f"/v1/{media}/generations/{encoded}"
        fmt = "b64_json" if is_image else "url"
        deadline = time.monotonic() + float(timeout_sec)
        last_prog_sig: tuple[Any, ...] | None = None
        res: dict[str, Any] | None = None
        transient_errors = 0
        transient_since: float | None = None

        try:
            with _install_interrupt_signals(True):
                while time.monotonic() < deadline:
                    try:
                        polled = _http_json(
                            "GET",
                            f"{self.base_url}{poll_path}?response_format={fmt}",
                            api_key=self.api_key,
                            timeout=60.0,
                        )
                    except Exception as poll_exc:
                        if not _is_transient_poll_error(poll_exc):
                            raise
                        now_m = time.monotonic()
                        if transient_since is None:
                            transient_since = now_m
                        transient_errors += 1
                        if (
                            transient_errors > _POLL_MAX_CONSECUTIVE_TRANSIENT_ERRORS
                            or (now_m - transient_since) >= _POLL_MAX_CONSECUTIVE_TRANSIENT_SEC
                            or now_m >= deadline
                        ):
                            raise
                        backoff = min(
                            15.0,
                            poll_sec * (2 ** min(transient_errors - 1, 3)),
                            max(0.05, deadline - now_m),
                        )
                        print(
                            f"[comfy-media] transient poll error on {jid} ({poll_exc}); "
                            f"retrying in {backoff:.1f}s ({transient_errors}/{_POLL_MAX_CONSECUTIVE_TRANSIENT_ERRORS})",
                            file=sys.stderr,
                            flush=True,
                        )
                        time.sleep(backoff)
                        continue
                    transient_errors = 0
                    transient_since = None
                    st = str(polled.get("status") or "").lower()
                    if st == "failed":
                        err_msg = (
                            (polled.get("error") or {}).get("message")
                            if isinstance(polled.get("error"), dict)
                            else str(polled)
                        )
                        raise RuntimeError(f"Video generation failed: {err_msg}")
                    if st == "cancelled":
                        err_msg = (
                            (polled.get("error") or {}).get("message")
                            if isinstance(polled.get("error"), dict)
                            else "Cancelled"
                        )
                        raise RuntimeError(f"Video generation cancelled: {err_msg}")
                    if st == "completed" or polled.get("data"):
                        res = polled
                        break
                    phase = str(polled.get("phase") or st or "running")
                    prog = polled.get("progress") if isinstance(polled.get("progress"), dict) else None
                    prog_sig: tuple[Any, ...] = (
                        phase,
                        prog.get("node") if prog else None,
                        prog.get("step") if prog else None,
                        prog.get("max_steps") if prog else None,
                    )
                    if prog_sig != last_prog_sig:
                        last_prog_sig = prog_sig
                        elapsed = polled.get("elapsed_sec")
                        elapsed_s = f" elapsed={int(elapsed)}s" if isinstance(elapsed, (int, float)) else ""
                        if prog and prog.get("max_steps"):
                            node_s = f" node={prog.get('node')}" if prog.get("node") else ""
                            print(
                                f"[comfy-media] {jid} {phase}{node_s} "
                                f"{prog.get('step')}/{prog.get('max_steps')} ({prog.get('percent')}%){elapsed_s}",
                                file=sys.stderr,
                                flush=True,
                            )
                        else:
                            print(f"[comfy-media] {jid} phase={phase}{elapsed_s}", file=sys.stderr, flush=True)
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    time.sleep(min(poll_sec, rem))
                else:
                    raise TimeoutError(
                        f"Video job {jid} timed out locally after {int(timeout_sec)}s "
                        f"(remote job is still running; resume with `watch {jid}` or cancel via `cancel {jid}`)"
                    )
                if res is None:
                    raise TimeoutError(
                        f"Video job {jid} timed out locally after {int(timeout_sec)}s "
                        f"(remote job is still running; resume with `watch {jid}` or cancel via `cancel {jid}`)"
                    )
        except (_SignalInterrupted, KeyboardInterrupt) as exc:
            if cancel_on_interrupt:
                print(
                    f"[comfy-media] interrupted ({exc}); cancelling remote video job {jid} to free GPU...",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    self.cancel_video(jid)
                except Exception as cancel_exc:  # noqa: BLE001
                    print(
                        f"[comfy-media] warning: failed to cancel remote job {jid}: {cancel_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                print(
                    f"[comfy-media] detached from video job {jid} (still running remotely; resume via `watch {jid}`)",
                    file=sys.stderr,
                    flush=True,
                )
            raise RuntimeError(
                f"Interrupted while watching video job {jid} "
                f"({'remote job cancelled' if cancel_on_interrupt else 'remote job left running'})"
            ) from exc

        assert res is not None
        if is_image:
            return self._save_images(res, output_path)
        saved = self._download_video_outputs(
            res, output_path=output_path, model_hint=model_hint, poll_path=poll_path
        )
        used_model = str(res.get("model") or model_hint or "video")
        return {
            "id": jid,
            "attached": attached,
            "model": used_model,
            "mode": res.get("mode"),
            "pipeline": res.get("pipeline"),
            "width": res.get("width"),
            "height": res.get("height"),
            "frames": res.get("frames"),
            "fps": res.get("fps"),
            "duration_sec": res.get("duration_sec"),
            "fast": res.get("fast"),
            "seed": res.get("seed"),
            "files": saved,
        }

    def generate_video(
        self,
        prompt: str,
        *,
        last_image_path: str | None = None,
        reference_images: list[str] | None = None,
        reference_videos: list[str] | None = None,
        reference_audios: list[str] | None = None,
        model: str = "auto",
        image_path: str | None = None,
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        duration_sec: float = 5.0,
        frames: int | None = None,
        fps: int | None = None,
        strength: float = 0.7,
        steps: int | None = None,
        cfg: float | None = None,
        fast: bool = False,
        style: str = "",
        first_frame_prompt: str = "",
        first_frame_model: str = "",
        loras: list[Any] | None = None,
        lora_preset: str = "",
        raw_prompt: bool = False,
        seed: int | None = None,
        negative_prompt: str = "",
        video_vae: str = "",
        output_path: str | None = None,
        free_vram: bool | None = None,
        timeout_sec: float | None = None,
        detach: bool = False,
        force: bool = False,
        attach_existing: bool = True,
        cancel_on_exit: bool = True,
        on_job_id: Callable[[str, bool], None] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "auto",
            "prompt": prompt,
            "duration": duration_sec,
            "strength": strength,
            "fast": bool(fast),
            "response_format": "url",
            "async": True,
        }
        if free_vram is not None:
            payload["free_vram"] = free_vram
        if force:
            payload["force"] = True
        if size:
            payload["size"] = size
        if width is not None:
            payload["width"] = width
        if height is not None:
            payload["height"] = height
        if fps is not None:
            payload["fps"] = fps
        if steps is not None:
            payload["steps"] = steps
        if cfg is not None:
            payload["cfg"] = cfg
        if style:
            payload["style"] = style
        if first_frame_prompt:
            payload["first_frame_prompt"] = first_frame_prompt
        if first_frame_model:
            payload["first_frame_model"] = first_frame_model
        if loras:
            payload["loras"] = loras
        if lora_preset:
            payload["lora_preset"] = lora_preset
        if raw_prompt:
            payload["raw_prompt"] = True
        if last_image_path:
            payload["last_image_b64"] = _encode_file_b64(last_image_path)
        for key, paths in (("images", reference_images), ("videos", reference_videos), ("audios", reference_audios)):
            if paths:
                payload[f"reference_{key}_b64"] = [_encode_file_b64(p) for p in paths]
        if image_path:
            payload["image_b64"] = _encode_file_b64(image_path)
        if frames is not None and frames > 0:
            payload["frames"] = frames
        if seed is not None and seed >= 0:
            payload["seed"] = seed
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
        if video_vae:
            payload["video_vae"] = video_vae

        if timeout_sec is None:
            timeout_sec = int(os.environ.get("COMFY_MEDIA_VIDEO_POLL_SEC") or "3900")
        if not 0 < timeout_sec <= 86400:
            raise ValueError("Video polling timeout must be positive and at most 86400 seconds")

        owned = True
        try:
            # Use async submit + short polling so long Wan 2.2 / LTX-2.5 renders never hit Cloudflare's ~100s HTTP 524 limit.
            res = _http_json(
                "POST",
                f"{self.base_url}/v1/videos/generations",
                api_key=self.api_key,
                payload=payload,
                timeout=60.0,
            )
        except _HTTPErrorResponse as exc:
            if (
                exc.status == 409
                and attach_existing
                and isinstance(exc.json_body, dict)
                and exc.json_body.get("id")
            ):
                owned = False
                res = dict(exc.json_body)
                res.setdefault("status", "running")
                print(
                    f"[comfy-media] attached to existing active video job: {res['id']} (use --force to submit a duplicate)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                raise

        if res.get("status") in ("queued", "running") and res.get("id"):
            job_id = str(res["id"])
            if owned:
                print(f"[comfy-media] video job: {job_id}", file=sys.stderr, flush=True)
            if on_job_id is not None:
                on_job_id(job_id, owned)
            if detach:
                return {
                    "id": job_id,
                    "status": res.get("status", "queued"),
                    "phase": res.get("phase"),
                    "poll_url": res.get("poll_url") or f"/v1/videos/generations/{job_id}",
                    "attached": not owned,
                    "model": res.get("model") or model,
                    "width": res.get("width", width),
                    "height": res.get("height", height),
                    "frames": res.get("frames", frames),
                    "fps": res.get("fps", fps),
                    "duration_sec": res.get("duration_sec", duration_sec),
                    "fast": res.get("fast", fast),
                    "seed": res.get("seed", seed),
                }
            watched = self.watch_video(
                job_id,
                output_path=output_path,
                timeout_sec=timeout_sec,
                cancel_on_interrupt=(owned and cancel_on_exit),
                model_hint=str(res.get("model") or model or "video"),
                attached=(not owned),
            )
            watched["mode"] = watched.get("mode") or ("i2v" if image_path else "t2v")
            if watched.get("width") is None:
                watched["width"] = res.get("width", width)
            if watched.get("height") is None:
                watched["height"] = res.get("height", height)
            if watched.get("fps") is None:
                watched["fps"] = res.get("fps", fps)
            if watched.get("duration_sec") is None:
                watched["duration_sec"] = res.get("duration_sec", duration_sec)
            if watched.get("fast") is None:
                watched["fast"] = res.get("fast", fast)
            return watched

        saved = self._download_video_outputs(res, output_path=output_path, model_hint=model)
        used_model = str(res.get("model") or model or "video")
        return {
            "model": used_model,
            "mode": res.get("mode", "i2v" if image_path else "t2v"),
            "pipeline": res.get("pipeline"),
            "width": res.get("width", width),
            "height": res.get("height", height),
            "frames": res.get("frames"),
            "fps": res.get("fps", fps),
            "duration_sec": res.get("duration_sec", duration_sec),
            "fast": res.get("fast", fast),
            "seed": res.get("seed"),
            "files": saved,
        }

    def cancel_video(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued or running async video job (or raw ComfyUI prompt_id) via DELETE /v1/videos/generations/{id}."""
        jid = str(job_id or "").strip()
        if not jid or "/" in jid:
            raise ValueError(f"invalid video job id: {job_id!r}")
        encoded = urllib.parse.quote(jid, safe="")
        return _http_json(
            "DELETE",
            f"{self.base_url}/v1/{'images' if jid.startswith('img_') else 'videos'}/generations/{encoded}",
            api_key=self.api_key,
            timeout=15.0,
        )

    def extend_video(
        self,
        prompts: list[str],
        *,
        image_path: str | None = None,
        model: str = "auto",
        size: str | None = None,
        width: int | None = None,
        height: int | None = None,
        segment_duration: float = 5.0,
        fps: int | None = None,
        fast: bool = False,
        style: str = "",
        first_frame_model: str = "",
        loras: list[Any] | None = None,
        lora_preset: str = "",
        raw_prompt: bool = False,
        negative_prompt: str = "",
        seed: int | None = None,
        output_path: str | None = None,
        timeout_sec: float | None = None,
        resume_dir: str | None = None,
        force: bool = False,
        cancel_on_exit: bool | None = None,
    ) -> dict[str, Any]:
        """Generate a multi-segment long video via lossless last-frame chaining (supports crash-safe --resume-dir)."""
        clean_prompts = [p.strip() for p in prompts if str(p).strip()]
        if not clean_prompts:
            raise ValueError("at least one segment prompt is required")
        ffmpeg_bin = shutil.which("ffmpeg")
        if len(clean_prompts) > 1 and not ffmpeg_bin:
            raise RuntimeError("ffmpeg is required locally to chain and stitch multi-segment videos")

        effective_cancel = (not bool(resume_dir)) if cancel_on_exit is None else bool(cancel_on_exit)
        seg_files: list[Path] = []
        seg_meta: list[dict[str, Any]] = []

        @contextlib.contextmanager
        def _workdir_ctx() -> Iterator[tuple[Path, bool]]:
            if resume_dir:
                p = Path(resume_dir).expanduser()
                p.mkdir(parents=True, exist_ok=True)
                yield p, True
            else:
                with tempfile.TemporaryDirectory(prefix="comfy_extend_") as td:
                    yield Path(td), False

        with _workdir_ctx() as (td_path, persistent):
            state_path = td_path / "state.json"
            state: dict[str, Any] = {"segments": {}}
            if persistent and state_path.is_file():
                try:
                    loaded = json.loads(state_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and isinstance(loaded.get("segments"), dict):
                        state = loaded
                except ValueError:
                    state = {"segments": {}}

            def _save_state() -> None:
                if persistent:
                    _atomic_write_json(state_path, state)

            cur_img = image_path
            for idx, seg_prompt in enumerate(clean_prompts):
                seg_key = str(idx)
                seg_out = td_path / f"seg_{idx:02d}.mp4"
                seg_seed = (seed + idx) if (seed is not None and seed >= 0) else None
                seg_rec = state["segments"].get(seg_key) if isinstance(state["segments"].get(seg_key), dict) else {}

                res: dict[str, Any] | None = None
                if persistent and seg_rec.get("completed") and seg_out.is_file() and seg_out.stat().st_size > 0:
                    print(
                        f"[comfy-media] resume: reusing completed segment {idx + 1}/{len(clean_prompts)} ({seg_out.name})",
                        file=sys.stderr,
                        flush=True,
                    )
                    res = {
                        "seed": seg_rec.get("seed", seg_seed),
                        "duration_sec": seg_rec.get("duration_sec", segment_duration),
                        "fps": seg_rec.get("fps", fps),
                        "files": [{"path": str(seg_out.resolve()), "bytes": seg_out.stat().st_size}],
                    }
                elif persistent and seg_rec.get("active_job_id"):
                    prev_jid = str(seg_rec["active_job_id"])
                    print(
                        f"[comfy-media] resume: re-attaching to segment {idx + 1} job {prev_jid}",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        res = self.watch_video(
                            prev_jid,
                            output_path=str(seg_out),
                            timeout_sec=timeout_sec,
                            cancel_on_interrupt=effective_cancel,
                            model_hint=model,
                            attached=True,
                        )
                    except RuntimeError as watch_err:
                        # If previous job failed/cancelled/expired, clear stale job_id and submit fresh.
                        if "Interrupted while watching" in str(watch_err):
                            raise
                        print(
                            f"[comfy-media] resume: prior job {prev_jid} unavailable ({watch_err}); resubmitting segment {idx + 1}",
                            file=sys.stderr,
                            flush=True,
                        )
                        seg_rec.pop("active_job_id", None)
                        state["segments"][seg_key] = seg_rec
                        _save_state()
                        res = None

                if res is None:
                    def _record_job_id(
                        jid: str,
                        _owned: bool,
                        _sk: str = seg_key,
                        _sr: dict[str, Any] = seg_rec,
                        _sp: str = seg_prompt,
                    ) -> None:
                        _sr["active_job_id"] = jid
                        _sr["prompt"] = _sp
                        state["segments"][_sk] = _sr
                        _save_state()

                    res = self.generate_video(
                        seg_prompt,
                        model=model,
                        image_path=cur_img,
                        size=size,
                        width=width,
                        height=height,
                        duration_sec=segment_duration,
                        fps=fps,
                        fast=fast,
                        style=style if idx == 0 else "",
                        first_frame_model=first_frame_model if idx == 0 else "",
                        loras=loras,
                        lora_preset=lora_preset,
                        raw_prompt=raw_prompt,
                        negative_prompt=negative_prompt,
                        seed=seg_seed,
                        output_path=str(seg_out),
                        free_vram=(idx == len(clean_prompts) - 1),
                        timeout_sec=timeout_sec,
                        force=force,
                        attach_existing=True,
                        cancel_on_exit=effective_cancel,
                        on_job_id=_record_job_id if persistent else None,
                    )

                if not res.get("files"):
                    raise RuntimeError(f"segment {idx + 1} returned no video file")
                seg_path = Path(res["files"][0]["path"])
                seg_rec["completed"] = True
                seg_rec.pop("active_job_id", None)
                seg_rec["seed"] = res.get("seed")
                seg_rec["duration_sec"] = res.get("duration_sec")
                seg_rec["fps"] = res.get("fps", fps)
                seg_rec["path"] = str(seg_path.resolve())
                state["segments"][seg_key] = seg_rec
                _save_state()

                seg_files.append(seg_path)
                seg_meta.append(
                    {
                        "segment": idx + 1,
                        "prompt": seg_prompt,
                        "seed": res.get("seed"),
                        "duration_sec": res.get("duration_sec"),
                        "fps": res.get("fps", fps),
                    }
                )
                if idx < len(clean_prompts) - 1:
                    last_frame = td_path / f"last_{idx:02d}.png"
                    if not (persistent and last_frame.is_file() and last_frame.stat().st_size > 0):
                        assert ffmpeg_bin
                        tmp_frame = td_path / f".last_{idx:02d}.tmp.png"
                        try:
                            subprocess.run(
                                [ffmpeg_bin, "-y", "-v", "error", "-sseof", "-1", "-i", str(seg_path),
                                 "-map", "0:v:0", "-update", "1", str(tmp_frame)],
                                check=False, capture_output=True, timeout=60,
                            )
                            if not tmp_frame.is_file() or tmp_frame.stat().st_size == 0:
                                tmp_frame.unlink(missing_ok=True)
                                subprocess.run(
                                    [ffmpeg_bin, "-y", "-v", "error", "-i", str(seg_path),
                                     "-map", "0:v:0", "-update", "1", str(tmp_frame)],
                                    check=False, capture_output=True, timeout=60,
                                )
                            if not tmp_frame.is_file() or tmp_frame.stat().st_size == 0:
                                raise RuntimeError(f"failed to extract final frame from segment {idx + 1}")
                            os.replace(tmp_frame, last_frame)
                        finally:
                            tmp_frame.unlink(missing_ok=True)
                    cur_img = str(last_frame)

            dst = _resolve_output_path(output_path, prefix="extended", ext="mp4")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.parent / f".{dst.name}.tmp.{os.getpid()}.mp4"
            if len(seg_files) == 1:
                shutil.copy2(seg_files[0], tmp_dst)
                os.replace(tmp_dst, dst)
            else:
                assert ffmpeg_bin
                # Drop frame 0 of segments 2..N to prevent a 1-frame freeze at every boundary seam.
                ffprobe_bin = shutil.which("ffprobe")

                def _segment_has_audio(seg_path: Path) -> bool:
                    if ffprobe_bin:
                        probe = subprocess.run(
                            [ffprobe_bin, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(seg_path)],
                            check=False, capture_output=True, text=True, timeout=15,
                        )
                        return bool(probe.stdout.strip())
                    probe = subprocess.run(
                        [ffmpeg_bin, "-hide_banner", "-i", str(seg_path)],
                        check=False, capture_output=True, text=True, timeout=15,
                    )
                    return "Stream #" in probe.stderr and "Audio:" in probe.stderr

                def _segment_fps(seg_path: Path, recorded_fps: Any) -> float:
                    if ffprobe_bin:
                        probe = subprocess.run(
                            [
                                ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=avg_frame_rate,r_frame_rate",
                                "-of", "csv=p=0", str(seg_path),
                            ],
                            check=False, capture_output=True, text=True, timeout=15,
                        )
                        for line in (probe.stdout or "").splitlines():
                            for tok in line.split(","):
                                parsed = _parse_fps_value(tok)
                                if parsed is not None:
                                    return parsed
                    rec_val = _parse_fps_value(recorded_fps)
                    if rec_val is not None:
                        return rec_val
                    req_val = _parse_fps_value(fps)
                    return req_val if req_val is not None else 16.0

                has_audio = all(_segment_has_audio(sf) for sf in seg_files)
                inputs: list[str] = []
                filters: list[str] = []
                concat_refs: list[str] = []
                for idx, sf in enumerate(seg_files):
                    seg_fps = _segment_fps(sf, seg_meta[idx].get("fps"))
                    seg_meta[idx]["fps"] = seg_fps
                    audio_trim = 1.0 / max(1.0, seg_fps)
                    inputs += ["-i", str(sf)]
                    if idx == 0:
                        filters.append(f"[{idx}:v]setpts=PTS-STARTPTS[v{idx}]")
                    else:
                        filters.append(f"[{idx}:v]select='gte(n,1)',setpts=PTS-STARTPTS[v{idx}]")
                    if has_audio:
                        if idx == 0:
                            filters.append(f"[{idx}:a]asetpts=PTS-STARTPTS[a{idx}]")
                        else:
                            filters.append(f"[{idx}:a]atrim=start={audio_trim:.6f},asetpts=PTS-STARTPTS[a{idx}]")
                        concat_refs.append(f"[v{idx}][a{idx}]")
                    else:
                        concat_refs.append(f"[v{idx}]")
                n_seg = len(seg_files)
                if has_audio:
                    filters.append(f"{''.join(concat_refs)}concat=n={n_seg}:v=1:a=1[vout][aout]")
                    map_args = ["-map", "[vout]", "-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
                else:
                    filters.append(f"{''.join(concat_refs)}concat=n={n_seg}:v=1:a=0[vout]")
                    map_args = ["-map", "[vout]"]
                stitch_timeout = min(1800, max(300, 120 * n_seg))
                try:
                    subprocess.check_call(
                        [
                            ffmpeg_bin, "-y", "-v", "error",
                            *inputs,
                            "-filter_complex", ";".join(filters),
                            *map_args,
                            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(tmp_dst),
                        ],
                        timeout=stitch_timeout,
                    )
                    os.replace(tmp_dst, dst)
                except Exception:
                    tmp_dst.unlink(missing_ok=True)
                    raise

        result: dict[str, Any] = {
            "model": model,
            "segments": seg_meta,
            "total_segments": len(seg_meta),
            "files": [{"path": str(dst.resolve()), "bytes": dst.stat().st_size, "mime_type": "video/mp4"}],
        }
        if resume_dir:
            result["resume_dir"] = str(Path(resume_dir).expanduser().resolve())
        return result

    def upload_image(self, local_path: str) -> str:
        p = Path(local_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Upload image not found: {p}")
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        body, content_type = _build_multipart_body(
            {"type": "input", "overwrite": "true"},
            {"image": (p.name, p.read_bytes(), ctype)},
        )
        _st, raw, _ct = _http_request(
            "POST",
            f"{self.base_url}/upload/image",
            headers={"Authorization": f"Bearer {self.comfy_key}", "Content-Type": content_type},
            body=body,
            timeout=60.0,
        )
        parsed = json.loads(raw.decode("utf-8", "replace"))
        name = str(parsed.get("name") or p.name)
        sub = str(parsed.get("subfolder") or "").strip("/")
        return f"{sub}/{name}" if sub else name

    def run_workflow(
        self,
        workflow: dict[str, Any],
        *,
        upload_images: dict[str, str] | None = None,
        output_dir: str | None = None,
        timeout_sec: float = 600.0,
    ) -> dict[str, Any]:
        uploaded_map: dict[str, str] = {}
        for placeholder, local_path in (upload_images or {}).items():
            uploaded_map[placeholder] = self.upload_image(local_path)
        wf_final = _substitute_workflow_placeholders(workflow, uploaded_map)

        res = _http_json(
            "POST",
            f"{self.base_url}/prompt",
            api_key=self.comfy_key,
            payload={"prompt": wf_final, "client_id": f"mcp-{secrets.token_hex(6)}"},
            timeout=30.0,
        )
        if res.get("node_errors"):
            raise RuntimeError(f"ComfyUI node_errors: {json.dumps(res['node_errors'], ensure_ascii=False)[:500]}")
        prompt_id = str(res.get("prompt_id") or "")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI /prompt missing prompt_id: {res}")

        deadline = time.monotonic() + timeout_sec
        entry: dict[str, Any] | None = None
        transient_errors = 0
        transient_since: float | None = None
        while time.monotonic() < deadline:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            time.sleep(min(0.75, rem))
            try:
                hist = _http_json("GET", f"{self.base_url}/history/{prompt_id}", api_key=self.comfy_key, timeout=15.0)
            except Exception as poll_exc:
                if not _is_transient_poll_error(poll_exc):
                    raise
                now_m = time.monotonic()
                if transient_since is None:
                    transient_since = now_m
                transient_errors += 1
                if (
                    transient_errors > _POLL_MAX_CONSECUTIVE_TRANSIENT_ERRORS
                    or (now_m - transient_since) >= _POLL_MAX_CONSECUTIVE_TRANSIENT_SEC
                    or now_m >= deadline
                ):
                    raise
                backoff = min(15.0, 0.75 * (2 ** min(transient_errors - 1, 4)), max(0.05, deadline - now_m))
                time.sleep(backoff)
                continue
            transient_errors = 0
            transient_since = None
            if prompt_id in hist and isinstance(hist[prompt_id], dict):
                cand = hist[prompt_id]
                st_obj = cand.get("status") if isinstance(cand.get("status"), dict) else {}
                if str(st_obj.get("status_str") or "").lower() == "error":
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(st_obj.get('messages'), ensure_ascii=False)[:500]}")
                if _extract_history_outputs(cand) or st_obj.get("completed"):
                    entry = cand
                    break
        if entry is None:
            raise TimeoutError(f"Workflow {prompt_id} timed out after {int(timeout_sec)}s")

        descs = _extract_history_outputs(entry)
        saved: list[dict[str, Any]] = []
        base_out = Path(output_dir or os.environ.get("COMFY_OUTPUT_DIR") or DEFAULT_OUTPUT_DIR).expanduser()
        base_out.mkdir(parents=True, exist_ok=True)
        for desc in descs:
            qs = urllib.parse.urlencode(
                {"filename": desc["filename"], "subfolder": desc["subfolder"], "type": desc["type"]}
            )
            _st, raw, ctype = _http_request(
                "GET",
                f"{self.base_url}/view?{qs}",
                headers={"Authorization": f"Bearer {self.comfy_key}"},
                timeout=120.0,
            )
            dst = base_out / Path(desc["filename"]).name
            if dst.exists():
                dst = base_out / f"{dst.stem}_{secrets.token_hex(3)}{dst.suffix}"
            dst.write_bytes(raw)
            mime = (ctype.split(";", 1)[0].strip() if ctype else "") or (
                mimetypes.guess_type(dst.name)[0] or "application/octet-stream"
            )
            rec: dict[str, Any] = {
                "path": str(dst.resolve()),
                "bytes": len(raw),
                "kind": desc["kind"],
                "mime_type": mime,
                "url": f"{self.base_url}/view?{qs}",
            }
            if mime.startswith("image/"):
                rec["b64_json"] = base64.b64encode(raw).decode("ascii")
                dims = _probe_image_dimensions(raw)
                if dims:
                    rec["width"], rec["height"] = dims
            saved.append(rec)

        return {"prompt_id": prompt_id, "uploaded": uploaded_map, "files": saved}

    # --- Qwen3-ASR / Qwen3-TTS Audio APIs (/v1/audio/*) ---

    def list_voices(self) -> dict[str, Any]:
        return _http_json("GET", f"{self.base_url}/v1/audio/voices", api_key=self.api_key, timeout=30.0)

    def text_to_speech(
        self,
        text: str,
        *,
        model: str = "qwen3-tts",
        voice: str = "Vivian",
        language: str = "Auto",
        instructions: str = "",
        response_format: str = "mp3",
        speed: float = 1.0,
        reference_audio: str | None = None,
        reference_text: str = "",
        x_vector_only_mode: bool = False,
        output_path: str | None = None,
        timeout_sec: float = 300.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "qwen3-tts",
            "input": text,
            "voice": voice or "Vivian",
            "language": language or "Auto",
            "response_format": (response_format or "mp3").lower(),
            "speed": float(speed),
        }
        if instructions:
            payload["instructions"] = instructions
        if reference_audio:
            ref_p = Path(reference_audio).expanduser()
            if not ref_p.is_file():
                raise FileNotFoundError(f"reference_audio not found: {reference_audio}")
            payload["reference_audio"] = base64.b64encode(ref_p.read_bytes()).decode("ascii")
            if reference_text:
                payload["reference_text"] = reference_text
            if x_vector_only_mode:
                payload["x_vector_only_mode"] = True
            if payload["model"] == "qwen3-tts":
                payload["model"] = "qwen3-tts-clone"

        raw_body = json.dumps(payload, ensure_ascii=False).encode()
        status, body, ctype = _http_request(
            "POST",
            f"{self.base_url}/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            body=raw_body,
            timeout=timeout_sec,
        )
        if status != 200:
            raise RuntimeError(f"POST /v1/audio/speech failed (HTTP {status}): {body.decode('utf-8', 'replace')[:500]}")

        ext = payload["response_format"]
        if output_path:
            dst = Path(output_path).expanduser()
            dst.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = Path(tempfile.gettempdir()) / "qwen3_audio"
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / f"tts_{int(time.time())}_{secrets.token_hex(3)}.{ext}"
        dst.write_bytes(body)
        return {
            "path": str(dst.resolve()),
            "bytes": len(body),
            "format": ext,
            "content_type": ctype,
            "model": payload["model"],
        }

    def speech_to_text(
        self,
        audio_path: str,
        *,
        model: str = "qwen3-asr",
        language: str = "",
        response_format: str = "json",
        translate: bool = False,
        timeout_sec: float = 300.0,
    ) -> dict[str, Any]:
        if translate:
            raise ValueError(
                "Audio translation (/v1/audio/translations) is not supported by Qwen3-ASR "
                "(server returns HTTP 501); transcribe in the original language and translate the text instead."
            )
        src = Path(audio_path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"audio file not found: {audio_path}")
        endpoint = "/v1/audio/transcriptions"
        mime = mimetypes.guess_type(src.name)[0] or "application/octet-stream"
        fmt = response_format or "json"
        fields: dict[str, str] = {
            "model": model or "qwen3-asr",
            "response_format": fmt,
        }
        if language:
            fields["language"] = language
        mp_body, content_type = _build_multipart_body(
            fields,
            {"file": (src.name, src.read_bytes(), mime)},
        )
        status, body, ctype = _http_request(
            "POST",
            f"{self.base_url}{endpoint}",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": content_type,
            },
            body=mp_body,
            timeout=timeout_sec,
        )
        if status != 200:
            raise RuntimeError(f"POST {endpoint} failed (HTTP {status}): {body.decode('utf-8', 'replace')[:500]}")
        if fmt == "text":
            return {"text": body.decode("utf-8", "replace"), "content_type": ctype}
        return json.loads(body.decode("utf-8", "replace"))


# ----------------------------- MCP stdio Server -----------------------------

_DISCOVERY = (
    "Call comfy_status({}) once before each new media task "
    "(optionally pass include=['models','loras','voices','videos']). "
    "Use live model metadata: match task/endpoints/capabilities, skip assets_ready=false (missing=unknown), "
    "prefer default_for unless requested otherwise, and never silently substitute an unavailable requested model. "
    "Do not re-call on video polls or cancellation."
)

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "comfy_status",
        "description": "Live G4 models and optional LoRAs, TTS voices, or video jobs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "Full /v1/models/{id} details."},
                "include": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["models", "loras", "voices", "videos"]},
                    "description": "Default: models + active_videos.",
                },
                "compact": {"type": "boolean", "default": True, "description": "Trim non-media ops metadata."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "comfy_generate_image",
        "description": "Save PNG(s); optional preview ≤512 KiB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Chinese/English or tags per comfy_status.",
                },
                "model": {"type": "string", "default": "auto"},
                "size": {"type": "string", "description": "WxH or preset (3:4,9:16,16:9,portrait,landscape)."},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "steps": {"type": "integer"},
                "cfg": {"type": "number"},
                "seed": {"type": "integer"},
                "n": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
                "negative_prompt": {"type": "string"},
                "loras": {"type": "array", "items": {"type": "string"}, "description": "['name.safetensors:0.8']"},
                "raw_prompt": {"type": "boolean"},
                "output_path": {"type": "string"},
                "return_image": {"type": "boolean", "default": True},
                "detach": {"type": "boolean", "description": "Return img_ ID."},
                "force": {"type": "boolean"},
                "free_vram": {"type": "boolean", "default": False, "description": "Unload now (else 300s idle)."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfy_edit_image",
        "description": "Edit/inpaint to PNG, optional preview.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Local PNG/JPG/WEBP."},
                "prompt": {
                    "type": "string",
                    "description": "Chinese/English or model-specific tags.",
                },
                "model": {"type": "string", "default": "auto"},
                "reference_images": {"type": "array", "items": {"type": "string"}, "maxItems": 15, "description": "Extra H3 edit image paths."},
                "size": {"type": "string", "description": "H3 edit WxH."},
                "mask_path": {"type": "string", "description": "Mask PNG (alpha=0 or white)."},
                "mask_channel": {"type": "string", "enum": ["auto", "alpha", "red", "grayscale"], "default": "auto"},
                "denoise": {"type": "number", "minimum": 0.05, "maximum": 1.0, "description": "Default 0.60/0.75 inpaint."},
                "steps": {"type": "integer"},
                "cfg": {"type": "number"},
                "seed": {"type": "integer"},
                "negative_prompt": {"type": "string"},
                "loras": {"type": "array", "items": {"type": "string"}},
                "raw_prompt": {"type": "boolean"},
                "output_path": {"type": "string"},
                "return_image": {"type": "boolean", "default": True},
                "detach": {"type": "boolean", "description": "Return img_ ID."},
                "force": {"type": "boolean"},
                "free_vram": {"type": "boolean", "default": False, "description": "Unload now (else 300s idle)."},
            },
            "required": ["image_path", "prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfy_generate_video",
        "description": "Generate MP4 async (T2V/I2V). Check audio & t2i_to_i2v_chain in comfy_status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Natural-language scene, motion and camera per comfy_status.",
                },
                "model": {"type": "string", "default": "auto"},
                "image_path": {"type": "string", "description": "First image for I2V."},
                "last_image_path": {"type": "string", "description": "H3 FL2VA last frame."},
                "reference_images": {"type": "array", "items": {"type": "string"}, "maxItems": 9},
                "reference_videos": {"type": "array", "items": {"type": "string"}, "maxItems": 3, "description": "Ref2VA: 24 fps MP4, 2-15s each; 15s total."},
                "reference_audios": {"type": "array", "items": {"type": "string"}, "maxItems": 3, "description": "Ref2VA: 2-15s each; 15s total."},
                "size": {"type": "string", "description": "WxH or preset (720x1280,832x480,9:16,16:9,3:4)."},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "duration_sec": {"type": "number", "default": 5.0},
                "frames": {"type": "integer", "description": "4k+1 Wan / 8k+1 LTX / 17k+5 H3."},
                "fps": {"type": "integer"},
                "steps": {"type": "integer"},
                "cfg": {"type": "number"},
                "fast": {"type": "boolean", "default": False, "description": "Wan 4-step fast mode."},
                "style": {"type": "string", "enum": ["realistic", "anime"], "description": "Prefer first_frame_model."},
                "first_frame_prompt": {"type": "string"},
                "first_frame_model": {"type": "string"},
                "loras": {"type": "array", "items": {"type": "string"}, "description": "['name.safetensors:0.8:both']"},
                "lora_preset": {"type": "string", "enum": ["none", "nsfw", "anime", "anime_nsfw"]},
                "raw_prompt": {"type": "boolean"},
                "strength": {"type": "number", "default": 0.7, "description": "I2V strength 0..1."},
                "seed": {"type": "integer"},
                "negative_prompt": {"type": "string"},
                "video_vae": {"type": "string"},
                "output_path": {"type": "string"},
                "free_vram": {"type": "boolean", "description": "Override automatic model cache policy."},
                "timeout_sec": {"type": "number", "default": 3900},
                "detach": {"type": "boolean", "default": False, "description": "Return job_id; watch via comfy_video_job."},
                "force": {"type": "boolean", "default": False, "description": "Bypass duplicate attach."},
                "cancel_on_exit": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfy_extend_video",
        "description": "Multi-segment video via last-frame I2V chaining and ffmpeg stitching.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompts": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Per-segment prompts."},
                "image_path": {"type": "string", "description": "Segment-1 image."},
                "model": {"type": "string", "default": "auto"},
                "size": {"type": "string"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "segment_duration": {"type": "number", "default": 5.0},
                "fps": {"type": "integer"},
                "fast": {"type": "boolean", "default": False},
                "style": {"type": "string", "enum": ["realistic", "anime"]},
                "first_frame_model": {"type": "string"},
                "loras": {"type": "array", "items": {"type": "string"}},
                "lora_preset": {"type": "string"},
                "negative_prompt": {"type": "string"},
                "seed": {"type": "integer"},
                "output_path": {"type": "string"},
                "timeout_sec": {"type": "number"},
                "resume_dir": {"type": "string", "description": "Resume cache dir."},
                "force": {"type": "boolean", "default": False},
            },
            "required": ["prompts"],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfy_video_job",
        "description": "List image or video jobs, watch to download PNG/MP4, or cancel.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "watch", "cancel"]},
                "media": {"type": "string", "enum": ["video", "image"], "description": "list only (default video)."},
                "job_id": {"type": "string", "description": "For watch/cancel (img_..., vid_... or prompt_id)."},
                "active_only": {"type": "boolean", "default": True, "description": "list: active only."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10, "description": "list: max items."},
                "output_path": {"type": "string", "description": "watch: PNG/MP4 path."},
                "poll_interval": {"type": "number", "minimum": 0.1, "maximum": 60.0, "default": 2.0, "description": "watch: poll sec."},
                "wait_timeout": {"type": "number", "default": 3900, "description": "watch: timeout sec."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "comfy_run_workflow",
        "description": "Run ComfyUI API workflow JSON, optionally uploading placeholder images.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workflow": {"type": "object", "description": "node_id -> {class_type, inputs}."},
                "upload_images": {"type": "object", "additionalProperties": {"type": "string"}, "description": "placeholder -> local path."},
                "output_dir": {"type": "string"},
                "timeout_sec": {"type": "number", "default": 600},
                "return_images": {"type": "boolean", "default": True},
            },
            "required": ["workflow"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio_tts",
        "description": "Synthesize speech (/v1/audio/speech): CustomVoice, cloning (reference_audio), or VoiceDesign (instructions). See comfy_status(include=['voices']).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "model": {"type": "string", "default": "qwen3-tts"},
                "voice": {"type": "string", "default": "Vivian"},
                "language": {"type": "string", "default": "Auto"},
                "instructions": {"type": "string", "description": "Style or VoiceDesign persona."},
                "response_format": {"type": "string", "enum": ["mp3", "wav", "opus", "aac", "flac", "pcm"], "default": "mp3"},
                "speed": {"type": "number", "minimum": 0.25, "maximum": 4.0, "default": 1.0},
                "reference_audio": {"type": "string", "description": "Reference audio for cloning."},
                "reference_text": {"type": "string", "description": "Reference transcript."},
                "x_vector_only_mode": {"type": "boolean", "default": False},
                "output_path": {"type": "string"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio_stt",
        "description": "Transcribe audio (/v1/audio/transcriptions). Oversized results save locally and truncate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_path": {"type": "string", "description": "Local audio (wav/mp3/m4a/ogg/flac/webm)."},
                "language": {"type": "string", "description": "Language hint (zh,en,ja...)."},
                "response_format": {"type": "string", "enum": ["json", "text", "verbose_json"], "default": "json"},
            },
            "required": ["audio_path"],
            "additionalProperties": False,
        },
    },
]


def _strip_b64_for_text(obj: dict[str, Any], *, strip_prompt: bool = False) -> dict[str, Any]:
    clean = {k: v for k, v in obj.items() if not (strip_prompt and k == "prompt")}
    if isinstance(clean.get("files"), list):
        clean["files"] = [
            {k: v for k, v in f.items() if k != "b64_json"}
            for f in clean["files"]
            if isinstance(f, dict)
        ]
    return clean


def _read_int_env(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _build_image_mcp_content(
    res: dict[str, Any],
    *,
    allow_inline: bool,
    strip_prompt: bool = False,
) -> list[dict[str, Any]]:
    """Build compact JSON summary + budget-capped inline image blocks (preventing base64 context blowups)."""
    max_single = _read_int_env("COMFY_MCP_MAX_IMAGE_BYTES", DEFAULT_MCP_MAX_IMAGE_BYTES, minimum=0)
    max_total = _read_int_env("COMFY_MCP_MAX_TOTAL_IMAGE_BYTES", DEFAULT_MCP_MAX_TOTAL_IMAGE_BYTES, minimum=0)
    max_count = _read_int_env("COMFY_MCP_MAX_INLINE_IMAGES", DEFAULT_MCP_MAX_INLINE_IMAGES, minimum=0)

    summary = {k: v for k, v in res.items() if k != "files" and not (strip_prompt and k == "prompt")}
    top_w = res.get("width")
    top_h = res.get("height")
    image_blocks: list[dict[str, Any]] = []
    clean_files: list[dict[str, Any]] = []
    inlined_count = 0
    inlined_bytes = 0

    for f in res.get("files") or []:
        if not isinstance(f, dict):
            continue
        meta = {k: v for k, v in f.items() if k != "b64_json"}
        b64 = str(f.get("b64_json") or "")
        mime = str(f.get("mime_type") or "")
        is_image = bool(b64) and (not mime or mime.startswith("image/"))

        if is_image:
            if ("width" not in meta or "height" not in meta) and b64:
                try:
                    dims = _probe_image_dimensions(base64.b64decode(b64[:65536] + "==="))
                except Exception:  # noqa: BLE001
                    dims = None
                if dims:
                    meta.setdefault("width", dims[0])
                    meta.setdefault("height", dims[1])
                else:
                    if top_w is not None:
                        meta.setdefault("width", top_w)
                    if top_h is not None:
                        meta.setdefault("height", top_h)

            img_bytes = int(f.get("bytes") or 0)
            if img_bytes <= 0:
                img_bytes = (len(b64) * 3) // 4

            if allow_inline:
                skip_reason = ""
                if inlined_count >= max_count:
                    skip_reason = "max_inline_images_reached"
                elif img_bytes > max_single:
                    skip_reason = "exceeds_max_image_bytes"
                elif inlined_bytes + img_bytes > max_total:
                    skip_reason = "exceeds_total_image_budget"

                if skip_reason:
                    meta["inline_image"] = False
                    meta["inline_skipped_reason"] = skip_reason
                else:
                    meta["inline_image"] = True
                    inlined_count += 1
                    inlined_bytes += img_bytes
                    image_blocks.append({"type": "image", "data": b64, "mimeType": mime or "image/png"})
        clean_files.append(meta)

    if isinstance(res.get("files"), list):
        summary["files"] = clean_files
    return [{"type": "text", "text": _compact_json(summary)}, *image_blocks]


def _format_stt_mcp_text(res: dict[str, Any]) -> str:
    """Serialize STT output compactly; save oversized results to disk and return a clear truncated view."""
    max_chars = _read_int_env("COMFY_MCP_MAX_STT_CHARS", DEFAULT_MCP_MAX_STT_CHARS, minimum=512)
    compact_full = _compact_json(res)
    if len(compact_full) <= max_chars:
        return compact_full

    out_dir_env = os.environ.get("COMFY_OUTPUT_DIR")
    out_dir = Path(out_dir_env).expanduser() if out_dir_env else (Path(tempfile.gettempdir()) / "qwen3_audio")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_path = out_dir / f"stt_{int(time.time())}_{secrets.token_hex(4)}.json"
    _atomic_write_bytes(saved_path, (json.dumps(res, ensure_ascii=False, indent=2) + "\n").encode())

    summary: dict[str, Any] = {
        "truncated": True,
        "total_chars": len(compact_full),
        "max_chars": max_chars,
        "full_output_path": str(saved_path.resolve()),
    }
    for key in ("language", "duration", "task", "content_type"):
        if key in res and res[key] is not None:
            summary[key] = res[key]
    if isinstance(res.get("segments"), list):
        summary["segments_count"] = len(res["segments"])
    if isinstance(res.get("words"), list):
        summary["words_count"] = len(res["words"])

    full_text = res.get("text")
    if isinstance(full_text, str):
        overhead = len(_compact_json(summary))
        budget = max(64, max_chars - overhead - 80)
        if len(full_text) > budget:
            summary["text"] = full_text[:budget] + "...[truncated]"
            summary["text_truncated"] = True
        else:
            summary["text"] = full_text
        encoded = _compact_json(summary)
        while len(encoded) > max_chars and len(summary["text"]) > 32:
            shrink = max(32, len(summary["text"]) - (len(encoded) - max_chars) - 32)
            summary["text"] = full_text[:shrink] + "...[truncated]"
            summary["text_truncated"] = True
            encoded = _compact_json(summary)
        return encoded
    return _compact_json(summary)


def _handle_video_job(client: ComfyMediaClient, args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action") or "").strip().lower()
    if action == "list":
        return client.list_videos(
            **({"media": args["media"]} if "media" in args else {}),
            active_only=bool(args.get("active_only", True)),
            limit=int(args.get("limit", 10)),
        )
    if action == "watch":
        job_id = str(args.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("job_id is required when action='watch'")
        raw_timeout = args.get("wait_timeout") if args.get("wait_timeout") is not None else args.get("timeout_sec")
        poll_interval = float(args["poll_interval"]) if args.get("poll_interval") is not None else 2.0
        return _strip_b64_for_text(
            client.watch_video(
                job_id,
                output_path=args.get("output_path"),
                timeout_sec=float(raw_timeout) if raw_timeout is not None else None,
                poll_interval=poll_interval,
            )
        )
    if action == "cancel":
        job_id = str(args.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("job_id is required when action='cancel'")
        return client.cancel_video(job_id)
    raise ValueError(f"Unsupported comfy_video_job action: {action!r} (expected 'list', 'watch', or 'cancel')")


def dispatch_mcp_request(
    req: dict[str, Any],
    *,
    client_factory: Any,
) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP message; return response dict or None for notifications."""
    req_id = req.get("id")
    method = str(req.get("method") or "")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    if "id" not in req or method.startswith("notifications/"):
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        proto = str(params.get("protocolVersion") or "2024-11-05")
        return ok(
            {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "instructions": _DISCOVERY,
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
        )
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": MCP_TOOLS})
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            client: ComfyMediaClient = client_factory()
            content: list[dict[str, Any]] = []
            if name == "comfy_status":
                inc = args.get("include")
                inc_list = list(inc) if isinstance(inc, list) else None
                res = client.status(
                    model_id=args.get("model_id"),
                    include=inc_list,
                    compact=bool(args.get("compact", True)),
                )
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "comfy_list_loras":
                # Legacy alias retained for 100% backwards compatibility
                res = client.list_loras()
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "comfy_generate_image":
                res = client.generate_image(
                    str(args["prompt"]),
                    model=str(args.get("model") or "auto"),
                    size=args.get("size"),
                    width=int(args["width"]) if args.get("width") is not None else None,
                    height=int(args["height"]) if args.get("height") is not None else None,
                    steps=int(args["steps"]) if args.get("steps") is not None else None,
                    cfg=float(args["cfg"]) if args.get("cfg") is not None else None,
                    seed=int(args["seed"]) if args.get("seed") is not None else None,
                    n=int(args.get("n", 1)),
                    negative_prompt=str(args.get("negative_prompt") or ""),
                    loras=args.get("loras"),
                    raw_prompt=bool(args.get("raw_prompt", False)),
                    output_path=args.get("output_path"),
                    free_vram=bool(args.get("free_vram", False)),
                    detach=bool(args.get("detach")), force=bool(args.get("force")),
                )
                content = _build_image_mcp_content(
                    res,
                    allow_inline=bool(args.get("return_image", True)),
                    strip_prompt=True,
                )
            elif name == "comfy_edit_image":
                res = client.edit_image(
                    str(args["image_path"]),
                    str(args["prompt"]),
                    model=str(args.get("model") or "auto"),
                    size=args.get("size"), reference_images=args.get("reference_images"),
                    mask_path=args.get("mask_path"),
                    mask_channel=str(args.get("mask_channel") or ""),
                    denoise=float(args["denoise"]) if args.get("denoise") is not None else None,
                    steps=int(args["steps"]) if args.get("steps") is not None else None,
                    cfg=float(args["cfg"]) if args.get("cfg") is not None else None,
                    seed=int(args["seed"]) if args.get("seed") is not None else None,
                    negative_prompt=str(args.get("negative_prompt") or ""),
                    loras=args.get("loras"),
                    raw_prompt=bool(args.get("raw_prompt", False)),
                    output_path=args.get("output_path"),
                    free_vram=bool(args.get("free_vram", False)),
                    detach=bool(args.get("detach")), force=bool(args.get("force")),
                )
                content = _build_image_mcp_content(
                    res,
                    allow_inline=bool(args.get("return_image", True)),
                    strip_prompt=True,
                )
            elif name == "comfy_generate_video":
                res = client.generate_video(
                    str(args["prompt"]),
                    last_image_path=args.get("last_image_path"), reference_images=args.get("reference_images"),
                    reference_videos=args.get("reference_videos"), reference_audios=args.get("reference_audios"),
                    model=str(args.get("model") or "auto"),
                    image_path=args.get("image_path"),
                    size=args.get("size"),
                    width=int(args["width"]) if args.get("width") is not None else None,
                    height=int(args["height"]) if args.get("height") is not None else None,
                    duration_sec=float(args.get("duration_sec", 5.0)),
                    frames=int(args["frames"]) if args.get("frames") is not None else None,
                    fps=int(args["fps"]) if args.get("fps") is not None else None,
                    steps=int(args["steps"]) if args.get("steps") is not None else None,
                    cfg=float(args["cfg"]) if args.get("cfg") is not None else None,
                    fast=bool(args.get("fast", False)),
                    style=str(args.get("style") or ""),
                    first_frame_prompt=str(args.get("first_frame_prompt") or ""),
                    first_frame_model=str(args.get("first_frame_model") or ""),
                    loras=args.get("loras"),
                    lora_preset=str(args.get("lora_preset") or ""),
                    raw_prompt=bool(args.get("raw_prompt", False)),
                    strength=float(args.get("strength", 0.7)),
                    seed=int(args["seed"]) if args.get("seed") is not None else None,
                    negative_prompt=str(args.get("negative_prompt") or ""),
                    video_vae=str(args.get("video_vae") or ""),
                    output_path=args.get("output_path"),
                    free_vram=bool(args["free_vram"]) if "free_vram" in args else None,
                    timeout_sec=float(args["timeout_sec"]) if args.get("timeout_sec") is not None else None,
                    detach=bool(args.get("detach", False)),
                    force=bool(args.get("force", False)),
                    cancel_on_exit=bool(args.get("cancel_on_exit", False)),
                )
                content.append({"type": "text", "text": _compact_json(_strip_b64_for_text(res))})
            elif name == "comfy_video_job":
                res = _handle_video_job(client, args)
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "comfy_list_videos":
                # Legacy alias -> comfy_video_job(action="list")
                res = _handle_video_job(client, {"action": "list", **args})
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "comfy_watch_video":
                # Legacy alias -> comfy_video_job(action="watch")
                res = _handle_video_job(client, {"action": "watch", **args})
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "comfy_cancel_video":
                # Legacy alias -> comfy_video_job(action="cancel")
                res = _handle_video_job(client, {"action": "cancel", **args})
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "comfy_extend_video":
                res = client.extend_video(
                    list(args["prompts"]),
                    image_path=args.get("image_path"),
                    model=str(args.get("model") or "auto"),
                    size=args.get("size"),
                    width=int(args["width"]) if args.get("width") is not None else None,
                    height=int(args["height"]) if args.get("height") is not None else None,
                    segment_duration=float(args.get("segment_duration", 5.0)),
                    fps=int(args["fps"]) if args.get("fps") is not None else None,
                    fast=bool(args.get("fast", False)),
                    style=str(args.get("style") or ""),
                    first_frame_model=str(args.get("first_frame_model") or ""),
                    loras=args.get("loras"),
                    lora_preset=str(args.get("lora_preset") or ""),
                    negative_prompt=str(args.get("negative_prompt") or ""),
                    seed=int(args["seed"]) if args.get("seed") is not None else None,
                    output_path=args.get("output_path"),
                    timeout_sec=float(args["timeout_sec"]) if args.get("timeout_sec") is not None else None,
                    resume_dir=args.get("resume_dir"),
                    force=bool(args.get("force", False)),
                )
                content.append({"type": "text", "text": _compact_json(_strip_b64_for_text(res))})
            elif name == "comfy_run_workflow":
                res = client.run_workflow(
                    args["workflow"],
                    upload_images=args.get("upload_images"),
                    output_dir=args.get("output_dir"),
                    timeout_sec=float(args.get("timeout_sec", 600.0)),
                )
                content = _build_image_mcp_content(
                    res,
                    allow_inline=bool(args.get("return_images", True)),
                    strip_prompt=False,
                )
            elif name == "audio_list_voices":
                # Legacy alias retained for 100% backwards compatibility
                res = client.list_voices()
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "audio_tts":
                res = client.text_to_speech(
                    str(args["text"]),
                    model=str(args.get("model") or "qwen3-tts"),
                    voice=str(args.get("voice") or "Vivian"),
                    language=str(args.get("language") or "Auto"),
                    instructions=str(args.get("instructions") or ""),
                    response_format=str(args.get("response_format") or "mp3"),
                    speed=float(args.get("speed", 1.0)),
                    reference_audio=args.get("reference_audio"),
                    reference_text=str(args.get("reference_text") or ""),
                    x_vector_only_mode=bool(args.get("x_vector_only_mode", False)),
                    output_path=args.get("output_path"),
                )
                content.append({"type": "text", "text": _compact_json(res)})
            elif name == "audio_stt":
                if args.get("translate"):
                    raise ValueError(
                        "audio_stt no longer supports 'translate' (Qwen3-ASR returns HTTP 501 on /v1/audio/translations); "
                        "transcribe first and translate the text instead."
                    )
                res = client.speech_to_text(
                    str(args["audio_path"]),
                    language=str(args.get("language") or ""),
                    response_format=str(args.get("response_format") or "json"),
                )
                content.append({"type": "text", "text": _format_stt_mcp_text(res)})
            else:
                return err(-32601, f"Unknown tool: {name}")
            return ok({"content": content, "isError": False})
        except Exception as exc:  # noqa: BLE001
            return ok({"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True})

    return err(-32601, f"Method not found: {method}")


def run_mcp_stdio(args: argparse.Namespace) -> int:
    """Run MCP JSON-RPC 2.0 server over stdin/stdout (auto-supporting NDJSON and Content-Length framing)."""
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    cached_conn_sig: tuple[str, str, str] | None = None
    cached_client: ComfyMediaClient | None = None

    def make_client() -> ComfyMediaClient:
        nonlocal cached_conn_sig, cached_client
        sig = resolve_connection(
            base_url=args.base_url,
            api_key=args.api_key,
            comfy_key=args.comfy_key,
            env_file=args.env_file,
        )
        if cached_client is None or cached_conn_sig != sig:
            cached_client = ComfyMediaClient(*sig)
            cached_conn_sig = sig
        return cached_client

    def write_msg(payload: dict[str, Any], framed: bool) -> None:
        raw = _compact_json(payload).encode()
        if framed:
            stdout_buf.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
        else:
            stdout_buf.write(raw + b"\n")
        stdout_buf.flush()

    while True:
        line = stdin_buf.readline()
        if not line:
            return 0
        stripped = line.strip()
        if not stripped:
            continue

        framed = False
        body = b""
        if b":" in stripped and not stripped.startswith((b"{", b"[")):
            framed = True
            headers = [stripped]
            while True:
                hdr = stdin_buf.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
                headers.append(hdr.strip())
            length = None
            for h in headers:
                if h.lower().startswith(b"content-length:"):
                    try:
                        length = int(h.split(b":", 1)[1].strip())
                    except ValueError:
                        length = None
                    break
            if length is None or length < 0:
                write_msg({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}}, framed)
                continue
            chunks: list[bytes] = []
            remaining = length
            while remaining > 0:
                chunk = stdin_buf.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            body = b"".join(chunks)
            if len(body) < length and not body:
                return 0
        else:
            body = stripped

        try:
            req = json.loads(body.decode("utf-8"))
        except ValueError as exc:
            write_msg({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}, framed)
            continue

        if isinstance(req, dict):
            resp = dispatch_mcp_request(req, client_factory=make_client)
            if resp is not None:
                write_msg(resp, framed)
        elif isinstance(req, list):
            responses: list[dict[str, Any]] = []
            for item in req:
                if not isinstance(item, dict):
                    responses.append({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
                    continue
                resp_item = dispatch_mcp_request(item, client_factory=make_client)
                if resp_item is not None:
                    responses.append(resp_item)
            if responses:
                write_msg(responses, framed)  # type: ignore[arg-type]
        else:
            write_msg({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}, framed)


def run_self_test() -> int:
    def _make_fake_png(width: int, height: int, total_bytes: int = 64) -> bytes:
        hdr = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x06\x00\x00\x00"
        pad = max(0, total_bytes - len(hdr))
        return hdr + (b"\x00" * pad)

    with tempfile.TemporaryDirectory(prefix="comfy_media_test_") as td:
        # 1) .env resolution + (path, mtime_ns, size) cache hit & invalidation
        envp = Path(td) / ".env"
        envp.write_text('PUBLIC_HOST="demo.example.com"\nBASALT_KEY=test-key-123\n', encoding="utf-8")
        old_env = {
            k: os.environ.pop(k, None)
            for k in (
                "COMFY_API_BASE",
                "COMFY_API_KEY",
                "PUBLIC_URL",
                "PUBLIC_HOST",
                "BASALT_KEY",
                "COMFYUI_KEY",
                "COMFY_MCP_MAX_IMAGE_BYTES",
                "COMFY_MCP_MAX_TOTAL_IMAGE_BYTES",
                "COMFY_MCP_MAX_INLINE_IMAGES",
                "COMFY_MCP_MAX_STT_CHARS",
                "COMFY_OUTPUT_DIR",
            )
        }
        try:
            reads_before = _ENV_FILE_DISK_READS
            u, k, ck = resolve_connection(env_file=str(envp))
            assert u == "https://demo.example.com", f"unexpected url: {u}"
            assert k == "test-key-123" and ck == "test-key-123"
            reads_after_first = _ENV_FILE_DISK_READS
            assert reads_after_first == reads_before + 1
            # Second call with unchanged file must hit cache (0 extra disk reads)
            u2, k2, _ = resolve_connection(env_file=str(envp))
            assert u2 == u and k2 == k and _ENV_FILE_DISK_READS == reads_after_first
            # Updating file size/mtime invalidates cache and reloads cleanly
            envp.write_text('PUBLIC_HOST="demo2.example.com"\nBASALT_KEY=test-key-4567\n', encoding="utf-8")
            u3, k3, _ = resolve_connection(env_file=str(envp))
            assert u3 == "https://demo2.example.com" and k3 == "test-key-4567"
            assert _ENV_FILE_DISK_READS == reads_after_first + 1
        finally:
            for k_env, v_env in old_env.items():
                if v_env is not None:
                    os.environ[k_env] = v_env

        # 2) Schema hygiene, 9-tool consolidation, token footprint, and zero-trap assertions
        tiny_png_bytes = _make_fake_png(896, 1152, 64)
        tiny_png = base64.b64encode(tiny_png_bytes).decode("ascii")
        recorded_calls: list[tuple[str, dict[str, Any]]] = []

        class _FakeClient:
            def status(
                self,
                *,
                model_id: str | None = None,
                include: list[str] | None = None,
                compact: bool = True,
            ) -> dict[str, Any]:
                recorded_calls.append(("status", {"model_id": model_id, "include": include, "compact": compact}))
                if model_id:
                    return {
                        "base_url": "https://demo.example.com",
                        "model": {"id": model_id, "task": "video", "comfyui": {"assets_ready": True}},
                    }
                if compact:
                    out: dict[str, Any] = {
                        "base_url": "https://demo.example.com",
                        "models": [
                            _summarize_model_compact(
                                {
                                    "id": "wan2.2-hq",
                                    "task": "video_generation",
                                    "default_for": ["video"],
                                    "endpoints": ["/v1/videos/generations"],
                                    "comfyui": {"assets_ready": True},
                                }
                            )
                        ],
                        "other_models": ["qwen4"],
                    }
                    if include and "loras" in include:
                        out["loras"] = [{"name": "style.safetensors"}]
                    if include and "voices" in include:
                        out["voices"] = {"voices": [{"id": "Vivian"}]}
                    if include and "videos" in include:
                        out["videos"] = {"active_count": 1, "data": [{"id": "vid_live1", "status": "running"}]}
                    return out
                return {
                    "base_url": "https://demo.example.com",
                    "models": ["qwen4", "qwen-image-2.1", "wan2.2-hq"],
                    "model_details": [
                        _summarize_model_entry(
                            {
                                "id": "qwen4",
                                "max_model_len": 1048576,
                                "weights": {"quantization": "NVFP4", "ple_quantization": "Q8_0"},
                                "basalt": {"kv": "nvfp4"},
                                "ignored_internal": "drop-me",
                            }
                        ),
                        _summarize_model_entry(
                            {
                                "id": "wan2.2-hq",
                                "task": "video",
                                "default_for": ["video"],
                                "comfyui": {"assets_ready": True},
                            }
                        ),
                    ],
                }

            def list_loras(self) -> dict[str, Any]:
                recorded_calls.append(("list_loras", {}))
                return {"base_url": "https://demo.example.com", "loras": [{"name": "style.safetensors"}]}

            def generate_image(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("generate_image", {"prompt": prompt, **kwargs}))
                count = int(kwargs.get("n", 1))
                w = int(kwargs.get("width") or 1024)
                h = int(kwargs.get("height") or 1024)
                files: list[dict[str, Any]] = []
                for idx in range(count):
                    p = Path(td) / f"out_{idx}.png"
                    p.write_bytes(tiny_png_bytes)
                    files.append(
                        {
                            "path": str(p),
                            "bytes": 200000 if count > 1 else len(tiny_png_bytes),
                            "width": w,
                            "height": h,
                            "b64_json": tiny_png,
                            "mime_type": "image/png",
                        }
                    )
                return {"model": "qwen-image-2.1", "width": w, "height": h, "seed": 42, "prompt": prompt, "files": files}

            def edit_image(self, image_path: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("edit_image", {"image_path": image_path, "prompt": prompt, **kwargs}))
                p = Path(td) / "edit.png"
                p.write_bytes(tiny_png_bytes)
                return {
                    "model": "qwen-image-2.1",
                    "seed": 7,
                    "denoise": 0.6,
                    "prompt": prompt,
                    "files": [
                        {
                            "path": str(p),
                            "bytes": len(tiny_png_bytes),
                            "width": 896,
                            "height": 1152,
                            "b64_json": tiny_png,
                            "mime_type": "image/png",
                        }
                    ],
                }

            def generate_video(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("generate_video", {"prompt": prompt, **kwargs}))
                if kwargs.get("detach"):
                    return {"id": "vid_detached1", "status": "queued", "poll_url": "/v1/videos/generations/vid_detached1"}
                return {"model": "wan2.2-hq", "mode": "t2i->i2v", "files": [{"path": str(Path(td) / "v.mp4"), "bytes": 99}]}

            def list_videos(self, *, active_only: bool = True, limit: int = 10) -> dict[str, Any]:
                recorded_calls.append(("list_videos", {"active_only": active_only, "limit": limit}))
                items = [
                    {"id": "vid_live1", "status": "running"},
                    {"id": "vid_done1", "status": "completed"},
                    {"id": "vid_done2", "status": "completed"},
                ]
                filtered = [j for j in items if j["status"] in _VIDEO_ACTIVE_STATUSES] if active_only else items
                return {
                    "object": "list",
                    "active_only": active_only,
                    "limit": limit,
                    "active_count": 1,
                    "data": filtered[:limit],
                }

            def watch_video(self, job_id: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("watch_video", {"job_id": job_id, **kwargs}))
                return {"id": job_id, "model": "wan2.2-hq", "files": [{"path": str(Path(td) / "watched.mp4"), "bytes": 99}]}

            def cancel_video(self, job_id: str) -> dict[str, Any]:
                recorded_calls.append(("cancel_video", {"job_id": job_id}))
                return {"id": job_id, "status": "cancelling", "cancelled": True}

            def extend_video(self, prompts: list[str], **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("extend_video", {"prompts": prompts, **kwargs}))
                return {"model": "wan2.2-hq", "total_segments": len(prompts), "files": [{"path": str(Path(td) / "ext.mp4"), "bytes": 199}]}

            def run_workflow(self, workflow: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("run_workflow", {"workflow": workflow, **kwargs}))
                return {
                    "prompt_id": "wf_1",
                    "uploaded": {},
                    "files": [
                        {"path": str(Path(td) / "wf0.png"), "bytes": 300000, "width": 512, "height": 512, "mime_type": "image/png", "b64_json": tiny_png},
                        {"path": str(Path(td) / "wf1.png"), "bytes": 300000, "width": 512, "height": 512, "mime_type": "image/png", "b64_json": tiny_png},
                    ],
                }

            def list_voices(self) -> dict[str, Any]:
                recorded_calls.append(("list_voices", {}))
                return {"object": "list", "voices": [{"id": "Vivian"}], "voice_cloning": True, "voice_design": True}

            def text_to_speech(self, text: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("text_to_speech", {"text": text, **kwargs}))
                return {"path": str(Path(td) / "tts.mp3"), "bytes": 12, "format": "mp3", "model": kwargs.get("model") or "qwen3-tts"}

            def speech_to_text(self, audio_path: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("speech_to_text", {"audio_path": audio_path, **kwargs}))
                if audio_path == "huge.mp3":
                    return {
                        "language": "Chinese",
                        "duration": 3600.0,
                        "text": "这是一段超长语音转写内容。" * 2000,
                        "segments": [{"id": i, "start": float(i), "end": float(i + 1), "text": "片段"} for i in range(400)],
                    }
                return {"text": "hello", "language": "English"}

        init_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            client_factory=_FakeClient,
        )
        assert init_resp and init_resp["result"]["protocolVersion"] == "2025-03-26"
        assert init_resp["result"]["serverInfo"]["version"] == SERVER_VERSION
        assert "comfy_status" in init_resp["result"]["instructions"]
        assert dispatch_mcp_request({"jsonrpc": "2.0", "method": "notifications/initialized"}, client_factory=_FakeClient) is None

        list_resp = dispatch_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, client_factory=_FakeClient)
        tools_list = list_resp["result"]["tools"]
        tool_names = [t["name"] for t in tools_list]
        assert tool_names == [
            "comfy_status",
            "comfy_generate_image",
            "comfy_edit_image",
            "comfy_generate_video",
            "comfy_extend_video",
            "comfy_video_job",
            "comfy_run_workflow",
            "audio_tts",
            "audio_stt",
        ]
        tools_by_name = {t["name"]: t for t in tools_list}
        tools_compact_chars = len(_compact_json(tools_list))
        assert tools_compact_chars < 9000, f"expected compact MCP_TOOLS schema < 9000 chars, got {tools_compact_chars}"

        for tool in tools_list:
            schema = tool["inputSchema"]
            assert schema.get("additionalProperties") is False, f"{tool['name']} missing additionalProperties: False"
            assert not tool["description"].startswith("First call comfy_status({})"), f"duplicate preflight in {tool['name']}"
            props = schema.get("properties") or {}
            # Never put dynamic model IDs in static enums (breaks prompt cache stability)
            for model_key in ("model", "model_id", "first_frame_model"):
                if model_key in props:
                    assert "enum" not in props[model_key], f"dynamic field {tool['name']}.{model_key} must not have static enum"

        assert "translate" not in tools_by_name["audio_stt"]["inputSchema"]["properties"]
        assert tools_by_name["audio_stt"]["inputSchema"]["properties"]["response_format"]["enum"] == ["json", "text", "verbose_json"]
        assert tools_by_name["audio_tts"]["inputSchema"]["properties"]["response_format"]["enum"] == ["mp3", "wav", "opus", "aac", "flac", "pcm"]
        assert tools_by_name["comfy_edit_image"]["inputSchema"]["properties"]["mask_channel"]["enum"] == ["auto", "alpha", "red", "grayscale"]
        assert tools_by_name["comfy_video_job"]["inputSchema"]["properties"]["action"]["enum"] == ["list", "watch", "cancel"]
        assert tools_by_name["comfy_status"]["inputSchema"]["properties"]["include"]["items"]["enum"] == ["models", "loras", "voices", "videos"]
        fv_desc = tools_by_name["comfy_generate_image"]["inputSchema"]["properties"]["free_vram"]["description"]
        assert "300s" in fv_desc and "60s" not in fv_desc
        assert "English prompt" not in tools_by_name["comfy_edit_image"]["inputSchema"]["properties"]["prompt"]["description"]
        assert "Chinese/English" in tools_by_name["comfy_edit_image"]["inputSchema"]["properties"]["prompt"]["description"]
        assert "Natural-language" in tools_by_name["comfy_generate_video"]["inputSchema"]["properties"]["prompt"]["description"]

        # 3) comfy_status compact/include/model_id + compact JSON output checks
        st_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "comfy_status", "arguments": {"include": ["models", "loras", "voices", "videos"]}}},
            client_factory=_FakeClient,
        )
        st_text = st_resp["result"]["content"][0]["text"]
        assert "\n  " not in st_text, "MCP text output must use compact JSON"
        st_json = json.loads(st_text)
        assert "model_details" not in st_json and st_json["models"][0]["id"] == "wan2.2-hq"
        assert st_json["loras"] and st_json["voices"] and st_json["videos"]
        assert recorded_calls[-1] == ("status", {"model_id": None, "include": ["models", "loras", "voices", "videos"], "compact": True})

        st_full = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 211, "method": "tools/call", "params": {"name": "comfy_status", "arguments": {"compact": False}}},
            client_factory=_FakeClient,
        )
        st_full_json = json.loads(st_full["result"]["content"][0]["text"])
        assert st_full_json["models"] == ["qwen4", "qwen-image-2.1", "wan2.2-hq"]
        assert st_full_json["model_details"][0]["weights"]["ple_quantization"] == "Q8_0"
        assert "ignored_internal" not in st_full_json["model_details"][0]

        st_one = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {"name": "comfy_status", "arguments": {"model_id": "wan2.2-hq"}}},
            client_factory=_FakeClient,
        )
        assert json.loads(st_one["result"]["content"][0]["text"])["model"]["comfyui"]["assets_ready"] is True

        # 4) generate_image / edit_image: no prompt echo, compact JSON, inline base64 budget enforcement
        call_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "comfy_generate_image", "arguments": {"prompt": "a red panda secret prompt", "width": 896, "height": 1152}},
            },
            client_factory=_FakeClient,
        )
        assert not call_resp["result"]["isError"]
        blocks = call_resp["result"]["content"]
        assert len(blocks) == 2 and blocks[0]["type"] == "text" and blocks[1]["type"] == "image"
        assert "\n  " not in blocks[0]["text"]
        assert "b64_json" not in blocks[0]["text"]
        assert "a red panda secret prompt" not in blocks[0]["text"]
        gen_meta = json.loads(blocks[0]["text"])
        assert "prompt" not in gen_meta and gen_meta["files"][0]["inline_image"] is True
        assert blocks[1]["data"] == tiny_png

        # Multi-image default cap: only 1st image inlined, remaining keep local path + dimensions
        multi_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {"name": "comfy_generate_image", "arguments": {"prompt": "batch test", "n": 3, "width": 640, "height": 960}},
            },
            client_factory=_FakeClient,
        )
        m_blocks = multi_resp["result"]["content"]
        assert len(m_blocks) == 2, f"expected 1 text + 1 inline image by default, got {len(m_blocks)}"
        m_json = json.loads(m_blocks[0]["text"])
        assert len(m_json["files"]) == 3
        assert m_json["files"][0]["inline_image"] is True
        assert m_json["files"][1]["inline_image"] is False and m_json["files"][1]["inline_skipped_reason"] == "max_inline_images_reached"
        assert m_json["files"][1]["width"] == 640 and m_json["files"][1]["height"] == 960 and m_json["files"][1]["path"]

        # Total budget cap when COMFY_MCP_MAX_INLINE_IMAGES allows multiple images (3x200KB > 512KB -> only 2 inlined)
        os.environ["COMFY_MCP_MAX_INLINE_IMAGES"] = "4"
        os.environ["COMFY_MCP_MAX_TOTAL_IMAGE_BYTES"] = "524288"
        try:
            tot_resp = dispatch_mcp_request(
                {
                    "jsonrpc": "2.0",
                    "id": 32,
                    "method": "tools/call",
                    "params": {"name": "comfy_generate_image", "arguments": {"prompt": "budget test", "n": 3}},
                },
                client_factory=_FakeClient,
            )
            t_blocks = tot_resp["result"]["content"]
            assert len(t_blocks) == 3, f"expected 1 text + 2 inline images under 512KiB total budget, got {len(t_blocks)}"
            t_json = json.loads(t_blocks[0]["text"])
            assert t_json["files"][0]["inline_image"] is True and t_json["files"][1]["inline_image"] is True
            assert t_json["files"][2]["inline_image"] is False and t_json["files"][2]["inline_skipped_reason"] == "exceeds_total_image_budget"
        finally:
            os.environ.pop("COMFY_MCP_MAX_INLINE_IMAGES", None)
            os.environ.pop("COMFY_MCP_MAX_TOTAL_IMAGE_BYTES", None)

        # Single image exceeding default 512KiB limit is skipped with clear reason
        oversized_blocks = _build_image_mcp_content(
            {"model": "qwen-image-2.1", "files": [{"path": "/tmp/big.png", "bytes": 600000, "width": 1024, "height": 1024, "b64_json": tiny_png, "mime_type": "image/png"}]},
            allow_inline=True,
            strip_prompt=True,
        )
        assert len(oversized_blocks) == 1
        ov_json = json.loads(oversized_blocks[0]["text"])
        assert ov_json["files"][0]["inline_image"] is False and ov_json["files"][0]["inline_skipped_reason"] == "exceeds_max_image_bytes"

        # Multi-output workflow respects default 1-image inline cap & total budget
        wf_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 33, "method": "tools/call", "params": {"name": "comfy_run_workflow", "arguments": {"workflow": {"1": {"class_type": "SaveImage", "inputs": {}}}}}},
            client_factory=_FakeClient,
        )
        assert len(wf_resp["result"]["content"]) == 2
        wf_json = json.loads(wf_resp["result"]["content"][0]["text"])
        assert wf_json["files"][0]["inline_image"] is True and wf_json["files"][1]["inline_image"] is False

        edit_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "comfy_edit_image",
                    "arguments": {"image_path": "a.png", "prompt": "refine lighting 中文测试", "mask_channel": "red"},
                },
            },
            client_factory=_FakeClient,
        )
        assert not edit_resp["result"]["isError"]
        assert "refine lighting" not in edit_resp["result"]["content"][0]["text"]
        assert recorded_calls[-1][1]["mask_channel"] == "red"

        vid_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "comfy_generate_video",
                    "arguments": {
                        "prompt": "slow dolly shot",
                        "steps": 24,
                        "cfg": 4.0,
                        "first_frame_model": "noobai-xl",
                        "video_vae": "custom_vae.safetensors",
                    },
                },
            },
            client_factory=_FakeClient,
        )
        assert not vid_resp["result"]["isError"]
        assert recorded_calls[-1][1]["steps"] == 24
        assert recorded_calls[-1][1]["cfg"] == 4.0
        assert recorded_calls[-1][1]["first_frame_model"] == "noobai-xl"
        assert recorded_calls[-1][1]["video_vae"] == "custom_vae.safetensors"

        ext_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "comfy_extend_video",
                    "arguments": {
                        "prompts": ["part 1", "part 2"],
                        "fps": 16,
                        "negative_prompt": "blurry",
                        "first_frame_model": "qwen-image-2.1",
                        "width": 480,
                        "height": 832,
                    },
                },
            },
            client_factory=_FakeClient,
        )
        assert not ext_resp["result"]["isError"]
        assert recorded_calls[-1][1]["fps"] == 16
        assert recorded_calls[-1][1]["negative_prompt"] == "blurry"
        assert recorded_calls[-1][1]["first_frame_model"] == "qwen-image-2.1"
        assert recorded_calls[-1][1]["width"] == 480 and recorded_calls[-1][1]["height"] == 832

        # 5) Unified comfy_video_job (all actions + validation)
        vj_list_default = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 70, "method": "tools/call", "params": {"name": "comfy_video_job", "arguments": {"action": "list"}}},
            client_factory=_FakeClient,
        )
        assert not vj_list_default["result"]["isError"]
        vj_l_json = json.loads(vj_list_default["result"]["content"][0]["text"])
        assert vj_l_json["active_only"] is True and vj_l_json["limit"] == 10 and len(vj_l_json["data"]) == 1

        vj_list_all = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 71, "method": "tools/call", "params": {"name": "comfy_video_job", "arguments": {"action": "list", "active_only": False, "limit": 2}}},
            client_factory=_FakeClient,
        )
        assert len(json.loads(vj_list_all["result"]["content"][0]["text"])["data"]) == 2

        vj_watch = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 72, "method": "tools/call", "params": {"name": "comfy_video_job", "arguments": {"action": "watch", "job_id": "vid_live1", "poll_interval": 1.5, "wait_timeout": 120}}},
            client_factory=_FakeClient,
        )
        assert not vj_watch["result"]["isError"]
        assert recorded_calls[-1] == ("watch_video", {"job_id": "vid_live1", "output_path": None, "timeout_sec": 120.0, "poll_interval": 1.5})

        vj_cancel = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 73, "method": "tools/call", "params": {"name": "comfy_video_job", "arguments": {"action": "cancel", "job_id": "vid_abc123"}}},
            client_factory=_FakeClient,
        )
        assert not vj_cancel["result"]["isError"] and recorded_calls[-1] == ("cancel_video", {"job_id": "vid_abc123"})

        vj_missing_id = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 74, "method": "tools/call", "params": {"name": "comfy_video_job", "arguments": {"action": "watch"}}},
            client_factory=_FakeClient,
        )
        assert vj_missing_id["result"]["isError"] is True

        # 6) Backwards-compatible routing for all 5 legacy tool names
        leg_loras = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 80, "method": "tools/call", "params": {"name": "comfy_list_loras", "arguments": {}}},
            client_factory=_FakeClient,
        )
        assert not leg_loras["result"]["isError"] and json.loads(leg_loras["result"]["content"][0]["text"])["loras"]

        leg_voices = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 81, "method": "tools/call", "params": {"name": "audio_list_voices", "arguments": {}}},
            client_factory=_FakeClient,
        )
        assert not leg_voices["result"]["isError"] and json.loads(leg_voices["result"]["content"][0]["text"])["voice_cloning"] is True

        leg_list_v = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 82, "method": "tools/call", "params": {"name": "comfy_list_videos", "arguments": {}}},
            client_factory=_FakeClient,
        )
        leg_lv_json = json.loads(leg_list_v["result"]["content"][0]["text"])
        assert not leg_list_v["result"]["isError"] and leg_lv_json["active_only"] is True and leg_lv_json["limit"] == 10

        leg_watch_v = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 83, "method": "tools/call", "params": {"name": "comfy_watch_video", "arguments": {"job_id": "vid_live1", "timeout_sec": 90}}},
            client_factory=_FakeClient,
        )
        assert not leg_watch_v["result"]["isError"] and recorded_calls[-1][0] == "watch_video" and recorded_calls[-1][1]["timeout_sec"] == 90.0

        leg_cancel_v = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 84, "method": "tools/call", "params": {"name": "comfy_cancel_video", "arguments": {"job_id": "vid_old1"}}},
            client_factory=_FakeClient,
        )
        assert not leg_cancel_v["result"]["isError"] and recorded_calls[-1] == ("cancel_video", {"job_id": "vid_old1"})

        # 7) Audio MCP tools: TTS + STT default json + translate rejection + oversized truncation
        tts_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "audio_tts", "arguments": {"text": "你好", "model": "qwen3-tts-clone", "reference_audio": "ref.wav", "reference_text": "参考"}}},
            client_factory=_FakeClient,
        )
        assert not tts_resp["result"]["isError"]
        assert recorded_calls[-1][1]["model"] == "qwen3-tts-clone" and recorded_calls[-1][1]["reference_audio"] == "ref.wav"

        stt_default_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "audio_stt", "arguments": {"audio_path": "sample.mp3", "language": "zh"}}},
            client_factory=_FakeClient,
        )
        assert not stt_default_resp["result"]["isError"]
        assert recorded_calls[-1] == ("speech_to_text", {"audio_path": "sample.mp3", "language": "zh", "response_format": "json"})

        stt_translate_err = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "audio_stt", "arguments": {"audio_path": "sample.mp3", "translate": True}}},
            client_factory=_FakeClient,
        )
        assert stt_translate_err["result"]["isError"] is True and "501" in stt_translate_err["result"]["content"][0]["text"]

        os.environ["COMFY_OUTPUT_DIR"] = td
        try:
            stt_huge_resp = dispatch_mcp_request(
                {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "audio_stt", "arguments": {"audio_path": "huge.mp3", "response_format": "verbose_json"}}},
                client_factory=_FakeClient,
            )
            assert not stt_huge_resp["result"]["isError"]
            huge_text = stt_huge_resp["result"]["content"][0]["text"]
            assert len(huge_text) <= DEFAULT_MCP_MAX_STT_CHARS
            huge_json = json.loads(huge_text)
            assert huge_json["truncated"] is True and huge_json["text_truncated"] is True
            assert huge_json["segments_count"] == 400
            saved_stt = Path(huge_json["full_output_path"])
            assert saved_stt.is_file()
            saved_full = json.loads(saved_stt.read_text(encoding="utf-8"))
            assert len(saved_full["segments"]) == 400
        finally:
            os.environ.pop("COMFY_OUTPUT_DIR", None)

        # 8) Real HTTP tests: keep-alive connection reuse, stale-socket auto-reconnect, compact status >50% reduction, list_videos, audio contracts
        from http.server import BaseHTTPRequestHandler
        from http.server import ThreadingHTTPServer as _THS

        seen_audio: dict[str, Any] = {}
        conn_addrs: set[tuple[str, int]] = set()
        drop_once = {"armed": False}

        class _UnifiedStub(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any], *, close: bool = False) -> None:
                payload = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                conn_addrs.add((str(self.client_address[0]), int(self.client_address[1])))
                if drop_once["armed"]:
                    drop_once["armed"] = False
                    self.close_connection = True
                    return
                if self.path == "/redirect-cross":
                    self.send_response(302)
                    self.send_header("Location", f"http://localhost:{stub_port}/check-auth-stripped")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/check-auth-stripped":
                    self._send_json(
                        200,
                        {
                            "has_auth": self.headers.get("Authorization") is not None,
                            "has_comfy_key": self.headers.get("X-Comfy-Key") is not None,
                        },
                    )
                    return
                if self.path == "/health":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "basalt": {"pid": 123, "vram_used_mib": 40000, "kv_cache_blocks": 8192, "extra": "x" * 600},
                            "embed": {"pid": 124, "status": "ok"},
                            "rerank": {"pid": 125, "status": "ok"},
                            "comfyui": {"ok": True, "vram_mib": 1024},
                        },
                    )
                    return
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": "qwen4",
                                    "owned_by": "basalt",
                                    "description": "Primary LLM",
                                    "max_model_len": 1048576,
                                    "endpoints": ["/v1/chat/completions"],
                                    "basalt": {"kv": "nvfp4", "metrics": "m" * 500},
                                    "weights": {"backbone": "qwen4.gguf", "quant": "NVFP4", "detail": "w" * 400},
                                    "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
                                },
                                {
                                    "id": "bge-m3",
                                    "owned_by": "llamacpp",
                                    "endpoints": ["/v1/embeddings"],
                                    "dimensions": 1024,
                                    "llamacpp": {"ctx": 8192, "meta": "e" * 300},
                                },
                                {
                                    "id": "qwen-image-2.1",
                                    "task": "image_generation",
                                    "default_for": ["image"],
                                    "endpoints": ["/v1/images/generations", "/v1/images/edits"],
                                    "aliases": ["qwen-image", "qwen_image", "qi21"],
                                    "description": "Qwen-Image 2.1 BF16 bilingual image generator/editor.",
                                    "capabilities": {"text_to_image": True, "image_edit": True, "inpaint": True},
                                    "parameters": {"default_size": "1024x1024", "default_width": 1024, "default_height": 1024, "default_steps": 8, "default_cfg": 1.0, "precision": "BF16", "sampler": "euler"},
                                    "weights": {"backbone": "qwen_image_bf16.safetensors", "clip": "qwen_clip.safetensors", "vae": "qwen_vae.safetensors"},
                                    "comfyui": {"assets_ready": True, "idle_unload_sec": 300},
                                },
                                {
                                    "id": "qwen3-tts",
                                    "owned_by": "qwen",
                                    "endpoints": ["/v1/audio/speech", "/v1/audio/voices"],
                                    "capabilities": {"tts": True, "speakers": 9},
                                    "runtime": {"backend": "qwen3-audio-server", "state": "idle", "residency": "on_demand_idle_unload", "supported_formats": ["mp3", "wav"]},
                                },
                            ],
                        },
                    )
                    return
                if self.path == "/v1/loras":
                    self._send_json(200, {"data": [{"name": "my_style.safetensors"}]})
                    return
                if self.path == "/v1/videos/generations":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "active_count": 1,
                            "data": [
                                {"id": "vid_act1", "status": "running", "prompt": "p" * 400},
                                *[{"id": f"vid_old_{i}", "status": "completed", "prompt": "old"} for i in range(15)],
                            ],
                            "queue": {"running_count": 1, "pending_count": 0, "running_prompt_ids": ["p1"], "pending_prompt_ids": []},
                        },
                    )
                    return
                if self.path == "/v1/audio/voices":
                    assert self.headers.get("Authorization") == "Bearer k1"
                    self._send_json(200, {"object": "list", "voices": [{"id": "Vivian"}]})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                conn_addrs.add((str(self.client_address[0]), int(self.client_address[1])))
                cl = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(cl)
                assert self.headers.get("Authorization") == "Bearer k1"
                if self.path == "/v1/audio/speech":
                    seen_audio["speech"] = json.loads(body.decode("utf-8"))
                    wav = b"RIFFfakewav"
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav)))
                    self.end_headers()
                    self.wfile.write(wav)
                    return
                if self.path == "/v1/audio/transcriptions":
                    seen_audio["transcribe_ct"] = self.headers.get("Content-Type") or ""
                    seen_audio["transcribe_body"] = body
                    self._send_json(200, {"text": "识别测试", "language": "Chinese"})
                    return
                self._send_json(404, {"error": "not found"})

        _HTTP_POOL.close_all()
        stub_srv = _THS(("127.0.0.1", 0), _UnifiedStub)
        stub_port = stub_srv.server_address[1]
        stub_t = threading.Thread(target=stub_srv.serve_forever, daemon=True)
        stub_t.start()
        try:
            live_client = ComfyMediaClient(f"http://127.0.0.1:{stub_port}", "k1")

            # Compact status vs full status: verifies >50% reduction and zero model/model_details duplication
            compact_st = live_client.status(compact=True)
            full_st = live_client.status(compact=False)
            assert "model_details" not in compact_st and "health" not in compact_st
            assert [m["id"] for m in compact_st["models"]] == ["qwen-image-2.1", "qwen3-tts"]
            assert compact_st["other_models"] == ["qwen4", "bge-m3"]
            assert compact_st["models"][0]["assets_ready"] is True and "weights" not in compact_st["models"][0]
            assert len(_compact_json(compact_st)) < len(_compact_json(full_st)) * 0.5

            # Combined include fetch in single status() call
            combo_st = live_client.status(include=["models", "loras", "voices", "videos"], compact=True)
            assert combo_st["loras"][0]["name"] == "my_style.safetensors"
            assert combo_st["voices"]["voices"][0]["id"] == "Vivian"
            assert combo_st["videos"]["active_count"] == 1 and len(combo_st["videos"]["data"]) == 10

            # list_videos defaults to active_only=True, limit=10 and truncates oversized prompts
            lv_active = live_client.list_videos()
            assert len(lv_active["data"]) == 1 and lv_active["data"][0]["id"] == "vid_act1"
            assert len(lv_active["data"][0]["prompt"]) == 300
            assert lv_active["total_available"] == 16
            lv_all = live_client.list_videos(active_only=False, limit=5)
            assert len(lv_all["data"]) == 5 and lv_all["truncated"] is True

            # Verify HTTP/1.1 keep-alive connection reuse across multiple sequential calls
            assert len(conn_addrs) == 1, f"expected 1 reused TCP connection, got {len(conn_addrs)}"

            # Simulate remote idle keep-alive close -> pool automatically reconnects and succeeds
            drop_once["armed"] = True
            v_res = live_client.list_voices()
            assert v_res["voices"][0]["id"] == "Vivian"
            assert len(conn_addrs) == 2, f"expected reconnect on new TCP connection, got {conn_addrs}"

            # End-to-end cross-origin redirect strips Authorization & X-Comfy-Key in connection pool
            _rst, rraw, _rct = _http_request(
                "GET",
                f"http://127.0.0.1:{stub_port}/redirect-cross",
                headers={"Authorization": "Bearer secret", "X-Comfy-Key": "ck"},
                timeout=10.0,
            )
            redir_info = json.loads(rraw.decode("utf-8"))
            assert redir_info == {"has_auth": False, "has_comfy_key": False}, redir_info

            # Audio TTS + STT default response_format='json' + translate rejection
            ref_wav = Path(td) / "ref.wav"
            ref_wav.write_bytes(b"RIFFref")
            out_wav = Path(td) / "tts_out.wav"
            tts_out = live_client.text_to_speech(
                "你好",
                model="qwen3-tts",
                voice="alloy",
                response_format="wav",
                reference_audio=str(ref_wav),
                reference_text="参考原文",
                output_path=str(out_wav),
            )
            assert out_wav.read_bytes() == b"RIFFfakewav"
            assert tts_out["model"] == "qwen3-tts-clone" and tts_out["content_type"] == "audio/wav"
            assert seen_audio["speech"]["model"] == "qwen3-tts-clone"
            assert "reference_audio" in seen_audio["speech"] and seen_audio["speech"]["reference_text"] == "参考原文"

            in_wav = Path(td) / "in.wav"
            in_wav.write_bytes(b"RIFFin")
            stt_out = live_client.speech_to_text(str(in_wav), language="zh")
            assert stt_out["text"] == "识别测试" and stt_out["language"] == "Chinese"
            assert seen_audio["transcribe_ct"].startswith("multipart/form-data; boundary=")
            assert b'name="response_format"\r\n\r\njson\r\n' in seen_audio["transcribe_body"]
            assert b'name="model"' in seen_audio["transcribe_body"] and b"RIFFin" in seen_audio["transcribe_body"]
            try:
                live_client.speech_to_text(str(in_wav), translate=True)
                raise AssertionError("expected ValueError when translate=True")
            except ValueError as ve:
                assert "501" in str(ve)
        finally:
            _HTTP_POOL.close_all()
            stub_srv.shutdown()
            stub_srv.server_close()

        # 9) URL normalization behind reverse proxy / Cloudflare Tunnel
        assert _normalize_media_download_url("https://g4.example.com", "/view?filename=a.mp4") == "https://g4.example.com/view?filename=a.mp4"
        assert _normalize_media_download_url("https://g4.example.com", "http://127.0.0.1:18060/view?filename=a.mp4") == "https://g4.example.com/view?filename=a.mp4"

        # 10) Ownership-aware signal cancellation + 409 duplicate auto-attach + crash-safe resume_dir
        test_client = ComfyMediaClient("https://g4.example.com", "k1")
        cancelled_ids: list[str] = []
        orig_http_json = globals()["_http_json"]
        orig_cancel = test_client.cancel_video
        try:
            test_client.cancel_video = lambda jid: (cancelled_ids.append(jid) or {"id": jid, "cancelled": True})  # type: ignore[method-assign]

            def _mock_image(method, url, **kw):
                if method == "POST":
                    assert kw["payload"]["async"] is True
                    if url.endswith("edits"):
                        raise _HTTPErrorResponse(409, url, b'{"id":"img_test.Beta-1"}')
                    return {"id": "img_test.Beta-1", "status": "queued"}
                assert url.endswith("/v1/images/generations/img_test.Beta-1?response_format=b64_json")
                return {"id": "img_test.Beta-1", "status": "completed", "model": "test",
                        "data": [{"b64_json": base64.b64encode(tiny_png_bytes).decode()}]}

            globals()["_http_json"] = _mock_image
            assert test_client.generate_image("prompt", detach=True)["id"] == "img_test.Beta-1"
            saved_path = Path(td) / "async.png"
            test_client.generate_image("prompt", output_path=str(saved_path))
            assert saved_path.read_bytes() == tiny_png_bytes
            assert test_client.edit_image(str(saved_path), "edit", detach=True)["attached"]

            def _mock_owned(method: str, url: str, **_kw: Any) -> dict[str, Any]:
                if method == "POST":
                    return {"id": "vid_owned1", "status": "queued", "poll_url": "/v1/videos/generations/vid_owned1"}
                raise _SignalInterrupted(15)

            globals()["_http_json"] = _mock_owned
            try:
                test_client.generate_video("prompt", cancel_on_exit=True)
                raise AssertionError("expected interruption")
            except RuntimeError as e:
                assert "remote job cancelled" in str(e)
            assert cancelled_ids == ["vid_owned1"]

            cancelled_ids.clear()
            conflict_body = json.dumps({"id": "vid_existing", "status": "running", "poll_url": "/v1/videos/generations/vid_existing"}).encode()

            def _mock_409(method: str, url: str, **_kw: Any) -> dict[str, Any]:
                if method == "POST":
                    raise _HTTPErrorResponse(409, url, conflict_body)
                raise _SignalInterrupted(2)

            globals()["_http_json"] = _mock_409
            try:
                test_client.generate_video("prompt", cancel_on_exit=True)
                raise AssertionError("expected interruption")
            except RuntimeError as e:
                assert "remote job left running" in str(e)
            assert cancelled_ids == [], "observer attached via 409 must not cancel original job on interrupt"

            rdir = Path(td) / "resume_case"
            rdir.mkdir()
            (rdir / "seg_00.mp4").write_bytes(b"FAKE_MP4_SEG0")
            (rdir / "last_00.png").write_bytes(b"FAKE_PNG_LAST0")
            _atomic_write_json(
                rdir / "state.json",
                {"segments": {"0": {"completed": True, "seed": 100}, "1": {"active_job_id": "vid_seg1_inflight"}}},
            )
            watched_jids: list[str] = []
            orig_watch = test_client.watch_video

            def _mock_watch(jid: str, *, output_path: str | None = None, **_kw: Any) -> dict[str, Any]:
                watched_jids.append(jid)
                assert output_path is not None
                Path(output_path).write_bytes(b"FAKE_MP4_SEG1")
                return {"id": jid, "seed": 101, "duration_sec": 5.0, "fps": 24, "files": [{"path": str(Path(output_path).resolve()), "bytes": 13}]}

            test_client.watch_video = _mock_watch  # type: ignore[method-assign]
            orig_sub_call = subprocess.check_call
            orig_sub_run = subprocess.run
            orig_which = shutil.which
            recorded_ffmpeg_cmds: list[tuple[list[str], Any]] = []
            try:
                shutil.which = lambda name: "/usr/bin/fake_ffmpeg" if name in ("ffmpeg", "ffprobe") else None  # type: ignore[assignment]

                def _fake_probe(cmd: list[str], *_a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
                    assert "timeout" in kw and kw["timeout"] > 0, f"missing subprocess timeout: {cmd}"
                    if "-select_streams" in cmd and "a" in cmd:
                        return subprocess.CompletedProcess(cmd, 0, stdout="1\n", stderr="")
                    if "avg_frame_rate,r_frame_rate" in cmd:
                        return subprocess.CompletedProcess(cmd, 0, stdout="24/1,24/1\n", stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

                subprocess.run = _fake_probe  # type: ignore[assignment]

                def _fake_ffmpeg(cmd: list[str], *_a: Any, **kw: Any) -> int:
                    assert "timeout" in kw and kw["timeout"] >= 300, f"missing stitch timeout: {kw}"
                    recorded_ffmpeg_cmds.append((list(cmd), kw.get("timeout")))
                    Path(cmd[-1]).write_bytes(b"STITCHED_MP4")
                    return 0

                subprocess.check_call = _fake_ffmpeg  # type: ignore[assignment]
                ext_out = Path(td) / "final_resumed.mp4"
                ext_res = test_client.extend_video(["p0", "p1"], resume_dir=str(rdir), output_path=str(ext_out))
                assert watched_jids == ["vid_seg1_inflight"]
                assert ext_res["total_segments"] == 2 and ext_out.read_bytes() == b"STITCHED_MP4"
                assert recorded_ffmpeg_cmds
                fc_idx = recorded_ffmpeg_cmds[0][0].index("-filter_complex")
                fc_str = recorded_ffmpeg_cmds[0][0][fc_idx + 1]
                # 24fps audio trim = 1/24 = 0.041667s (not hardcoded 1/16 = 0.062500s)
                assert "atrim=start=0.041667" in fc_str, fc_str
            finally:
                shutil.which = orig_which  # type: ignore[assignment]
                subprocess.run = orig_sub_run  # type: ignore[assignment]
                subprocess.check_call = orig_sub_call  # type: ignore[assignment]
                test_client.watch_video = orig_watch  # type: ignore[method-assign]

            # 10b) Transient poll retries (502/524/network) succeed while 4xx fails immediately; exact workflow placeholder substitution.
            poll_attempts = {"n": 0}
            orig_dl = test_client._download_video_outputs
            try:
                test_client._download_video_outputs = lambda *_a, **_kw: [{"path": "/tmp/ok.mp4", "bytes": 4}]  # type: ignore[method-assign]

                def _mock_transient_watch(method: str, url: str, **_kw: Any) -> dict[str, Any]:
                    poll_attempts["n"] += 1
                    if poll_attempts["n"] == 1:
                        raise _HTTPErrorResponse(524, url, b"cf timeout")
                    if poll_attempts["n"] == 2:
                        raise RuntimeError(f"Network error contacting {url}: reset")
                    return {"id": "vid_retry", "status": "completed", "data": [{"url": "/view?filename=ok.mp4"}]}

                globals()["_http_json"] = _mock_transient_watch
                w_ok = test_client.watch_video("vid_retry", poll_interval=0.1, timeout_sec=10.0)
                assert w_ok["id"] == "vid_retry" and poll_attempts["n"] == 3

                poll_attempts["n"] = 0

                def _mock_404_watch(method: str, url: str, **_kw: Any) -> dict[str, Any]:
                    poll_attempts["n"] += 1
                    raise _HTTPErrorResponse(404, url, b'{"error":"not found"}')

                globals()["_http_json"] = _mock_404_watch
                try:
                    test_client.watch_video("vid_404", poll_interval=0.1, timeout_sec=10.0)
                    raise AssertionError("expected 404 to fail immediately")
                except _HTTPErrorResponse as e404:
                    assert e404.status == 404 and poll_attempts["n"] == 1
            finally:
                test_client._download_video_outputs = orig_dl  # type: ignore[method-assign]

            # Exact placeholder substitution never touches substrings or breaks quotes/backslashes.
            wf_in = {
                "1": {"class_type": "LoadImage", "inputs": {"image": "IMG_1"}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "keep IMG_1_SUBSTRING untouched", "items": ["IMG_1", "prefix_IMG_1"]}},
            }
            wf_out = _substitute_workflow_placeholders(wf_in, {"IMG_1": 'sub/a"b\\c.png'})
            assert wf_out["1"]["inputs"]["image"] == 'sub/a"b\\c.png'
            assert wf_out["2"]["inputs"]["text"] == "keep IMG_1_SUBSTRING untouched"
            assert wf_out["2"]["inputs"]["items"] == ['sub/a"b\\c.png', "prefix_IMG_1"]
            assert wf_in["1"]["inputs"]["image"] == "IMG_1"
        finally:
            globals()["_http_json"] = orig_http_json
            test_client.cancel_video = orig_cancel  # type: ignore[method-assign]

        # 11) Security & MCP protocol stdio tests
        try:
            _http_request("GET", "file:///etc/passwd")
            raise AssertionError("expected ValueError for file:// URL")
        except ValueError:
            pass

        h = _SafeRedirectHandler()
        req_same = urllib.request.Request("https://gw.example/a", headers={"Authorization": "Bearer secret"})
        nr_same = h.redirect_request(req_same, None, 302, "Found", {}, "https://gw.example/b")
        assert nr_same is not None and nr_same.headers.get("Authorization") == "Bearer secret"
        req_cross = urllib.request.Request("https://gw.example/a", headers={"Authorization": "Bearer secret", "X-Comfy-Key": "ck"})
        nr_cross = h.redirect_request(req_cross, None, 302, "Found", {}, "https://evil.example/b")
        assert nr_cross is not None
        assert nr_cross.headers.get("Authorization") is None and nr_cross.headers.get("X-Comfy-Key") is None

        assert dispatch_mcp_request({"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {}}, client_factory=_FakeClient) is None
        recorded_calls.clear()
        gv_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 91, "method": "tools/call", "params": {"name": "comfy_generate_video", "arguments": {"prompt": "test clip"}}},
            client_factory=_FakeClient,
        )
        assert gv_resp and not gv_resp["result"]["isError"], gv_resp
        gv_call = [c for c in recorded_calls if c[0] == "generate_video"][-1][1]
        assert gv_call.get("cancel_on_exit") is False, gv_call

        framed_payload = json.dumps({"jsonrpc": "2.0", "id": 77, "method": "ping"}).encode()
        wire = (
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(framed_payload)}\r\n\r\n".encode("ascii")
            + framed_payload
        )
        old_stdin, old_stdout = sys.stdin, sys.stdout
        try:
            sin = io.BytesIO(wire)
            sout = io.BytesIO()
            sin_buf = io.BufferedReader(sin)

            class _W:
                buffer = sout

            sys.stdin = types.SimpleNamespace(buffer=sin_buf)  # type: ignore[assignment]
            sys.stdout = _W()  # type: ignore[assignment]
            ns = argparse.Namespace(base_url="https://demo.example.com", api_key="k", comfy_key="", env_file="")
            rc = run_mcp_stdio(ns)
            assert rc == 0
            out_bytes = sout.getvalue()
            assert b"Content-Length:" in out_bytes and b'"id":77' in out_bytes, out_bytes
        finally:
            sys.stdin, sys.stdout = old_stdin, old_stdout

    print("COMFY_MEDIA_SELF_TEST_OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="", help="Gateway URL (e.g. https://your-domain.example.com)")
    ap.add_argument("--api-key", default="", help="API key (BASALT_KEY / COMFY_API_KEY)")
    ap.add_argument("--comfy-key", default="", help="Optional dedicated COMFYUI_KEY for raw ComfyUI workflow calls")
    ap.add_argument("--env-file", default="", help="Optional .env path containing PUBLIC_HOST/PUBLIC_URL & BASALT_KEY")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests")

    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("mcp", help="Run as an MCP stdio server for Pi / Claude Code / Codex / Cursor / Cline")
    p_st = sub.add_parser("status", help="Inspect server /v1/models (and optional loras/voices/videos or single /v1/models/{id})")
    p_st.add_argument("--model", default=None, help="Optional model ID / alias to retrieve full metadata via /v1/models/{id}")
    p_st.add_argument("--include", action="append", choices=("models", "loras", "voices", "videos"), default=None, help="Optional sections to include (repeatable)")
    p_st.add_argument("--full", action="store_true", help="Return full non-compact diagnostics including /health and non-media model metadata")
    sub.add_parser("loras", help="List available .safetensors LoRAs on ComfyUI server")

    p_t2i = sub.add_parser("t2i", help="Text-to-Image (run `status` first to see live model IDs)")
    p_t2i.add_argument("prompt")
    p_t2i.add_argument("-o", "--output", default=None)
    p_t2i.add_argument("--model", default="auto", help="Model ID from `status` / /v1/models, or 'auto'")
    p_t2i.add_argument("--size", default=None, help="WIDTHxHEIGHT or preset (3:4, 9:16, 16:9, portrait, landscape)")
    p_t2i.add_argument("--width", type=int, default=None)
    p_t2i.add_argument("--height", type=int, default=None)
    p_t2i.add_argument("--steps", type=int, default=None)
    p_t2i.add_argument("--cfg", type=float, default=None)
    p_t2i.add_argument("--seed", type=int, default=-1)
    p_t2i.add_argument("--n", type=int, default=1)
    p_t2i.add_argument("--negative", default="")
    p_t2i.add_argument("--lora", action="append", default=[], help="LoRA spec e.g. style.safetensors:0.8 (repeatable)")
    p_t2i.add_argument("--free-vram", action="store_true")

    p_i2i = sub.add_parser("i2i", help="Edit / refine an image (Img2Img or masked Inpaint)")
    p_i2i.add_argument("image", help="Local input image path")
    p_i2i.add_argument("prompt")
    p_i2i.add_argument("-o", "--output", default=None)
    p_i2i.add_argument("--model", default="auto", help="Model ID from `status` / /v1/models, or 'auto'")
    p_i2i.add_argument("--size", help="H3 edit output size; e.g. 4096x4096")
    p_i2i.add_argument("--ref-image", action="append", help="H3 extra reference image (repeatable)")
    p_i2i.add_argument("--mask", default=None, help="Optional mask PNG path")
    p_i2i.add_argument("--mask-channel", default="", help="Optional mask channel: auto | alpha | red | grayscale")
    p_i2i.add_argument("--denoise", type=float, default=None)
    p_i2i.add_argument("--steps", type=int, default=None)
    p_i2i.add_argument("--cfg", type=float, default=None)
    p_i2i.add_argument("--seed", type=int, default=-1)
    p_i2i.add_argument("--negative", default="")
    p_i2i.add_argument("--lora", action="append", default=[], help="LoRA spec (repeatable)")
    p_i2i.add_argument("--free-vram", action="store_true")

    p_t2v = sub.add_parser("t2v", help="Text-to-Video (run `status` first to see live model IDs)")
    p_t2v.add_argument("prompt")
    p_t2v.add_argument("-o", "--output", default=None)
    p_t2v.add_argument("--model", default="auto", help="Video model ID from `status` / /v1/models, or 'auto'")
    p_t2v.add_argument("--size", default=None, help="WIDTHxHEIGHT or preset (3:4, 9:16, 16:9, 832x480, 480x832)")
    p_t2v.add_argument("--width", type=int, default=None)
    p_t2v.add_argument("--height", type=int, default=None)
    p_t2v.add_argument("--duration", type=float, default=5.0)
    p_t2v.add_argument("--frames", type=int, default=None)
    p_t2v.add_argument("--fps", type=int, default=None)
    p_t2v.add_argument("--steps", type=int, default=None)
    p_t2v.add_argument("--cfg", type=float, default=None)
    p_t2v.add_argument("--fast", action="store_true", help="Wan 2.2 fast 4-step LightX2V LoRA mode")
    p_t2v.add_argument("--style", default="", help="Key-frame style for wan2.2-hq T2V: realistic | anime")
    p_t2v.add_argument("--first-frame-prompt", default="", help="Optional separate prompt for Step-1 keyframe")
    p_t2v.add_argument("--first-frame-model", default="", help="Optional explicit Step-1 T2I model ID from `status`")
    p_t2v.add_argument("--lora", action="append", default=[], help="LoRA spec e.g. motion.safetensors:0.8:both")
    p_t2v.add_argument("--lora-preset", default="", help="Wan 2.2 bundled LoRA preset: none | nsfw | anime | anime_nsfw")
    p_t2v.add_argument("--seed", type=int, default=-1)
    p_t2v.add_argument("--negative", default="")
    p_t2v.add_argument("--video-vae", default="")
    p_t2v.add_argument("--timeout", type=float, default=None, help="Client poll timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)")
    p_t2v.add_argument("--detach", action="store_true", help="Submit async job and return job_id immediately (use `watch <job_id>` later)")
    p_t2v.add_argument("--force", action="store_true", help="Bypass duplicate-job protection and queue a new job anyway")
    p_t2v.add_argument("--no-attach-existing", action="store_true", help="Fail with HTTP 409 instead of attaching to an identical running job")
    p_t2v.add_argument("--no-cancel-on-exit", action="store_true", help="Leave remote job running if this CLI receives SIGTERM/SIGINT")

    p_i2v = sub.add_parser("i2v", help="Image-to-Video (run `status` first to see live model IDs)")
    p_i2v.add_argument("image", help="Local first-frame image path")
    p_i2v.add_argument("prompt")
    p_i2v.add_argument("-o", "--output", default=None)
    p_i2v.add_argument("--model", default="auto", help="Video model ID from `status` / /v1/models, or 'auto'")
    p_i2v.add_argument("--size", default=None, help="WIDTHxHEIGHT or video preset (720x1280, 1280x720, 3:4, 9:16, 16:9)")
    p_i2v.add_argument("--width", type=int, default=None)
    p_i2v.add_argument("--height", type=int, default=None)
    p_i2v.add_argument("--duration", type=float, default=5.0)
    p_i2v.add_argument("--frames", type=int, default=None)
    p_i2v.add_argument("--fps", type=int, default=None)
    p_i2v.add_argument("--steps", type=int, default=None)
    p_i2v.add_argument("--cfg", type=float, default=None)
    p_i2v.add_argument("--fast", action="store_true", help="Wan 2.2 fast 4-step LightX2V LoRA mode")
    p_i2v.add_argument("--lora", action="append", default=[], help="LoRA spec (repeatable)")
    p_i2v.add_argument("--lora-preset", default="", help="Wan 2.2 bundled LoRA preset: none | nsfw | anime | anime_nsfw")
    p_i2v.add_argument("--strength", type=float, default=0.7)
    p_i2v.add_argument("--seed", type=int, default=-1)
    p_i2v.add_argument("--negative", default="")
    p_i2v.add_argument("--video-vae", default="")
    p_i2v.add_argument("--timeout", type=float, default=None, help="Client poll timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)")
    p_i2v.add_argument("--detach", action="store_true", help="Submit async job and return job_id immediately (use `watch <job_id>` later)")
    p_i2v.add_argument("--force", action="store_true", help="Bypass duplicate-job protection and queue a new job anyway")
    p_i2v.add_argument("--no-attach-existing", action="store_true", help="Fail with HTTP 409 instead of attaching to an identical running job")
    p_i2v.add_argument("--no-cancel-on-exit", action="store_true", help="Leave remote job running if this CLI receives SIGTERM/SIGINT")

    p_i2v.add_argument("--last-image", help="H3 FL2VA final frame")
    for parser in (p_t2i, p_i2i):
        parser.add_argument("--detach", action="store_true", help="Return image job ID for watch/cancel")
        parser.add_argument("--force", action="store_true", help="Allow identical active jobs")
        parser.add_argument("--raw-prompt", action="store_true", help="Bypass automatic CJK->English prompt compilation")
    for parser in (p_t2v, p_i2v):
        parser.add_argument("--free-vram", action="store_true", default=None)
        parser.add_argument("--raw-prompt", action="store_true", help="Bypass automatic CJK->English prompt compilation")
        for kind in ("image", "video", "audio"):
            parser.add_argument(f"--ref-{kind}", action="append", help=f"H3 Ref2VA {kind} path (repeatable)")

    p_jobs = sub.add_parser("jobs", help="List gateway image or video jobs and queue status")
    p_jobs.add_argument("--media", choices=("image", "video"), default="video")
    p_jobs.add_argument("--all", dest="show_all", action="store_true", help="Include recent finished/failed/cancelled jobs (default: active only)")
    p_jobs.add_argument("--limit", type=int, default=10, help="Max jobs to return (default 10, max 50)")

    p_watch = sub.add_parser("watch", help="Watch an image/video job and download PNG or MP4")
    p_watch.add_argument("job_id", help="Video job ID (vid_...)")
    p_watch.add_argument("-o", "--output", default=None)
    p_watch.add_argument("--timeout", type=float, default=None, help="Client poll timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)")
    p_watch.add_argument("--poll-interval", type=float, default=2.0, help="Poll interval seconds (default 2.0)")
    p_watch.add_argument("--cancel-on-exit", action="store_true", help="Also cancel remote job if interrupted (default leaves it running)")

    p_cancel = sub.add_parser("cancel", help="Cancel an image or video job by ID")
    p_cancel.add_argument("job_id", help="Video job ID (vid_...) or raw ComfyUI prompt_id")

    p_ext = sub.add_parser("extend", help="Multi-segment seamless long video via last-frame I2V chaining")
    p_ext.add_argument("prompts", nargs="+", help="One or more ordered segment prompts (each segment ~5s)")
    p_ext.add_argument("--image", default=None, help="Optional initial first-frame image for segment 1")
    p_ext.add_argument("-o", "--output", default=None)
    p_ext.add_argument("--model", default="auto")
    p_ext.add_argument("--size", default=None)
    p_ext.add_argument("--width", type=int, default=None)
    p_ext.add_argument("--height", type=int, default=None)
    p_ext.add_argument("--segment-duration", type=float, default=5.0)
    p_ext.add_argument("--fps", type=int, default=None)
    p_ext.add_argument("--fast", action="store_true")
    p_ext.add_argument("--style", default="")
    p_ext.add_argument("--first-frame-model", default="", help="Optional explicit T2I model for segment 1 keyframe")
    p_ext.add_argument("--lora", action="append", default=[])
    p_ext.add_argument("--lora-preset", default="", help="Wan 2.2 bundled LoRA preset: none | nsfw | anime | anime_nsfw")
    p_ext.add_argument("--seed", type=int, default=-1)
    p_ext.add_argument("--negative", default="")
    p_ext.add_argument("--timeout", type=float, default=None, help="Per-segment client poll timeout seconds")
    p_ext.add_argument("--resume-dir", default=None, help="Persistent directory to cache completed segments & active job_id for crash-safe resumption")
    p_ext.add_argument("--force", action="store_true", help="Bypass duplicate-job protection")
    p_ext.add_argument("--cancel-on-exit", dest="cancel_on_exit", action="store_true", default=None, help="Cancel remote job on SIGTERM/SIGINT even with --resume-dir")
    p_ext.add_argument("--no-cancel-on-exit", dest="cancel_on_exit", action="store_false", help="Leave remote job running on SIGTERM/SIGINT")

    p_wf = sub.add_parser("workflow", help="Run a custom ComfyUI API workflow JSON file")
    p_wf.add_argument("workflow_json")
    p_wf.add_argument("-o", "--output-dir", default=None)
    p_wf.add_argument("--upload", action="append", default=[], help="PLACEHOLDER=/path/to/img.png (repeatable)")
    p_wf.add_argument("--timeout", type=float, default=600.0)

    sub.add_parser("voices", help="List available Qwen3-TTS voices and audio capabilities")

    p_tts = sub.add_parser("tts", help="Synthesize speech with Qwen3-TTS (built-in speakers, zero-shot voice clone, or voice design)")
    p_tts.add_argument("text", help="Text to synthesize")
    p_tts.add_argument("-m", "--model", default="qwen3-tts", help="qwen3-tts | qwen3-tts-clone | qwen3-tts-design")
    p_tts.add_argument("-v", "--voice", default="Vivian", help="Speaker name or OpenAI alias")
    p_tts.add_argument("-l", "--language", default="Auto", help="Language (Auto, Chinese, English, Japanese, Korean, ...)")
    p_tts.add_argument("--instruct", default="", help="Emotion/style instruction or VoiceDesign description")
    p_tts.add_argument("--format", dest="response_format", default="mp3", help="mp3 | wav | opus | aac | flac | pcm")
    p_tts.add_argument("--speed", type=float, default=1.0)
    p_tts.add_argument("--ref-audio", default=None, help="Reference audio path for zero-shot voice cloning")
    p_tts.add_argument("--ref-text", default="", help="Transcript of --ref-audio")
    p_tts.add_argument("--x-vector-only", action="store_true", help="Clone using speaker embedding only (no --ref-text)")
    p_tts.add_argument("-o", "--output", default=None, help="Output audio file path")

    p_stt = sub.add_parser("stt", help="Transcribe audio with Qwen3-ASR")
    p_stt.add_argument("audio", help="Input audio file path")
    p_stt.add_argument("-l", "--language", default="", help="Optional language hint (auto-detected if omitted)")
    p_stt.add_argument("--format", dest="response_format", default="json", choices=("json", "text", "verbose_json"))
    p_stt.add_argument("--translate", action="store_true", help="Unsupported on Qwen3-ASR (raises clear error; transcribe then translate text)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.cmd:
        ap.print_help()
        return 2
    if args.cmd == "mcp":
        return run_mcp_stdio(args)

    url, key, ckey = resolve_connection(
        base_url=args.base_url,
        api_key=args.api_key,
        comfy_key=args.comfy_key,
        env_file=args.env_file,
    )
    client = ComfyMediaClient(url, key, ckey)

    if args.cmd == "status":
        res = client.status(model_id=args.model, include=args.include, compact=not args.full)
    elif args.cmd == "loras":
        res = client.list_loras()
    elif args.cmd == "voices":
        res = client.list_voices()
    elif args.cmd == "tts":
        res = client.text_to_speech(
            args.text,
            model=args.model,
            voice=args.voice,
            language=args.language,
            instructions=args.instruct,
            response_format=args.response_format,
            speed=args.speed,
            reference_audio=args.ref_audio,
            reference_text=args.ref_text,
            x_vector_only_mode=args.x_vector_only,
            output_path=args.output,
        )
    elif args.cmd == "stt":
        res = client.speech_to_text(
            args.audio,
            language=args.language,
            response_format=args.response_format,
            translate=args.translate,
        )
    elif args.cmd == "t2i":
        res = _strip_b64_for_text(
            client.generate_image(
                args.prompt,
                model=args.model,
                size=args.size,
                width=args.width,
                height=args.height,
                steps=args.steps,
                cfg=args.cfg,
                seed=args.seed if args.seed >= 0 else None,
                n=args.n,
                negative_prompt=args.negative,
                loras=args.lora or None,
                raw_prompt=args.raw_prompt,
                output_path=args.output,
                free_vram=args.free_vram, detach=args.detach, force=args.force,
            )
        )
    elif args.cmd == "i2i":
        res = _strip_b64_for_text(
            client.edit_image(
                args.image,
                args.prompt,
                model=args.model,
                size=args.size, reference_images=args.ref_image,
                mask_path=args.mask,
                mask_channel=args.mask_channel,
                denoise=args.denoise,
                steps=args.steps,
                cfg=args.cfg,
                seed=args.seed if args.seed >= 0 else None,
                negative_prompt=args.negative,
                loras=args.lora or None,
                raw_prompt=args.raw_prompt,
                output_path=args.output,
                free_vram=args.free_vram, detach=args.detach, force=args.force,
            )
        )
    elif args.cmd == "t2v":
        res = _strip_b64_for_text(
            client.generate_video(
                args.prompt,
                last_image_path=getattr(args, "last_image", None), reference_images=args.ref_image,
                reference_videos=args.ref_video, reference_audios=args.ref_audio,
                model=args.model,
                size=args.size,
                width=args.width,
                height=args.height,
                duration_sec=args.duration,
                frames=args.frames,
                fps=args.fps,
                steps=args.steps,
                cfg=args.cfg,
                fast=args.fast,
                style=args.style,
                first_frame_prompt=args.first_frame_prompt,
                first_frame_model=args.first_frame_model,
                loras=args.lora or None,
                lora_preset=args.lora_preset,
                raw_prompt=args.raw_prompt,
                seed=args.seed if args.seed >= 0 else None,
                negative_prompt=args.negative,
                video_vae=args.video_vae,
                output_path=args.output,
                timeout_sec=args.timeout,
                detach=args.detach, free_vram=args.free_vram,
                force=args.force,
                attach_existing=not args.no_attach_existing,
                cancel_on_exit=not args.no_cancel_on_exit,
            )
        )
    elif args.cmd == "i2v":
        res = _strip_b64_for_text(
            client.generate_video(
                args.prompt,
                last_image_path=getattr(args, "last_image", None), reference_images=args.ref_image,
                reference_videos=args.ref_video, reference_audios=args.ref_audio,
                model=args.model,
                image_path=args.image,
                size=args.size,
                width=args.width,
                height=args.height,
                duration_sec=args.duration,
                frames=args.frames,
                fps=args.fps,
                steps=args.steps,
                cfg=args.cfg,
                fast=args.fast,
                loras=args.lora or None,
                lora_preset=args.lora_preset,
                raw_prompt=args.raw_prompt,
                strength=args.strength,
                seed=args.seed if args.seed >= 0 else None,
                negative_prompt=args.negative,
                video_vae=args.video_vae,
                output_path=args.output,
                timeout_sec=args.timeout,
                detach=args.detach, free_vram=args.free_vram,
                force=args.force,
                attach_existing=not args.no_attach_existing,
                cancel_on_exit=not args.no_cancel_on_exit,
            )
        )
    elif args.cmd == "jobs":
        res = client.list_videos(active_only=not args.show_all, limit=args.limit, media=args.media)
    elif args.cmd == "watch":
        res = _strip_b64_for_text(
            client.watch_video(
                args.job_id,
                output_path=args.output,
                timeout_sec=args.timeout,
                poll_interval=args.poll_interval,
                cancel_on_interrupt=args.cancel_on_exit,
            )
        )
    elif args.cmd == "cancel":
        res = client.cancel_video(args.job_id)
    elif args.cmd == "extend":
        res = _strip_b64_for_text(
            client.extend_video(
                args.prompts,
                image_path=args.image,
                model=args.model,
                size=args.size,
                width=args.width,
                height=args.height,
                segment_duration=args.segment_duration,
                fps=args.fps,
                fast=args.fast,
                style=args.style,
                first_frame_model=args.first_frame_model,
                loras=args.lora or None,
                lora_preset=args.lora_preset,
                negative_prompt=args.negative,
                seed=args.seed if args.seed >= 0 else None,
                output_path=args.output,
                timeout_sec=args.timeout,
                resume_dir=args.resume_dir,
                force=args.force,
                cancel_on_exit=args.cancel_on_exit,
            )
        )
    elif args.cmd == "workflow":
        wf = json.loads(Path(args.workflow_json).expanduser().read_text(encoding="utf-8"))
        uploads: dict[str, str] = {}
        for item in args.upload:
            if "=" not in item:
                raise SystemExit(f"Invalid --upload {item!r}, expected PLACEHOLDER=/path/to/file.png")
            ph, lpath = item.split("=", 1)
            uploads[ph] = lpath
        res = _strip_b64_for_text(
            client.run_workflow(wf, upload_images=uploads, output_dir=args.output_dir, timeout_sec=args.timeout)
        )
    else:
        raise SystemExit(f"Unknown command: {args.cmd}")

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
