#!/usr/bin/env python3
"""Unified single-port HTTP/WebSocket gateway for Basalt + llama.cpp RAG + optional ComfyUI.

Listens on a single loopback port (default 18060) behind Cloudflare and/or SSH tunnels,
enabling shared-domain access across both CF and SSH tunnel domains:
  - `GET /health`, `GET /v1/health`                  -> aggregated Basalt + RAG + ComfyUI health
  - `GET /v1/models`, `GET /v1/models/{id}`          -> auto-enriched model catalog (real Basalt/RAG/ComfyUI parameters)
  - `POST /v1/embeddings`, `POST /embeddings`, `POST /embedding`
                                                     -> llama-embed (when RAG enabled)
  - `POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`
                                                     -> llama-rerank (/v1/rerank, when RAG enabled)
  - Basalt routes (`/v1/*`, `/metrics`, `/slots`, `/props`, `/sleep`, `/wake`, `/load`,
    `/api/state/stream`, `/api/pricing`)             -> true streaming passthrough to Basalt
  - ComfyUI auth routes (`/_comfy_auth/login`, `/_comfy_auth/logout`)
                                                     -> built-in login form issuing HMAC-SHA256 HttpOnly Cookie
  - Remaining routes when ComfyUI enabled (`/`, `/ws`, `/prompt`, `/queue`, `/history`,
    `/view`, `/upload/*`, `/object_info`, `/system_stats`, `/free`, `/interrupt`,
    `GET /embeddings`, `/api/*`, `/assets/*`, ...)   -> authenticated HTTP streaming + WebSocket proxy to ComfyUI

Security invariants:
  - ComfyUI browser session cookies are strictly scoped to ComfyUI routes and never accepted for Basalt/RAG APIs.
  - Cookie-authenticated WebSocket upgrades and non-GET/HEAD/OPTIONS mutations enforce strict Origin == Host/X-Forwarded-Host checks to prevent CSRF/CSWSH.
  - Pure routing/auth/header/merge logic has zero external dependencies so `--self-test` runs cleanly offline.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import hmac
import html
import json
import math
import os
import re
import secrets
import struct
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import comfy_workflows  # noqa: E402
import model_catalog as catalog  # noqa: E402

_VIDEO_JOB_LOG_LOCK = threading.Lock()
_VIDEO_JOB_LOG_MAX_BYTES = 8 * 1024 * 1024


def _video_job_log_path() -> Path:
    raw = os.environ.get("COMFYUI_VIDEO_LOG_FILE", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parent / "logs" / "video_jobs.log"


def _video_log_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        s = f"{v:.1f}"
    elif isinstance(v, (int, str)):
        s = str(v)
    else:
        s = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    s = s.replace("\r", " ").replace("\n", " ").strip()
    if not s:
        return '""'
    if any(ch.isspace() or ch in '"=' for ch in s):
        s = json.dumps(s[:280], ensure_ascii=False)
    return s


def video_job_log(event: str, *, job_id: str = "", **fields: Any) -> str:
    """Append one concise human-readable video job event to stdout and logs/video_jobs.log."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    parts = [ts, "[video]", event]
    if job_id:
        parts.append(f"job={job_id}")
    for k, v in fields.items():
        if v is None or v == "":
            continue
        parts.append(f"{k}={_video_log_value(v)}")
    line = " ".join(parts)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        p = _video_job_log_path()
        with _VIDEO_JOB_LOG_LOCK:
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                if p.is_file() and p.stat().st_size >= _VIDEO_JOB_LOG_MAX_BYTES:
                    os.replace(p, p.with_name(p.name + ".1"))
            except OSError:
                pass
            with p.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:
        pass
    return line


def _video_job_elapsed_sec(rec: Mapping[str, Any], now: Optional[float] = None) -> int:
    cur = float(time.time() if now is None else now)
    try:
        created = float(rec.get("created")) if rec.get("created") is not None else cur
    except (TypeError, ValueError):
        created = cur
    end_raw = rec.get("finished_at")
    if end_raw is not None:
        try:
            end = float(end_raw)
        except (TypeError, ValueError):
            end = cur
    else:
        end = cur
    return max(0, int(round(end - created)))


_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

_BASALT_EXACT_PATHS = frozenset(
    {
        "/metrics",
        "/slots",
        "/props",
        "/sleep",
        "/wake",
        "/load",
        "/tokenize",
        "/detokenize",
        "/api/state/stream",
        "/api/pricing",
    }
)

_COMFY_COOKIE_NAME = "g4_comfy_auth"
_COMFY_COOKIE_TTL_SEC = 7 * 24 * 3600


def normalize_host(host_header: str) -> str:
    """Normalize an HTTP Host header or allowed-host entry by stripping optional :port and lowercasing."""
    s = (host_header or "").strip().lower()
    if not s:
        return ""
    if s.startswith("["):
        end = s.find("]")
        if end != -1:
            return s[1:end]
        return s.strip("[]")
    if s.count(":") == 1:
        host_part, port_part = s.split(":", 1)
        if port_part.isdigit() or port_part == "":
            return host_part
    return s


def parse_allowed_hosts_arg(raw: str) -> set[str]:
    """Parse comma-separated allowed-host entries into normalized host strings."""
    hosts: set[str] = set()
    for part in (raw or "").split(","):
        norm = normalize_host(part)
        if norm:
            hosts.add(norm)
    return hosts


def check_allowed_host(host_header: str, allowed_hosts: set[str]) -> bool:
    """Verify request Host against allowed_hosts (empty set permits any host)."""
    if not allowed_hosts:
        return True
    norm_req = normalize_host(host_header)
    if not norm_req:
        return False
    norm_allowed = {normalize_host(h) for h in allowed_hosts if normalize_host(h)}
    return norm_req in norm_allowed


def _header_get_ci(headers: Mapping[str, str], name: str) -> str:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v or ""
    return ""


def extract_client_key(headers: Mapping[str, str]) -> str:
    """Extract client API key from Authorization: Bearer or x-api-key (case-insensitive)."""
    bearer = ""
    api_key = ""
    for k, v in headers.items():
        lk = k.lower()
        if lk == "authorization" and not bearer:
            val = (v or "").strip()
            if len(val) >= 7 and val[:7].lower() == "bearer ":
                bearer = val[7:].strip()
        elif lk == "x-api-key" and not api_key:
            api_key = (v or "").strip()
    return bearer or api_key


def extract_basic_credentials(headers: Mapping[str, str]) -> Optional[tuple[str, str]]:
    """Decode HTTP Basic Auth header into (user, password) if present and valid."""
    auth = _header_get_ci(headers, "authorization").strip()
    if len(auth) < 6 or auth[:6].lower() != "basic ":
        return None
    raw_b64 = auth[6:].strip()
    try:
        decoded = base64.b64decode(raw_b64, validate=True).decode("utf-8", "strict")
    except Exception:  # noqa: BLE001
        return None
    if ":" not in decoded:
        return None
    user, pwd = decoded.split(":", 1)
    return user, pwd


def _const_time_str_eq(a: str, b: str) -> bool:
    """Compare two strings in constant time without leaking secret length."""
    da = hashlib.sha256(a.encode("utf-8")).digest()
    db = hashlib.sha256(b.encode("utf-8")).digest()
    return hmac.compare_digest(da, db)


def check_auth(headers: Mapping[str, str], expected_key: str) -> bool:
    """Validate client API key using constant-time SHA-256 digest comparison (fails closed when expected_key empty)."""
    if not expected_key:
        return False
    got = extract_client_key(headers)
    if not got:
        return False
    return _const_time_str_eq(got, expected_key)


def make_comfy_cookie_token(expected_key: str, *, issued_at: Optional[int] = None) -> str:
    """Create a deterministic-secret HMAC-SHA256 session cookie token bound to expected_key."""
    ts = int(time.time()) if issued_at is None else int(issued_at)
    msg = f"comfy-v1:{ts}".encode("utf-8")
    sig = hmac.new(expected_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"{ts}.{sig}"


def verify_comfy_cookie_token(
    token: str,
    expected_key: str,
    *,
    now: Optional[int] = None,
    ttl_sec: int = _COMFY_COOKIE_TTL_SEC,
) -> bool:
    """Verify HMAC-SHA256 ComfyUI browser session cookie token."""
    if not token or not expected_key or "." not in token:
        return False
    ts_str, got_sig = token.split(".", 1)
    if not ts_str.isdigit() or len(got_sig) != 64:
        return False
    ts = int(ts_str)
    cur = int(time.time()) if now is None else int(now)
    if ts > cur + 300 or (cur - ts) > ttl_sec:
        return False
    expected_tok = make_comfy_cookie_token(expected_key, issued_at=ts)
    _, exp_sig = expected_tok.split(".", 1)
    return hmac.compare_digest(got_sig.encode("utf-8"), exp_sig.encode("utf-8"))


def extract_cookie(headers: Mapping[str, str], name: str) -> str:
    """Extract a named cookie value from Cookie request headers."""
    raw = _header_get_ci(headers, "cookie")
    if not raw:
        return ""
    for part in raw.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k.strip() == name:
            return v.strip()
    return ""


def check_comfy_auth(
    headers: Mapping[str, str],
    expected_key: str,
    *,
    now: Optional[int] = None,
) -> tuple[bool, str]:
    """Authenticate a ComfyUI request via Bearer/x-api-key, HTTP Basic, or signed browser cookie.

    Returns (ok, auth_kind) where auth_kind is one of 'header', 'basic', 'cookie', or 'none'.
    """
    if not expected_key:
        return False, "none"
    if check_auth(headers, expected_key):
        return True, "header"
    basic = extract_basic_credentials(headers)
    if basic is not None:
        user, pwd = basic
        pwd_ok = _const_time_str_eq(pwd, expected_key)
        user_ok = _const_time_str_eq(user, expected_key)
        if pwd_ok or user_ok:
            return True, "basic"
    cookie_val = extract_cookie(headers, _COMFY_COOKIE_NAME)
    if verify_comfy_cookie_token(cookie_val, expected_key, now=now):
        return True, "cookie"
    return False, "none"


def is_websocket_upgrade(headers: Mapping[str, str]) -> bool:
    """Return True when HTTP request headers ask for a WebSocket upgrade."""
    upgrade = _header_get_ci(headers, "upgrade").strip().lower()
    conn = _header_get_ci(headers, "connection").lower()
    return upgrade == "websocket" and "upgrade" in conn


def check_cookie_origin(
    headers: Mapping[str, str],
    allowed_hosts: set[str],
) -> bool:
    """Enforce strict same-origin verification for cookie-authenticated WS upgrades and mutations."""
    origin = _header_get_ci(headers, "origin").strip()
    if not origin:
        return False
    parsed = urllib.parse.urlsplit(origin)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    origin_host = normalize_host(parsed.netloc)
    if not origin_host:
        return False

    req_host = normalize_host(_header_get_ci(headers, "host"))
    if req_host and origin_host == req_host:
        return True

    # Support reverse proxies (e.g., Nginx over SSH tunnel forwarding Host: 127.0.0.1 + X-Forwarded-Host: <public>).
    xf_host_raw = _header_get_ci(headers, "x-forwarded-host").split(",", 1)[0].strip()
    xf_host = normalize_host(xf_host_raw)
    if xf_host and check_allowed_host(xf_host_raw, allowed_hosts) and origin_host == xf_host:
        return True
    return False


def sanitize_next_path(raw: str) -> str:
    """Restrict post-login redirect targets to safe relative paths on this origin."""
    s = (raw or "").strip()
    if not s or not s.startswith("/") or s.startswith("//") or s.startswith("/\\"):
        return "/"
    if "\r" in s or "\n" in s:
        return "/"
    if s.startswith("/_comfy_auth"):
        return "/"
    return s


def is_browser_html_request(method: str, path: str, headers: Mapping[str, str]) -> bool:
    """Return True if a browser navigation should be redirected to the login page instead of raw 401 JSON."""
    if (method or "").upper() != "GET":
        return False
    if is_websocket_upgrade(headers):
        return False
    clean = (path or "/").split("?", 1)[0]
    if clean.startswith("/api/") or clean in ("/system_stats", "/queue", "/history", "/object_info", "/prompt"):
        return False
    accept = _header_get_ci(headers, "accept").lower()
    return "text/html" in accept or clean == "/"


def resolve_route(
    method: str,
    path: str,
    *,
    rag_enabled: bool = True,
    comfy_enabled: bool = False,
    audio_enabled: bool = False,
) -> tuple[str, str]:
    """Map HTTP (method, path) to (route_name, upstream_path)."""
    clean = (path or "/").split("?", 1)[0] or "/"
    m = (method or "").upper()

    if clean in ("/health", "/v1/health"):
        return ("health", "/health")
    if clean == "/v1/sys/hw" and m in ("GET", "HEAD"):
        return ("sys_hw", "/v1/sys/hw")
    if clean == "/v1/sys/logs" and m in ("GET", "HEAD"):
        return ("sys_logs", "/v1/sys/logs")
    if clean in ("/v1/models", "/v1/models/") and m in ("GET", "HEAD"):
        return ("models", "/v1/models")
    if clean.startswith("/v1/models/") and len(clean) > len("/v1/models/") and m in ("GET", "HEAD"):
        return ("model_retrieve", clean)

    if comfy_enabled and clean in ("/_comfy_auth/login", "/_comfy_auth/logout"):
        return ("comfy_auth", clean)

    if audio_enabled:
        if m == "POST" and clean in ("/v1/audio/speech", "/v1/audio/transcriptions", "/v1/audio/translations"):
            return ("audio", clean)
        if m in ("GET", "HEAD") and clean == "/v1/audio/voices":
            return ("audio", clean)

    if rag_enabled:
        if clean == "/v1/embeddings":
            return ("embed", "/v1/embeddings")
        if clean == "/embeddings" and (m != "GET" or not comfy_enabled):
            return ("embed", "/v1/embeddings")
        if clean == "/embedding":
            return ("embed", "/embedding")
        if clean in ("/v1/rerank", "/v1/reranking", "/rerank", "/reranking"):
            return ("rerank", "/v1/rerank")

    if comfy_enabled:
        if m == "GET" and clean == "/v1/loras":
            return ("loras_list", "/v1/loras")
        if m in ("GET", "HEAD") and clean == "/v1/media/view":
            return ("media_view", "/view")
        if m == "POST" and clean == "/v1/images/generations":
            return ("images_gen", "/v1/images/generations")
        if m == "POST" and clean == "/v1/images/edits":
            return ("images_edit", "/v1/images/edits")
        if m == "POST" and clean == "/v1/videos/generations":
            return ("videos_gen", "/v1/videos/generations")
        for media in ("images", "videos"):
            base = f"/v1/{media}/generations"
            if m == "GET" and clean.rstrip("/") == base:
                return ("videos_list", base)
            if clean.startswith(base + "/") and clean[len(base)+1:]:
                if m == "GET":
                    return ("videos_poll", clean)
                if m == "DELETE" or (m == "POST" and clean.endswith("/cancel")):
                    return ("videos_cancel", clean)
        if clean == "/v1" or clean.startswith("/v1/") or clean in _BASALT_EXACT_PATHS:
            return ("basalt", clean)
        return ("comfyui", clean)

    return ("basalt", clean)


def filter_hop_by_hop_headers(
    headers: Mapping[str, str],
    *,
    keep_host: bool,
    drop_content_length: bool = False,
) -> dict[str, str]:
    """Filter RFC 9110 hop-by-hop headers (plus Connection-listed tokens and optionally Host/Content-Length)."""
    extra_hop: set[str] = set()
    for k, v in headers.items():
        if k.lower() == "connection":
            for tok in (v or "").split(","):
                t = tok.strip().lower()
                if t:
                    extra_hop.add(t)

    out: dict[str, str] = {}
    for k, v in headers.items():
        lk = k.lower()
        if lk in _HOP_BY_HOP_HEADERS or lk in extra_hop:
            continue
        if not keep_host and lk == "host":
            continue
        if drop_content_length and lk == "content-length":
            continue
        out[k] = v
    return out


def _pick_model_entry(payload: Any, alias: str) -> dict[str, Any]:
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        for item in payload["data"]:
            if isinstance(item, dict) and item.get("id") == alias:
                return dict(item)
        if len(payload["data"]) == 1 and isinstance(payload["data"][0], dict):
            entry = dict(payload["data"][0])
            entry["id"] = alias
            return entry
    return {"id": alias, "object": "model", "owned_by": "llama.cpp"}


_BASALT_FILE_MAGIC = b"BASALTMF"
_BASALT_FILE_VERSION = 2
_BASALT_HEADER_BYTES = 64 << 10
_BASALT_HEADER_STRUCT = struct.Struct("<8sIIQ40s")
_BASALT_ENTRY_STRUCT = struct.Struct("<64sQQ32s16s")
_BASALT_MAX_SECTIONS = (_BASALT_HEADER_BYTES - _BASALT_HEADER_STRUCT.size) // _BASALT_ENTRY_STRUCT.size
_BASALT_META_MAX_BYTES = 8 << 20
_BASALT_FILE_META_CACHE: dict[tuple[str, int, int, int], dict[str, Any]] = {}
_BASALT_FILE_META_LOCK = threading.Lock()
_INSTANCE_META_CACHE: dict[str, tuple[int, int, int, dict[str, Any]]] = {}
_INSTANCE_META_LOCK = threading.Lock()

_QUANT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[-_.])MXFP8(?:$|[-_.])", re.IGNORECASE), "MXFP8"),
    (re.compile(r"(?:^|[-_.])NVFP4(?:$|[-_.])", re.IGNORECASE), "NVFP4"),
    (re.compile(r"(?:^|[-_.])MXFP4(?:$|[-_.])", re.IGNORECASE), "MXFP4"),
    (re.compile(r"(?:^|[-_.])STQ(?:$|[-_.])", re.IGNORECASE), "STQ"),
    (re.compile(r"(?:^|[-_.])FP8[-_.]SCALED(?:$|[-_.])", re.IGNORECASE), "FP8_SCALED"),
    (re.compile(r"(?:^|[-_.])BF16(?:$|[-_.])", re.IGNORECASE), "BF16"),
    (re.compile(r"(?:^|[-_.])FP16(?:$|[-_.])", re.IGNORECASE), "FP16"),
    (re.compile(r"(?:^|[-_.])FP8(?:$|[-_.])", re.IGNORECASE), "FP8"),
    (re.compile(r"(?:^|[-_.])INT8(?:$|[-_.])", re.IGNORECASE), "INT8"),
    (re.compile(r"(?:^|[-_.])INT4(?:$|[-_.])", re.IGNORECASE), "INT4"),
    (re.compile(r"(?:^|[-_.])(Q8_0|Q6_K_L|Q6_K|Q5_K_M|Q5_K_S|Q5_K|Q4_K_M|Q4_K_S|Q4_K|IQ4_NL|IQ4_XS)(?:$|[-_.])", re.IGNORECASE), ""),
)
_PLE_QUANT_RE = re.compile(
    r"(?:^|[-_.])(?:PLE[-_.]?(Q8_0|Q8|Q6_K|Q5_K|Q4_K|F16|BF16|FP16|NVFP4|MXFP8)|(Q8_0|Q8|Q6_K|Q5_K|Q4_K|F16|BF16|FP16)[-_.]?PLE)(?:$|[-_.])",
    re.IGNORECASE,
)


def _safe_basename(raw_path: Any) -> str:
    if not isinstance(raw_path, str):
        return ""
    s = raw_path.strip().replace("\\", "/")
    if not s:
        return ""
    return s.rsplit("/", 1)[-1]


def _sanitize_host_path_fields(entry: dict[str, Any]) -> None:
    """Strip host filesystem directory prefixes from preserved upstream fields (`root`, `meta.model_path`, `meta.path`)."""
    raw_root = entry.get("root")
    if isinstance(raw_root, str) and (raw_root.startswith("/") or "\\" in raw_root):
        entry["root"] = _safe_basename(raw_root)
    raw_meta = entry.get("meta")
    if isinstance(raw_meta, dict):
        changed = False
        sanitized_meta = dict(raw_meta)
        for pkey in ("model_path", "path"):
            pval = sanitized_meta.get(pkey)
            if isinstance(pval, str) and (pval.startswith("/") or "\\" in pval):
                sanitized_meta[pkey] = _safe_basename(pval)
                changed = True
        if changed:
            entry["meta"] = sanitized_meta


def _positive_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    if isinstance(val, float) and val.is_integer():
        iv = int(val)
        return iv if iv > 0 else None
    if isinstance(val, str) and val.strip().isdigit():
        iv = int(val.strip())
        return iv if iv > 0 else None
    return None


def _nonneg_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float) and val.is_integer():
        iv = int(val)
        return iv if iv >= 0 else None
    if isinstance(val, str) and val.strip().isdigit():
        iv = int(val.strip())
        return iv if iv >= 0 else None
    return None


def _infer_quant_from_filename(name: str) -> str:
    if not name:
        return ""
    stem = _safe_basename(name)
    for ext in (".basalt", ".gguf", ".safetensors"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    # Strip PLE suffix before detecting main weight quantization so PLE-Q8_0 / Q8PLE never masks NVFP4,
    # keeping a separator so adjacent tokens stay bounded.
    stem_no_ple = _PLE_QUANT_RE.sub("-", stem)
    for pat, label in _QUANT_PATTERNS:
        m = pat.search(stem_no_ple)
        if m:
            return label or m.group(1).upper()
    return ""


def _infer_ple_quant_from_filename(name: str) -> str:
    if not name:
        return ""
    m = _PLE_QUANT_RE.search(_safe_basename(name))
    if not m:
        return ""
    raw = (m.group(1) or m.group(2) or "").upper()
    return "Q8_0" if raw == "Q8" else raw


def _infer_model_variant(weight_file: str, hf_repo: str) -> str:
    combined = f"{weight_file} {hf_repo}".lower()
    if "heretic" in combined:
        if "cyber" in combined:
            return "swift-heretic-cyber" if "swift" in combined else "heretic-cyber"
        return "swift-heretic" if "swift" in combined else "heretic"
    if "unbound" in combined:
        return "unbound"
    if "uncensored" in combined or "abliterated" in combined:
        return "uncensored"
    if "swift" in combined:
        return "swift"
    if (hf_repo or "").strip().lower() in (
        "jesdga/qwen4-35b-a3b-basalt",
        "jesdga/muse-glimmer-1.5-basalt",
    ):
        return "official"
    return ""


def read_basalt_file_meta(model_path: str) -> dict[str, Any]:
    """Read scalar architecture metadata from a local `.basalt` v2 file header + `meta` section (fail-open, stat-cached)."""
    if not model_path or not isinstance(model_path, str):
        return {}
    p = Path(model_path)
    try:
        st = p.stat()
    except OSError:
        return {}
    if not p.is_file() or st.st_size < _BASALT_HEADER_BYTES:
        return {}

    cache_key = (str(p), st.st_ino, st.st_mtime_ns, st.st_size)
    with _BASALT_FILE_META_LOCK:
        cached = _BASALT_FILE_META_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    try:
        with p.open("rb") as fh:
            head = fh.read(_BASALT_HEADER_BYTES)
            if len(head) < _BASALT_HEADER_BYTES:
                return {}
            magic, version, n_sections, file_bytes, _reserved = _BASALT_HEADER_STRUCT.unpack_from(head, 0)
            if (
                magic != _BASALT_FILE_MAGIC
                or version != _BASALT_FILE_VERSION
                or n_sections == 0
                or n_sections > _BASALT_MAX_SECTIONS
                or file_bytes > st.st_size
            ):
                return {}
            sections: dict[str, tuple[int, int]] = {}
            for i in range(n_sections):
                raw_name, off, size, _digest, _pad = _BASALT_ENTRY_STRUCT.unpack_from(
                    head, _BASALT_HEADER_STRUCT.size + i * _BASALT_ENTRY_STRUCT.size
                )
                sec_name = raw_name.split(b"\0", 1)[0].decode("utf-8", "ignore")
                if sec_name:
                    sections[sec_name] = (off, size)
            meta_entry = sections.get("meta")
            meta_obj: dict[str, Any] = {}
            if meta_entry is not None:
                meta_off, meta_size = meta_entry
                if 0 < meta_size <= _BASALT_META_MAX_BYTES and meta_off + meta_size <= st.st_size:
                    fh.seek(meta_off)
                    raw_meta = fh.read(meta_size)
                    parsed = json.loads(raw_meta.decode("utf-8", "replace"))
                    if isinstance(parsed, dict):
                        meta_obj = parsed
    except Exception:  # noqa: BLE001
        return {}

    gguf_kv = meta_obj.get("gguf_kv") if isinstance(meta_obj.get("gguf_kv"), dict) else {}
    arch = str(gguf_kv.get("general.architecture") or "").strip()
    model_name = str(meta_obj.get("name") or gguf_kv.get("general.name") or "").strip()

    has_vision_kv = (
        _positive_int(gguf_kv.get("vision.block_count")) is not None
        or any(str(k).startswith("museglimmer.vision.") for k in gguf_kv)
        or (bool(arch) and any(str(k).startswith(f"{arch}.vision.") for k in gguf_kv))
    )
    has_dflash2_kv = (
        _positive_int(gguf_kv.get("museglimmer.dflash.block_count")) is not None
        or (bool(arch) and _positive_int(gguf_kv.get(f"{arch}.dflash.block_count")) is not None)
    )

    out: dict[str, Any] = {
        "file_size_bytes": int(st.st_size),
        "format_version": _BASALT_FILE_VERSION,
        "has_vision_mmproj": any(s.startswith("vision/") for s in sections) or has_vision_kv,
        "has_dflash2": ("dflash2" in sections) or has_dflash2_kv,
        "has_dmtp": "dmtp" in sections,
        "has_mtp": any(s.startswith("mtp/") for s in sections),
    }
    if model_name:
        out["model_name"] = model_name
    if arch:
        out["architecture"] = arch
        for suffix, out_key in (
            ("context_length", "n_ctx_train"),
            ("block_count", "n_layer"),
            ("embedding_length", "n_embd"),
            ("attention.head_count", "n_head"),
            ("attention.head_count_kv", "n_head_kv"),
            ("expert_count", "n_expert"),
            ("expert_used_count", "n_expert_used"),
            ("vocab_size", "n_vocab"),
        ):
            val = _positive_int(gguf_kv.get(f"{arch}.{suffix}"))
            if val is not None:
                out[out_key] = val
    if "n_vocab" not in out:
        gen_vocab = _positive_int(gguf_kv.get("general.vocab_size"))
        if gen_vocab is not None:
            out["n_vocab"] = gen_vocab

    with _BASALT_FILE_META_LOCK:
        if len(_BASALT_FILE_META_CACHE) >= 16:
            _BASALT_FILE_META_CACHE.clear()
        _BASALT_FILE_META_CACHE[cache_key] = dict(out)
    return out


def load_instance_meta(meta_path: str) -> dict[str, Any]:
    """Load non-secret instance metadata JSON written by boot_g4.py (stat-cached; reloads on change)."""
    if not meta_path or not isinstance(meta_path, str):
        return {}
    p = Path(meta_path)
    try:
        st = p.stat()
    except OSError:
        return {}
    if not p.is_file() or st.st_size <= 0 or st.st_size > (2 << 20):
        return {}
    key = str(p)
    with _INSTANCE_META_LOCK:
        prev = _INSTANCE_META_CACHE.get(key)
        if prev is not None and prev[0] == st.st_ino and prev[1] == st.st_mtime_ns and prev[2] == st.st_size:
            return prev[3]
    try:
        parsed = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return {}
    except Exception:  # noqa: BLE001
        return {}
    with _INSTANCE_META_LOCK:
        if len(_INSTANCE_META_CACHE) >= 16:
            _INSTANCE_META_CACHE.clear()
        _INSTANCE_META_CACHE[key] = (st.st_ino, st.st_mtime_ns, st.st_size, parsed)
    return parsed


def prune_comfy_output_dir(
    out_dir: Path,
    *,
    max_bytes: int,
    min_age_sec: float = 180.0,
    now: Optional[float] = None,
) -> tuple[int, int]:
    """LRU-prune terminal ComfyUI output artifacts above `max_bytes`, sparing files newer than `min_age_sec`."""
    if max_bytes <= 0 or not out_dir.is_dir():
        return (0, 0)
    now_ts = time.time() if now is None else float(now)
    entries: list[tuple[float, int, Path]] = []
    total_bytes = 0
    try:
        for root_str, _dirs, files in os.walk(out_dir):
            root_p = Path(root_str)
            for fname in files:
                if fname.startswith(".") or fname.endswith((".tmp", ".part", ".incomplete")):
                    continue
                p = root_p / fname
                try:
                    st = p.stat()
                except OSError:
                    continue
                if not p.is_file():
                    continue
                total_bytes += st.st_size
                entries.append((st.st_mtime, st.st_size, p))
    except OSError:
        return (0, 0)

    if total_bytes <= max_bytes:
        return (0, 0)

    # Oldest mtime first (LRU eviction), skipping freshly generated/in-flight outputs.
    entries.sort(key=lambda item: item[0])
    deleted = 0
    freed = 0
    touched_parents: set[Path] = set()
    for mtime, sz, p in entries:
        if total_bytes <= max_bytes:
            break
        if (now_ts - mtime) < min_age_sec:
            continue
        try:
            p.unlink()
        except OSError:
            continue
        deleted += 1
        freed += sz
        total_bytes -= sz
        if p.parent != out_dir:
            touched_parents.add(p.parent)

    for sub in sorted(touched_parents, key=lambda d: len(d.parts), reverse=True):
        cur = sub
        while cur != out_dir and out_dir in cur.parents:
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent
    return (deleted, freed)


def _comfy_pack_spec(pack: str, active_packs: list[str]) -> dict[str, Any]:
    """Return canonical real-parameter specification for a ComfyUI media pack (derived from comfy_workflows)."""
    has_t2i = any(p in active_packs for p in _COMFY_IMAGE_FAMILIES)
    def_img_fam, def_img_id = resolve_image_backend("auto", active_packs) if has_t2i else ("", "")
    has_vid = any(p in active_packs for p in _COMFY_VIDEO_FAMILIES)
    def_vid_fam, def_vid_id = resolve_video_backend("auto", active_packs) if has_vid else ("", "")
    _ = (def_img_fam, def_vid_fam)

    if pack in catalog.H3_PACKS:
        image = pack == "h3_image"
        ref = pack == "h3_ref"
        model_id = _COMFY_PACK_TO_MODEL_ID[pack]
        weights = comfy_workflows.h3_weights(pack)
        iq, vq, enc, vae = catalog.PRECISION.split(":")
        params = {"precision": (iq if image else vq).upper(), "encoder_precision": enc.upper(),
                  "vae_precision": "FP16" if image else vae.upper(), "size_step": 32,
                  "default_steps": 6 if image else 20, "scheduler": "simple",
                  "sampler": "euler" if image else "res_multistep",
                  "default_width": 2048 if image else 1344, "default_height": 2048 if image else 768,
                  "default_size": "2048x2048" if image else "1344x768", "min_size": 512 if image else 320,
                  "max_size": 6144 if image else 1344, "max_pixels": (20 if image else 1) * 1024**2,
                  "max_images": 16 if image else (9 if ref else 2)}
        caps = {"negative_prompt": False, "loras": False, "prompt_language": "zh,en", "auto_translate_zh": False}
        if image:
            params.update(default_cfg=1.0, max_batch_size=1)
            caps.update(text_to_image=True, image_to_image=True, inpainting=False, multi_reference=True)
        else:
            params.update(default_fps=24, default_duration_sec=5, min_duration_sec=4, max_duration_sec=15,
                          min_frames=107, max_frames=362, frame_rule="17k+5", audio_vae_precision="FP32")
            caps.update(text_to_video=not ref, image_to_video=True, audio=True, first_last_frame=not ref,
                        multi_reference=ref, **{"async": True})
            if ref:
                params.update(max_videos=3, max_audios=3, max_references=12)
        kind = "image" if image else "video"
        return {
            "id": model_id, "task": kind + "_generation", "aliases": [pack, pack.replace("_", "-")],
            "description": {"h3_image": "MiniMax H3 Image: text or 1-16 images for editing (image_b64 + reference_images_b64).",
                            "h3_video": "MiniMax H3 FL2VA: text, first image_b64 or first + last_image_b64 with stereo sound.",
                            "h3_ref": "MiniMax H3 Ref2VA: mixed reference_images_b64, reference_videos_b64, reference_audios_b64; not locked first/last."}[pack],
            "architecture": {"input_modalities": ["text", "image"] + (["video", "audio"] if ref else []),
                             "output_modalities": ["image"] if image else ["video", "audio"]},
            "endpoints": ["/v1/images/generations", "/v1/images/edits"] if image else ["/v1/videos/generations"],
            "default_for": [kind] if model_id in (def_img_id, def_vid_id) else [],
            "capabilities": caps, "parameters": params, "weights": weights,
            "_primary_asset_kind": "diffusion_models", "_primary_assets": [weights["backbone"]],
        }

    if pack == "anima":
        return {
            "id": "anima",
            "description": "Uncensored 2B anime DiT (Anima Aesthetic v1.1 + Qwen3-0.6B): excels at hybrid natural-language + Danbooru prompts, lighting, and multi-character scenes (non-commercial CircleStone license, default 896x1152).",
            "task": "image_generation",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
            "endpoints": ["/v1/images/generations", "/v1/images/edits"],
            "aliases": ["anima-aesthetic", "anima-v1.1", "anima-1.1", "anima-v1"],
            "default_for": ["image"] if def_img_id == "anima" else [],
            "capabilities": {
                "text_to_image": True,
                "image_to_image": True,
                "inpainting": True,
                "negative_prompt": True,
                "loras": True,
                "lora_targets": ["model"],
                "prompt_language": "en",
                "auto_translate_zh": True,
            },
            "parameters": {
                "precision": "BF16",
                "sampler": "er_sde",
                "scheduler": "simple",
                "default_size": "896x1152",
                "default_width": 896,
                "default_height": 1152,
                "size_step": 16,
                "min_size": 512,
                "max_size": 1536,
                "default_steps": 30,
                "default_cfg": 4.5,
                "default_denoise": 0.6,
                "default_inpaint_denoise": 0.75,
                "max_loras": 6,
            },
            "weights": {
                "backbone": comfy_workflows.DEFAULT_ANIMA_UNET,
                "text_encoder": comfy_workflows.DEFAULT_ANIMA_CLIP,
                "vae": comfy_workflows.DEFAULT_ANIMA_VAE,
            },
            "_primary_asset_kind": "diffusion_models",
            "_primary_assets": [comfy_workflows.DEFAULT_ANIMA_UNET],
        }
    if pack == "illustrious":
        return {
            "id": "wai-illustrious",
            "description": "Uncensored WAI-NSFW-Illustrious v17 FP16 SDXL: clean vibrant anime aesthetics, reliable anatomy, and broad Illustrious LoRA compatibility (default 832x1216).",
            "task": "image_generation",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
            "endpoints": ["/v1/images/generations", "/v1/images/edits"],
            "aliases": ["illustrious", "wai", "wai-nsfw-illustrious", "wai-illustrious-v17", "wai-v17"],
            "default_for": ["image"] if def_img_id == "wai-illustrious" else [],
            "capabilities": {
                "text_to_image": True,
                "image_to_image": True,
                "inpainting": True,
                "negative_prompt": True,
                "loras": True,
                "lora_targets": ["model", "clip"],
                "prompt_language": "en",
                "auto_translate_zh": True,
            },
            "parameters": {
                "precision": "FP16",
                "sampler": "euler_ancestral",
                "scheduler": "normal",
                "clip_skip": -2,
                "default_size": "832x1216",
                "default_width": 832,
                "default_height": 1216,
                "size_step": 8,
                "min_size": 512,
                "max_size": 1536,
                "default_steps": 28,
                "default_cfg": 5.5,
                "default_denoise": 0.6,
                "default_inpaint_denoise": 0.75,
                "max_loras": 6,
            },
            "weights": {"checkpoint": comfy_workflows.DEFAULT_ILLUSTRIOUS_CKPT},
            "_primary_asset_kind": "checkpoints",
            "_primary_assets": [comfy_workflows.DEFAULT_ILLUSTRIOUS_CKPT],
        }
    if pack == "noobai":
        return {
            "id": "noobai-xl",
            "description": "Uncensored anime V-Pred SDXL with strong character/artist tag fidelity (non-commercial Fair AI license, default 832x1216).",
            "task": "image_generation",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
            "endpoints": ["/v1/images/generations", "/v1/images/edits"],
            "aliases": ["noobai", "noobai-vpred", "noobai-xl-vpred"],
            "default_for": ["image"] if def_img_id == "noobai-xl" else [],
            "capabilities": {
                "text_to_image": True,
                "image_to_image": True,
                "inpainting": True,
                "negative_prompt": True,
                "loras": True,
                "lora_targets": ["model", "clip"],
                "prompt_language": "en",
                "auto_translate_zh": True,
            },
            "parameters": {
                "precision": "FP16",
                "sampler": "euler",
                "scheduler": "normal",
                "prediction_type": "v_prediction",
                "zsnr": True,
                "clip_skip": -2,
                "default_size": "832x1216",
                "default_width": 832,
                "default_height": 1216,
                "size_step": 8,
                "min_size": 512,
                "max_size": 1536,
                "default_steps": 30,
                "default_cfg": 4.5,
                "default_denoise": 0.6,
                "default_inpaint_denoise": 0.75,
                "max_loras": 6,
            },
            "weights": {"checkpoint": comfy_workflows.DEFAULT_NOOBAI_CKPT},
            "_primary_asset_kind": "checkpoints",
            "_primary_assets": [comfy_workflows.DEFAULT_NOOBAI_CKPT],
        }
    if pack == "qwen_image":
        return {
            "id": "qwen-image-2.1",
            "description": "SFW Qwen-Image 2.1 Turbo BF16 (8-step): top-tier Chinese/English typography + native instruction-based image editing.",
            "task": "image_generation",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
            "endpoints": ["/v1/images/generations", "/v1/images/edits"],
            "aliases": ["qwen_image", "qwen-image", "qwen-image-2.1-turbo", "qwen21"],
            "default_for": ["image"] if def_img_id == "qwen-image-2.1" else [],
            "capabilities": {
                "text_to_image": True,
                "image_to_image": True,
                "inpainting": True,
                "negative_prompt": True,
                "negative_prompt_requires_cfg_gt_1": True,
                "loras": True,
                "lora_targets": ["model"],
                "prompt_language": "zh,en",
                "auto_translate_zh": False,
            },
            "parameters": {
                "precision": "BF16",
                "sampler": "euler",
                "scheduler": "simple",
                "default_size": "1024x1024",
                "default_width": 1024,
                "default_height": 1024,
                "size_step": 32,
                "min_size": 256,
                "max_size": 2048,
                "default_steps": 8,
                "default_cfg": 1.0,
                "default_denoise": 1.0,
                "default_inpaint_denoise": 0.75,
                "max_loras": 6,
            },
            "weights": {
                "backbone": comfy_workflows.DEFAULT_QWEN_IMAGE_UNET,
                "text_encoder": comfy_workflows.DEFAULT_QWEN_IMAGE_CLIP,
                "vae": comfy_workflows.DEFAULT_QWEN_IMAGE_VAE,
            },
            "_primary_asset_kind": "diffusion_models",
            "_primary_assets": [comfy_workflows.DEFAULT_QWEN_IMAGE_UNET],
        }
    if pack == "qwen_image_unc":
        return {
            "id": "qwen-image-2.1-uncensored",
            "description": "Uncensored Qwen-Image 2.1 Omni BF16 (4-step Turbo LoRA): fast T2I + native instruction image editing + strong Chinese/English text.",
            "task": "image_generation",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
            "endpoints": ["/v1/images/generations", "/v1/images/edits"],
            "aliases": ["qwen_image_unc", "qwen-image-unc", "qwen-image-omni", "qwen-image-2.1-omni"],
            "default_for": ["image"] if def_img_id == "qwen-image-2.1-uncensored" else [],
            "capabilities": {
                "text_to_image": True,
                "image_to_image": True,
                "inpainting": True,
                "negative_prompt": True,
                "negative_prompt_requires_cfg_gt_1": True,
                "loras": True,
                "lora_targets": ["model"],
                "prompt_language": "zh,en",
                "auto_translate_zh": False,
            },
            "parameters": {
                "precision": "BF16",
                "sampler": "euler",
                "scheduler": "simple",
                "default_size": "1024x1024",
                "default_width": 1024,
                "default_height": 1024,
                "size_step": 32,
                "min_size": 256,
                "max_size": 2048,
                "default_steps": 4,
                "default_cfg": 1.0,
                "default_denoise": 1.0,
                "default_inpaint_denoise": 0.75,
                "max_loras": 6,
            },
            "weights": {
                "backbone": comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_UNET,
                "turbo_lora": comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_LORA,
                "text_encoder": comfy_workflows.DEFAULT_QWEN_IMAGE_CLIP,
                "vae": comfy_workflows.DEFAULT_QWEN_IMAGE_VAE,
            },
            "_primary_asset_kind": "diffusion_models",
            "_primary_assets": [comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_UNET],
        }
    if pack == "wan22_hq":
        params: dict[str, Any] = {
            "precision": "FP16",
            "default_size": "832x480",
            "default_width": 832,
            "default_height": 480,
            "size_step": 16,
            "min_size": 320,
            "max_size": 1280,
            "default_fps": 16,
            "default_duration_sec": 5.0,
            "min_frames": 17,
            "max_frames": 161,
            "frame_rule": "4k+1",
            "default_steps": 20,
            "default_cfg": 3.5,
            "fast_steps": 4,
            "fast_cfg": 1.0,
            "max_loras": 6,
            "lora_presets": ["none", "nsfw", "anime", "anime_nsfw"],
            "bundled_loras": {
                "nsfw_high": comfy_workflows.DEFAULT_WAN22_NSFW_LORA_HIGH,
                "nsfw_low": comfy_workflows.DEFAULT_WAN22_NSFW_LORA_LOW,
                "anime_low": comfy_workflows.DEFAULT_WAN22_ANIME_LORA_LOW,
            },
        }
        if has_t2i and def_img_id:
            params["default_first_frame_model"] = def_img_id
        if _wan_portrait_720(active_packs):
            params["default_size"] = "720x1280"
            params["default_width"] = 720
            params["default_height"] = 1280
        return {
            "id": "wan2.2-hq",
            "description": "Uncensored Wan 2.2 14B FP16 MoE video (silent, 20-step / 4-step fast, bundled lora_preset=anime_nsfw|nsfw|anime, auto T2I->I2V).",
            "task": "video_generation",
            "architecture": {
                "input_modalities": ["text", "image"] if has_t2i else ["image"],
                "output_modalities": ["video"],
            },
            "endpoints": ["/v1/videos/generations"],
            "aliases": ["wan22-hq", "wan22_hq", "wan-hq", "wan", "wan2.2", "wan22", "wan2.2-i2v"],
            "default_for": ["video"] if def_vid_id == "wan2.2-hq" else [],
            "capabilities": {
                "image_to_video": True,
                "text_to_video": has_t2i,
                "t2i_to_i2v_chain": has_t2i,
                "audio": False,
                "fast_mode": True,
                "async": True,
                "tiled_vae": True,
                "loras": True,
                "lora_targets": ["both", "high", "low"],
                "prompt_language": "zh,en",
                "auto_translate_zh": False,
            },
            "parameters": params,
            "weights": {
                "high_noise": comfy_workflows.DEFAULT_WAN22_I2V_HIGH_FP16,
                "low_noise": comfy_workflows.DEFAULT_WAN22_I2V_LOW_FP16,
                "text_encoder": comfy_workflows.DEFAULT_WAN22_CLIP,
                "vae": comfy_workflows.DEFAULT_WAN22_VAE,
            },
            "_primary_asset_kind": "diffusion_models",
            "_primary_assets": [
                comfy_workflows.DEFAULT_WAN22_I2V_HIGH_FP16,
                comfy_workflows.DEFAULT_WAN22_I2V_LOW_FP16,
            ],
        }
    if pack == "ltx25_unc":
        return {
            "id": "ltx-2.5-uncensored",
            "description": "Uncensored LTX-2.5 v1.1 FP8_scaled video + synced 48kHz audio (up to 20s, 4-8 step DMD + Eros10 baked-in, supports [VISUAL]/[SPEECH]/[SOUNDS] tags).",
            "task": "video_generation",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["video", "audio"]},
            "endpoints": ["/v1/videos/generations"],
            "aliases": ["ltx_unc", "ltx25_unc", "ltx-2.5-unc", "ltx2.5-uncensored", "ltx", "ltx2.5", "ltx-2.5", "ltx25"],
            "default_for": ["video"] if def_vid_id == "ltx-2.5-uncensored" else [],
            "capabilities": {
                "text_to_video": True,
                "image_to_video": True,
                "audio": True,
                "async": True,
                "tiled_vae": True,
                "loras": False,
                "prompt_language": "en",
                "auto_translate_zh": True,
            },
            "parameters": {
                "precision": "FP8_SCALED",
                "default_size": "1280x704",
                "default_width": 1280,
                "default_height": 704,
                "size_step": 64,
                "min_size": 512,
                "max_size": 1920,
                "default_fps": 24,
                "default_duration_sec": 5.0,
                "max_duration_sec": 20.0,
                "min_frames": 25,
                "max_frames": 481,
                "frame_rule": "8k+1",
                "default_strength": 0.7,
            },
            "weights": {
                "backbone": comfy_workflows.DEFAULT_LTX25_UNC_UNET,
                "text_encoder": comfy_workflows.DEFAULT_LTX25_UNC_CLIP,
                "video_vae": comfy_workflows.DEFAULT_LTX25_UNC_VIDEO_VAE,
                "audio_vae": comfy_workflows.DEFAULT_LTX25_UNC_AUDIO_VAE,
                "upscaler": comfy_workflows.DEFAULT_LTX25_UPSCALER,
            },
            "_primary_asset_kind": "diffusion_models",
            "_primary_assets": [comfy_workflows.DEFAULT_LTX25_UNC_UNET],
        }
    raise ValueError(f"unsupported ComfyUI pack: {pack!r}")

_REASONING_EFFORT_ORDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_TASK_TO_TOP_LEVEL_TYPE: dict[str, str] = {
    "embedding": "embedding",
    "rerank": "rerank",
    "text_to_speech": "speech",
    "speech_to_text": "transcription",
    "image_generation": "image",
    "video_generation": "video",
}


def _order_reasoning_levels(efforts: Sequence[Any]) -> list[str]:
    """Normalize and order reasoning effort levels low->high (matching Codex/Magpie)."""
    seen: list[str] = []
    for raw in efforts:
        if not isinstance(raw, str):
            continue
        lv = raw.strip().lower()
        if lv and lv not in seen:
            seen.append(lv)
    ordered = [lv for lv in _REASONING_EFFORT_ORDER if lv in seen]
    for lv in seen:
        if lv not in ordered:
            ordered.append(lv)
    return ordered


def _apply_model_top_level_compat(entry: dict[str, Any]) -> dict[str, Any]:
    """Project standard top-level fields read by OpenRouter/Codex/Magpie/models.dev clients."""
    arch = entry.get("architecture") if isinstance(entry.get("architecture"), dict) else {}
    in_mods = [str(x) for x in (arch.get("input_modalities") or []) if isinstance(x, str) and x]
    out_mods = [str(x) for x in (arch.get("output_modalities") or []) if isinstance(x, str) and x]
    if in_mods:
        entry["input_modalities"] = in_mods
    if out_mods:
        entry["output_modalities"] = out_mods
    if entry.get("task") == "chat" and in_mods:
        entry["supports_images"] = "image" in in_mods

    eps = [str(x) for x in (entry.get("endpoints") or []) if isinstance(x, str) and x]
    if eps:
        entry["supported_endpoints"] = eps

    reasoning = entry.get("reasoning") if isinstance(entry.get("reasoning"), dict) else {}
    raw_efforts = reasoning.get("supported_efforts")
    if isinstance(raw_efforts, list) and raw_efforts:
        levels = _order_reasoning_levels(raw_efforts)
        if levels:
            entry["supported_reasoning_levels"] = levels

    top_type = _TASK_TO_TOP_LEVEL_TYPE.get(str(entry.get("task") or ""))
    if top_type and not entry.get("type"):
        entry["type"] = top_type
    return entry


def enrich_basalt_model_entry(
    item: dict[str, Any],
    *,
    props: Optional[dict[str, Any]] = None,
    status: Optional[dict[str, Any]] = None,
    metrics: Optional[dict[str, Any]] = None,
    instance_meta: Optional[dict[str, Any]] = None,
    file_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Non-destructively enrich a Basalt `/v1/models` row with live runtime & weight parameters."""
    entry = dict(item)
    _sanitize_host_path_fields(entry)
    model_id = str(entry.get("id") or "")

    b_meta = (
        instance_meta.get("basalt")
        if isinstance(instance_meta, dict) and isinstance(instance_meta.get("basalt"), dict)
        else {}
    )
    props_ok = isinstance(props, dict) and (not props.get("model_alias") or props.get("model_alias") == model_id)
    status_ok = isinstance(status, dict) and (not status.get("model") or status.get("model") == model_id)
    eng = (
        metrics.get("engine")
        if isinstance(metrics, dict) and isinstance(metrics.get("engine"), dict)
        else {}
    )
    metrics_ok = bool(eng) and (not eng.get("model") or eng.get("model") == model_id)
    meta_matches = bool(b_meta) and (not b_meta.get("alias") or b_meta.get("alias") == model_id)

    p_obj = props if props_ok else {}
    s_obj = status if status_ok else {}
    e_obj = eng if metrics_ok else {}
    m_obj = b_meta if meta_matches else {}
    has_primary_alias = bool(
        (isinstance(props, dict) and props.get("model_alias"))
        or b_meta.get("alias")
    )
    file_meta_ok = isinstance(file_meta, dict) and (
        (props_ok and bool(p_obj))
        or meta_matches
        or not has_primary_alias
    )
    f_obj = file_meta if file_meta_ok else {}

    # Real context length & elastic KV ceiling
    cur_meta = dict(entry["meta"]) if isinstance(entry.get("meta"), dict) else {}
    n_ctx = (
        _positive_int(entry.get("context_length"))
        or _positive_int(cur_meta.get("n_ctx"))
        or _positive_int((s_obj.get("context") or {}).get("native") if isinstance(s_obj.get("context"), dict) else None)
        or _positive_int(
            (p_obj.get("default_generation_settings") or {}).get("n_ctx")
            if isinstance(p_obj.get("default_generation_settings"), dict)
            else None
        )
        or _positive_int(e_obj.get("max_context"))
        or _positive_int(m_obj.get("max_context"))
    )
    elastic_kv = (
        _positive_int((s_obj.get("context") or {}).get("elastic_kv_ceiling") if isinstance(s_obj.get("context"), dict) else None)
        or _positive_int(e_obj.get("elastic_kv_ceiling"))
    )
    if n_ctx is not None:
        cur_meta["n_ctx"] = n_ctx
        entry["context_length"] = n_ctx
        entry["max_model_len"] = n_ctx
    if elastic_kv is not None:
        cur_meta["elastic_kv_ceiling"] = elastic_kv
    for k in ("n_ctx_train", "n_vocab", "n_layer", "n_embd", "n_head", "n_head_kv", "n_expert", "n_expert_used"):
        v = _positive_int(f_obj.get(k))
        if v is not None:
            cur_meta.setdefault(k, v)
    if "n_vocab" not in cur_meta:
        lb_vocab = _positive_int(e_obj.get("logit_bias"))
        if lb_vocab is not None:
            cur_meta["n_vocab"] = lb_vocab
    f_size = _positive_int(f_obj.get("file_size_bytes"))
    if f_size is not None:
        cur_meta["size_bytes"] = f_size
    if cur_meta:
        entry["meta"] = cur_meta

    entry.setdefault("task", "chat")

    # Supported API endpoints
    dialects_raw = s_obj.get("dialects") if isinstance(s_obj.get("dialects"), list) else None
    endpoints = [str(d) for d in dialects_raw if isinstance(d, str) and d] if dialects_raw else [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/responses",
    ]
    if "/v1/completions" not in endpoints:
        endpoints.append("/v1/completions")
    entry["endpoints"] = endpoints

    # Capabilities grounded in live /props, /v1/status, and /v1/models
    arch_obj = entry.get("architecture") if isinstance(entry.get("architecture"), dict) else {}
    in_mods = [str(x) for x in (arch_obj.get("input_modalities") or [])] if isinstance(arch_obj.get("input_modalities"), list) else []
    p_mods = p_obj.get("modalities") if isinstance(p_obj.get("modalities"), dict) else {}
    s_vis = s_obj.get("vision") if isinstance(s_obj.get("vision"), dict) else {}
    tpl_caps = p_obj.get("chat_template_caps") if isinstance(p_obj.get("chat_template_caps"), dict) else {}
    so_obj = s_obj.get("structured_output") if isinstance(s_obj.get("structured_output"), dict) else {}
    p_basalt = p_obj.get("basalt") if isinstance(p_obj.get("basalt"), dict) else {}
    p_b_caps = [str(x) for x in (p_basalt.get("capabilities") or [])] if isinstance(p_basalt.get("capabilities"), list) else []
    reasoning_obj = dict(entry["reasoning"]) if isinstance(entry.get("reasoning"), dict) else {}
    raw_efforts = reasoning_obj.get("supported_efforts")
    efforts = [str(x) for x in raw_efforts if isinstance(x, str) and x] if isinstance(raw_efforts, list) else []
    if not efforts and isinstance(tpl_caps.get("reasoning_effort_levels"), list):
        efforts = [str(x) for x in reversed(tpl_caps["reasoning_effort_levels"]) if isinstance(x, str) and x]

    vision_mode_low = str(m_obj.get("vision_mode") or "").strip().lower()
    file_has_vision = bool(f_obj.get("has_vision_mmproj")) and vision_mode_low != "off"
    dynamic_vision = vision_mode_low == "dynamic" or str(s_vis.get("mode") or "").strip().lower() == "dynamic"
    if vision_mode_low == "off":
        vision_on = False
    elif dynamic_vision and (
        file_has_vision
        or bool(s_vis.get("enabled"))
        or bool(s_vis.get("available"))
        or bool(p_mods.get("vision"))
        or ("image" in in_mods)
    ):
        vision_on = True
    elif "vision" in p_mods:
        vision_on = bool(p_mods.get("vision"))
    elif "available" in s_vis:
        vision_on = bool(s_vis.get("available"))
    else:
        vision_on = ("image" in in_mods) or file_has_vision
    video_on = False if vision_mode_low == "off" else (
        bool(p_mods.get("video")) if "video" in p_mods else ("video" in in_mods)
    )
    merged_in_mods = list(in_mods) if in_mods else ["text"]
    if "text" not in merged_in_mods:
        merged_in_mods.insert(0, "text")
    if vision_on and "image" not in merged_in_mods:
        merged_in_mods.append("image")
    elif not vision_on and "image" in merged_in_mods:
        merged_in_mods = [m for m in merged_in_mods if m != "image"]
    if video_on and "video" not in merged_in_mods:
        merged_in_mods.append("video")
    elif not video_on and "video" in merged_in_mods:
        merged_in_mods = [m for m in merged_in_mods if m != "video"]
    out_mods = (
        [str(x) for x in arch_obj.get("output_modalities", []) if isinstance(x, str) and x]
        if isinstance(arch_obj.get("output_modalities"), list)
        else []
    )
    entry["architecture"] = {
        **arch_obj,
        "input_modalities": merged_in_mods,
        "output_modalities": out_mods or ["text"],
    }

    caps: dict[str, Any] = {
        "chat": True,
        "completions": True,
        "streaming": True,
        "vision": vision_on,
        "video": video_on,
    }
    if "supports_tool_calls" in tpl_caps:
        caps["tools"] = bool(tpl_caps["supports_tool_calls"])
    if "supports_parallel_tool_calls" in tpl_caps:
        caps["parallel_tool_calls"] = bool(tpl_caps["supports_parallel_tool_calls"])
    if efforts or "supports_reasoning_effort" in tpl_caps:
        caps["reasoning"] = True
        if "supports_reasoning_effort" in tpl_caps:
            caps["reasoning_effort"] = bool(tpl_caps["supports_reasoning_effort"])
        elif efforts:
            caps["reasoning_effort"] = any(e != "none" for e in efforts)
    if efforts:
        reasoning_obj["supported_efforts"] = list(efforts)
        entry["reasoning"] = reasoning_obj
    if "supports_preserve_reasoning" in tpl_caps:
        caps["preserve_reasoning"] = bool(tpl_caps["supports_preserve_reasoning"])
    if "supports_system_role" in tpl_caps:
        caps["system_role"] = bool(tpl_caps["supports_system_role"])
    if so_obj:
        fmts = [str(x) for x in (so_obj.get("formats") or [])] if isinstance(so_obj.get("formats"), list) else []
        caps["structured_outputs"] = bool(fmts)
        if fmts:
            caps["structured_output_formats"] = fmts
        if "constrained_decoding" in so_obj:
            caps["constrained_decoding"] = bool(so_obj["constrained_decoding"])
    for flag in ("logprobs", "documents", "answer_now"):
        if flag in p_b_caps:
            caps[flag] = True
    entry["capabilities"] = caps

    sup_params: list[str] = []
    if caps.get("tools"):
        sup_params.append("tools")
    if caps.get("reasoning"):
        sup_params.append("reasoning")
    if caps.get("reasoning_effort"):
        sup_params.append("reasoning_effort")
    if caps.get("structured_outputs"):
        sup_params.append("structured_outputs")
    if caps.get("logprobs"):
        sup_params.append("logprobs")
    if sup_params:
        entry["supported_parameters"] = sup_params

    # Real sampling defaults from Basalt /props
    dgs = p_obj.get("default_generation_settings") if isinstance(p_obj.get("default_generation_settings"), dict) else {}
    raw_params = dgs.get("params") if isinstance(dgs.get("params"), dict) else {}
    sampling: dict[str, Any] = {}
    for sk, sv in raw_params.items():
        if sk == "n_predict" and sv == -1:
            continue
        if sv is not None:
            sampling[sk] = sv
    if sampling:
        entry["default_sampling"] = sampling

    # Weight provenance (strictly basenames — never leak internal host filesystem paths)
    weight_file = _safe_basename(p_obj.get("model_path")) or _safe_basename(m_obj.get("weight_file"))
    hf_repo = str(m_obj.get("hf_repo") or "").strip()
    quant = str(e_obj.get("quant") or "").strip() or _infer_quant_from_filename(weight_file)
    ple_quant = _infer_ple_quant_from_filename(weight_file)
    variant = _infer_model_variant(weight_file, hf_repo)
    weights: dict[str, Any] = {}
    if f_obj.get("model_name"):
        weights["name"] = f_obj["model_name"]
    if f_obj.get("architecture"):
        weights["architecture"] = f_obj["architecture"]
    if weight_file:
        weights["file"] = weight_file
    if hf_repo:
        weights["hf_repo"] = hf_repo
    if m_obj.get("model_source"):
        weights["source"] = str(m_obj["model_source"])
    if quant:
        weights["quantization"] = quant
    if ple_quant:
        weights["ple_quantization"] = ple_quant
    if variant:
        weights["variant"] = variant
    if f_size is not None:
        weights["size_bytes"] = f_size
    if weights:
        entry["weights"] = weights
    if preset := catalog.chat_preset(weight_file, hf_repo):
        entry["presets"] = [catalog.chat_route_id(preset)]

    # Extend Basalt runtime block non-destructively with real engine + instance parameters
    b_block = dict(entry["basalt"]) if isinstance(entry.get("basalt"), dict) else {}
    kv_val = str(e_obj.get("kv") or b_block.get("kv") or m_obj.get("kv_dtype") or "").strip()
    if kv_val:
        b_block["kv"] = kv_val
    slots_val = (
        _positive_int(e_obj.get("batch_slots"))
        or _positive_int((s_obj.get("concurrency") or {}).get("serving") if isinstance(s_obj.get("concurrency"), dict) else None)
        or _positive_int(p_obj.get("total_slots"))
        or _positive_int(b_block.get("slots"))
        or _positive_int(m_obj.get("max_running"))
    )
    if slots_val is not None:
        b_block["slots"] = slots_val
    eng_ver = str(e_obj.get("version") or s_obj.get("engine") or p_basalt.get("version") or "").strip()
    if eng_ver:
        b_block["version"] = eng_ver
    eng_commit = str(e_obj.get("commit") or "").strip()
    if eng_commit:
        b_block["commit"] = eng_commit
    if m_obj.get("model_arch"):
        b_block["model_arch"] = str(m_obj["model_arch"])
    if "single_slot_boost" in m_obj:
        b_block["single_slot_boost"] = bool(m_obj["single_slot_boost"])
    if m_obj.get("vision_mode"):
        b_block["vision_mode"] = str(m_obj["vision_mode"])
    if m_obj.get("drafter"):
        b_block["drafter"] = str(m_obj["drafter"])
    spec_val = (
        _positive_int(e_obj.get("spec"))
        or _positive_int(e_obj.get("mtp_max"))
        or _positive_int(m_obj.get("spec"))
    )
    if spec_val is not None:
        b_block["spec_max_tokens"] = spec_val
    if elastic_kv is not None:
        b_block["elastic_kv_ceiling"] = elastic_kv
    if "fit_max_tokens" in m_obj:
        b_block["fit_max_tokens"] = bool(m_obj["fit_max_tokens"])
    ans_room = _nonneg_int(m_obj.get("answer_room"))
    if ans_room is not None:
        b_block["answer_room"] = ans_room
    if "more_samplers" in m_obj:
        b_block["more_samplers"] = bool(m_obj["more_samplers"])
    exp_slots = _nonneg_int(e_obj.get("expert_slots"))
    exp_total = _nonneg_int(e_obj.get("expert_total"))
    if exp_slots is not None:
        b_block["expert_slots"] = exp_slots
    if exp_total is not None:
        b_block["expert_total"] = exp_total
        if "spill" in e_obj:
            spill_obj = e_obj.get("spill")
            if isinstance(spill_obj, dict) and _nonneg_int(spill_obj.get("experts")) is not None:
                b_block["expert_spill"] = _nonneg_int(spill_obj.get("experts"))
            elif spill_obj is None:
                b_block["expert_spill"] = max(0, exp_total - exp_slots) if exp_slots is not None else 0
        elif exp_slots is not None:
            b_block["expert_spill"] = max(0, exp_total - exp_slots)
    for src_key, dst_key in (
        ("vram_reserve_mib", "vram_reserve_mib"),
        ("ram_reserve_mib", "ram_reserve_mib"),
        ("checkpoint_pool_mib", "checkpoint_pool_mib"),
    ):
        iv = _positive_int(m_obj.get(src_key))
        if iv is not None:
            b_block[dst_key] = iv
    kv_pool_val = str(m_obj.get("kv_pool") or "").strip()
    if kv_pool_val:
        b_block["kv_pool"] = kv_pool_val
    conv_mib = _positive_int(e_obj.get("conversation_cache_mib")) or _positive_int(m_obj.get("conversation_cache_mib"))
    if conv_mib is not None:
        b_block["conversation_cache_mib"] = conv_mib
    conv_slots = _positive_int(e_obj.get("conversation_cache_slots")) or _positive_int(m_obj.get("conversation_cache_slots"))
    if conv_slots is not None:
        b_block["conversation_cache_slots"] = conv_slots

    hw_static = (
        metrics.get("hardware_static")
        if isinstance(metrics, dict) and isinstance(metrics.get("hardware_static"), dict)
        else {}
    )
    hw_gpus = hw_static.get("gpus") if isinstance(hw_static.get("gpus"), list) else []
    s_gpu = (
        (s_obj.get("machine") or {}).get("gpu")
        if isinstance(s_obj.get("machine"), dict) and isinstance((s_obj.get("machine") or {}).get("gpu"), dict)
        else {}
    )
    gpu_name = (
        str(hw_gpus[0].get("name") or "").strip()
        if hw_gpus and isinstance(hw_gpus[0], dict)
        else str(s_gpu.get("name") or "").strip()
    )
    if gpu_name:
        b_block["gpu_name"] = gpu_name
    raw_vram = s_gpu.get("total_mib")
    if isinstance(raw_vram, (int, float)) and not isinstance(raw_vram, bool) and raw_vram > 0:
        b_block["gpu_vram_total_mib"] = int(round(raw_vram))
    cuda_ver = str(hw_static.get("cuda") or "").strip()
    if cuda_ver:
        b_block["cuda_version"] = cuda_ver
    if b_block:
        entry["basalt"] = b_block

    return _apply_model_top_level_compat(entry)


def enrich_llama_model_entry(
    entry: dict[str, Any],
    *,
    role: str,
    props: Optional[dict[str, Any]] = None,
    instance_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Enrich a llama.cpp embed/rerank model row with live `/v1/models` + `/props` + manifest parameters."""
    out = dict(entry)
    _sanitize_host_path_fields(out)
    out.setdefault("object", "model")
    out.setdefault("owned_by", "llamacpp")

    rag_meta = (
        instance_meta.get("rag")
        if isinstance(instance_meta, dict) and isinstance(instance_meta.get("rag"), dict)
        else {}
    )
    role_meta = rag_meta.get(role) if isinstance(rag_meta.get(role), dict) else {}
    p_obj = props if isinstance(props, dict) else {}
    raw_meta = dict(out["meta"]) if isinstance(out.get("meta"), dict) else {}

    total_ctx = _positive_int(rag_meta.get("ctx_size"))
    slots = _positive_int(p_obj.get("total_slots")) or _positive_int(rag_meta.get("parallel"))
    dgs = p_obj.get("default_generation_settings") if isinstance(p_obj.get("default_generation_settings"), dict) else {}
    slot_ctx = (
        _positive_int(raw_meta.get("n_ctx"))
        or _positive_int(dgs.get("n_ctx"))
        or (total_ctx // slots if (total_ctx and slots) else total_ctx)
    )
    if slot_ctx is not None:
        raw_meta.setdefault("n_ctx", slot_ctx)
        out["context_length"] = slot_ctx
        out["max_model_len"] = slot_ctx
    if raw_meta:
        out["meta"] = raw_meta

    is_embed = role == "embed"
    out["task"] = "embedding" if is_embed else "rerank"
    out["architecture"] = {
        "input_modalities": ["text"],
        "output_modalities": ["embedding" if is_embed else "scores"],
    }
    out["endpoints"] = (
        ["/v1/embeddings", "/embeddings", "/embedding"]
        if is_embed
        else ["/v1/rerank", "/v1/reranking", "/rerank", "/reranking"]
    )
    out["capabilities"] = {"embeddings": True} if is_embed else {"rerank": True}

    n_embd = _positive_int(raw_meta.get("n_embd"))
    if is_embed and n_embd is not None:
        out["dimensions"] = n_embd

    weight_file = _safe_basename(p_obj.get("model_path")) or _safe_basename(role_meta.get("weight_file"))
    hf_repo = str(role_meta.get("hf_repo") or "").strip()
    quant = _infer_quant_from_filename(weight_file)
    weights: dict[str, Any] = {}
    if weight_file:
        weights["file"] = weight_file
    if hf_repo:
        weights["hf_repo"] = hf_repo
    if quant:
        weights["quantization"] = quant
    sz = _positive_int(raw_meta.get("size"))
    if sz is not None:
        weights["size_bytes"] = sz
    n_params = _positive_int(raw_meta.get("n_params"))
    if n_params is not None:
        weights["n_params"] = n_params
    if weights:
        out["weights"] = weights

    rt: dict[str, Any] = {}
    if slots is not None:
        rt["slots"] = slots
    if slot_ctx is not None:
        rt["slot_ctx"] = slot_ctx
    if total_ctx is not None:
        rt["total_ctx"] = total_ctx
    n_ctx_train = _positive_int(raw_meta.get("n_ctx_train"))
    if n_ctx_train is not None:
        rt["n_ctx_train"] = n_ctx_train
    for rk in ("batch_size", "ubatch_size"):
        v = _positive_int(rag_meta.get(rk))
        if v is not None:
            rt[rk] = v
    pooling = str(role_meta.get("pooling") or ("last" if is_embed else "rank")).strip()
    if pooling:
        rt["pooling"] = pooling
    if rag_meta.get("profile"):
        rt["profile"] = str(rag_meta["profile"])
    if rt:
        out["llamacpp"] = rt
    return _apply_model_top_level_compat(out)


_UNSET = object()


def _opt_int(fields_or_val: Any, key: Any = _UNSET, default: Optional[int] = None) -> Optional[int]:
    """Parse optional integer field while rejecting booleans, non-finite floats, and non-numeric types."""
    v = fields_or_val.get(key) if (key is not _UNSET and isinstance(fields_or_val, Mapping)) else fields_or_val
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        raise ValueError(f"expected integer, got boolean {v!r}")
    if isinstance(v, float):
        if not math.isfinite(v) or not v.is_integer():
            raise ValueError(f"expected integer, got non-integral float {v!r}")
        return int(v)
    try:
        return int(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid integer value: {v!r}") from exc


def _opt_float(fields_or_val: Any, key: Any = _UNSET, default: Any = None) -> Any:
    """Parse optional finite float field while rejecting booleans, NaN/Inf, and non-numeric types."""
    v = fields_or_val.get(key) if (key is not _UNSET and isinstance(fields_or_val, Mapping)) else fields_or_val
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        raise ValueError(f"expected float, got boolean {v!r}")
    try:
        val = float(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid float value: {v!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite float value is not allowed: {v!r}")
    return val


_WEIGHT_ROLE_TO_COMFY_FOLDER: dict[str, str] = {
    "checkpoint": "checkpoints",
    "backbone": "diffusion_models",
    "high_noise": "diffusion_models",
    "low_noise": "diffusion_models",
    "i2v_high_noise": "diffusion_models",
    "i2v_low_noise": "diffusion_models",
    "t2v_high_noise": "diffusion_models",
    "t2v_low_noise": "diffusion_models",
    "text_encoder": "text_encoders",
    "vae": "vae",
    "image_vae": "vae",
    "video_vae": "vae",
    "audio_vae": "vae",
    "upscaler": "latent_upscale_models",
}


def build_comfy_model_entry(
    pack: str,
    active_packs: list[str],
    *,
    comfy_probe: Optional[dict[str, Any]] = None,
    instance_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build an enriched ComfyUI media model row grounded in active packs and live ComfyUI probes."""
    spec = _comfy_pack_spec(pack, active_packs)
    asset_kind = str(spec.pop("_primary_asset_kind", ""))
    primary_assets = list(spec.pop("_primary_assets", ()))

    weights_map = dict(spec["weights"])
    aliases = list(spec["aliases"])
    if pack in ("qwen_image_unc", "qwen_image") and resolve_image_backend("photo", active_packs)[0] == pack:
        aliases.extend(["photo", "realistic"])
    if pack in ("anima", "illustrious", "noobai") and resolve_image_backend("anime", active_packs)[0] == pack and "anime" not in aliases:
        aliases.append("anime")

    entry: dict[str, Any] = {
        "id": spec["id"],
        "object": "model",
        "owned_by": "comfyui",
        "task": spec["task"],
        "architecture": spec["architecture"],
        "endpoints": spec["endpoints"],
        "aliases": aliases,
        "capabilities": spec["capabilities"],
        "parameters": spec["parameters"],
        "weights": weights_map,
    }
    if spec.get("description"):
        entry["description"] = spec["description"]
    if spec.get("default_for"):
        entry["default_for"] = spec["default_for"]

    if spec["task"] == "image_generation":
        entry["capabilities"] = {**entry["capabilities"], "async": True}
    c_meta = (
        instance_meta.get("comfyui")
        if isinstance(instance_meta, dict) and isinstance(instance_meta.get("comfyui"), dict)
        else {}
    )
    c_probe = comfy_probe if isinstance(comfy_probe, dict) else {}
    c_info: dict[str, Any] = {"pack": pack}

    if isinstance(c_probe.get(asset_kind), list) and primary_assets:
        required_by_folder: dict[str, list[str]] = {}
        if asset_kind:
            required_by_folder[asset_kind] = list(primary_assets)
        for role_key, w_val in weights_map.items():
            folder = _WEIGHT_ROLE_TO_COMFY_FOLDER.get(role_key)
            if folder and isinstance(w_val, str) and w_val:
                bucket = required_by_folder.setdefault(folder, [])
                if w_val not in bucket:
                    bucket.append(w_val)

        ready = True
        for folder_name, req_files in required_by_folder.items():
            raw_list = c_probe.get(folder_name)
            if not isinstance(raw_list, list):
                # Secondary folder endpoint unprobed or 404 on older/mock ComfyUI -> fail open
                continue
            exact_set = {str(x) for x in raw_list if isinstance(x, str)}
            norm_set = {str(x).strip().replace("\\", "/") for x in raw_list if isinstance(x, str)}
            if not all(
                (req in exact_set or req.strip().replace("\\", "/") in norm_set)
                for req in req_files
            ):
                ready = False
                break
        c_info["assets_ready"] = ready
    if spec["capabilities"].get("loras") and isinstance(c_probe.get("loras"), list):
        c_info["loras_available"] = sum(
            1 for x in c_probe["loras"] if isinstance(x, str) and x.lower().endswith(".safetensors")
        )
    sys_stats = c_probe.get("system_stats") if isinstance(c_probe.get("system_stats"), dict) else {}
    sys_block = sys_stats.get("system") if isinstance(sys_stats.get("system"), dict) else {}
    if sys_block.get("comfyui_version"):
        c_info["version"] = str(sys_block["comfyui_version"])
    raw_reserve = c_meta.get("reserve_vram_gib")
    if isinstance(raw_reserve, (int, float)) and not isinstance(raw_reserve, bool) and raw_reserve >= 0:
        c_info["reserve_vram_gib"] = raw_reserve
    idle_sec = _nonneg_int(c_meta.get("idle_unload_sec"))
    if idle_sec is not None:
        c_info["idle_unload_sec"] = idle_sec
    entry["comfyui"] = c_info
    return _apply_model_top_level_compat(entry)


def find_model_entry(models_payload: Mapping[str, Any], raw_model_id: str) -> Optional[dict[str, Any]]:
    """Locate a single model object in a merged `/v1/models` payload by canonical ID, alias, or weight file."""
    target = urllib.parse.unquote(raw_model_id or "").strip("/")
    if not target:
        return None
    items = models_payload.get("data")
    if not isinstance(items, list):
        return None
    for item in items:
        if isinstance(item, dict) and str(item.get("id") or "") == target:
            return item
    target_low = target.lower()
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("task") == "chat" and target in (item.get("presets") or []):
            return {**item, "id": target}
        aliases = item.get("aliases")
        if isinstance(aliases, list) and any(isinstance(a, str) and a.lower() == target_low for a in aliases):
            return item
        weights = item.get("weights")
        if isinstance(weights, dict) and isinstance(weights.get("file"), str) and weights["file"] == target:
            return item
    return None


_COMFY_META_PACKS: dict[str, tuple[str, ...]] = {
    "all": ("qwen_image", "ltx25_unc"),
    "adult_omni": ("qwen_image_unc", "ltx25_unc"),
    "omni_img": ("qwen_image_unc", "noobai"),
    "adult": ("qwen_image_unc", "noobai", "wan22_hq"),
    "adult_fp8": ("qwen_image_unc", "noobai", "wan22_hq"),
    "adult_img": ("qwen_image_unc", "noobai"),
    "anime": ("noobai", "wan22_hq"),
    "anime_img": ("anima", "illustrious", "noobai"),
    "anime_silent": ("anima", "illustrious", "noobai", "wan22_hq"),
    "anime_audio": ("anima", "illustrious", "noobai", "ltx25_unc"),
    "photo": ("qwen_image_unc", "wan22_hq"),
}

_COMFY_LEGACY_PACK_MAP: dict[str, str] = {
    "krea2": "qwen_image",
    "zimage": "qwen_image",
    "chroma": "qwen_image_unc",
    "ltx25": "ltx25_unc",
    "wan22_fp8": "wan22_hq",
}

_COMFY_PACK_TO_MODEL_ID: dict[str, str] = {
    "anima": "anima",
    "illustrious": "wai-illustrious",
    "qwen_image_unc": "qwen-image-2.1-uncensored",
    "qwen_image": "qwen-image-2.1",
    "noobai": "noobai-xl",
    "h3_image": "minimax-h3-image",
    "h3_video": "minimax-h3",
    "h3_ref": "minimax-h3-ref",
    "wan22_hq": "wan2.2-hq",
    "ltx25_unc": "ltx-2.5-uncensored",
}


def _expand_comfy_packs(comfy_packs: str) -> list[str]:
    norm = (comfy_packs or "all").strip().lower()
    if norm == "none":
        return []
    out: list[str] = []
    for part in norm.split(","):
        p = part.strip()
        if not p or p == "none":
            continue
        p = _COMFY_LEGACY_PACK_MAP.get(p, p)
        expanded = _COMFY_META_PACKS.get(p, (p,))
        for sub in expanded:
            if sub in _COMFY_PACK_TO_MODEL_ID and sub not in out:
                out.append(sub)
    if "h3_video" in out and "h3_ref" in out:
        raise ValueError("Choose h3_video OR h3_ref")
    return out


def _comfy_model_ids_for_packs(comfy_packs: str) -> list[str]:
    return [_COMFY_PACK_TO_MODEL_ID[p] for p in _expand_comfy_packs(comfy_packs)]


def _wan_portrait_720(active_packs: list[str]) -> bool:
    """Plan C/D default Wan canvas is 720x1280: wan22_hq with no other video pack and either
    <=1 image pack or only lightweight anime image packs (anima/illustrious/noobai).

    Mixed heavy + anime dual-image + Wan (`adult` = qwen_image_unc + noobai + wan22_hq) keeps 832x480.
    """
    if "wan22_hq" not in active_packs:
        return False
    if set(active_packs) & {"ltx25_unc", "h3_video", "h3_ref"}:
        return False
    img_packs = [p for p in active_packs if p in _COMFY_IMAGE_FAMILIES]
    return len(img_packs) <= 1 or all(p in _COMFY_LIGHT_ANIME_IMAGE_FAMILIES for p in img_packs)


def resolve_image_backend(requested_model: str, active_packs: list[str]) -> tuple[str, str]:
    """Resolve requested image model string to (family, canonical_model_id)."""
    m = (requested_model or "").strip().lower()
    if m in ("realistic", "photo"):
        if "qwen_image_unc" in active_packs:
            return ("qwen_image_unc", "qwen-image-2.1-uncensored")
        if "qwen_image" in active_packs:
            return ("qwen_image", "qwen-image-2.1")
        return ("qwen_image_unc", "qwen-image-2.1-uncensored")
    if m == "anime":
        for pack, cid in (("illustrious", "wai-illustrious"), ("anima", "anima"), ("noobai", "noobai-xl")):
            if pack in active_packs:
                return (pack, cid)
        return ("noobai", "noobai-xl")
    if m in ("anima", "anima-aesthetic", "anima-v1.1", "anima-1.1", "anima-v1"):
        return ("anima", "anima")
    if m in ("illustrious", "wai", "wai-illustrious", "wai-nsfw-illustrious", "wai-illustrious-v17", "wai-v17"):
        return ("illustrious", "wai-illustrious")
    if m in ("h3_image", "h3-image", "minimax-h3-image"):
        return ("h3_image", "minimax-h3-image")
    if m in ("qwen_image_unc", "qwen-image-unc", "qwen-image-2.1-uncensored", "qwen-image-omni", "qwen-image-2.1-omni"):
        return ("qwen_image_unc", "qwen-image-2.1-uncensored")
    if m in ("qwen_image", "qwen-image", "qwen-image-2.1", "qwen-image-2.1-turbo", "qwen21"):
        return ("qwen_image", "qwen-image-2.1")
    if m in ("noobai", "noobai-xl", "noobai-vpred", "noobai-xl-vpred"):
        return ("noobai", "noobai-xl")
    if m in ("", "auto", "default", "dall-e-3", "dall-e-2", "gpt-image-1", "gpt-image"):
        for pack, fam, cid in (
            ("qwen_image_unc", "qwen_image_unc", "qwen-image-2.1-uncensored"),
            ("qwen_image", "qwen_image", "qwen-image-2.1"),
            ("illustrious", "illustrious", "wai-illustrious"),
            ("anima", "anima", "anima"),
            ("noobai", "noobai", "noobai-xl"),
            ("h3_image", "h3_image", "minimax-h3-image"),
        ):
            if pack in active_packs:
                return (fam, cid)
        return ("qwen_image", "qwen-image-2.1")
    avail = [_COMFY_PACK_TO_MODEL_ID[p] for p in active_packs if p in _COMFY_IMAGE_FAMILIES]
    hint = f" (active image models: {', '.join(avail)})" if avail else ""
    raise ValueError(f"unsupported or unknown image model {requested_model!r}{hint}")


def resolve_video_backend(requested_model: str, active_packs: list[str]) -> tuple[str, str]:
    """Resolve requested video model string to (family, canonical_model_id)."""
    m = (requested_model or "").strip().lower()
    for pack in ("h3_video", "h3_ref"):
        if m in (pack, pack.replace("_", "-"), _COMFY_PACK_TO_MODEL_ID[pack]):
            return (pack, _COMFY_PACK_TO_MODEL_ID[pack])
    if m in ("wan2.2-hq", "wan22-hq", "wan22_hq", "wan-hq", "wan", "wan2.2", "wan22", "wan2.2-i2v"):
        return ("wan22_hq", "wan2.2-hq")
    if m in ("ltx25_unc", "ltx_unc", "ltx-2.5-unc", "ltx-2.5-uncensored", "ltx2.5-uncensored", "ltx", "ltx2.5", "ltx-2.5", "ltx25"):
        return ("ltx25_unc", "ltx-2.5-uncensored")
    if m in ("", "auto", "default", "sora", "sora-2", "video"):
        for pack in _COMFY_VIDEO_FAMILIES:
            if pack in active_packs:
                return (pack, _COMFY_PACK_TO_MODEL_ID[pack])
        return ("ltx25_unc", "ltx-2.5-uncensored")
    avail = [_COMFY_PACK_TO_MODEL_ID[p] for p in active_packs if p in _COMFY_VIDEO_FAMILIES]
    hint = f" (active video models: {', '.join(avail)})" if avail else ""
    raise ValueError(f"unsupported or unknown video model {requested_model!r}{hint}")


_COMFY_IMAGE_FAMILIES = ("anima", "illustrious", "noobai", "qwen_image_unc", "qwen_image", "h3_image")
_COMFY_LIGHT_ANIME_IMAGE_FAMILIES = frozenset({"anima", "illustrious", "noobai"})
_COMFY_VIDEO_FAMILIES = ("h3_video", "h3_ref", "wan22_hq", "ltx25_unc")


def _comfy_queue_prompt_state(qdata: Any, prompt_id: str) -> tuple[bool, bool, int]:
    """Inspect ComfyUI GET /queue JSON for `prompt_id`.

    Returns `(in_running, in_pending, pending_index)` where `pending_index` is 0-based or -1.
    ComfyUI represents each queue entry as a positional list `[number, prompt_id, prompt, extra, outputs]`.
    """
    if not prompt_id or not isinstance(qdata, dict):
        return (False, False, -1)
    in_running = False
    for item in qdata.get("queue_running") or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == prompt_id:
            in_running = True
            break
    in_pending = False
    pending_idx = -1
    for idx, item in enumerate(qdata.get("queue_pending") or ()):
        if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == prompt_id:
            in_pending = True
            pending_idx = idx
            break
    return (in_running, in_pending, pending_idx)


_VIDEO_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_GATEWAY_INSTANCE_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _new_media_id(request, prefix: str) -> str:
    owner = request.headers.get("X-G4-Media-Instance", "")
    suffix = "." + owner if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,11}", owner) else ""
    return f"{prefix}_{secrets.token_hex(8)}{suffix}"


def _is_valid_video_job_id(job_id: str) -> bool:
    return bool(job_id) and job_id not in (".", "..") and bool(_VIDEO_JOB_ID_RE.fullmatch(job_id))


def _validate_and_rebuild_view_query(raw_query: str) -> Optional[str]:
    """Validate cross-key /view query against HPP & path traversal, returning canonical query or None."""
    pairs = urllib.parse.parse_qsl(raw_query or "", keep_blank_values=True)
    counts: dict[str, int] = {"type": 0, "filename": 0, "subfolder": 0}
    vals: dict[str, str] = {"type": "output", "filename": "", "subfolder": ""}
    for k, v in pairs:
        if k in counts:
            counts[k] += 1
            if counts[k] > 1:
                return None
            vals[k] = v
    if counts["filename"] != 1:
        return None
    v_type = (vals["type"] or "output").strip().lower()
    v_file = vals["filename"]
    v_sub = vals["subfolder"]
    if v_type != "output":
        return None
    if not v_file or "/" in v_file or "\\" in v_file or ".." in v_file or "\x00" in v_file:
        return None
    if "\\" in v_sub or ".." in v_sub or "\x00" in v_sub or v_sub.startswith("/"):
        return None
    return urllib.parse.urlencode({"filename": v_file, "subfolder": v_sub, "type": "output"})


def _parse_comfy_ws_event(
    raw_text: str,
    *,
    target_prompt_id: str,
    state: dict[str, Any],
    now: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """Parse one ComfyUI /ws TEXT JSON frame into a compact progress dict for `target_prompt_id`."""
    try:
        ev = json.loads(raw_text)
    except ValueError:
        return None
    if not isinstance(ev, dict):
        return None
    ev_type = str(ev.get("type") or "")
    data = ev.get("data")
    if not isinstance(data, dict):
        return None

    ts = int(now) if now is not None else int(time.time())
    if ev_type == "executing":
        pid = str(data.get("prompt_id") or "")
        if pid:
            state["active_prompt_id"] = pid
        node = data.get("node")
        state["active_node"] = str(node) if node is not None else ""
        if node is None and target_prompt_id and pid == target_prompt_id:
            state["done"] = True
        return None

    if ev_type in ("execution_success", "execution_error", "execution_interrupted"):
        pid = str(data.get("prompt_id") or state.get("active_prompt_id") or "")
        if target_prompt_id and pid and pid == target_prompt_id:
            state["done"] = True
        return None

    if ev_type == "progress":
        if not target_prompt_id:
            return None
        pid = str(data.get("prompt_id") or state.get("active_prompt_id") or "")
        if not pid or pid != target_prompt_id:
            return None
        try:
            step = int(data.get("value") or 0)
            max_steps = int(data.get("max") or 0)
        except (TypeError, ValueError):
            return None
        if max_steps <= 0:
            return None
        node = str(data.get("node") or state.get("active_node") or "")
        return {
            "node": node,
            "step": step,
            "max_steps": max_steps,
            "percent": round(min(100.0, max(0.0, 100.0 * step / max_steps)), 1),
            "updated_at": ts,
        }

    if ev_type == "progress_state":
        if not target_prompt_id:
            return None
        pid = str(data.get("prompt_id") or "")
        if pid != target_prompt_id:
            return None
        nodes = data.get("nodes")
        if not isinstance(nodes, dict):
            return None
        chosen: Optional[dict[str, Any]] = None
        for nid, ninfo in nodes.items():
            if not isinstance(ninfo, dict):
                continue
            try:
                step = int(ninfo.get("value") or 0)
                max_steps = int(ninfo.get("max") or 0)
            except (TypeError, ValueError):
                continue
            if max_steps <= 0:
                continue
            nstate = str(ninfo.get("state") or "").lower()
            entry = {
                "node": str(ninfo.get("display_node_id") or ninfo.get("node_id") or nid),
                "step": step,
                "max_steps": max_steps,
                "percent": round(min(100.0, max(0.0, 100.0 * step / max_steps)), 1),
                "updated_at": ts,
            }
            if nstate == "running":
                return entry
            chosen = entry
        return chosen

    return None


def _check_comfy_stall(
    now_mono: float,
    running_since_mono: Optional[float],
    last_activity_mono: Optional[float],
    stall_timeout_sec: float,
) -> tuple[bool, float]:
    """Return (stalled, idle_sec) when a running ComfyUI prompt has had no step/node activity."""
    if stall_timeout_sec <= 0 or running_since_mono is None:
        return (False, 0.0)
    anchor = running_since_mono
    if last_activity_mono is not None and last_activity_mono > anchor:
        anchor = last_activity_mono
    idle_sec = max(0.0, now_mono - anchor)
    return (idle_sec >= stall_timeout_sec, idle_sec)


def validate_requested_comfy_pack(
    family: str,
    model_id: str,
    active_packs: list[str],
    *,
    media_kind: str,
) -> None:
    """Fail fast with HTTP 400 (ValueError) if the requested ComfyUI model family is not installed.

    When `active_packs` is empty (e.g. standalone gateway without pack metadata), degrade gracefully.
    """
    if not active_packs or family in active_packs:
        return
    if media_kind == "image":
        valid_packs = _COMFY_IMAGE_FAMILIES
    else:
        valid_packs = _COMFY_VIDEO_FAMILIES
    installed = [_COMFY_PACK_TO_MODEL_ID[p] for p in valid_packs if p in active_packs]
    installed_desc = ", ".join(installed) if installed else "(none)"
    raise ValueError(
        f"{media_kind.capitalize()} model '{model_id}' (pack '{family}') is not installed on this instance "
        f"(active packs: {', '.join(active_packs)}; installed {media_kind} models: {installed_desc}). "
        f"Use model='auto' or one of the installed models."
    )


def _extract_comfy_torch_vram_bytes(sys_stats: Any) -> int:
    """Return max PyTorch reserved VRAM bytes (`torch_vram_total`) reported by ComfyUI /system_stats."""
    if not isinstance(sys_stats, dict):
        return 0
    devices = sys_stats.get("devices")
    if not isinstance(devices, list):
        return 0
    peak = 0
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        raw = dev.get("torch_vram_total")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > peak:
            peak = int(raw)
    return peak


def _comfy_process_mib() -> Optional[int]:
    """One NVML snapshot on gateway handover, not a subprocess per request or tick."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        )
        return max((int(mem.strip()) for line in out.splitlines()
                    for name, _, mem in [line.rpartition(",")]
                    if name.strip().startswith("/opt/envs/comfyui/bin/python") and mem.strip().isdigit()),
                   default=0)
    except (OSError, subprocess.SubprocessError):
        return None


def _gpu_free_bytes(stats: Any) -> int:
    devices = stats.get("devices") if isinstance(stats, dict) else None
    if not isinstance(devices, list):
        return 0
    return max((_nonneg_int(d.get("vram_free")) or 0 for d in devices
                if isinstance(d, dict) and d.get("type", "cuda") == "cuda"), default=0)


def _extract_comfy_card_used_vram_bytes(sys_stats: Any) -> Optional[int]:
    """Return max whole-card used VRAM bytes (`vram_total - vram_free`) to detect comfy-aimdo VMM weights."""
    if not isinstance(sys_stats, dict):
        return None
    devices = sys_stats.get("devices")
    if not isinstance(devices, list):
        return None
    peak: Optional[int] = None
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        tot = dev.get("vram_total")
        free = dev.get("vram_free")
        if (
            isinstance(tot, (int, float))
            and not isinstance(tot, bool)
            and isinstance(free, (int, float))
            and not isinstance(free, bool)
            and tot > 0
        ):
            used = max(0, int(tot) - int(free))
            if peak is None or used > peak:
                peak = used
    return peak


class _ComfyIdleReaperState:
    """Anti-spam idle-VRAM state machine for reaping idle ComfyUI weights (PyTorch + comfy-aimdo VMM)."""

    def __init__(
        self,
        *,
        threshold_bytes: int = 512 * 1024 * 1024,
        growth_rearm_bytes: int = 256 * 1024 * 1024,
        card_growth_rearm_bytes: int = 1024 * 1024 * 1024,
    ) -> None:
        self.threshold_bytes = max(1, int(threshold_bytes))
        self.growth_rearm_bytes = max(1, int(growth_rearm_bytes))
        self.card_growth_rearm_bytes = max(1, int(card_growth_rearm_bytes))
        self.idle_since: Optional[float] = None
        self.freed_baseline: Optional[int] = None
        self.card_freed_baseline: Optional[int] = None
        self.saw_activity: bool = False

    def reset(self) -> None:
        self.idle_since = None
        self.freed_baseline = None
        self.card_freed_baseline = None
        self.saw_activity = False

    def note_activity(self) -> None:
        """Record observed ComfyUI execution (API or direct Web UI) so aimdo weights are reaped after idle."""
        self.idle_since = None
        self.freed_baseline = None
        self.card_freed_baseline = None
        self.saw_activity = True

    def mark_freed(self, post_free_bytes: int, post_card_used_bytes: Optional[int] = None) -> None:
        self.idle_since = None
        self.saw_activity = False
        self.freed_baseline = max(0, int(post_free_bytes))
        if post_card_used_bytes is not None:
            self.card_freed_baseline = max(0, int(post_card_used_bytes))

    def observe(
        self,
        now: float,
        *,
        queue_idle: bool,
        torch_reserved_bytes: int,
        idle_unload_sec: int,
        card_used_bytes: Optional[int] = None,
    ) -> bool:
        if idle_unload_sec <= 0:
            self.reset()
            return False
        if not queue_idle:
            self.note_activity()
            return False

        # Track whether PyTorch cache or whole-card VMM (comfy-aimdo) shows reapable residency.
        torch_above = torch_reserved_bytes >= self.threshold_bytes
        if (
            card_used_bytes is not None
            and self.card_freed_baseline is None
            and not self.saw_activity
            and not torch_above
        ):
            self.card_freed_baseline = max(0, int(card_used_bytes))

        if self.freed_baseline is not None:
            torch_grew = torch_reserved_bytes > self.freed_baseline + self.growth_rearm_bytes
        else:
            torch_grew = False

        card_grew = False
        if card_used_bytes is not None and self.card_freed_baseline is not None:
            if card_used_bytes < self.card_freed_baseline and self.idle_since is None:
                # Ratchet baseline downward when co-tenants free VRAM while idle.
                self.card_freed_baseline = max(0, int(card_used_bytes))
            elif card_used_bytes > self.card_freed_baseline + self.card_growth_rearm_bytes:
                card_grew = True

        if self.freed_baseline is not None and not self.saw_activity:
            if not torch_grew and not card_grew:
                return False
            # New model weights were loaded after the previous reap; re-arm timer from now.
            self.freed_baseline = None
            self.card_freed_baseline = None
            if card_grew:
                self.saw_activity = True
            self.idle_since = now
            return False

        if not (torch_above or self.saw_activity or card_grew):
            self.idle_since = None
            return False

        if self.idle_since is None:
            self.idle_since = now
            return False
        return (now - self.idle_since) >= float(idle_unload_sec)


_CJK_PROMPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_PROMPT_PREFIX_RE = re.compile(
    r"^(?:translated\s+prompt|english\s+prompt|danbooru\s+tags?|prompt|output|result)\s*[:：]\s*",
    re.IGNORECASE,
)
_PROMPT_COMPILE_ENGLISH_FAMILIES = frozenset({"anima", "illustrious", "noobai", "ltx25_unc"})


def _has_cjk_text(text: str) -> bool:
    return bool(text and _CJK_PROMPT_RE.search(text))


def _needs_prompt_compile(
    family: str,
    text: str,
    *,
    raw_prompt: bool = False,
    lora_preset: str = "",
) -> bool:
    """Return True when `text` contains CJK and targets an English-trained model (or English LoRA preset)."""
    if raw_prompt or not text or not _has_cjk_text(text):
        return False
    if family in _PROMPT_COMPILE_ENGLISH_FAMILIES:
        return True
    if family == "wan22_hq" and lora_preset in ("anime", "nsfw", "anime_nsfw"):
        return True
    return False


def _build_prompt_compile_messages(
    family: str,
    text: str,
    *,
    is_negative: bool = False,
    lora_preset: str = "",
) -> list[dict[str, str]]:
    if is_negative:
        sys_msg = (
            "Translate the user's negative prompt into concise, comma-separated English negative tags "
            "for an AI image/video model. Preserve all intent without censoring. "
            "Output ONLY the comma-separated English tags with no quotes or explanation."
        )
    elif family in ("illustrious", "noobai"):
        sys_msg = (
            "Compile the user's prompt into concise, comma-separated English Danbooru tags for an anime SDXL model "
            "(lowercase tags with spaces, start with subject count like 1girl/1boy/2girls, faithfully keep all "
            "appearance, outfit, pose, expression, background, lighting, framing, and adult/explicit details without "
            "censoring). Interpret photography words like '写真', '35mm镜头', or '真实肤质' as anime illustration "
            "composition, depth of field, and refined anime shading—do NOT add photorealistic, candid photograph, "
            "35mm film, or live action unless the user explicitly asks for a real person or cosplay. Preserve any "
            "existing English tags, @artist names, or (weight:1.2) syntax. Output ONLY the final tag list with no "
            "quotes or explanation."
        )
    elif family == "anima":
        sys_msg = (
            "Translate and adapt the user's prompt into English for Anima Aesthetic v1.1 (an anime illustration model). "
            "Combine concise anime anchors (e.g. 'anime style, 2d anime illustration, 1girl') with clear natural "
            "English description of subject, outfit, pose, background, and lighting. Keep all details (including "
            "adult/explicit content) faithfully without censoring. Do NOT add score_* tags. Interpret words like "
            "'写真', '35mm镜头', or '真实肤质' as anime film cinematography, bokeh, and cel/painterly anime shading—"
            "do NOT add photorealistic, candid photograph, 35mm film, or real life unless the user explicitly asks "
            "for a real human or cosplay. Preserve @artist tags and existing English phrases. Output ONLY the final "
            "English prompt with no quotes or explanation."
        )
    else:
        anime_hint = (
            " Keep 2D anime animation language (and preserve trigger words like An1meStyl3 if appropriate) and do NOT "
            "introduce live-action/photorealistic wording."
            if (family == "wan22_hq" and lora_preset in ("anime", "anime_nsfw"))
            else ""
        )
        sys_msg = (
            "Translate the user's video prompt into concise, natural English for an AI video generation model. "
            "Faithfully preserve all camera movement, character actions, lighting, sound/dialogue cues (including "
            "[VISUAL]/[SPEECH]/[SOUNDS] markers if present), LoRA triggers, and adult/explicit details without "
            f"censoring.{anime_hint} Output ONLY the final English prompt with no quotes or explanation."
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": text.strip()},
    ]


def _clean_compiled_prompt(raw: str) -> str:
    """Strip reasoning tags, code fences, labels, and enclosing quotes; return '' if invalid/untranslated."""
    if not isinstance(raw, str):
        return ""
    s = _THINK_BLOCK_RE.sub("", raw).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    s = _PROMPT_PREFIX_RE.sub("", s).strip()
    s = " ".join(line.strip() for line in s.splitlines() if line.strip())
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'", "`"):
        s = s[1:-1].strip()
    if not s:
        return ""
    cjk_count = len(_CJK_PROMPT_RE.findall(s))
    ascii_letters = sum(1 for ch in s if "a" <= ch.lower() <= "z")
    # Reject responses that failed to translate (mostly CJK or almost no English letters).
    if ascii_letters < 3 or (cjk_count > 0 and cjk_count * 2 >= ascii_letters):
        return ""
    return s


def _video_request_fingerprint(
    *,
    model_id: str,
    family: str,
    prompt: str,
    first_frame_prompt: str = "",
    first_frame_model: str = "",
    width: int,
    height: int,
    duration: float,
    frames: Optional[int],
    fps: int,
    fast: bool = False,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    strength: Optional[float] = None,
    video_cfg: Optional[float] = None,
    audio_cfg: Optional[float] = None,
    video_vae: str = "",
    seed: Optional[int] = None,
    negative_prompt: str = "",
    loras: Optional[list[Any]] = None,
    lora_preset: str = "",
    image_sha256: str = "",
) -> str:
    """Deterministic SHA256 fingerprint for deduplicating identical active video submissions."""
    canonical = {
        "model_id": model_id,
        "family": family,
        "prompt": prompt.strip(),
        "first_frame_prompt": first_frame_prompt.strip(),
        "first_frame_model": first_frame_model,
        "width": int(width),
        "height": int(height),
        "duration": round(float(duration), 4),
        "frames": int(frames) if frames is not None else None,
        "fps": int(fps),
        "fast": bool(fast),
        "steps": int(steps) if steps is not None else None,
        "cfg": round(float(cfg), 4) if cfg is not None else None,
        "strength": round(float(strength), 4) if strength is not None else None,
        "video_cfg": round(float(video_cfg), 4) if video_cfg is not None else None,
        "audio_cfg": round(float(audio_cfg), 4) if audio_cfg is not None else None,
        "video_vae": video_vae,
        "seed": int(seed) if seed is not None else None,
        "negative_prompt": negative_prompt.strip(),
        "loras": loras or [],
        "lora_preset": lora_preset,
        "image_sha256": image_sha256,
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _find_active_duplicate_video_job(
    jobs: Mapping[str, dict[str, Any]],
    fingerprint: str,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Return (job_id, record) if an identical active (non-cancelling) video job is already queued/running."""
    if not fingerprint:
        return None
    for jid, rec in jobs.items():
        if not isinstance(rec, dict):
            continue
        if rec.get("fingerprint") != fingerprint:
            continue
        if rec.get("cancel_requested"):
            continue
        if str(rec.get("status") or "").lower() in ("queued", "running"):
            return jid, rec
    return None


def _prune_video_jobs(jobs: dict[str, dict[str, Any]], max_entries: int = 200) -> int:
    """Evict oldest terminal video job records (`completed`/`failed`/`cancelled`), never active jobs."""
    limit = max(1, int(max_entries))
    if len(jobs) <= limit:
        return 0
    terminal_statuses = ("completed", "failed", "cancelled")
    terminal_candidates: list[tuple[int, int, str]] = []
    for idx, (jid, rec) in enumerate(list(jobs.items())):
        if not isinstance(rec, dict):
            terminal_candidates.append((0, idx, jid))
            continue
        st = str(rec.get("status") or "").lower()
        if st in terminal_statuses:
            terminal_candidates.append((int(rec.get("created") or 0), idx, jid))
    terminal_candidates.sort(key=lambda t: (t[0], t[1]))
    need_remove = len(jobs) - limit
    removed = 0
    for _created, _idx, jid in terminal_candidates[:need_remove]:
        if jobs.pop(jid, None) is not None:
            removed += 1
    return removed


def _serialize_video_job_summary(
    job_id: str,
    rec: Mapping[str, Any],
    *,
    now: Optional[int] = None,
) -> dict[str, Any]:
    """Return a concise JSON-safe status summary for a gateway-tracked video job."""
    cur_ts = int(now if now is not None else time.time())
    created = int(rec.get("created") or cur_ts)
    elapsed_sec = _video_job_elapsed_sec(rec, cur_ts)
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    raw_status = str(rec.get("status") or "running")
    if raw_status not in ("completed", "failed", "cancelled"):
        eff_status = (
            "cancelling"
            if rec.get("cancel_requested")
            else ("queued" if rec.get("phase") == "queued" else "running")
        )
    else:
        eff_status = raw_status
    summary: dict[str, Any] = {
        "id": job_id,
        "status": eff_status,
        "phase": str(rec.get("phase") or eff_status),
        "model": str(rec.get("model") or ""),
        "poll_url": f"/v1/{'images' if rec.get('kind') == 'image' else 'videos'}/generations/{job_id}",
        "queue_sec": rec.get("queue_sec"),
        "created": created,
        "elapsed_sec": elapsed_sec,
        "seed": rec.get("seed"),
    }
    for k in ("mode", "width", "height", "frames", "fps", "duration_sec", "fast", "steps", "cfg", "precision", "pipeline"):
        if k in meta and meta[k] is not None:
            summary[k] = meta[k]
    if rec.get("first_frame_model"):
        summary["first_frame_model"] = rec["first_frame_model"]
    if rec.get("prompt_id"):
        summary["prompt_id"] = rec["prompt_id"]
    if isinstance(rec.get("progress"), dict):
        summary["progress"] = rec["progress"]
    if rec.get("error"):
        summary["error"] = str(rec["error"])
    return summary


_AUDIO_MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "qwen3-asr": {
        "owned_by": "qwen",
        "task": "speech_to_text",
        "aliases": ["whisper-1", "asr", "stt"],
        "default_for": ["stt"],
        "hf_repo": "Qwen/Qwen3-ASR-1.7B",
        "architecture": {"input_modalities": ["audio"], "output_modalities": ["text"]},
        "endpoints": ["/v1/audio/transcriptions", "/v1/audio/translations"],
        "capabilities": {"stt": True, "language_detection": True, "multilingual": True, "chinese_dialects": True},
    },
    "qwen3-tts": {
        "owned_by": "qwen",
        "task": "text_to_speech",
        "aliases": ["tts-1", "tts-1-hd", "tts"],
        "default_for": ["tts"],
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "architecture": {"input_modalities": ["text"], "output_modalities": ["audio"]},
        "endpoints": ["/v1/audio/speech", "/v1/audio/voices"],
        "capabilities": {"tts": True, "custom_voice": True, "instruct_control": True, "speakers": 9},
    },
    "qwen3-tts-clone": {
        "owned_by": "qwen",
        "task": "text_to_speech",
        "aliases": ["tts-clone"],
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "architecture": {"input_modalities": ["text", "audio"], "output_modalities": ["audio"]},
        "endpoints": ["/v1/audio/speech"],
        "capabilities": {"tts": True, "voice_cloning": True, "zero_shot": True},
    },
    "qwen3-tts-design": {
        "owned_by": "qwen",
        "task": "text_to_speech",
        "aliases": ["tts-design"],
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "architecture": {"input_modalities": ["text"], "output_modalities": ["audio"]},
        "endpoints": ["/v1/audio/speech"],
        "capabilities": {"tts": True, "voice_design": True, "instruct_control": True},
    },
}


def build_audio_model_entry(
    model_id: str,
    *,
    audio_health: Optional[dict[str, Any]] = None,
    instance_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    spec = _AUDIO_MODEL_CATALOG.get(model_id, {})
    h = audio_health if isinstance(audio_health, dict) else {}
    meta_audio = instance_meta.get("audio") if isinstance(instance_meta, dict) and isinstance(instance_meta.get("audio"), dict) else {}
    active_model = h.get("active_model")
    loaded_models = h.get("loaded_models") if isinstance(h.get("loaded_models"), list) else []
    residency_mode = str(h.get("residency") or meta_audio.get("residency") or "ondemand")
    entry: dict[str, Any] = {
        "id": model_id,
        "object": "model",
        "owned_by": spec.get("owned_by", "qwen"),
        "task": spec.get("task", "text_to_speech"),
        "hf_repo": spec.get("hf_repo", ""),
        "architecture": dict(spec.get("architecture", {"input_modalities": ["text"], "output_modalities": ["audio"]})),
        "endpoints": list(spec.get("endpoints", ["/v1/audio/speech"])),
        "capabilities": dict(spec.get("capabilities", {})),
        "runtime": {
            "backend": "qwen3-audio-server",
            "residency": "gpu_resident" if residency_mode == "resident" else "on_demand_idle_unload",
            "loaded": bool(model_id in loaded_models or active_model == model_id),
            "state": str(h.get("state") or "idle"),
            "idle_unload_sec": h.get("idle_unload_sec", meta_audio.get("idle_unload_sec", 120)),
            "supported_formats": h.get("supported_formats", ["wav", "mp3", "opus", "aac", "flac", "pcm"]),
        },
    }
    if spec.get("aliases"):
        entry["aliases"] = list(spec["aliases"])
    if spec.get("default_for"):
        entry["default_for"] = list(spec["default_for"])
    return _apply_model_top_level_compat(entry)


def merge_models_payload(
    basalt_payload: Optional[dict[str, Any]],
    embed_ok: bool,
    embed_alias: str,
    rerank_ok: bool,
    rerank_alias: str,
    embed_payload: Optional[dict[str, Any]] = None,
    rerank_payload: Optional[dict[str, Any]] = None,
    *,
    comfy_ok: bool = False,
    comfy_packs: str = "",
    audio_ok: bool = False,
    audio_health: Optional[dict[str, Any]] = None,
    basalt_props: Optional[dict[str, Any]] = None,
    basalt_status: Optional[dict[str, Any]] = None,
    basalt_metrics: Optional[dict[str, Any]] = None,
    basalt_file_meta: Optional[dict[str, Any]] = None,
    embed_props: Optional[dict[str, Any]] = None,
    rerank_props: Optional[dict[str, Any]] = None,
    comfy_probe: Optional[dict[str, Any]] = None,
    instance_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Merge and enrich Basalt /v1/models list (first/primary) with healthy embed/rerank and ComfyUI media models."""
    merged: dict[str, Any] = {}
    if isinstance(basalt_payload, dict):
        merged.update(basalt_payload)
    merged.setdefault("object", "list")

    raw_data = merged.get("data")
    data: list[Any] = []
    if isinstance(raw_data, list):
        for item in raw_data:
            if isinstance(item, dict):
                data.append(
                    enrich_basalt_model_entry(
                        item,
                        props=basalt_props,
                        status=basalt_status,
                        metrics=basalt_metrics,
                        instance_meta=instance_meta,
                        file_meta=basalt_file_meta,
                    )
                )
            else:
                data.append(item)
    seen_ids = {
        str(item["id"])
        for item in data
        if isinstance(item, dict) and item.get("id") is not None
    }

    for ok, alias, src_payload, role, role_props in (
        (embed_ok, embed_alias, embed_payload, "embed", embed_props),
        (rerank_ok, rerank_alias, rerank_payload, "rerank", rerank_props),
    ):
        if ok and alias and alias not in seen_ids:
            picked = _pick_model_entry(src_payload, alias)
            data.append(
                enrich_llama_model_entry(
                    picked,
                    role=role,
                    props=role_props,
                    instance_meta=instance_meta,
                )
            )
            seen_ids.add(alias)

    if comfy_ok:
        active_packs = _expand_comfy_packs(comfy_packs)
        for pack in active_packs:
            mid = _COMFY_PACK_TO_MODEL_ID[pack]
            if mid not in seen_ids:
                data.append(
                    build_comfy_model_entry(
                        pack,
                        active_packs,
                        comfy_probe=comfy_probe,
                        instance_meta=instance_meta,
                    )
                )
                seen_ids.add(mid)

    if audio_ok and isinstance(audio_health, dict):
        avail = audio_health.get("available_models")
        if isinstance(avail, list):
            for raw_mid in avail:
                mid = str(raw_mid or "").strip()
                if mid and mid not in seen_ids:
                    data.append(
                        build_audio_model_entry(
                            mid,
                            audio_health=audio_health,
                            instance_meta=instance_meta,
                        )
                    )
                    seen_ids.add(mid)

    merged["data"] = data
    # Keep Basalt's top-level `models` array (used by newer Codex clients) strictly synced with `data`.
    if "models" in merged:
        merged["models"] = list(data)
    return merged


def merge_health_payload(
    basalt_status: int,
    basalt_body: Any,
    embed_ok: bool,
    embed_alias: str,
    rerank_ok: bool,
    rerank_alias: str,
    *,
    rag_enabled: bool = True,
    comfy_enabled: bool = False,
    comfy_ok: bool = False,
    comfy_packs: str = "",
    audio_enabled: bool = False,
    audio_ok: bool = False,
    audio_packs: str = "",
    audio_health: Optional[dict[str, Any]] = None,
    last_business_activity_ts: Optional[float] = None,
    active_video_jobs: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Preserve Basalt /health fields while attaching non-breaking `rag` and `comfyui` sub-status."""
    payload: dict[str, Any] = {}
    if isinstance(basalt_body, dict):
        payload.update(basalt_body)
    elif isinstance(basalt_body, (str, bytes)):
        text = basalt_body.decode("utf-8", "replace") if isinstance(basalt_body, bytes) else basalt_body
        if text.strip():
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    payload.update(parsed)
            except ValueError:
                pass

    status_code = basalt_status if basalt_status and basalt_status > 0 else 503
    if "status" not in payload:
        payload["status"] = "ok" if status_code == 200 else "error"

    if rag_enabled:
        payload["rag"] = {
            "enabled": True,
            "embed": {"ok": bool(embed_ok), "alias": embed_alias},
            "rerank": {"ok": bool(rerank_ok), "alias": rerank_alias},
        }
    else:
        payload["rag"] = {"enabled": False}

    if comfy_enabled:
        payload["comfyui"] = {
            "enabled": True,
            "ok": bool(comfy_ok),
            "packs": comfy_packs or "all",
            "h3_precision": catalog.PRECISION,
        }
    else:
        payload["comfyui"] = {"enabled": False, "ok": False}

    if audio_enabled:
        ah = audio_health if isinstance(audio_health, dict) else {}
        payload["audio"] = {
            "enabled": True,
            "ok": bool(audio_ok),
            "packs": audio_packs or "standard",
            "residency": str(ah.get("residency") or "ondemand"),
            "state": str(ah.get("state") or ("idle" if audio_ok else "unavailable")),
            "active_model": ah.get("active_model"),
            "loaded_models": ah.get("loaded_models", []),
            "available_models": ah.get("available_models", []),
        }
    else:
        payload["audio"] = {"enabled": False, "ok": False}
    if last_business_activity_ts is not None:
        ts_val = float(last_business_activity_ts)
        payload["last_business_activity_ts"] = round(ts_val, 3)
        payload["idle_sec"] = 0 if active_video_jobs else max(0, int(time.time() - ts_val))
    return status_code, payload


def render_login_html(next_path: str, error_msg: str = "") -> str:
    safe_next = html.escape(sanitize_next_path(next_path), quote=True)
    err_html = f'<p class="err">{html.escape(error_msg)}</p>' if error_msg else ""
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>ComfyUI 访问认证</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;"
        "display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}"
        ".card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:28px;"
        "width:min(380px,90vw);box-shadow:0 20px 50px rgba(0,0,0,.4)}"
        "h1{margin:0 0 8px;font-size:18px}p{margin:0 0 18px;font-size:13px;color:#94a3b8}"
        ".err{color:#f87171;background:#450a0a;border:1px solid #7f1d1d;padding:8px 10px;border-radius:6px}"
        "input{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;"
        "border:1px solid #475569;background:#0f172a;color:#f8fafc;font-size:14px;margin-bottom:14px}"
        "button{width:100%;padding:10px 14px;border:0;border-radius:8px;background:#3b82f6;"
        "color:#fff;font-weight:600;font-size:14px;cursor:pointer}"
        "button:hover{background:#2563eb}"
        "</style></head><body><div class='card'>"
        "<h1>ComfyUI 工作台认证</h1>"
        "<p>请输入 COMFYUI_KEY（未单独配置时复用 BASALT_KEY）</p>"
        f"{err_html}"
        "<form method='post' action='/_comfy_auth/login'>"
        f"<input type='hidden' name='next' value='{safe_next}'>"
        "<input type='password' name='key' placeholder='输入访问密钥' autofocus required>"
        "<button type='submit'>登录进入 ComfyUI</button>"
        "</form></div></body></html>"
    )


def _read_api_key(path_str: str) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_file():
        raise SystemExit(f"[rag_gateway] FATAL: api-key file missing: {p}")
    key = p.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"[rag_gateway] FATAL: empty api-key file: {p}")
    return key


_SYS_SECRET_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s\"']+")
_SYS_SECRET_QUERY_RE = re.compile(
    r"(?i)(\b(?:access_token|id_token|refresh_token|api_key|token|key)=)[^&\s\"'#]+"
)
_SYS_SECRET_TOKEN_RE = re.compile(
    r"(?:eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]*|ya29\.[A-Za-z0-9_.-]{12,}|[A-Za-z0-9_=-]{36,})"
)


def _redact_sys_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    out = text or ""
    for sec in extra_secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "<redacted>")
    out = _SYS_SECRET_BEARER_RE.sub(r"\1<redacted>", out)
    out = _SYS_SECRET_QUERY_RE.sub(r"\1<redacted>", out)
    # Preserve .basalt filenames and repos while masking long secret-like tokens.
    parts: list[str] = []
    last = 0
    for m in _SYS_SECRET_TOKEN_RE.finditer(out):
        s, e = m.span()
        seg_low = out[s:e].lower()
        if out[e:].lower().startswith(".basalt") or seg_low.endswith(("-basalt", "_basalt")):
            continue
        parts.append(out[last:s])
        parts.append("<redacted>")
        last = e
    parts.append(out[last:])
    return "".join(parts)


def _tail_file_bounded(path: Path, max_lines: int, max_bytes: int = 256 * 1024) -> str:
    """Read up to max_lines from the end of path without scanning whole multi-MB logs."""
    if not path.is_file():
        return f"missing: {path}"
    want = max(1, min(int(max_lines), 300))
    cap = max(4096, min(int(max_bytes), 512 * 1024))
    chunk_size = 32 * 1024
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            pos = fh.tell()
            buf = b""
            while pos > 0 and buf.count(b"\n") <= want and len(buf) < cap:
                step = min(chunk_size, pos, cap - len(buf))
                pos -= step
                fh.seek(pos)
                buf = fh.read(step) + buf
        text = buf.decode("utf-8", errors="replace").rstrip("\n")
        if not text:
            return ""
        lines = text.splitlines()
        if len(lines) > want:
            lines = lines[-want:]
        return "\n".join(lines)
    except OSError as exc:
        return f"read error ({path.name}): {exc}"


def _resolve_sys_log_paths(target: str, log_dir: Path, tunnel_mode: str = "cf") -> Optional[list[Path]]:
    t = (target or "").strip().lower()
    mapping: dict[str, list[str]] = {
        "basalt": ["basalt_server.log"],
        "rag": ["rag_gateway.log", "llama_embed.log", "llama_rerank.log"],
        "video": ["video_jobs.log"],
        "all": ["boot_g4.log", "audio_server.log", "comfyui.log", "rag_gateway.log", "video_jobs.log"],
        "comfyui": ["comfyui.log"],
        "audio": ["audio_server.log"],
        "rag-gateway": ["rag_gateway.log"],
        "llama-embed": ["llama_embed.log"],
        "llama-rerank": ["llama_rerank.log"],
        "cf-tunnel": ["cloudflared.log"],
        "ssh-tunnel": ["ssh_tunnel.log"],
        "boot": ["boot_g4.log"],
    }
    if t == "tunnel":
        tm = (tunnel_mode or "cf").strip().lower()
        if tm == "ssh":
            names = ["ssh_tunnel.log"]
        elif tm == "both":
            names = ["cloudflared.log", "ssh_tunnel.log"]
        else:
            names = ["cloudflared.log"]
    elif t in mapping:
        names = mapping[t]
    else:
        return None
    return [log_dir / name for name in names]


def collect_sys_logs(
    target: str,
    lines: int,
    *,
    log_dir: Optional[Path] = None,
    tunnel_mode: str = "cf",
    extra_secrets: tuple[str, ...] = (),
) -> Optional[str]:
    base_dir = log_dir or Path("/content/colab-g4-basalt/logs")
    paths = _resolve_sys_log_paths(target, base_dir, tunnel_mode=tunnel_mode)
    if paths is None:
        return None
    max_lines = max(1, min(int(lines), 300))
    per_file_cap = max(8192, (256 * 1024) // max(1, len(paths)))
    chunks: list[str] = []
    for idx, p in enumerate(paths):
        body = _tail_file_bounded(p, max_lines, max_bytes=per_file_cap)
        if len(paths) > 1:
            prefix = "\n" if idx > 0 else ""
            chunks.append(f"{prefix}=== {p} ===\n{body}")
        else:
            chunks.append(body)
    return _redact_sys_text("\n".join(chunks), extra_secrets=extra_secrets)


def collect_sys_hw(
    *,
    work_dir: Optional[Path] = None,
    default_port: int = 18060,
) -> dict[str, Any]:
    """Collect local GPU/host/service telemetry matching `ctl_g4.sh hw --json` schema."""
    import socket
    import subprocess

    def to_int(v: Any) -> int:
        try:
            return int(round(float(str(v).strip())))
        except Exception:
            return 0

    def to_float(v: Any) -> float:
        try:
            return float(str(v).strip())
        except Exception:
            return 0.0

    wdir = work_dir or Path("/content/work")
    gpu: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total,memory.free,temperature.gpu,pstate,utilization.gpu,utilization.memory,power.draw,power.limit,clocks.current.sm,clocks.current.memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if q.returncode == 0 and q.stdout.strip():
            parts = [p.strip() for p in q.stdout.strip().splitlines()[0].split(",")]
            while len(parts) < 13:
                parts.append("")
            gpu = {
                "name": parts[0],
                "driver_version": parts[1],
                "mem_used_mib": to_int(parts[2]),
                "mem_total_mib": to_int(parts[3]),
                "mem_free_mib": to_int(parts[4]),
                "temp_c": to_int(parts[5]),
                "pstate": parts[6],
                "util_gpu_pct": to_int(parts[7]),
                "util_mem_pct": to_int(parts[8]),
                "power_w": round(to_float(parts[9]), 2),
                "power_limit_w": round(to_float(parts[10]), 2),
                "clock_sm_mhz": to_int(parts[11]),
                "clock_mem_mhz": to_int(parts[12]),
            }
            cuda_ver = ""
            ver_json = Path("/usr/local/cuda/version.json")
            ver_txt = Path("/usr/local/cuda/version.txt")
            if ver_json.is_file():
                with contextlib.suppress(Exception):
                    cuda_ver = str((json.loads(ver_json.read_text(encoding="utf-8")).get("cuda") or {}).get("version") or "").strip()
            if not cuda_ver and ver_txt.is_file():
                with contextlib.suppress(Exception):
                    m = re.search(r"CUDA Version\s+([0-9.]+)", ver_txt.read_text(encoding="utf-8"))
                    if m:
                        cuda_ver = m.group(1)
            if cuda_ver:
                gpu["cuda_version"] = cuda_ver

    meminfo: dict[str, int] = {}
    with contextlib.suppress(Exception):
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, rest = line.split(":", 1)
                toks = rest.strip().split()
                if toks:
                    meminfo[k] = int(toks[0]) * 1024
    mem_total = meminfo.get("MemTotal", 0)
    mem_free = meminfo.get("MemFree", 0)
    mem_cache = meminfo.get("Buffers", 0) + meminfo.get("Cached", 0) + meminfo.get("SReclaimable", 0)
    mem_avail = meminfo.get("MemAvailable", mem_free + mem_cache)
    mem_used = max(0, mem_total - mem_free - mem_cache)

    disk_mount = "/content" if Path("/content").is_dir() else "/"
    disk_total = disk_free = disk_used = 0
    disk_pct = 0.0
    with contextlib.suppress(Exception):
        stv = os.statvfs(disk_mount)
        disk_total = stv.f_blocks * stv.f_frsize
        disk_free = stv.f_bavail * stv.f_frsize
        disk_used = max(0, (stv.f_blocks - stv.f_bfree) * stv.f_frsize)
        disk_pct = round(disk_used * 100.0 / disk_total, 1) if disk_total > 0 else 0.0

    model_bytes = rag_model_bytes = comfy_model_bytes = 0
    model_files: list[dict[str, Any]] = []
    if wdir.is_dir():
        for p in wdir.glob("*.basalt"):
            if p.is_file():
                with contextlib.suppress(OSError):
                    sz = p.stat().st_size
                    model_bytes += sz
                    model_files.append({"name": p.name, "bytes": sz})
        for p in wdir.glob("*.gguf"):
            if p.is_file():
                with contextlib.suppress(OSError):
                    rag_model_bytes += p.stat().st_size
        comfy_models = wdir / "ComfyUI" / "models"
        if comfy_models.is_dir():
            for p in comfy_models.rglob("*.safetensors"):
                if p.is_file():
                    with contextlib.suppress(OSError):
                        comfy_model_bytes += p.stat().st_size
    model_files.sort(key=lambda item: (-item["bytes"], item["name"]))

    load1 = load5 = load15 = 0.0
    with contextlib.suppress(Exception):
        load1, load5, load15 = os.getloadavg()
    uptime_sec = 0.0
    with contextlib.suppress(Exception):
        uptime_sec = float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])

    host = {
        "cpu_cores": os.cpu_count() or 0,
        "load_1m": round(load1, 2),
        "load_5m": round(load5, 2),
        "load_15m": round(load15, 2),
        "uptime_sec": round(uptime_sec, 1),
        "mem_total_bytes": mem_total,
        "mem_used_bytes": mem_used,
        "mem_cache_bytes": mem_cache,
        "mem_avail_bytes": mem_avail,
        "disk_mount": disk_mount,
        "disk_total_bytes": disk_total,
        "disk_used_bytes": disk_used,
        "disk_free_bytes": disk_free,
        "disk_used_pct": disk_pct,
        "model_bytes": model_bytes,
        "rag_model_bytes": rag_model_bytes,
        "comfy_model_bytes": comfy_model_bytes,
        "model_files": model_files,
    }

    tmux_sessions: list[str] = []
    with contextlib.suppress(Exception):
        tmux_out = subprocess.run(["tmux", "ls", "-F", "#S"], capture_output=True, text=True, timeout=3)
        if tmux_out.returncode == 0:
            tmux_sessions = [x.strip() for x in tmux_out.stdout.splitlines() if x.strip()]

    boot_ready = None
    basalt_port = 0
    br_path = wdir / ".boot_ready"
    if br_path.is_file():
        with contextlib.suppress(Exception):
            br = json.loads(br_path.read_text(encoding="utf-8"))
            basalt_port = to_int(br.get("port", 0))
            boot_ready = {
                "alias": br.get("alias", ""),
                "model": br.get("model", ""),
                "model_arch": br.get("model_arch", ""),
                "hf_repo": br.get("hf_repo", ""),
                "kv_dtype": br.get("kv_dtype", ""),
                "kv_pool": br.get("kv_pool", ""),
                "single_slot_boost": bool(br.get("single_slot_boost", False)),
                "max_running": to_int(br.get("max_running", 0)),
                "spec": to_int(br.get("spec", 0)),
                "tunnel_mode": br.get("tunnel_mode", ""),
                "rag_enabled": bool(br.get("rag_enabled", False)),
                "rag_profile": br.get("rag_profile", ""),
                "embed_alias": br.get("embed_alias", ""),
                "rerank_alias": br.get("rerank_alias", ""),
                "comfyui_enabled": bool(br.get("comfyui_enabled", False)),
                "comfyui_packs": br.get("comfyui_packs", ""),
                "h3_precision": br.get("h3_precision", ""),
                "audio_enabled": bool(br.get("audio_enabled", False)),
                "audio_packs": br.get("audio_packs", ""),
                "audio_residency": br.get("audio_residency", ""),
                "ts": br.get("ts", ""),
                "nonce": br.get("nonce", ""),
            }
    if basalt_port <= 0:
        basalt_port = int(default_port) or 18060
    port_open = False
    with contextlib.suppress(OSError):
        with socket.create_connection(("127.0.0.1", basalt_port), timeout=1.0):
            port_open = True

    procs: list[dict[str, Any]] = []
    with contextlib.suppress(Exception):
        ps_res = subprocess.run(["ps", "-eo", "pid,pcpu,rss,etime,args"], capture_output=True, text=True, timeout=3)
        for line in (ps_res.stdout or "").splitlines()[1:]:
            toks = line.strip().split(None, 4)
            if len(toks) < 5:
                continue
            pid_s, cpu_s, rss_s, etime_s, cmd_s = toks
            low = cmd_s.lower()
            if "ps -eo pid" in low or "ctl_g4" in low or "grep" in low:
                continue
            name = ""
            if "bin/basalt" in cmd_s or "basalt-server" in low:
                name = "basalt"
            elif "serve.server" in low:
                name = "serve.server"
            elif "llama-server" in low and "--reranking" in low:
                name = "llama-rerank"
            elif "llama-server" in low:
                name = "llama-embed"
            elif "rag_gateway" in low:
                name = "rag-gateway"
            elif "comfyui/main.py" in low or ("main.py" in low and "--reserve-vram" in low):
                name = "comfyui"
            elif "audio_server.py" in low:
                name = "audio-server"
            elif "cloudflared" in low:
                name = "cloudflared"
            elif "run_ssh_tunnel" in low or "ssh-tunnel.key" in low:
                name = "ssh-tunnel"
            elif "boot_g4.py" in low:
                name = "boot_g4"
            if not name:
                continue
            procs.append({
                "pid": to_int(pid_s),
                "name": name,
                "cpu_pct": round(to_float(cpu_s), 1),
                "rss_mib": round(to_int(rss_s) / 1024.0, 1),
                "etime": etime_s,
            })
    procs.sort(key=lambda x: x["rss_mib"], reverse=True)
    return {
        "ok": True,
        "status": "online",
        "gpu": gpu,
        "host": host,
        "services": {
            "tmux_sessions": tmux_sessions,
            "port_18060_open": port_open,
            "port": basalt_port,
            "port_open": port_open,
            "boot_ready": boot_ready,
            "processes": procs[:10],
        },
    }


def is_local_sys_request(headers: Mapping[str, str]) -> bool:
    """Restrict /v1/sys/* endpoints to direct loopback/SSH-tunnel requests (never public CF/proxy edges)."""
    if _header_get_ci(headers, "cf-connecting-ip").strip():
        return False
    if _header_get_ci(headers, "x-forwarded-for").strip():
        return False
    if _header_get_ci(headers, "x-forwarded-host").strip():
        return False
    host = normalize_host(_header_get_ci(headers, "host"))
    return host in ("127.0.0.1", "localhost", "::1")


_CHAT_PATHS = frozenset(("/v1/chat/completions", "/v1/completions", "/v1/messages",
                         "/v1/responses", "/v1/messages/count_tokens"))
_CHAT_NAMES = {name for p in catalog.CHAT for name in (p["Alias"], catalog.chat_route_id(p))}
_STRUCT = re.compile(rb'["{}\[\]]')
_COLON = re.compile(rb'\s*:\s*')


def _chat_field(data: Any) -> tuple[str, int, int]:
    """Locate the sole top-level model string, ignoring prompt/tool contents.

    Works on bytes and read-only file mappings. Never decode a giant messages
    array, and don't let a second or escaped model key override authorization.
    The upstream JSON parser remains authoritative for non-routing fields.
    """
    if not re.match(rb'\s*\{', data):
        raise ValueError("expected a JSON object")
    pos = depth = 0
    result = None
    while match := _STRUCT.search(data, pos):
        i = match.start()
        char = data[i]
        pos = i + 1
        if char != 34:
            depth += 1 if char in (123, 91) else -1
            if depth == 0:
                if not _ONLY_SPACE.fullmatch(data, pos):
                    raise ValueError("trailing data")
                break
            continue
        end = _quote_end(data, pos)
        pos = end + 1
        if depth != 1 or end - i > 64:
            continue
        sep = _COLON.match(data, pos)
        if sep is None or json.loads(data[i:pos]) != "model":
            continue
        start = sep.end()
        if result is not None or data[start:start+1] != b'"':
            raise ValueError("ambiguous or invalid model")
        pos = _quote_end(data, start + 1) + 1
        if pos - start > 2048:
            raise ValueError("model name too long")
        name = json.loads(data[start:pos]).strip()
        if not name or len(name.encode("utf-8")) > 256 or not name.isprintable():
            raise ValueError("invalid model")
        result = (name, start, pos)
    if depth or result is None:
        raise ValueError("specify a model, or use auto")
    return result


_ONLY_SPACE = re.compile(rb'\s*')


def _quote_end(data: Any, start: int) -> int:
    while True:
        end = data.find(b'"', start)
        if end < 0:
            raise ValueError("unterminated JSON string")
        p = end
        while p > start and data[p - 1] == 92:
            p -= 1
        if (end - p) % 2 == 0:
            return end
        start = end + 1


def _chat_identity(alias: str, file: str, repo: str) -> tuple[str, str, str]:
    preset = catalog.chat_preset(file, repo)
    exact = catalog.chat_route_id(preset) if preset else ""
    family = preset["Alias"] if preset else alias
    if alias == "auto" or (alias in _CHAT_NAMES and alias not in (exact, family)):
        raise ValueError("inconsistent model identity")
    return alias, family, exact


def _spooled_chat_field(f: Any) -> tuple[str, int, int]:
    import mmap
    f.flush()
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return _chat_field(data)


async def _read_chat(request: Any) -> tuple[Any, int, tuple[str, int, int]]:
    """Bound heap use for large or chunked requests. Caller closes the spool."""
    import tempfile
    buf = bytearray()
    spool = None
    size = 0
    try:
        async for chunk in request.content.iter_chunked(256 << 10):
            size += len(chunk)
            if size > 512 << 20:
                raise OverflowError("request exceeds 512 MiB")
            if spool is None and size <= 2 << 20:
                buf.extend(chunk)
                continue
            if spool is None:
                spool = tempfile.TemporaryFile()
                await asyncio.to_thread(spool.write, buf)
                buf.clear()
            await asyncio.to_thread(spool.write, chunk)
        if spool is not None:
            field = await asyncio.to_thread(_spooled_chat_field, spool)
            return spool, size, field
        field = await asyncio.to_thread(_chat_field, buf) if size > 65536 else _chat_field(buf)
        return buf, size, field
    except BaseException:
        if spool is not None:
            spool.close()
        raise


async def _chat_chunks(source: Any, start: int, end: int, alias: bytes) -> Any:
    # Preserve every byte other than the model field, including tool arguments.
    if isinstance(source, bytearray):
        yield memoryview(source)[:start]
        yield alias
        yield memoryview(source)[end:]
        return
    source.seek(0)
    while start:
        chunk = await asyncio.to_thread(source.read, min(start, 256 << 10))
        if not chunk:
            raise OSError("short read from request spool")
        start -= len(chunk)
        yield chunk
    yield alias
    source.seek(end)
    while chunk := await asyncio.to_thread(source.read, 256 << 10):
        yield chunk


def build_web_app(args: argparse.Namespace) -> Any:
    """Build and configure the aiohttp web.Application for the unified gateway."""
    try:
        import aiohttp
        from aiohttp import web
    except ImportError as exc:
        raise SystemExit(
            "[rag_gateway] FATAL: aiohttp is required to run the gateway server "
            f"(install via `uv pip install aiohttp`): {exc}"
        ) from exc

    expected_key = _read_api_key(args.api_key_file)
    comfy_key = _read_api_key(args.comfy_key_file) if args.comfy_key_file else expected_key
    allowed_hosts = parse_allowed_hosts_arg(args.allowed_hosts)
    basalt_base = args.basalt_url.rstrip("/")
    rag_enabled = not args.disable_rag
    embed_base = args.embed_url.rstrip("/")
    rerank_base = args.rerank_url.rstrip("/")
    comfy_enabled = bool(args.comfy_url and args.comfy_url.strip())
    comfy_base = (args.comfy_url or "").strip().rstrip("/")
    comfy_packs = (args.comfy_packs or "all").strip()
    auto_translate_enabled = os.environ.get("COMFYUI_AUTO_TRANSLATE_PROMPT", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )
    try:
        prompt_compile_timeout_sec = max(2.0, min(60.0, float(os.environ.get("COMFYUI_PROMPT_COMPILE_TIMEOUT_SEC", "12"))))
    except ValueError:
        prompt_compile_timeout_sec = 12.0
    prompt_compile_cache: dict[tuple[str, bool, str, str], tuple[float, str]] = {}
    prompt_compile_model_cache: dict[str, Any] = {"id": "", "ts": 0.0}
    audio_enabled = bool(getattr(args, "audio_url", "") and str(getattr(args, "audio_url", "")).strip())
    audio_base = str(getattr(args, "audio_url", "") or "").strip().rstrip("/")
    audio_packs = str(getattr(args, "audio_packs", "standard") or "standard").strip()
    instance_meta_file = (getattr(args, "instance_meta_file", "") or "").strip()

    async def probe_json_any(
        session: "aiohttp.ClientSession",
        url: str,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout_sec: float = 3.0,
    ) -> tuple[int, Any]:
        try:
            async with session.get(
                url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout_sec),
            ) as resp:
                raw = await resp.read()
                try:
                    parsed = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    parsed = None
                return resp.status, parsed
        except Exception:  # noqa: BLE001
            return 503, None

    async def probe_json(
        session: "aiohttp.ClientSession",
        url: str,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout_sec: float = 3.0,
    ) -> tuple[int, Optional[dict[str, Any]]]:
        st, parsed = await probe_json_any(session, url, headers=headers, timeout_sec=timeout_sec)
        return st, (parsed if isinstance(parsed, dict) else None)

    async def probe_json_list(
        session: "aiohttp.ClientSession",
        url: str,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout_sec: float = 2.0,
    ) -> Optional[list[Any]]:
        st, parsed = await probe_json_any(session, url, headers=headers, timeout_sec=timeout_sec)
        return parsed if (st == 200 and isinstance(parsed, list)) else None

    class _SingleflightTTLCache:
        """Coalesce concurrent loopback metadata probes via shared inflight Tasks with stale/partial handling."""

        def __init__(self, ttl_sec: float = 15.0) -> None:
            self.ttl_sec = ttl_sec
            self._ts: float = 0.0
            self._active_ttl: float = ttl_sec
            self._key: Any = None
            self._val: Any = None
            self._inflight: dict[Any, asyncio.Task[Any]] = {}

        async def get(
            self,
            key: Any,
            fetcher: Any,
            *,
            is_complete: Optional[Any] = None,
            partial_ttl_sec: float = 2.0,
        ) -> Any:
            now = time.monotonic()
            if self._val is not None and self._key == key and (now - self._ts) < self._active_ttl:
                return self._val

            task = self._inflight.get(key)
            if task is None or task.done():
                async def _run_refresh() -> Any:
                    fresh = await fetcher()
                    if isinstance(fresh, dict) and fresh:
                        merged_val = (
                            {**self._val, **fresh}
                            if (isinstance(self._val, dict) and self._key == key)
                            else fresh
                        )
                        complete = bool(is_complete(merged_val)) if callable(is_complete) else True
                        self._key = key
                        self._val = merged_val
                        self._ts = time.monotonic()
                        self._active_ttl = self.ttl_sec if complete else min(self.ttl_sec, partial_ttl_sec)
                        return merged_val
                    if self._val is not None and self._key == key:
                        return self._val
                    return {}

                task = asyncio.create_task(_run_refresh())
                self._inflight[key] = task

                def _cleanup(done_task: asyncio.Task[Any], k: Any = key) -> None:
                    if self._inflight.get(k) is done_task:
                        self._inflight.pop(k, None)
                    if not done_task.cancelled():
                        _ = done_task.exception()

                task.add_done_callback(_cleanup)

            # Shield shared refresh so one timed-out caller never cancels an in-flight probe for other waiters.
            return await asyncio.shield(task)

        def cancel_all(self) -> None:
            for t in list(self._inflight.values()):
                if not t.done():
                    t.cancel()
            self._inflight.clear()

    # This server has one Basalt process. Reconfirm its live name on cold start,
    # metadata replacement or expiry. Do not serve stale metadata on an error.
    chat_identity_lock = asyncio.Lock()
    chat_snapshot: tuple[Any, float, tuple[str, str, str]] | None = None

    async def current_chat(session: Any, host: str) -> tuple[str, str, str]:
        nonlocal chat_snapshot
        async with chat_identity_lock:
            meta = load_instance_meta(instance_meta_file)
            if (chat_snapshot and meta is chat_snapshot[0] and
                    time.monotonic() < chat_snapshot[1]):
                return chat_snapshot[2]
            headers = {"Authorization": f"Bearer {expected_key}"}
            if host:
                headers["Host"] = host
            status, reply = await probe_json(session, f"{basalt_base}/v1/models", headers=headers)
            items = (reply or {}).get("data")
            if status != 200 or not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
                raise ValueError("model unavailable")
            alias = str(items[0].get("id") or "")
            info = meta.get("basalt") or {}
            if not alias or (info.get("alias") and info["alias"] != alias):
                raise ValueError("transition in progress")
            file = _safe_basename(info.get("weight_file"))
            if file and not items[0].get("asleep"):
                code, props = await probe_json(session, f"{basalt_base}/props", headers=headers)
                if code != 200 or not props:
                    raise ValueError("model identity unavailable")
                observed = _safe_basename(props.get("model_path"))
                if (observed and observed != file) or props.get("model_alias", alias) != alias:
                    raise ValueError("transition in progress")
            identity = _chat_identity(alias, file, str(info.get("hf_repo") or ""))
            chat_snapshot = (meta, time.monotonic() + 10, identity)
            return identity

    basalt_aux_cache = _SingleflightTTLCache(ttl_sec=15.0)
    embed_props_cache = _SingleflightTTLCache(ttl_sec=30.0)
    rerank_props_cache = _SingleflightTTLCache(ttl_sec=30.0)
    comfy_aux_cache = _SingleflightTTLCache(ttl_sec=15.0)

    async def check_llama_health(
        session: "aiohttp.ClientSession",
        base_url: str,
    ) -> bool:
        if not rag_enabled:
            return False
        hdrs = {"Authorization": f"Bearer {expected_key}"} if expected_key else None
        status, parsed = await probe_json(session, f"{base_url}/health", headers=hdrs, timeout_sec=3.0)
        if status != 200:
            return False
        if parsed and parsed.get("status") in ("error", "loading model", "unavailable"):
            return False
        return True

    async def check_comfy_status(
        session: "aiohttp.ClientSession",
        *,
        timeout_sec: float = 2.0,
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        if not comfy_enabled:
            return False, None
        status, parsed = await probe_json(session, f"{comfy_base}/system_stats", timeout_sec=timeout_sec)
        if status == 200 and isinstance(parsed, dict):
            return True, parsed
        return False, None

    async def check_comfy_health(session: "aiohttp.ClientSession") -> bool:
        ok, _ = await check_comfy_status(session, timeout_sec=3.0)
        return ok

    async def check_audio_status(
        session: "aiohttp.ClientSession",
        *,
        timeout_sec: float = 2.0,
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        if not audio_enabled:
            return False, None
        status, parsed = await probe_json(session, f"{audio_base}/health", timeout_sec=timeout_sec)
        if status == 200 and isinstance(parsed, dict) and parsed.get("ok"):
            return True, parsed
        return False, None

    def log_access(method: str, path: str, route: str, status: int, start_ns: int) -> None:
        ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        print(
            f"[rag-gateway] {method} {path} -> {route} status={status} {ms:.1f}ms",
            flush=True,
        )

    def is_https_request(request: "web.Request") -> bool:
        xf_proto = request.headers.get("X-Forwarded-Proto", "").split(",", 1)[0].strip().lower()
        if xf_proto:
            return xf_proto == "https"
        return request.scheme == "https"

    async def handle_comfy_auth(request: "web.Request", clean_path: str, t0: int) -> "web.StreamResponse":
        if clean_path == "/_comfy_auth/logout":
            resp = web.HTTPFound("/_comfy_auth/login")
            resp.del_cookie(_COMFY_COOKIE_NAME, path="/")
            log_access(request.method, request.path, "comfy_auth", 302, t0)
            return resp

        if request.method == "GET":
            next_path = sanitize_next_path(request.query.get("next", "/"))
            return web.Response(
                text=render_login_html(next_path),
                content_type="text/html",
                charset="utf-8",
            )

        if request.method == "POST":
            max_login_bytes = 16 * 1024
            if request.content_length is not None and request.content_length > max_login_bytes:
                log_access(request.method, request.path, "comfy_auth", 413, t0)
                return web.json_response({"error": {"message": "login payload too large"}}, status=413)
            raw_body = await request.content.read(max_login_bytes + 1)
            if len(raw_body) > max_login_bytes:
                log_access(request.method, request.path, "comfy_auth", 413, t0)
                return web.json_response({"error": {"message": "login payload too large"}}, status=413)
            parsed_form = urllib.parse.parse_qs(raw_body.decode("utf-8", "replace"), keep_blank_values=True)
            submitted = str((parsed_form.get("key") or [""])[0]).strip()
            next_path = sanitize_next_path(str((parsed_form.get("next") or ["/"])[0]))
            if comfy_key and _const_time_str_eq(submitted, comfy_key):
                token = make_comfy_cookie_token(comfy_key)
                resp = web.HTTPFound(next_path)
                resp.set_cookie(
                    _COMFY_COOKIE_NAME,
                    token,
                    max_age=_COMFY_COOKIE_TTL_SEC,
                    path="/",
                    httponly=True,
                    samesite="Lax",
                    secure=is_https_request(request),
                )
                log_access(request.method, request.path, "comfy_auth", 302, t0)
                return resp
            log_access(request.method, request.path, "comfy_auth", 401, t0)
            return web.Response(
                text=render_login_html(next_path, error_msg="密钥错误，请重试。"),
                status=401,
                content_type="text/html",
                charset="utf-8",
            )

        return web.json_response({"error": {"message": "method not allowed"}}, status=405)

    async def proxy_comfy_ws(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        upstream_path: str,
        t0: int,
    ) -> "web.StreamResponse":
        ws_base = comfy_base.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
        target_ws_url = f"{ws_base}{upstream_path}"
        if request.query_string:
            target_ws_url = f"{target_ws_url}?{request.query_string}"

        req_protos = [
            p.strip()
            for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            if p.strip()
        ]
        ws_client = web.WebSocketResponse(protocols=req_protos, autoping=True, heartbeat=30.0)
        await ws_client.prepare(request)

        try:
            async with session.ws_connect(
                target_ws_url,
                protocols=req_protos,
                autoping=True,
                heartbeat=30.0,
                max_msg_size=0,
            ) as ws_upstream:
                async def c2u() -> None:
                    async for msg in ws_client:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_upstream.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_upstream.send_bytes(msg.data)
                        elif msg.type == aiohttp.WSMsgType.CLOSE:
                            await ws_upstream.close()
                            break
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            break

                async def u2c() -> None:
                    async for msg in ws_upstream:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_client.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_client.send_bytes(msg.data)
                        elif msg.type == aiohttp.WSMsgType.CLOSE:
                            await ws_client.close()
                            break
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            break

                tasks = [asyncio.create_task(c2u()), asyncio.create_task(u2c())]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for d in done:
                    _ = d.exception()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "comfyui-ws", 502, t0)
            if not ws_client.closed:
                await ws_client.close(code=1011, message=f"upstream error: {type(exc).__name__}".encode("utf-8"))
        return ws_client

    def public_base_url(request: "web.Request") -> str:
        proto = "https" if is_https_request(request) else "http"
        req_host_raw = request.headers.get("Host", "").strip()
        req_host_norm = normalize_host(req_host_raw)
        is_loopback_host = req_host_norm in ("127.0.0.1", "localhost", "::1")
        xf_host = request.headers.get("X-Forwarded-Host", "").split(",", 1)[0].strip()
        if (
            xf_host
            and normalize_host(xf_host)
            and not any(ch in xf_host for ch in ("/", "\\", "@", " ", "\t", "\r", "\n"))
            and (check_allowed_host(xf_host, allowed_hosts) or is_loopback_host)
        ):
            host = xf_host
        else:
            host = req_host_raw
        return f"{proto}://{host}" if host else ""

    def _decode_b64_payload(raw_val: str) -> bytes:
        s = (raw_val or "").strip()
        if s.startswith("data:") and "," in s:
            s = s.split(",", 1)[1]
        return base64.b64decode(s, validate=False)

    async def comfy_upload_image(
        session: "aiohttp.ClientSession",
        img_bytes: bytes,
        filename: str = "input.png",
        *,
        prefix: str = "api",
    ) -> str:
        ext = Path(filename).suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mov", ".wav", ".mp3", ".flac", ".ogg"):
            ext = ".png"
        safe_prefix = "".join(ch for ch in (prefix or "") if ch.isalnum() or ch in "_-") or "api"
        safe_name = f"{safe_prefix}_{secrets.token_hex(8)}{ext}"
        form = aiohttp.FormData()
        form.add_field("image", img_bytes, filename=safe_name, content_type="application/octet-stream")
        form.add_field("type", "input")
        form.add_field("overwrite", "true")
        async with session.post(
            f"{comfy_base}/upload/image",
            data=form,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            raw = await resp.read()
            if resp.status != 200:
                raise RuntimeError(f"ComfyUI /upload/image HTTP {resp.status}: {raw.decode('utf-8', 'replace')[:300]}")
            parsed = json.loads(raw.decode("utf-8", "replace"))
            name = str(parsed.get("name") or safe_name)
            sub = str(parsed.get("subfolder") or "").strip("/")
            return f"{sub}/{name}" if sub else name

    async def comfy_free_memory(
        session: "aiohttp.ClientSession",
        *,
        unload_models: bool = False,
    ) -> bool:
        pre_ok = False
        pre_torch = 0
        pre_card: Optional[int] = None
        if unload_models:
            pre_ok, pre_stats = await check_comfy_status(session, timeout_sec=1.5)
            if pre_ok:
                pre_torch = _extract_comfy_torch_vram_bytes(pre_stats)
                pre_card = _extract_comfy_card_used_vram_bytes(pre_stats)
        try:
            async with session.post(
                f"{comfy_base}/free",
                json={"unload_models": bool(unload_models), "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status >= 400:
                    return False
        except Exception:  # noqa: BLE001
            return False

        if not unload_models:
            return True
        if not pre_ok:
            return False
        # /free only queues a flag. Do not count a 200 or a stable, still full card as freed.
        t_start = time.monotonic()
        deadline = t_start + 4.0
        prev_card = None
        while time.monotonic() < deadline:
            await asyncio.sleep(0.15)
            if not await comfy_queue_is_idle(session):
                break
            cur_ok, cur_stats = await check_comfy_status(session, timeout_sec=1.5)
            if not cur_ok:
                break
            cur_torch = _extract_comfy_torch_vram_bytes(cur_stats)
            cur_card = _extract_comfy_card_used_vram_bytes(cur_stats)
            torch_low = cur_torch < (512 << 20)
            card_drop = pre_card - cur_card if pre_card is not None and cur_card is not None else 0
            # On G4 the first GiB can disappear in 40 ms while another 60 GiB
            # are still draining. Wait for a plateau, not just the first drop.
            stable = prev_card is not None and cur_card is not None and abs(prev_card - cur_card) < (64 << 20)
            prev_card = cur_card
            if torch_low and ((stable and card_drop >= (1 << 30)) or (pre_card is None and pre_torch >= (512 << 20))):
                video_job_log("vram_released", card_drop_mib=card_drop >> 20, elapsed_s=round(time.monotonic()-t_start, 2))
                return True
        # A concurrent LLM allocation can hide a drop; check the ComfyUI process itself.
        resident = await asyncio.to_thread(_comfy_process_mib)
        if resident and resident < 2048:
            return True
        video_job_log("vram_release_unconfirmed", pre_card_mib=(pre_card or 0) >> 20)
        return False

    async def comfy_queue_is_idle(session: "aiohttp.ClientSession") -> bool:
        st, qdata = await probe_json(session, f"{comfy_base}/queue", timeout_sec=5.0)
        if st != 200 or not isinstance(qdata, dict):
            return False
        running = qdata.get("queue_running")
        pending = qdata.get("queue_pending")
        return (not running) and (not pending)

    async def comfy_free_if_idle(
        session: "aiohttp.ClientSession",
        *,
        unload_models: bool = True,
    ) -> bool:
        """Unload ComfyUI models only when ComfyUI's own /queue has no running or pending prompts."""
        if not await comfy_queue_is_idle(session):
            return False
        if not await comfy_free_memory(session, unload_models=unload_models):
            return False
        if unload_models:
            comfy_state["last_family"] = ""
        return True

    try:
        video_timeout_sec = int(os.environ.get("COMFYUI_VIDEO_TIMEOUT_SEC", "3600"))
        if not 1 <= video_timeout_sec <= 86400:
            raise ValueError
    except ValueError:
        video_timeout_sec = 3600
        print("[rag_gateway] invalid COMFYUI_VIDEO_TIMEOUT_SEC; using 3600s", file=sys.stderr, flush=True)
    try:
        video_queue_timeout_sec = int(os.environ.get("COMFYUI_VIDEO_QUEUE_TIMEOUT_SEC", "1800"))
        if not 1 <= video_queue_timeout_sec <= 86400:
            raise ValueError
    except ValueError:
        video_queue_timeout_sec = 1800
        print("[rag_gateway] invalid COMFYUI_VIDEO_QUEUE_TIMEOUT_SEC; using 1800s", file=sys.stderr, flush=True)
    try:
        video_progress_heartbeat_sec = float(os.environ.get("COMFYUI_VIDEO_HEARTBEAT_SEC", "15"))
        if not 1.0 <= video_progress_heartbeat_sec <= 300.0:
            raise ValueError
    except ValueError:
        video_progress_heartbeat_sec = 15.0
    try:
        video_lost_grace_sec = float(os.environ.get("COMFYUI_VIDEO_LOST_GRACE_SEC", "45"))
        if not 5.0 <= video_lost_grace_sec <= 600.0:
            raise ValueError
    except ValueError:
        video_lost_grace_sec = 45.0
    try:
        video_stall_timeout_sec = float(os.environ.get("COMFYUI_VIDEO_STALL_TIMEOUT_SEC", "300"))
        if not 0.0 <= video_stall_timeout_sec <= 3600.0:
            raise ValueError
    except ValueError:
        video_stall_timeout_sec = 300.0
    comfy_auto_restart = os.environ.get("COMFYUI_AUTO_RESTART", "1").strip().lower() not in ("0", "false", "no", "off")
    try:
        comfy_idle_unload_sec = max(0, int(os.environ.get("COMFYUI_IDLE_UNLOAD_SEC", "300")))
        image_timeout_sec = min(86400, max(1, int(os.environ.get("COMFYUI_IMAGE_TIMEOUT_SEC", "900"))))
    except ValueError:
        comfy_idle_unload_sec, image_timeout_sec = 300, 900
    reuse_h3 = os.environ.get("COMFYUI_REUSE_H3", "1").lower() not in ("0", "off", "no", "false")
    try:
        comfy_output_max_mb = max(0, int(os.environ.get("COMFYUI_OUTPUT_MAX_MB", "4096")))
    except ValueError:
        comfy_output_max_mb = 4096
    comfy_output_max_bytes = comfy_output_max_mb * 1024 * 1024
    try:
        comfy_output_min_age_sec = max(0.0, float(os.environ.get("COMFYUI_OUTPUT_MIN_AGE_SEC", "180")))
    except ValueError:
        comfy_output_min_age_sec = 180.0
    try:
        models_probe_timeout_sec = max(0.05, float(os.environ.get("RAG_GATEWAY_MODELS_PROBE_TIMEOUT_SEC", "1.2")))
    except ValueError:
        models_probe_timeout_sec = 1.2
    try:
        models_aux_timeout_sec = max(0.08, float(os.environ.get("RAG_GATEWAY_MODELS_AUX_TIMEOUT_SEC", "1.8")))
    except ValueError:
        models_aux_timeout_sec = 1.8
    comfy_restart_lock = asyncio.Lock()
    comfy_state: dict[str, Any] = {
        "last_family": "",
        "idle_task": None,
        "idle_gen": 0,
        "draining_prompts": set(),
        "last_restart_mono": 0.0,
        "last_output_prune_mono": 0.0,
    }
    activity_state: dict[str, Any] = {
        "last_business_activity_ts": time.time(),
        "business_requests": 0,
    }
    reaper_state = _ComfyIdleReaperState()

    async def _b64encode_bytes(data: bytes) -> str:
        """Encode large media buffers in a worker thread to avoid stalling the asyncio event loop."""
        if len(data) < 65536:
            return base64.b64encode(data).decode("ascii")
        return await asyncio.to_thread(lambda b: base64.b64encode(b).decode("ascii"), data)

    async def _maybe_prune_comfy_output(*, force: bool = False) -> None:
        if not comfy_enabled or comfy_output_max_bytes <= 0:
            return
        now_m = time.monotonic()
        last_m = float(comfy_state.get("last_output_prune_mono") or 0.0)
        if not force and last_m > 0.0 and (now_m - last_m) < 60.0:
            return
        comfy_state["last_output_prune_mono"] = now_m
        out_dir = _resolve_comfy_subdir("output", "COMFYUI_OUTPUT_DIR", "/content/work/ComfyUI/output")
        try:
            deleted, freed = await asyncio.to_thread(
                prune_comfy_output_dir,
                out_dir,
                max_bytes=comfy_output_max_bytes,
                min_age_sec=comfy_output_min_age_sec,
            )
            if deleted > 0:
                print(
                    f"[rag_gateway] LRU-pruned {deleted} ComfyUI output file(s) "
                    f"({freed / (1024**2):.1f} MiB freed, cap={comfy_output_max_mb} MiB)",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[rag_gateway] WARNING: output LRU prune failed: {exc}", file=sys.stderr, flush=True)

    def _cancel_idle_unload() -> None:
        comfy_state["idle_gen"] = int(comfy_state.get("idle_gen") or 0) + 1
        t = comfy_state.get("idle_task")
        if t is not None and not t.done():
            t.cancel()
        comfy_state["idle_task"] = None

    def _schedule_idle_unload(session: "aiohttp.ClientSession") -> None:
        if closing or comfy_idle_unload_sec <= 0:
            return
        _cancel_idle_unload()
        my_gen = int(comfy_state["idle_gen"])

        async def _delayed() -> None:
            try:
                await asyncio.sleep(comfy_idle_unload_sec)
                async with app["comfy_sem"]:
                    # Re-check generation after acquiring comfy_sem so a newly arrived job is never interrupted.
                    if int(comfy_state.get("idle_gen") or 0) != my_gen:
                        return
                    if await comfy_free_if_idle(session, unload_models=True):
                        _, post_stats = await check_comfy_status(session, timeout_sec=3.0)
                        reaper_state.mark_freed(
                            _extract_comfy_torch_vram_bytes(post_stats),
                            _extract_comfy_card_used_vram_bytes(post_stats),
                        )
                        print(
                            f"[rag_gateway] idle-unloaded ComfyUI models after {comfy_idle_unload_sec}s",
                            flush=True,
                        )
            except asyncio.CancelledError:
                return
            except Exception:  # noqa: BLE001
                return

        comfy_state["idle_task"] = asyncio.create_task(_delayed())

    async def _comfy_idle_reaper_loop(app_ref: "web.Application") -> None:
        """Periodic safety reaper: unloads idle ComfyUI VRAM (PyTorch + aimdo) even after direct Web UI runs."""
        # A gateway-only restart can inherit tens of GiB of idle aimdo allocations
        # even with an empty queue and almost zero torch_reserved. Don't learn that
        # as the idle baseline. Only look at our venv, never the LLM's allocations.
        resident = await asyncio.to_thread(_comfy_process_mib)
        if resident is not None and resident >= 2048:
            reaper_state.note_activity()
            video_job_log("warm_handover", resident_mib=resident)
        poll_interval = float(min(30, max(5, comfy_idle_unload_sec // 2)))
        while True:
            try:
                await asyncio.sleep(poll_interval)
                await _maybe_prune_comfy_output()
                sem: asyncio.Semaphore = app_ref["comfy_sem"]
                if sem.locked():
                    reaper_state.note_activity()
                    continue
                session_ref: aiohttp.ClientSession = app_ref["http_client"]
                async with sem:
                    queue_idle = await comfy_queue_is_idle(session_ref)
                    if not queue_idle:
                        reaper_state.note_activity()
                        continue
                    ok_stats, sys_stats = await check_comfy_status(session_ref, timeout_sec=3.0)
                    if not ok_stats:
                        continue
                    reserved_b = _extract_comfy_torch_vram_bytes(sys_stats)
                    card_used_b = _extract_comfy_card_used_vram_bytes(sys_stats)
                    if reaper_state.observe(
                        time.monotonic(),
                        queue_idle=True,
                        torch_reserved_bytes=reserved_b,
                        idle_unload_sec=comfy_idle_unload_sec,
                        card_used_bytes=card_used_b,
                    ):
                        if await comfy_free_if_idle(session_ref, unload_models=True):
                            _, post_stats = await check_comfy_status(session_ref, timeout_sec=3.0)
                            post_b = _extract_comfy_torch_vram_bytes(post_stats)
                            post_card_b = _extract_comfy_card_used_vram_bytes(post_stats)
                            reaper_state.mark_freed(post_b, post_card_b)
                            card_msg = (
                                f", card {card_used_b / (1024**2):.0f} -> {post_card_b / (1024**2):.0f} MiB"
                                if card_used_b is not None and post_card_b is not None
                                else ""
                            )
                            print(
                                f"[rag_gateway] idle-reaped ComfyUI VRAM "
                                f"(torch {reserved_b / (1024**2):.0f} -> {post_b / (1024**2):.0f} MiB"
                                f"{card_msg} after {comfy_idle_unload_sec}s idle)",
                                flush=True,
                            )
            except asyncio.CancelledError:
                return
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[rag_gateway] WARNING: _comfy_idle_reaper_loop iteration error (continuing): {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

    async def comfy_cancel_prompt(
        session: "aiohttp.ClientSession",
        prompt_id: str,
        *,
        reason: str = "timeout",
        wait_sec: float = 30.0,
    ) -> bool:
        """Delete a queued ComfyUI prompt and/or interrupt it if running, waiting briefly for drain."""
        if not prompt_id:
            return True
        draining: set[str] = comfy_state["draining_prompts"]
        # Always attempt pending deletion first to beat pending -> running races.
        try:
            async with session.post(
                f"{comfy_base}/queue",
                json={"delete": [prompt_id]},
                timeout=aiohttp.ClientTimeout(total=10),
            ):
                pass
        except Exception:  # noqa: BLE001
            pass

        deadline = time.monotonic() + max(0.0, float(wait_sec))
        last_interrupt_at = 0.0
        while True:
            st, qdata = await probe_json(session, f"{comfy_base}/queue", timeout_sec=5.0)
            if st != 200 or not isinstance(qdata, dict):
                draining.add(prompt_id)
                print(
                    f"[rag-gateway] comfy_cancel_prompt({prompt_id}) queue probe failed (reason={reason})",
                    flush=True,
                )
                return False
            in_running, in_pending, _ = _comfy_queue_prompt_state(qdata, prompt_id)
            if not in_running and not in_pending:
                draining.discard(prompt_id)
                print(
                    f"[rag-gateway] cancelled ComfyUI prompt {prompt_id} (reason={reason}, drained=true)",
                    flush=True,
                )
                return True
            if in_pending:
                try:
                    async with session.post(
                        f"{comfy_base}/queue",
                        json={"delete": [prompt_id]},
                        timeout=aiohttp.ClientTimeout(total=10),
                    ):
                        pass
                except Exception:  # noqa: BLE001
                    pass
            now_mono = time.monotonic()
            if in_running and (last_interrupt_at == 0.0 or (now_mono - last_interrupt_at) >= 5.0):
                last_interrupt_at = now_mono
                try:
                    async with session.post(
                        f"{comfy_base}/interrupt",
                        json={"prompt_id": prompt_id},
                        timeout=aiohttp.ClientTimeout(total=10),
                    ):
                        pass
                except Exception:  # noqa: BLE001
                    pass
            if now_mono >= deadline:
                draining.add(prompt_id)
                print(
                    f"[rag-gateway] interrupt sent for ComfyUI prompt {prompt_id} "
                    f"(reason={reason}), still draining after {int(wait_sec)}s",
                    flush=True,
                )
                return False
            await asyncio.sleep(0.5)

    async def comfy_soft_restart(
        session: "aiohttp.ClientSession",
        *,
        reason: str = "stalled",
        wait_ready_sec: float = 90.0,
    ) -> bool:
        """Soft-restart only the ComfyUI tmux service without touching Basalt, RAG, or tunnels."""
        if not comfy_auto_restart:
            return False
        runner = Path("/content/work/run_comfyui.sh")
        if not runner.is_file():
            return False
        async with comfy_restart_lock:
            import subprocess

            now_mono = time.monotonic()
            last_restart = float(comfy_state.get("last_restart_mono") or 0.0)
            if last_restart > 0.0 and (now_mono - last_restart) < 120.0:
                print(
                    f"[rag-gateway] comfy_soft_restart skipped (cooldown {int(120 - (now_mono - last_restart))}s, reason={reason})",
                    flush=True,
                )
                return False
            comfy_state["last_restart_mono"] = now_mono
            print(f"[rag-gateway] soft-restarting ComfyUI tmux session (reason={reason})", flush=True)
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    ["tmux", "kill-session", "-t", "comfyui"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            except Exception:  # noqa: BLE001
                pass

            def _comfy_main_pids() -> list[int]:
                pids: list[int] = []
                proc_root = Path("/proc")
                if proc_root.is_dir():
                    for ent in proc_root.glob("[0-9]*"):
                        try:
                            cmd_raw = (ent / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
                        except OSError:
                            continue
                        if "ComfyUI/main.py" in cmd_raw or ("main.py" in cmd_raw and "--reserve-vram" in cmd_raw):
                            pids.append(int(ent.name))
                    return pids
                res_pg = subprocess.run(
                    ["pgrep", "-f", "ComfyUI/main\\.py"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                return [int(tok) for tok in (res_pg.stdout or "").split() if tok.isdigit()]

            exit_t0 = time.monotonic()
            sent_term = False
            sent_kill = False
            while (time.monotonic() - exit_t0) < 8.0:
                alive_pids = await asyncio.to_thread(_comfy_main_pids)
                if not alive_pids:
                    break
                elapsed_exit = time.monotonic() - exit_t0
                if elapsed_exit >= 6.5 and not sent_kill:
                    sent_kill = True
                    await asyncio.to_thread(
                        subprocess.run,
                        ["pkill", "-KILL", "-f", "ComfyUI/main\\.py"],
                        capture_output=True,
                        timeout=5,
                        check=False,
                    )
                elif elapsed_exit >= 4.0 and not sent_term:
                    sent_term = True
                    await asyncio.to_thread(
                        subprocess.run,
                        ["pkill", "-TERM", "-f", "ComfyUI/main\\.py"],
                        capture_output=True,
                        timeout=5,
                        check=False,
                    )
                await asyncio.sleep(0.4)
            comfy_state["draining_prompts"].clear()
            comfy_state["last_family"] = ""
            try:
                res = await asyncio.to_thread(
                    subprocess.run,
                    ["tmux", "new-session", "-d", "-s", "comfyui", "bash", str(runner)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if res.returncode != 0:
                    print(
                        f"[rag-gateway] comfy_soft_restart tmux launch failed rc={res.returncode}: {res.stderr.strip()[:200]}",
                        flush=True,
                    )
                    return False
            except Exception as exc:  # noqa: BLE001
                print(f"[rag-gateway] comfy_soft_restart failed: {exc}", flush=True)
                return False
            ready_deadline = time.monotonic() + max(10.0, float(wait_ready_sec))
            while time.monotonic() < ready_deadline:
                ok_c, _ = await check_comfy_status(session, timeout_sec=3.0)
                if ok_c:
                    print(f"[rag-gateway] ComfyUI soft-restart recovered (reason={reason})", flush=True)
                    return True
                await asyncio.sleep(2.0)
            print(f"[rag-gateway] ComfyUI soft-restart timed out waiting for /system_stats ({int(wait_ready_sec)}s)", flush=True)
            return False

    async def comfy_drain_stale_prompts(
        session: "aiohttp.ClientSession",
        *,
        wait_sec: float = 30.0,
    ) -> None:
        draining: set[str] = comfy_state["draining_prompts"]
        if not draining:
            return
        still_busy: list[str] = []
        for stale_pid in list(draining):
            ok = await comfy_cancel_prompt(session, stale_pid, reason="pre_submit_drain", wait_sec=wait_sec)
            if not ok:
                still_busy.append(stale_pid)
        if still_busy:
            if await comfy_soft_restart(session, reason=f"stale_drain_{still_busy[0]}"):
                return
            raise RuntimeError(
                f"ComfyUI is still draining interrupted prompt(s) {', '.join(still_busy)}; "
                f"refusing to queue another workflow until the GPU is free"
            )

    async def comfy_submit_workflow(
        session: "aiohttp.ClientSession",
        workflow: dict[str, Any],
        *,
        family: str = "",
        client_id: Optional[str] = None,
    ) -> str:
        _cancel_idle_unload()
        await comfy_drain_stale_prompts(session, wait_sec=30.0)
        # H3 graphs share the exact CLIPLoader node. Leave eviction to ComfyUI's
        # normal memory manager when there is headroom; never force GPU residency.
        last_family = str(comfy_state.get("last_family") or "")
        if last_family and family:
            shared = reuse_h3 and family in catalog.H3_PACKS and last_family in catalog.H3_PACKS
            if shared:
                ok, stats = await check_comfy_status(session, timeout_sec=1.5)
                free = _gpu_free_bytes(stats) if ok else 0
                shared = free >= (5 << 30)
                video_job_log("cache_decision", previous=last_family, family=family,
                              free_mib=free >> 20, reuse=shared)
            if not shared and (last_family != family or family in catalog.H3_PACKS):
                await comfy_free_if_idle(session)
        if family:
            comfy_state["last_family"] = family

        cid = client_id or f"g4gw-{secrets.token_hex(6)}"
        async with session.post(
            f"{comfy_base}/prompt",
            json={"prompt": workflow, "client_id": cid},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            raw = await resp.read()
            try:
                pdata = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                pdata = {}
            if resp.status != 200:
                err_detail = pdata.get("node_errors") or pdata.get("error") or raw.decode("utf-8", "replace")[:400]
                raise ValueError(f"ComfyUI rejected workflow (HTTP {resp.status}): {err_detail}")
            if isinstance(pdata.get("node_errors"), dict) and pdata["node_errors"]:
                raise ValueError(f"ComfyUI node_errors: {json.dumps(pdata['node_errors'], ensure_ascii=False)[:500]}")
            prompt_id = str(pdata.get("prompt_id") or "").strip()
            if not prompt_id:
                raise RuntimeError(f"ComfyUI /prompt missing prompt_id: {pdata}")
            return prompt_id

    active_comfy_packs = _expand_comfy_packs(comfy_packs)

    def _resolve_comfy_subdir(subdir: str, env_var: str, default_path: str) -> Path:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            return Path(env_val)
        def_p = Path(default_path)
        if def_p.is_dir():
            return def_p
        im = load_instance_meta(instance_meta_file)
        c_im = im.get("comfyui") if isinstance(im.get("comfyui"), dict) else {}
        mdir = c_im.get("models_dir")
        if isinstance(mdir, str) and mdir.strip():
            return Path(mdir.strip()).parent / subdir
        return def_p

    def _start_ws_progress_watcher(
        session: "aiohttp.ClientSession",
        *,
        client_id: str,
        target_ref: dict[str, str],
        job_record: Optional[dict[str, Any]],
        stage: str = "",
        done_event: Optional["asyncio.Event"] = None,
        ws_connected_event: Optional["asyncio.Event"] = None,
    ) -> Optional["asyncio.Task[None]"]:
        """Best-effort ComfyUI /ws listener that records step progress and wakes `done_event` on completion."""
        if (job_record is None and done_event is None) or not client_id or not comfy_base:
            return None
        ws_base = comfy_base
        if ws_base.startswith("https://"):
            ws_base = "wss://" + ws_base[len("https://"):]
        elif ws_base.startswith("http://"):
            ws_base = "ws://" + ws_base[len("http://"):]
        ws_url = f"{ws_base}/ws?clientId={urllib.parse.quote(client_id)}"

        async def _watch() -> None:
            ws_state: dict[str, Any] = {}
            last_sig: Any = None
            last_node: str = ""
            node_started = time.monotonic()
            last_log_mono = 0.0
            backoff = 0.5
            while True:
                try:
                    async with session.ws_connect(ws_url, autoping=True, heartbeat=30.0, timeout=10.0) as ws:
                        backoff = 0.5
                        if ws_connected_event is not None:
                            ws_connected_event.set()
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            target_pid = target_ref.get("prompt_id", "")
                            prog = _parse_comfy_ws_event(
                                msg.data,
                                target_prompt_id=target_pid,
                                state=ws_state,
                            )
                            if ws_state.get("done") and done_event is not None:
                                done_event.set()
                            if job_record is None:
                                continue
                            cur_node = str(ws_state.get("active_node") or "")
                            active_pid = str(ws_state.get("active_prompt_id") or "")
                            if (
                                target_pid
                                and active_pid == target_pid
                                and cur_node
                                and cur_node != last_node
                            ):
                                now = time.monotonic()
                                if last_node:
                                    video_job_log("node_done", job_id=job_record.get("id", ""), stage=stage,
                                                  node=last_node, elapsed_s=round(now - node_started, 3))
                                node_started = now
                                last_node = cur_node
                                job_record["active_node"] = cur_node
                                job_record["last_activity_mono"] = time.monotonic()
                            if prog is not None:
                                job_record["progress"] = prog
                                job_record["last_activity_mono"] = time.monotonic()
                                sig = (prog.get("node"), prog.get("step"), prog.get("max_steps"))
                                now_mono = time.monotonic()
                                if sig != last_sig or (now_mono - last_log_mono) >= 5.0:
                                    last_sig = sig
                                    last_log_mono = now_mono
                                    video_job_log(
                                        "progress",
                                        job_id=str(job_record.get("id") or ""),
                                        stage=stage or "video",
                                        prompt_id=str(target_pid or job_record.get("prompt_id") or ""),
                                        node=prog.get("node"),
                                        step=prog.get("step"),
                                        max_steps=prog.get("max_steps"),
                                        pct=prog.get("percent"),
                                    )
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    if ws_connected_event is not None:
                        ws_connected_event.clear()
                if ws_state.get("done"):
                    return
                await asyncio.sleep(backoff)
                backoff = min(15.0, backoff * 2.0)

        return asyncio.create_task(_watch())

    async def comfy_wait_prompt(
        session: "aiohttp.ClientSession",
        prompt_id: str,
        *,
        timeout_sec: float = 900.0,
        job_record: Optional[dict[str, Any]] = None,
        stage: str = "",
        lost_grace_sec: Optional[float] = None,
        heartbeat_sec: Optional[float] = None,
        stall_timeout_sec: Optional[float] = None,
        done_event: Optional["asyncio.Event"] = None,
        ws_connected_event: Optional["asyncio.Event"] = None,
    ) -> list[dict[str, str]]:
        wait_start = time.monotonic()
        deadline = wait_start + timeout_sec
        history_entry: Optional[dict[str, Any]] = None
        job_id = str(job_record.get("id") or "") if isinstance(job_record, dict) else ""
        if isinstance(job_record, dict) and done_event is not None:
            job_record["_wake_event"] = done_event
        grace = float(video_lost_grace_sec if lost_grace_sec is None else lost_grace_sec)
        hb = float(video_progress_heartbeat_sec if heartbeat_sec is None else heartbeat_sec)
        eff_stall = float(
            (video_stall_timeout_sec if job_record is not None else 0.0)
            if stall_timeout_sec is None
            else stall_timeout_sec
        )
        unreachable_limit = max(90.0, grace * 2.0)

        def _vwait(event: str, **fields: Any) -> None:
            if job_record is not None:
                video_job_log(event, job_id=job_id, prompt_id=prompt_id, stage=stage or "workflow", **fields)

        _vwait("wait_start", timeout_s=int(timeout_sec), stall_timeout_s=int(eff_stall))
        next_heartbeat = wait_start + hb
        last_queue_probe = 0.0
        last_seen_mono: Optional[float] = None
        running_since_mono: Optional[float] = None
        ws_connected_since_mono: Optional[float] = None
        first_missing_mono: Optional[float] = None
        unreachable_since: Optional[float] = None
        in_running = False
        in_pending = False
        queue_running = 0
        queue_pending = 0
        last_history_ok = False
        last_queue_ok = False
        first_iter = True
        try:
            while True:
                now_mono = time.monotonic()
                if job_record is not None and job_record.get("cancel_requested"):
                    _vwait("cancel_detected", elapsed_s=round(now_mono - wait_start, 1))
                    raise asyncio.CancelledError
                if now_mono >= deadline:
                    break
                ws_alive = ws_connected_event is not None and ws_connected_event.is_set()
                base_wait = 0.5 if first_iter else (5.0 if ws_alive else 1.0)
                first_iter = False
                sleep_dur = min(base_wait, max(0.05, deadline - now_mono))
                if done_event is not None:
                    try:
                        await asyncio.wait_for(done_event.wait(), timeout=sleep_dur)
                        done_event.clear()
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(sleep_dur)
                now_mono = time.monotonic()
                if job_record is not None and job_record.get("cancel_requested"):
                    _vwait("cancel_detected", elapsed_s=round(now_mono - wait_start, 1))
                    raise asyncio.CancelledError
                st, hdata = await probe_json(session, f"{comfy_base}/history/{prompt_id}", timeout_sec=10.0)
                last_history_ok = st == 200
                if st == 200 and isinstance(hdata, dict) and prompt_id in hdata:
                    entry = hdata[prompt_id]
                    if isinstance(entry, dict):
                        status_obj = entry.get("status") if isinstance(entry.get("status"), dict) else {}
                        status_str = str(status_obj.get("status_str") or "").lower()
                        if status_str == "error":
                            msgs = status_obj.get("messages") or []
                            err_text = f"ComfyUI execution error: {json.dumps(msgs, ensure_ascii=False)[:500]}"
                            _vwait("execution_error", elapsed_s=round(now_mono - wait_start, 1), error=err_text)
                            raise RuntimeError(err_text)
                        outs = comfy_workflows.extract_history_outputs(entry)
                        if outs or bool(status_obj.get("completed")):
                            history_entry = entry
                            _vwait("history_ready", elapsed_s=round(now_mono - wait_start, 1), outputs=len(outs))
                            break
                q_interval = 5.0 if (ws_connected_event is not None and ws_connected_event.is_set()) else 2.0
                if now_mono - last_queue_probe >= q_interval or last_queue_probe == 0.0:
                    last_queue_probe = now_mono
                    st_q, qdata = await probe_json(session, f"{comfy_base}/queue", timeout_sec=5.0)
                    last_queue_ok = st_q == 200 and isinstance(qdata, dict)
                    if last_queue_ok and isinstance(qdata, dict):
                        in_running, in_pending, _ = _comfy_queue_prompt_state(qdata, prompt_id)
                        running_items = qdata.get("queue_running") or []
                        pending_items = qdata.get("queue_pending") or []
                        queue_running = len(running_items) if isinstance(running_items, list) else 0
                        queue_pending = len(pending_items) if isinstance(pending_items, list) else 0
                        if in_running and running_since_mono is None:
                            running_since_mono = now_mono
                        if in_running or in_pending:
                            if last_seen_mono is None:
                                _vwait("seen_in_queue", running=in_running, pending=in_pending, queue_running=queue_running, queue_pending=queue_pending)
                            last_seen_mono = now_mono
                            first_missing_mono = None
                        elif last_seen_mono is not None or first_missing_mono is None:
                            if first_missing_mono is None:
                                first_missing_mono = now_mono
                if last_history_ok or last_queue_ok:
                    unreachable_since = None
                else:
                    if unreachable_since is None:
                        unreachable_since = now_mono
                    elif (now_mono - unreachable_since) >= unreachable_limit:
                        err_msg = (
                            f"ComfyUI unreachable for {int(now_mono - unreachable_since)}s while waiting for prompt {prompt_id}"
                        )
                        _vwait("comfy_unreachable", elapsed_s=round(now_mono - wait_start, 1), error=err_msg)
                        await comfy_soft_restart(session, reason=f"unreachable_{prompt_id}")
                        raise RuntimeError(err_msg)
                if first_missing_mono is not None and (now_mono - first_missing_mono) >= grace:
                    err_msg = (
                        f"ComfyUI prompt {prompt_id} disappeared from queue and history after "
                        f"{int(grace)}s (ComfyUI may have restarted, crashed, or evicted it)"
                    )
                    _vwait("lost_prompt", grace_s=int(grace), elapsed_s=round(now_mono - wait_start, 1), error=err_msg)
                    raise RuntimeError(err_msg)
                ws_connected_now = ws_connected_event is not None and ws_connected_event.is_set()
                if not ws_connected_now:
                    ws_connected_since_mono = None
                elif ws_connected_since_mono is None:
                    ws_connected_since_mono = now_mono
                if eff_stall > 0 and in_running and running_since_mono is not None and ws_connected_now:
                    last_act = float(job_record.get("last_activity_mono") or 0.0) if isinstance(job_record, dict) else 0.0
                    effective_anchor = max(running_since_mono, ws_connected_since_mono or running_since_mono)
                    stalled, idle_s = _check_comfy_stall(now_mono, effective_anchor, last_act or None, eff_stall)
                    if stalled:
                        active_node = str(job_record.get("active_node") or "") if isinstance(job_record, dict) else ""
                        _vwait(
                            "stall_timeout",
                            elapsed_s=round(now_mono - wait_start, 1),
                            stall_s=round(idle_s, 1),
                            node=active_node or "unknown",
                        )
                        drained = await comfy_cancel_prompt(session, prompt_id, reason=f"stall_{int(eff_stall)}s", wait_sec=30.0)
                        if not drained:
                            await comfy_soft_restart(session, reason=f"stall_undrained_{prompt_id}")
                        raise TimeoutError(
                            f"ComfyUI prompt {prompt_id} stalled with no progress for {int(idle_s)}s "
                            f"(node={active_node or 'unknown'})"
                        )
                if now_mono >= next_heartbeat:
                    next_heartbeat = now_mono + hb
                    if job_record is None:
                        if (now_mono - wait_start) >= 30.0:
                            print(
                                f"[rag-gateway] waiting prompt {prompt_id} elapsed={int(now_mono - wait_start)}s "
                                f"running={in_running} pending={in_pending}",
                                flush=True,
                            )
                    else:
                        fields: dict[str, Any] = {
                            "phase": job_record.get("phase"),
                            "elapsed_s": round(now_mono - wait_start, 1),
                            "in_queue": bool(in_running or in_pending),
                            "queue_running": queue_running,
                            "queue_pending": queue_pending,
                            "queue_ok": last_queue_ok,
                        }
                        prog = job_record.get("progress") if isinstance(job_record.get("progress"), dict) else {}
                        if prog:
                            fields["progress"] = f"{prog.get('step')}/{prog.get('max_steps')}"
                            fields["node"] = prog.get("node")
                            upd = prog.get("updated_at")
                            if isinstance(upd, (int, float)):
                                fields["progress_age_s"] = round(max(0.0, time.time() - float(upd)), 1)
                        if first_missing_mono is not None:
                            fields["missing_s"] = round(now_mono - first_missing_mono, 1)
                        _vwait("heartbeat", **fields)
        except asyncio.CancelledError:
            if closing and journal and job_record and not job_record.get("cancel_requested") and stage != "keyframe":
                raise
            _vwait("wait_cancelled", elapsed_s=round(time.monotonic() - wait_start, 1))
            drained = await asyncio.shield(comfy_cancel_prompt(session, prompt_id, reason="cancelled", wait_sec=30.0))
            if not drained:
                await asyncio.shield(comfy_soft_restart(session, reason=f"cancel_undrained_{prompt_id}"))
            raise
        finally:
            if isinstance(job_record, dict) and job_record.get("_wake_event") is done_event:
                job_record.pop("_wake_event", None)
        if history_entry is None:
            _vwait("timeout", elapsed_s=round(time.monotonic() - wait_start, 1), timeout_s=int(timeout_sec))
            drained = await comfy_cancel_prompt(session, prompt_id, reason=f"timeout_{int(timeout_sec)}s", wait_sec=30.0)
            if not drained:
                await comfy_soft_restart(session, reason=f"timeout_undrained_{prompt_id}")
            raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {int(timeout_sec)}s")
        outputs = comfy_workflows.extract_history_outputs(history_entry)
        if not outputs:
            _vwait("no_outputs")
            raise RuntimeError(f"ComfyUI prompt {prompt_id} completed without output files")
        return outputs

    async def comfy_execute_workflow(
        session: "aiohttp.ClientSession",
        workflow: dict[str, Any],
        *,
        family: str = "",
        timeout_sec: float = 300.0,
        free_vram: bool = False,
        job_record: Optional[dict[str, Any]] = None,
        stage: str = "",
    ) -> list[dict[str, str]]:
        is_video_family = family in _COMFY_VIDEO_FAMILIES
        ws_task: Optional[asyncio.Task[None]] = None
        succeeded = False
        async with video_sem_slot(job_record, stage or family):
            reaper_state.note_activity()
            if job_record is not None and job_record.get("cancel_requested"):
                raise asyncio.CancelledError
            try:
                if job_record is not None:
                    job_record["status"] = "running"
                    job_record["phase"] = "generating_video" if is_video_family else "generating_image"
                    if not job_record.get("started_at"):
                        job_record["started_at"] = time.time()
                    job_record["progress"] = None
                    job_record["active_node"] = ""
                    job_record["last_activity_mono"] = time.monotonic()
                    video_job_log(
                        "phase_start",
                        job_id=str(job_record.get("id") or ""),
                        stage=stage or family or "workflow",
                        family=family,
                    )
                cid = f"g4gw-{secrets.token_hex(6)}"
                target_ref: dict[str, str] = {"prompt_id": ""}
                done_event = asyncio.Event()
                ws_connected_event = asyncio.Event()
                ws_task = _start_ws_progress_watcher(
                    session,
                    client_id=cid,
                    target_ref=target_ref,
                    job_record=job_record,
                    stage=stage or family or "workflow",
                    done_event=done_event,
                    ws_connected_event=ws_connected_event,
                )
                prompt_id = await comfy_submit_workflow(session, workflow, family=family, client_id=cid)
                target_ref["prompt_id"] = prompt_id
                if job_record is not None:
                    job_record["prompt_id"] = prompt_id
                    checkpoint()
                    video_job_log(
                        "prompt_submitted",
                        job_id=str(job_record.get("id") or ""),
                        stage=stage or family or "workflow",
                        prompt_id=prompt_id,
                        family=family,
                    )
                outputs = await comfy_wait_prompt(
                    session,
                    prompt_id,
                    timeout_sec=timeout_sec,
                    job_record=job_record,
                    stage=stage or family,
                    stall_timeout_sec=None if is_video_family else 0,
                    done_event=done_event,
                    ws_connected_event=ws_connected_event,
                )
                succeeded = True
            finally:
                if ws_task is not None:
                    ws_task.cancel()
                    await asyncio.gather(ws_task, return_exceptions=True)
                    ws_task = None
                release = free_vram or not succeeded or (is_video_family and family in catalog.H3_PACKS and not reuse_h3)
                if not release and family in catalog.H3_PACKS:
                    ok, stats = await check_comfy_status(session, timeout_sec=1.5)
                    release = not ok or _gpu_free_bytes(stats) < (5 << 30)
                freed = not closing and release and await asyncio.shield(comfy_free_if_idle(session))
                if job_record is not None:
                    job_record["freed"] = freed
                if not freed:
                    _schedule_idle_unload(session)
                await asyncio.shield(_maybe_prune_comfy_output())
            return outputs

    @contextlib.asynccontextmanager
    async def video_sem_slot(job_record: Optional[dict[str, Any]], stage: str):
        sem: asyncio.Semaphore = app["comfy_sem"]
        job_id = str(job_record.get("id") or "") if isinstance(job_record, dict) else ""
        t0 = time.monotonic()
        if job_record is not None:
            job_record["phase"] = "queued"
            job_record["status"] = "queued"
            video_job_log(
                "queued",
                job_id=job_id,
                stage=stage,
                sem_locked=bool(sem.locked()),
                queue_timeout_s=int(video_queue_timeout_sec),
            )
        acquired = False
        try:
            try:
                await asyncio.wait_for(sem.acquire(), timeout=video_queue_timeout_sec)
            except asyncio.TimeoutError as exc:
                msg = f"timed out waiting {int(video_queue_timeout_sec)}s for media GPU queue slot"
                if job_record is not None:
                    video_job_log(
                        "queue_timeout",
                        job_id=job_id,
                        stage=stage,
                        wait_s=round(time.monotonic() - t0, 1),
                        error=msg,
                    )
                raise TimeoutError(msg) from exc
            acquired = True
            if job_record is not None:
                job_record["queue_sec"] = round(time.monotonic() - t0, 3)
                video_job_log("slot_acquired", job_id=job_id, stage=stage, wait_s=job_record["queue_sec"])
            yield
        finally:
            if acquired:
                activity_state["last_business_activity_ts"] = time.time()
                sem.release()

    def _cleanup_temp_comfy_input(filename: Optional[str]) -> None:
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            return
        if not (filename.startswith("_tmp_t2v_") or filename.startswith("api_")):
            return
        try:
            in_dir = _resolve_comfy_subdir("input", "COMFYUI_INPUT_DIR", "/content/work/ComfyUI/input")
            p = in_dir / filename
            if p.is_file():
                p.unlink()
        except OSError:
            pass

    def _cleanup_temp_comfy_output(desc: Optional[dict[str, str]]) -> None:
        if not isinstance(desc, dict):
            return
        if str(desc.get("type") or "output") != "output":
            return
        fname = str(desc.get("filename") or "")
        sub = str(desc.get("subfolder") or "").strip("/")
        if not fname or "/" in fname or "\\" in fname or ".." in fname or ".." in sub or "\\" in sub:
            return
        if not (fname.startswith("api_") and "_t2i" in fname):
            return
        try:
            out_dir = _resolve_comfy_subdir("output", "COMFYUI_OUTPUT_DIR", "/content/work/ComfyUI/output")
            p = (out_dir / sub / fname) if sub else (out_dir / fname)
            if p.is_file():
                p.unlink()
        except OSError:
            pass

    async def handle_loras_list(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        try:
            async with session.get(
                f"{comfy_base}/models/loras",
                timeout=aiohttp.ClientTimeout(total=10.0),
            ) as resp:
                raw = await resp.read()
                data = json.loads(raw.decode("utf-8", "replace")) if resp.status == 200 else None
        except Exception:  # noqa: BLE001
            data = None
        if not isinstance(data, list):
            log_access(request.method, request.path, "loras_list", 502, t0)
            return web.json_response({"error": {"message": "ComfyUI /models/loras unavailable"}}, status=502)
        loras = sorted(str(x) for x in data if isinstance(x, str) and x.lower().endswith(".safetensors"))
        log_access(request.method, request.path, "loras_list", 200, t0)
        return web.json_response({"object": "list", "data": loras}, status=200)

    async def comfy_fetch_output_bytes(
        session: "aiohttp.ClientSession",
        desc: dict[str, str],
    ) -> bytes:
        qs = urllib.parse.urlencode(
            {
                "filename": desc["filename"],
                "subfolder": desc.get("subfolder", ""),
                "type": desc.get("type", "output"),
            }
        )
        async with session.get(
            f"{comfy_base}/view?{qs}",
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            raw = await resp.read()
            if resp.status != 200:
                raise RuntimeError(f"ComfyUI /view HTTP {resp.status}")
            return raw

    def _output_view_url(request: "web.Request", desc: dict[str, str], index: int = 0) -> str:
        # /view follows the site's UI tunnel, not necessarily the issuing replica.
        jid = request.get("media_job_id", "")
        if "." in jid:
            media = "images" if jid.startswith("img_") else "videos"
            return f"/v1/{media}/generations/{jid}?response_format=content&index={index}"
        gw_inst = (
            request.headers.get("X-G4-Gateway-Instance", "").strip()
            or request.headers.get("X-G4-Media-Instance", "").strip()
        )
        base = public_base_url(request)
        if gw_inst and _GATEWAY_INSTANCE_RE.fullmatch(gw_inst):
            qs = urllib.parse.urlencode(
                {
                    "instance": gw_inst,
                    "filename": desc["filename"],
                    "subfolder": desc.get("subfolder", ""),
                    "type": desc.get("type", "output"),
                }
            )
            return f"{base}/v1/media/view?{qs}" if base else f"/v1/media/view?{qs}"
        qs = urllib.parse.urlencode(
            {
                "filename": desc["filename"],
                "subfolder": desc.get("subfolder", ""),
                "type": desc.get("type", "output"),
            }
        )
        return f"{base}/view?{qs}" if base else f"/view?{qs}"

    async def _read_media_request(request: "web.Request") -> tuple[dict[str, Any], dict[str, tuple[bytes, str]]]:
        """Accept either application/json or multipart/form-data (standard OpenAI SDK image/video upload)."""
        ctype = (request.content_type or "").lower()
        fields: dict[str, Any] = {}
        files: dict[str, tuple[bytes, str]] = {}
        if ctype.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                name = part.name or ""
                if not name:
                    continue
                if part.filename:
                    data = await part.read(decode=False)
                    base_name = name[:-2] if name.endswith("[]") else name
                    if base_name == "image" and "image" in files:
                        base_name = "reference_images"
                    if base_name in ("reference_images", "reference_videos", "reference_audios"):
                        base_name = f"{base_name}:{len(files)}"
                    files[base_name] = (data, part.filename)
                else:
                    text = await part.text()
                    fields[name] = text
        else:
            try:
                body = await request.json()
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"invalid JSON body: {exc}") from exc
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
            fields = body
        return fields, files

    def _opt_bool(fields: dict[str, Any], key: str, default: bool = False) -> bool:
        v = fields.get(key)
        if isinstance(v, bool):
            return v
        if v is None or v == "":
            return default
        return str(v).strip().lower() not in ("0", "false", "no", "off")

    def _parse_loras_field(fields: dict[str, Any]) -> list[dict[str, Any]]:
        raw = fields.get("loras")
        if isinstance(raw, str) and raw.strip().startswith("["):
            try:
                raw = json.loads(raw)
            except ValueError:
                pass
        return comfy_workflows.normalize_loras(raw)

    async def _resolve_local_compile_model(session: "aiohttp.ClientSession") -> str:
        now = time.monotonic()
        cached_id = str(prompt_compile_model_cache.get("id") or "")
        if cached_id and (now - float(prompt_compile_model_cache.get("ts") or 0.0)) < 60.0:
            return cached_id
        im = load_instance_meta(instance_meta_file)
        b_meta = im.get("basalt") if isinstance(im, dict) and isinstance(im.get("basalt"), dict) else {}
        alias = str(b_meta.get("alias") or "").strip()
        if alias and alias.lower() != "auto":
            prompt_compile_model_cache.update(id=alias, ts=now)
            return alias
        hdrs = {"Authorization": f"Bearer {expected_key}"} if expected_key else {}
        st, body = await probe_json(session, f"{basalt_base}/v1/models", headers=hdrs, timeout_sec=2.0)
        if st == 200 and isinstance(body, dict) and isinstance(body.get("data"), list):
            for row in body["data"]:
                if isinstance(row, dict):
                    mid = str(row.get("id") or "").strip()
                    if mid and mid.lower() != "auto":
                        prompt_compile_model_cache.update(id=mid, ts=now)
                        return mid
        return cached_id or "auto"

    async def compile_prompt_for_family(
        session: "aiohttp.ClientSession",
        family: str,
        text: str,
        *,
        is_negative: bool = False,
        raw_prompt: bool = False,
        lora_preset: str = "",
    ) -> tuple[str, bool]:
        """Auto-compile CJK prompts into model-native English via co-resident loopback Basalt LLM (fail-open)."""
        if not auto_translate_enabled or not basalt_base:
            return text, False
        if not _needs_prompt_compile(family, text, raw_prompt=raw_prompt, lora_preset=lora_preset):
            return text, False
        cache_key = (family, bool(is_negative), lora_preset, text.strip())
        now = time.monotonic()
        hit = prompt_compile_cache.get(cache_key)
        if hit is not None and (now - hit[0]) < 600.0:
            return hit[1], True
        try:
            model_name = await _resolve_local_compile_model(session)
            hdrs = {"Content-Type": "application/json"}
            if expected_key:
                hdrs["Authorization"] = f"Bearer {expected_key}"
            payload = {
                "model": model_name,
                "messages": _build_prompt_compile_messages(
                    family, text, is_negative=is_negative, lora_preset=lora_preset
                ),
                "temperature": 0.2,
                "max_tokens": 512,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            async with session.post(
                f"{basalt_base}/v1/chat/completions",
                headers=hdrs,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=prompt_compile_timeout_sec),
            ) as resp:
                raw_body = await resp.read()
                if resp.status != 200:
                    print(
                        f"[rag-gateway] prompt_compile fallback family={family} neg={is_negative} http={resp.status}",
                        flush=True,
                    )
                    return text, False
                parsed = json.loads(raw_body.decode("utf-8", "replace"))
            choices = parsed.get("choices") if isinstance(parsed, dict) else None
            msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
            content = str(msg.get("content") or "") if isinstance(msg, dict) else ""
            compiled = _clean_compiled_prompt(content)
            if not compiled:
                print(
                    f"[rag-gateway] prompt_compile fallback family={family} neg={is_negative} reason=empty_or_untranslated",
                    flush=True,
                )
                return text, False
            if len(prompt_compile_cache) >= 128:
                oldest_key = min(prompt_compile_cache.items(), key=lambda kv: kv[1][0])[0]
                prompt_compile_cache.pop(oldest_key, None)
            prompt_compile_cache[cache_key] = (now, compiled)
            return compiled, True
        except Exception as exc:  # noqa: BLE001
            print(
                f"[rag-gateway] prompt_compile fallback family={family} neg={is_negative} err={type(exc).__name__}",
                flush=True,
            )
            return text, False

    def _references(fields: dict, files: dict, family: str, primary: bool) -> dict[str, list[tuple[bytes, str]]]:
        # No client-provided Comfy paths: only upload bytes to generated api_* names.
        refs = {"images": [], "videos": [], "audios": []}
        for kind, suffix in (("images", "png"), ("videos", "mp4"), ("audios", "wav")):
            key = "reference_" + kind
            values = fields.get(key + "_b64", [])
            if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
                raise ValueError(f"{key}_b64 must be a list of base64 strings")
            refs[kind].extend((_decode_b64_payload(x), f"ref.{suffix}") for x in values)
            refs[kind].extend(v for k, v in files.items() if k.split(":")[0] == key)
        last = files.get("last_image")
        if fields.get("last_image_b64"):
            last = (_decode_b64_payload(fields["last_image_b64"]), "last.png")
        if last:
            if family != "h3_video" or not primary or any(refs.values()):
                raise ValueError("last_image requires a first image and minimax-h3 (FL2VA)")
            refs["images"].append(last)
        elif family == "h3_video" and any(refs.values()):
            raise ValueError("FL2VA uses image_b64 and last_image_b64, not mixed references")
        if family == "h3_ref":
            counts = (len(refs["images"]) + int(primary), len(refs["videos"]), len(refs["audios"]))
            if not 1 <= sum(counts) <= 12 or any(n > lim for n, lim in zip(counts, (9, 3, 3), strict=True)):
                raise ValueError("Ref2VA needs 1..12 inputs (up to 9 images, 3 video and 3 audio clips)")
        elif family == "h3_image":
            if len(refs["images"]) > 15 or refs["videos"] or refs["audios"]:
                raise ValueError("H3 Image supports one source and up to 15 other images")
        elif any(refs.values()) and not last:
            raise ValueError("Additional references require an H3 reference model")
        if any(not data for items in refs.values() for data, _ in items):
            raise ValueError("Empty media reference")
        return refs

    def _check_reference_clips(refs: dict) -> None:
        import subprocess
        import tempfile
        for kind, selector in (("videos", "v:0"), ("audios", "a:0")):
            total = 0.0
            for data, _ in refs[kind]:
                with tempfile.NamedTemporaryFile() as tmp:
                    tmp.write(data)
                    tmp.flush()
                    try:
                        probe = subprocess.run([
                            "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist",
                            "mov,matroska,webm,wav,mp3,flac,ogg,aac", "-select_streams", selector,
                            "-show_entries", "format=duration:stream=width,height,avg_frame_rate", "-of", "json", tmp.name,
                        ], capture_output=True, timeout=10, check=True)
                        info = json.loads(probe.stdout)
                        duration = float(info["format"]["duration"])
                        stream = info["streams"][0]
                        if kind == "videos":
                            num, den = map(int, stream["avg_frame_rate"].split("/"))
                            if not 23.9 <= num / den <= 24.1 or stream["width"] * stream["height"] > 1920*1080:
                                raise ValueError("Video references need 24 fps, up to 1080p")
                    except (subprocess.SubprocessError, KeyError, IndexError, ZeroDivisionError) as exc:
                        raise ValueError(f"Invalid {kind} reference; supply a local media clip") from exc
                total += duration
                if not 2 <= duration <= 15 or total > 15:
                    raise ValueError(f"Reference {kind}: each clip 2..15s, combined duration at most 15s")

    async def _upload_refs(session, refs, cleanup):
        result = {}
        for kind, items in refs.items():
            result[kind] = []
            for data, filename in items:
                name = await comfy_upload_image(session, data, filename)
                cleanup.append(name)
                result[kind].append(name)
        return result

    def _check_h3_options(fields, neg, loras):
        if (neg or loras or _opt_bool(fields, "fast") or _opt_float(fields, "cfg", 1.0) != 1.0
                or _opt_int(fields, "n", 1) != 1 or fields.get("video_vae")):
            raise ValueError("H3 uses CFG 1, n=1; no negative prompt, LoRAs, fast mode or VAE override")

    async def execute_image(
        request, session, fields, files, wf, family, model, seed, meta, free_vram, inputs=(), *,
        extra_async_fields: Optional[dict[str, Any]] = None,
    ):
        # Ignore random upload names and generated seeds. Never store request bodies.
        def fingerprint():
            opts = {k: v for k, v in fields.items() if k not in ("async", "force", "response_format", "free_vram")}
            digests = {k: hashlib.sha256(data).hexdigest() for k, (data, _) in files.items()}
            return hashlib.sha256(json.dumps([request.path, model, opts, digests], sort_keys=True).encode()).hexdigest()

        fp = await asyncio.to_thread(fingerprint)
        jobs = app["video_jobs"]
        dup = _find_active_duplicate_video_job(jobs, fp)
        if dup and not _opt_bool(fields, "force"):
            return web.json_response({**_serialize_video_job_summary(*dup),
                                      "error": {"code": "duplicate_image_job", "message": "Image job already active"}}, status=409)
        jid = _new_media_id(request, "img")
        rec = dict(id=jid, kind="image", status="queued", phase="queued", model=model, seed=seed,
                   created=int(time.time()), meta=meta, fingerprint=fp, free_vram=free_vram,
                   response_format=str(fields.get("response_format") or "b64_json"))
        register_job(rec)
        if _opt_bool(fields, "async"):
            track_media_task(rec, asyncio.create_task(run_direct(rec, session, wf, family)), inputs)
            async_body = _serialize_video_job_summary(jid, rec)
            if extra_async_fields:
                async_body.update(extra_async_fields)
            return web.json_response(
                async_body,
                status=202,
                headers={
                    "X-G4-Served-Model": model,
                    "X-G4-Media-Count": str(max(1, _opt_int(fields, "n", 1) or 1)),
                },
            )
        request["media_job_id"] = jid
        return await run_direct(rec, session, wf, family)

    async def handle_images_gen(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        uploaded_img: Optional[str] = None
        extra_inputs: list[str] = []
        try:
            fields, files = await _read_media_request(request)
            prompt = str(fields.get("prompt") or "").strip()
            if not prompt:
                return web.json_response({"error": {"message": "prompt is required"}}, status=400)
            family, model_id = resolve_image_backend(str(fields.get("model") or "auto"), active_comfy_packs)
            validate_requested_comfy_pack(family, model_id, active_comfy_packs, media_kind="image")
            if "mask" in files or fields.get("mask_b64"):
                raise ValueError("mask inputs require POST /v1/images/edits")
            img_bytes: Optional[bytes] = None
            img_fname = "input.png"
            if "image" in files:
                img_bytes, img_fname = files["image"]
            elif fields.get("image_b64"):
                img_bytes = _decode_b64_payload(str(fields["image_b64"]))
            elif fields.get("image") and isinstance(fields.get("image"), str):
                img_bytes = _decode_b64_payload(str(fields["image"]))
            refs = _references(fields, files, family, bool(img_bytes))
            if (img_bytes or any(refs.values())) and family != "h3_image":
                raise ValueError("image/reference inputs require POST /v1/images/edits")
            if family == "h3_image" and len(refs["images"]) + int(bool(img_bytes)) > 16:
                raise ValueError("H3 Image supports at most 16 reference images")
            if family == "h3_image":
                default_size, step_align, size_min, size_max = (2048, 2048), 32, 512, 6144
            elif family == "anima":
                default_size, step_align, size_min, size_max = (896, 1152), 16, 512, 1536
            elif family in ("illustrious", "noobai"):
                default_size, step_align, size_min, size_max = (832, 1216), 8, 512, 1536
            else:
                default_size, step_align, size_min, size_max = (1024, 1024), 32, 256, 2048
            w, h = comfy_workflows.parse_size(
                fields.get("size"),
                width=_opt_int(fields, "width"),
                height=_opt_int(fields, "height"),
                default=default_size,
                step=step_align,
                minimum=size_min,
                maximum=size_max,
                preset_profile="h3_image" if family == "h3_image" else "image",
                strict_bounds=True,
            )
            n = _opt_int(fields, "n", 1) or 1
            seed = _opt_int(fields, "seed")
            neg = str(fields.get("negative_prompt") or "")
            loras = _parse_loras_field(fields)
            raw_prompt = _opt_bool(fields, "raw_prompt", False) or (not _opt_bool(fields, "auto_translate", True))
            resp_fmt = str(fields.get("response_format") or "b64_json").strip().lower()
            free_vram = _opt_bool(fields, "free_vram", False)

            orig_prompt = prompt
            prompt, prompt_compiled = await compile_prompt_for_family(
                session, family, prompt, raw_prompt=raw_prompt
            )
            if neg:
                neg, _ = await compile_prompt_for_family(
                    session, family, neg, is_negative=True, raw_prompt=raw_prompt
                )

            if family == "h3_image":
                _check_h3_options(fields, neg, loras)
                h3_imgs: list[str] = []
                if img_bytes:
                    uploaded_img = await comfy_upload_image(session, img_bytes, img_fname)
                    h3_imgs.append(uploaded_img)
                if refs["images"]:
                    names = await _upload_refs(session, refs, extra_inputs)
                    h3_imgs.extend(names["images"])
                wf, used_seed = comfy_workflows.build_h3_image_workflow(
                    prompt, width=w, height=h, images=h3_imgs, seed=seed, steps=_opt_int(fields, "steps", 6))
            elif family == "anima":
                steps = _opt_int(fields, "steps", 30) or 30
                cfg_val = _opt_float(fields, "cfg", 4.5)
                wf, used_seed = comfy_workflows.build_anima_t2i_workflow(
                    prompt, width=w, height=h, batch_size=n, steps=steps, cfg=cfg_val,
                    seed=seed, negative_prompt=neg, loras=loras,
                )
            elif family == "illustrious":
                steps = _opt_int(fields, "steps", 28) or 28
                cfg_val = _opt_float(fields, "cfg", 5.5)
                wf, used_seed = comfy_workflows.build_illustrious_t2i_workflow(
                    prompt, width=w, height=h, batch_size=n, steps=steps, cfg=cfg_val,
                    seed=seed, negative_prompt=neg, loras=loras,
                )
            elif family == "noobai":
                steps = _opt_int(fields, "steps", 30) or 30
                cfg_val = _opt_float(fields, "cfg", 4.5)
                wf, used_seed = comfy_workflows.build_noobai_t2i_workflow(
                    prompt, width=w, height=h, batch_size=n, steps=steps, cfg=cfg_val,
                    seed=seed, negative_prompt=neg, loras=loras,
                )
            else:
                is_unc = family == "qwen_image_unc"
                def_steps = 4 if is_unc else 8
                steps = _opt_int(fields, "steps", def_steps) or def_steps
                cfg_val = _opt_float(fields, "cfg", 1.0)
                wf, used_seed = comfy_workflows.build_qwen_image_t2i_workflow(
                    prompt, width=w, height=h, batch_size=n, steps=steps, cfg=cfg_val,
                    seed=seed, negative_prompt=neg, loras=loras, uncensored=is_unc,
                )

            extra_compile = {"prompt_compiled": True, "revised_prompt": prompt} if prompt_compiled else None
            outputs = await execute_image(request, session, fields, files, wf, family, model_id,
                                          used_seed, {"width": w, "height": h}, free_vram,
                                          (uploaded_img, *extra_inputs), extra_async_fields=extra_compile)
            if isinstance(outputs, web.StreamResponse):
                if outputs.status == 202:
                    uploaded_img = None
                    extra_inputs.clear()
                return outputs
            data_items: list[dict[str, Any]] = []
            for desc in outputs:
                item: dict[str, Any] = {
                    "revised_prompt": prompt,
                    "seed": used_seed,
                    "filename": desc["filename"],
                    "url": _output_view_url(request, desc, len(data_items)),
                }
                if resp_fmt != "url":
                    img_bytes_out = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = await _b64encode_bytes(img_bytes_out)
                data_items.append(item)
            log_access(request.method, request.path, f"images_gen({family})", 200, t0)
            resp_payload: dict[str, Any] = {
                "created": int(time.time()),
                "model": model_id,
                "width": w,
                "height": h,
                "seed": used_seed,
                "data": data_items,
            }
            if prompt_compiled:
                resp_payload["prompt_compiled"] = True
                resp_payload["revised_prompt"] = prompt
                resp_payload["original_prompt"] = orig_prompt
            return web.json_response(
                resp_payload,
                status=200,
                headers={"X-G4-Served-Model": model_id, "X-G4-Media-Count": str(len(data_items))},
            )
        except web.HTTPException:
            raise
        except ValueError as exc:
            log_access(request.method, request.path, "images_gen", 400, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        except TimeoutError as exc:
            log_access(request.method, request.path, "images_gen", 504, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=504)
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "images_gen", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)
        finally:
            _cleanup_temp_comfy_input(uploaded_img)
            for name in extra_inputs:
                _cleanup_temp_comfy_input(name)

    async def handle_images_edit(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        uploaded_img: Optional[str] = None
        uploaded_mask: Optional[str] = None
        extra_inputs: list[str] = []
        try:
            fields, files = await _read_media_request(request)
            prompt = str(fields.get("prompt") or "").strip()
            if not prompt:
                return web.json_response({"error": {"message": "prompt is required"}}, status=400)

            family, model_id = resolve_image_backend(str(fields.get("model") or "auto"), active_comfy_packs)
            validate_requested_comfy_pack(family, model_id, active_comfy_packs, media_kind="image")
            img_bytes: Optional[bytes] = None
            img_fname = "input.png"
            if "image" in files:
                img_bytes, img_fname = files["image"]
            elif "image[]" in files:
                img_bytes, img_fname = files["image[]"]
            elif fields.get("image_b64"):
                img_bytes = _decode_b64_payload(str(fields["image_b64"]))
            elif fields.get("image") and isinstance(fields.get("image"), str):
                img_bytes = _decode_b64_payload(str(fields["image"]))
            if not img_bytes:
                return web.json_response(
                    {"error": {"message": "image file (multipart) or image_b64 (JSON) is required"}},
                    status=400,
                )

            mask_bytes: Optional[bytes] = None
            mask_fname = "mask.png"
            if "mask" in files:
                mask_bytes, mask_fname = files["mask"]
            elif fields.get("mask_b64"):
                mask_bytes = _decode_b64_payload(str(fields["mask_b64"]))

            refs = _references(fields, files, family, True)
            if family == "h3_image" and (mask_bytes or _opt_float(fields, "denoise", 1.0) != 1.0):
                raise ValueError("H3 Image uses reference editing, not mask or partial denoise")
            uploaded_img = await comfy_upload_image(session, img_bytes, img_fname)
            mask_from_alpha = True
            mask_channel_pref = str(fields.get("mask_channel") or "auto").strip().lower()
            if mask_bytes:
                uploaded_mask = await comfy_upload_image(session, mask_bytes, mask_fname)
                if mask_channel_pref == "alpha":
                    mask_from_alpha = True
                elif mask_channel_pref in ("red", "luma", "gray", "grayscale"):
                    mask_from_alpha = False
                else:
                    mask_from_alpha = comfy_workflows.png_has_alpha(mask_bytes)

            default_denoise = 0.75 if uploaded_mask else 0.60
            denoise = _opt_float(fields, "denoise", default_denoise)
            seed = _opt_int(fields, "seed")
            neg = str(fields.get("negative_prompt") or "")
            loras = _parse_loras_field(fields)
            raw_prompt = _opt_bool(fields, "raw_prompt", False) or (not _opt_bool(fields, "auto_translate", True))
            resp_fmt = str(fields.get("response_format") or "b64_json").strip().lower()
            free_vram = _opt_bool(fields, "free_vram", False)

            orig_prompt = prompt
            prompt, prompt_compiled = await compile_prompt_for_family(
                session, family, prompt, raw_prompt=raw_prompt
            )
            if neg:
                neg, _ = await compile_prompt_for_family(
                    session, family, neg, is_negative=True, raw_prompt=raw_prompt
                )

            if family == "h3_image":
                _check_h3_options(fields, neg, loras)
                w, h = comfy_workflows.parse_size(fields.get("size"), width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"), default=(2048, 2048), step=32, minimum=512,
                    maximum=6144, preset_profile="h3_image", strict_bounds=True)
                names = await _upload_refs(session, refs, extra_inputs)
                effective_denoise = 1.0
                wf, used_seed = comfy_workflows.build_h3_image_workflow(prompt, width=w, height=h,
                    images=[uploaded_img, *names["images"]], seed=seed, steps=_opt_int(fields, "steps", 6))
            elif family == "anima":
                steps = _opt_int(fields, "steps", 30) or 30
                cfg_val = _opt_float(fields, "cfg", 4.5)
                effective_denoise = max(0.05, min(1.0, float(denoise)))
                wf, used_seed = comfy_workflows.build_anima_edit_workflow(
                    prompt, uploaded_img, mask_filename=uploaded_mask, mask_from_alpha=mask_from_alpha,
                    denoise=effective_denoise, steps=steps, cfg=cfg_val, seed=seed, negative_prompt=neg, loras=loras,
                )
            elif family == "illustrious":
                steps = _opt_int(fields, "steps", 28) or 28
                cfg_val = _opt_float(fields, "cfg", 5.5)
                effective_denoise = max(0.05, min(1.0, float(denoise)))
                wf, used_seed = comfy_workflows.build_illustrious_edit_workflow(
                    prompt, uploaded_img, mask_filename=uploaded_mask, mask_from_alpha=mask_from_alpha,
                    denoise=effective_denoise, steps=steps, cfg=cfg_val, seed=seed, negative_prompt=neg, loras=loras,
                )
            elif family == "noobai":
                steps = _opt_int(fields, "steps", 30) or 30
                cfg_val = _opt_float(fields, "cfg", 4.5)
                effective_denoise = max(0.05, min(1.0, float(denoise)))
                wf, used_seed = comfy_workflows.build_noobai_edit_workflow(
                    prompt, uploaded_img, mask_filename=uploaded_mask, mask_from_alpha=mask_from_alpha,
                    denoise=effective_denoise, steps=steps, cfg=cfg_val, seed=seed, negative_prompt=neg, loras=loras,
                )
            else:
                is_unc = family == "qwen_image_unc"
                def_steps = 4 if is_unc else 8
                steps = _opt_int(fields, "steps", def_steps) or def_steps
                cfg_val = _opt_float(fields, "cfg", 1.0)
                # Qwen-Image 2.1 native edit without a mask runs full-sequence reference conditioning (denoise=1.0).
                effective_denoise = max(0.05, min(1.0, float(denoise))) if uploaded_mask else 1.0
                wf, used_seed = comfy_workflows.build_qwen_image_edit_workflow(
                    prompt, uploaded_img, mask_filename=uploaded_mask, mask_from_alpha=mask_from_alpha,
                    denoise=effective_denoise, steps=steps, cfg=cfg_val, seed=seed, negative_prompt=neg,
                    loras=loras, uncensored=is_unc,
                )

            meta = {"denoise": effective_denoise}
            if family == "h3_image":
                meta.update(width=w, height=h)
            extra_compile = {"prompt_compiled": True, "revised_prompt": prompt} if prompt_compiled else None
            outputs = await execute_image(request, session, fields, files, wf, family, model_id, used_seed,
                                          meta, free_vram, (uploaded_img, uploaded_mask, *extra_inputs),
                                          extra_async_fields=extra_compile)
            if isinstance(outputs, web.StreamResponse):
                if outputs.status == 202:
                    uploaded_img = uploaded_mask = None
                    extra_inputs.clear()
                return outputs
            data_items: list[dict[str, Any]] = []
            for desc in outputs:
                item: dict[str, Any] = {
                    "revised_prompt": prompt,
                    "seed": used_seed,
                    "denoise": effective_denoise,
                    "filename": desc["filename"],
                    "url": _output_view_url(request, desc, len(data_items)),
                }
                if resp_fmt != "url":
                    out_bytes = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = await _b64encode_bytes(out_bytes)
                data_items.append(item)
            log_access(request.method, request.path, f"images_edit({family})", 200, t0)
            edit_payload: dict[str, Any] = {
                "created": int(time.time()),
                "model": model_id,
                "seed": used_seed,
                "denoise": effective_denoise,
                "data": data_items,
            }
            if prompt_compiled:
                edit_payload["prompt_compiled"] = True
                edit_payload["revised_prompt"] = prompt
                edit_payload["original_prompt"] = orig_prompt
            return web.json_response(
                edit_payload,
                status=200,
                headers={"X-G4-Served-Model": model_id, "X-G4-Media-Count": str(len(data_items))},
            )
        except web.HTTPException:
            raise
        except ValueError as exc:
            log_access(request.method, request.path, "images_edit", 400, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        except TimeoutError as exc:
            log_access(request.method, request.path, "images_edit", 504, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=504)
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "images_edit", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)
        finally:
            _cleanup_temp_comfy_input(uploaded_img)
            _cleanup_temp_comfy_input(uploaded_mask)
            for name in extra_inputs:
                _cleanup_temp_comfy_input(name)

    async def _run_t2i_then_wan_i2v(
        session: "aiohttp.ClientSession",
        job_id: str,
        *,
        prompt: str,
        first_frame_prompt: str,
        ff_family: str,
        ff_model_id: str,
        video_family: str,
        precision: str,
        fast: bool,
        w: int,
        h: int,
        duration: float,
        frames: Optional[int],
        fps: int,
        steps: Optional[int],
        cfg_val: Optional[float],
        seed: Optional[int],
        neg: str,
        loras: list[dict[str, Any]],
        lora_preset: str = "",
        free_vram: bool,
        job_record: Optional[dict[str, Any]] = None,
    ) -> tuple[list[dict[str, str]], int, dict[str, Any]]:
        """Two-stage T2I (~1MP keyframe) -> /free unload -> Wan 2.2 14B I2V under a single semaphore hold."""
        kw, kh = comfy_workflows.keyframe_size_for_video(w, h)
        kf_prompt = first_frame_prompt.strip() or prompt
        if ff_family == "h3_image":
            kf_wf, kf_seed = comfy_workflows.build_h3_image_workflow(
                kf_prompt, width=kw // 32 * 32, height=kh // 32 * 32, seed=seed)
        elif ff_family == "anima":
            kf_wf, kf_seed = comfy_workflows.build_anima_t2i_workflow(
                kf_prompt, width=kw, height=kh, seed=seed, negative_prompt=neg
            )
        elif ff_family == "illustrious":
            kf_wf, kf_seed = comfy_workflows.build_illustrious_t2i_workflow(
                kf_prompt, width=kw, height=kh, seed=seed, negative_prompt=neg
            )
        elif ff_family == "noobai":
            kf_wf, kf_seed = comfy_workflows.build_noobai_t2i_workflow(
                kf_prompt, width=kw, height=kh, seed=seed, negative_prompt=neg
            )
        else:
            is_unc = ff_family == "qwen_image_unc"
            kf_wf, kf_seed = comfy_workflows.build_qwen_image_t2i_workflow(
                kf_prompt, width=kw, height=kh, steps=(4 if is_unc else 8), seed=seed, uncensored=is_unc
            )

        tmp_name: Optional[str] = None
        kf_outs: list[dict[str, str]] = []
        ws_task: Optional[asyncio.Task[None]] = None
        try:
            if job_record is not None and job_record.get("cancel_requested"):
                raise asyncio.CancelledError
            async with video_sem_slot(job_record, "pipeline"):
                reaper_state.note_activity()
                try:
                    if job_record is not None and job_record.get("cancel_requested"):
                        raise asyncio.CancelledError
                    if job_record is not None:
                        job_record["status"] = "running"
                        job_record["phase"] = "generating_keyframe"
                        job_record["started_at"] = int(time.time())
                        job_record["first_frame_model"] = ff_model_id
                        job_record["progress"] = None
                        job_record["active_node"] = ""
                        job_record["last_activity_mono"] = time.monotonic()
                        video_job_log(
                            "phase_start",
                            job_id=str(job_record.get("id") or job_id),
                            stage="keyframe",
                            family=ff_family,
                            model=ff_model_id,
                            size=f"{kw}x{kh}",
                        )
                    kf_cid = f"g4gw-{secrets.token_hex(6)}"
                    kf_target: dict[str, str] = {"prompt_id": ""}
                    kf_done = asyncio.Event()
                    kf_ws_conn = asyncio.Event()
                    ws_task = _start_ws_progress_watcher(
                        session,
                        client_id=kf_cid,
                        target_ref=kf_target,
                        job_record=job_record,
                        stage="keyframe",
                        done_event=kf_done,
                        ws_connected_event=kf_ws_conn,
                    )
                    kf_pid = await comfy_submit_workflow(session, kf_wf, family=ff_family, client_id=kf_cid)
                    kf_target["prompt_id"] = kf_pid
                    if job_record is not None:
                        job_record["prompt_id"] = kf_pid
                        video_job_log(
                            "prompt_submitted",
                            job_id=str(job_record.get("id") or job_id),
                            stage="keyframe",
                            prompt_id=kf_pid,
                            family=ff_family,
                        )
                    kf_outs = await comfy_wait_prompt(
                        session,
                        kf_pid,
                        timeout_sec=360.0,
                        job_record=job_record,
                        stage="keyframe",
                        done_event=kf_done,
                        ws_connected_event=kf_ws_conn,
                    )
                    if ws_task is not None:
                        ws_task.cancel()
                        await asyncio.gather(ws_task, return_exceptions=True)
                        ws_task = None
                    if job_record is not None:
                        video_job_log(
                            "keyframe_ready",
                            job_id=str(job_record.get("id") or job_id),
                            prompt_id=kf_pid,
                            elapsed_s=_video_job_elapsed_sec(job_record),
                            files=len(kf_outs),
                        )
                    kf_bytes = await comfy_fetch_output_bytes(session, kf_outs[0])
                    for kf_desc in kf_outs:
                        _cleanup_temp_comfy_output(kf_desc)
                    kf_outs = []

                    if job_record is not None and job_record.get("cancel_requested"):
                        raise asyncio.CancelledError

                    # Explicitly evict Step-1 T2I backbone & text encoder from VRAM+RAM before loading Wan 2.2 14B.
                    freed_ok = await comfy_free_if_idle(session, unload_models=True)
                    if job_record is not None:
                        video_job_log("keyframe_vram_freed", job_id=str(job_record.get("id") or job_id), ok=freed_ok)

                    tmp_name = await comfy_upload_image(session, kf_bytes, f"_tmp_t2v_{job_id}.png", prefix="_tmp_t2v")
                    wan_wf, used_seed, meta = comfy_workflows.build_wan22_video_workflow(
                        prompt,
                        image_filename=tmp_name,
                        precision=precision,
                        fast=fast,
                        width=w,
                        height=h,
                        duration_sec=duration,
                        frames=frames,
                        fps=fps,
                        steps=steps,
                        cfg=cfg_val,
                        seed=seed,
                        negative_prompt=neg,
                        loras=loras,
                        lora_preset=lora_preset,
                    )
                    meta["pipeline"] = f"t2i({ff_model_id})->wan2.2({precision})"
                    meta["first_frame_model"] = ff_model_id
                    meta["first_frame_seed"] = kf_seed
                    if job_record is not None:
                        job_record["phase"] = "generating_video"
                        job_record["seed"] = used_seed
                        job_record["meta"] = meta
                        job_record["progress"] = None
                        job_record["active_node"] = ""
                        job_record["last_activity_mono"] = time.monotonic()
                        video_job_log(
                            "phase_start",
                            job_id=str(job_record.get("id") or job_id),
                            stage="video",
                            family=video_family,
                            size=f"{w}x{h}",
                            frames=meta.get("frames"),
                            fps=meta.get("fps"),
                            steps=meta.get("steps"),
                            precision=precision,
                            fast=fast,
                        )

                    vid_cid = f"g4gw-{secrets.token_hex(6)}"
                    vid_target: dict[str, str] = {"prompt_id": ""}
                    vid_done = asyncio.Event()
                    vid_ws_conn = asyncio.Event()
                    ws_task = _start_ws_progress_watcher(
                        session,
                        client_id=vid_cid,
                        target_ref=vid_target,
                        job_record=job_record,
                        stage="video",
                        done_event=vid_done,
                        ws_connected_event=vid_ws_conn,
                    )
                    vid_pid = await comfy_submit_workflow(session, wan_wf, family=video_family, client_id=vid_cid)
                    vid_target["prompt_id"] = vid_pid
                    if job_record is not None:
                        job_record["prompt_id"] = vid_pid
                        job_record["inputs"] = [tmp_name]
                        checkpoint()
                        video_job_log(
                            "prompt_submitted",
                            job_id=str(job_record.get("id") or job_id),
                            stage="video",
                            prompt_id=vid_pid,
                            family=video_family,
                        )
                    outputs = await comfy_wait_prompt(
                        session,
                        vid_pid,
                        timeout_sec=video_timeout_sec,
                        job_record=job_record,
                        stage="video",
                        done_event=vid_done,
                        ws_connected_event=vid_ws_conn,
                    )
                    if job_record is not None:
                        job_record["status"] = "completed"
                        job_record["phase"] = "completed"
                        job_record["outputs"] = outputs
                        job_record["finished_at"] = time.time()
                        video_job_log(
                            "completed",
                            job_id=str(job_record.get("id") or job_id),
                            model=job_record.get("model"),
                            elapsed_s=_video_job_elapsed_sec(job_record),
                            outputs=",".join(d.get("filename", "") for d in outputs)[:200],
                            first_frame_model=ff_model_id,
                        )
                    return outputs, used_seed, meta
                finally:
                    if ws_task is not None:
                        ws_task.cancel()
                        await asyncio.gather(ws_task, return_exceptions=True)
                        ws_task = None
                    for kf_desc in kf_outs:
                        _cleanup_temp_comfy_output(kf_desc)
                    kf_outs = []
                    if not closing:
                        _cleanup_temp_comfy_input(tmp_name)
                        checkpoint()
                    if free_vram and not closing:
                        await asyncio.shield(comfy_free_if_idle(session, unload_models=True))
                    else:
                        _schedule_idle_unload(session)
                    await asyncio.shield(_maybe_prune_comfy_output())
        except asyncio.CancelledError:
            if job_record is not None:
                job_record["status"] = "cancelled"
                job_record["phase"] = "cancelled"
                job_record["cancel_requested"] = True
                job_record["error"] = "Cancelled by request"
                job_record["finished_at"] = time.time()
                video_job_log(
                    "cancelled",
                    job_id=str(job_record.get("id") or job_id),
                    model=job_record.get("model"),
                    elapsed_s=_video_job_elapsed_sec(job_record),
                )
            raise
        except Exception as exc:  # noqa: BLE001
            if job_record is not None:
                job_record["status"] = "failed"
                job_record["phase"] = "failed"
                job_record["error"] = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                job_record["finished_at"] = time.time()
                video_job_log(
                    "failed",
                    job_id=str(job_record.get("id") or job_id),
                    model=job_record.get("model"),
                    elapsed_s=_video_job_elapsed_sec(job_record),
                    error=job_record["error"],
                )
            raise
        finally:
            for kf_desc in kf_outs:
                _cleanup_temp_comfy_output(kf_desc)
            _cleanup_temp_comfy_input(tmp_name)

    # A small, per-instance journal. Persist identifiers/descriptors, never prompts,
    # workflows, exception text or media bytes. No auto-replay after an uncertain POST.
    journal = os.environ.get("COMFYUI_JOB_STATE", "").strip()
    closing = False
    durable_fields = ("id", "kind", "status", "phase", "model", "seed", "meta", "created",
                      "started_at", "finished_at", "queue_sec", "prompt_id", "outputs", "fingerprint",
                      "response_format", "free_vram", "cancel_requested", "inputs", "freed")

    def checkpoint():
        if not journal or closing:
            return
        # Bounded local atomic rename, only on transitions (not progress ticks or polls).
        jobs = app["video_jobs"]
        tmp = Path(journal + f".{os.getpid()}.tmp")
        try:
            data = [{k: rec[k] for k in durable_fields if k in rec} for rec in jobs.values()]
            with open(tmp, "w", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
                json.dump(data, f, separators=(",", ":"))
            os.replace(tmp, journal)
        except (OSError, TypeError, ValueError) as exc:
            video_job_log("checkpoint_failed", error=type(exc).__name__)
            with contextlib.suppress(OSError):
                tmp.unlink()

    def register_job(rec):
        jobs = app["video_jobs"]
        if sum(j.get("status") in ("queued", "running") for j in jobs.values()) >= 32:
            raise web.HTTPTooManyRequests(text="Media queue full", headers={"Retry-After": "30"})
        jobs[rec["id"]] = rec
        _prune_video_jobs(jobs)
        checkpoint()

    async def reattach(rec):
        # ComfyUI survives a gateway-only restart. Follow /history and /queue
        # without sending a second /prompt or starting a new generation.
        session = app["http_client"]
        async with app["comfy_sem"]:
            limit = image_timeout_sec if rec["kind"] == "image" else video_timeout_sec
            age = max(0, time.time() - float(rec.get("started_at") or rec["created"]))
            try:
                outputs = await comfy_wait_prompt(session, rec["prompt_id"], timeout_sec=max(5, limit - age),
                                                  job_record=rec, stage="resume", stall_timeout_sec=0)
                rec.update(status="completed", phase="completed", outputs=outputs, finished_at=time.time())
            finally:
                if not closing:
                    activity_state["last_business_activity_ts"] = time.time()
                    if rec.get("free_vram") or rec["status"] != "completed":
                        rec["freed"] = await comfy_free_if_idle(session)
                    if not rec.get("freed"):
                        _schedule_idle_unload(session)

    def restore_jobs():
        if not journal or not Path(journal).is_file():
            return
        try:
            records = json.loads(Path(journal).read_text(encoding="utf-8"))
            if not isinstance(records, list):
                raise ValueError("bad media journal")
            for rec in records[-200:]:
                if not isinstance(rec, dict) or not isinstance(rec.get("id"), str) or not _is_valid_video_job_id(rec["id"]):
                    continue
                app["video_jobs"][rec["id"]] = rec
                if rec.get("status") in ("queued", "running"):
                    if rec.get("prompt_id") and rec.get("phase") in ("generating_image", "generating_video"):
                        track_media_task(rec, asyncio.create_task(reattach(rec)), rec.get("inputs", ()))
                    else:
                        rec.update(status="failed", phase="failed", finished_at=time.time(),
                                   error="Gateway restarted before final prompt submission; not replayed")
                        for name in rec.pop("inputs", ()):
                            _cleanup_temp_comfy_input(name)
            checkpoint()
        except (OSError, TypeError, ValueError) as exc:
            video_job_log("journal_read_failed", error=type(exc).__name__)

    async def run_direct(rec, session, workflow, family):
        image = rec["kind"] == "image"
        try:
            outputs = await comfy_execute_workflow(
                session, workflow, family=family, job_record=rec,
                timeout_sec=image_timeout_sec if image else video_timeout_sec,
                free_vram=rec["free_vram"], stage="image" if image else "video",
            )
            rec.update(status="completed", phase="completed", outputs=outputs)
            return outputs
        except asyncio.CancelledError:
            rec.update(status="cancelled", phase="cancelled", cancel_requested=True, error="Cancelled")
            raise
        except Exception as exc:
            rec.update(status="failed", phase="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            rec["finished_at"] = time.time()
            checkpoint()
            video_job_log(rec["status"], job_id=rec["id"], model=rec["model"],
                          elapsed_s=_video_job_elapsed_sec(rec), error=rec.get("error", ""))

    def track_media_task(rec, task, inputs=()):
        rec["task"] = task
        rec["inputs"] = [name for name in inputs if name]
        app["bg_tasks"].add(task)
        checkpoint()

        def done(t):
            app["bg_tasks"].discard(t)
            rec["task"] = None
            if t.cancelled():
                # Cancellation can race with the first invocation of the coroutine.
                rec.update(status="cancelled", phase="cancelled", finished_at=time.time())
            elif (exc := t.exception()) is not None:
                rec.update(status="failed", phase="failed", finished_at=time.time(), error=str(exc))
            if not closing:
                for name in rec.pop("inputs", ()):
                    _cleanup_temp_comfy_input(name)
                checkpoint()

        task.add_done_callback(done)

    async def handle_videos_gen(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        uploaded_img: Optional[str] = None
        extra_inputs: list[str] = []
        bg_owns_upload = False
        try:
            fields, files = await _read_media_request(request)
            prompt = str(fields.get("prompt") or "").strip()
            if not prompt:
                return web.json_response({"error": {"message": "prompt is required"}}, status=400)

            family, model_id = resolve_video_backend(str(fields.get("model") or "auto"), active_comfy_packs)
            validate_requested_comfy_pack(family, model_id, active_comfy_packs, media_kind="video")
            is_wan = family == "wan22_hq"
            is_h3 = family in ("h3_video", "h3_ref")

            img_bytes: Optional[bytes] = None
            img_fname = "start.png"
            if "image" in files:
                img_bytes, img_fname = files["image"]
            elif fields.get("image_b64"):
                img_bytes = _decode_b64_payload(str(fields["image_b64"]))
            refs = _references(fields, files, family, bool(img_bytes))
            img_sha256 = hashlib.sha256(img_bytes).hexdigest() if img_bytes else ""

            duration = _opt_float(fields, "duration", 5.0)
            frames = _opt_int(fields, "frames")
            seed = _opt_int(fields, "seed")
            neg = str(fields.get("negative_prompt") or "")
            loras = _parse_loras_field(fields)
            raw_lora_preset = str(fields.get("lora_preset") or "").strip()
            lora_preset = comfy_workflows.normalize_wan_lora_preset(raw_lora_preset) if is_wan else ""
            if raw_lora_preset and not is_wan:
                raise ValueError(f"lora_preset is only supported for wan2.2-hq, not {model_id}")
            raw_prompt = _opt_bool(fields, "raw_prompt", False) or (not _opt_bool(fields, "auto_translate", True))
            orig_prompt = prompt
            prompt, prompt_compiled = await compile_prompt_for_family(
                session, family, prompt, raw_prompt=raw_prompt, lora_preset=lora_preset
            )
            if neg:
                neg, _ = await compile_prompt_for_family(
                    session, family, neg, is_negative=True, raw_prompt=raw_prompt, lora_preset=lora_preset
                )
            resp_fmt = str(fields.get("response_format") or "b64_json").strip().lower()
            free_vram = _opt_bool(fields, "free_vram", not (is_h3 and reuse_h3))
            async_mode = _opt_bool(fields, "async", False)
            force_submit = _opt_bool(fields, "force", False)
            jobs: dict[str, dict[str, Any]] = app["video_jobs"]

            def _duplicate_conflict_response(existing_id: str, existing_rec: Mapping[str, Any]) -> "web.Response":
                summary = _serialize_video_job_summary(existing_id, existing_rec)
                video_job_log(
                    "duplicate",
                    job_id=existing_id,
                    status=summary.get("status"),
                    phase=summary.get("phase"),
                    elapsed_s=summary.get("elapsed_sec"),
                )
                log_access(request.method, request.path, "videos_gen(duplicate)", 409, t0)
                return web.json_response(
                    {
                        "error": {
                            "message": (
                                f"Identical video job is already active ({existing_id}, phase={summary['phase']}); "
                                f"poll/watch {summary['poll_url']} or pass force=true to queue another."
                            ),
                            "type": "conflict_error",
                            "code": "duplicate_video_job",
                        },
                        "id": existing_id,
                        "status": summary["status"],
                        "poll_url": summary["poll_url"],
                        "existing_job": summary,
                    },
                    status=409,
                )

            # Wan 2.2 HQ (full FP16 I2V) without an input image automatically runs 2-stage T2I -> I2V!
            if family == "wan22_hq" and not img_bytes:
                if not any(p in active_comfy_packs for p in _COMFY_IMAGE_FAMILIES):
                    return web.json_response(
                        {
                            "error": {
                                "message": (
                                    "wan2.2-hq requires a start image (image_b64/multipart) or an installed "
                                    "T2I model pack (COMFYUI_PACKS=adult) for automatic T2I->I2V chaining"
                                )
                            }
                        },
                        status=400,
                    )
                wan_is_720 = _wan_portrait_720(active_comfy_packs)
                w, h = comfy_workflows.parse_size(
                    fields.get("size"),
                    width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"),
                    default=(720, 1280) if wan_is_720 else (832, 480),
                    step=16,
                    minimum=320,
                    maximum=1280,
                    preset_profile="video_720" if wan_is_720 else "video_480",
                    strict_bounds=True,
                )
                fps = _opt_int(fields, "fps", 16) or 16
                fast = _opt_bool(fields, "fast", False)
                steps = _opt_int(fields, "steps")
                cfg_val = _opt_float(fields, "cfg", None)
                style = str(fields.get("style") or "").strip().lower()
                if fields.get("first_frame_model"):
                    ff_default = str(fields.get("first_frame_model"))
                elif style == "anime":
                    ff_default = "anime"
                elif style in ("realistic", "photo") and any(
                    p in active_comfy_packs for p in ("qwen_image_unc", "qwen_image")
                ):
                    ff_default = style
                else:
                    ff_default = "auto"
                ff_req = ff_default
                ff_family, ff_model_id = resolve_image_backend(ff_req, active_comfy_packs)
                validate_requested_comfy_pack(ff_family, ff_model_id, active_comfy_packs, media_kind="image")
                raw_ff_prompt = str(fields.get("first_frame_prompt") or "").strip() or orig_prompt
                ff_prompt, ff_compiled = await compile_prompt_for_family(
                    session, ff_family, raw_ff_prompt, raw_prompt=raw_prompt
                )
                if not ff_compiled and not str(fields.get("first_frame_prompt") or "").strip():
                    ff_prompt = ""

                req_fp = _video_request_fingerprint(
                    model_id=model_id,
                    family=family,
                    prompt=prompt,
                    first_frame_prompt=ff_prompt,
                    first_frame_model=ff_model_id,
                    width=w,
                    height=h,
                    duration=duration,
                    frames=frames,
                    fps=fps,
                    fast=fast,
                    steps=steps,
                    cfg=cfg_val,
                    seed=seed,
                    negative_prompt=neg,
                    loras=loras,
                    lora_preset=lora_preset,
                )
                if not force_submit:
                    dup = _find_active_duplicate_video_job(jobs, req_fp)
                    if dup is not None:
                        return _duplicate_conflict_response(dup[0], dup[1])

                job_id = _new_media_id(request, "vid")
                request["media_job_id"] = job_id
                rec: dict[str, Any] = {
                    "id": job_id,
                    "kind": "pipeline",
                    "status": "queued",
                    "phase": "queued",
                    "model": model_id,
                    "first_frame_model": ff_model_id,
                    "seed": seed,
                    "fingerprint": req_fp,
                    "meta": {"mode": "t2i->i2v", "width": w, "height": h, "fps": fps, "fast": fast},
                    "response_format": resp_fmt,
                    "free_vram": free_vram,
                    "created": int(time.time()),
                    "started_at": None,
                    "finished_at": None,
                    "freed": True,
                    "cancel_requested": False,
                    "progress": None,
                    "task": None,
                }
                register_job(rec)
                video_job_log(
                    "submit",
                    job_id=job_id,
                    model=model_id,
                    mode="t2i->i2v",
                    first_frame_model=ff_model_id,
                    size=f"{w}x{h}",
                    frames=frames,
                    duration_s=duration,
                    fps=fps,
                    steps=steps,
                    fast=fast,
                    async_mode=async_mode,
                    force=force_submit,
                )
                if not async_mode:
                    video_job_log(
                        "sync_mode_hint",
                        job_id=job_id,
                        hint="prefer async=true + poll/watch to avoid Cloudflare 100s HTTP 524",
                    )
                if async_mode:
                    task = asyncio.create_task(
                        _run_t2i_then_wan_i2v(
                            session, job_id, prompt=prompt, first_frame_prompt=ff_prompt,
                            ff_family=ff_family, ff_model_id=ff_model_id,
                            video_family=family, precision="fp16", fast=fast,
                            w=w, h=h, duration=duration, frames=frames, fps=fps,
                            steps=steps, cfg_val=cfg_val, seed=seed, neg=neg, loras=loras,
                            lora_preset=lora_preset, free_vram=free_vram, job_record=rec,
                        )
                    )
                    track_media_task(rec, task)
                    log_access(request.method, request.path, "videos_gen(wan22_hq_pipeline_async)", 202, t0)
                    pipe_async: dict[str, Any] = {
                        "id": job_id,
                        "status": "queued",
                        "phase": str(rec.get("phase") or "queued"),
                        "poll_url": f"/v1/videos/generations/{job_id}",
                        "model": model_id,
                        "first_frame_model": ff_model_id,
                        "width": w,
                        "height": h,
                        "fps": fps,
                        "fast": fast,
                    }
                    if prompt_compiled:
                        pipe_async["prompt_compiled"] = True
                        pipe_async["revised_prompt"] = prompt
                    if ff_compiled and ff_prompt:
                        pipe_async["first_frame_prompt_compiled"] = True
                        pipe_async["revised_first_frame_prompt"] = ff_prompt
                    return web.json_response(
                        pipe_async,
                        status=202,
                        headers={"X-G4-Served-Model": model_id, "X-G4-Media-Count": "1"},
                    )

                outputs, used_seed, meta = await _run_t2i_then_wan_i2v(
                    session, job_id, prompt=prompt, first_frame_prompt=ff_prompt,
                    ff_family=ff_family, ff_model_id=ff_model_id,
                    video_family=family, precision="fp16", fast=fast,
                    w=w, h=h, duration=duration, frames=frames, fps=fps,
                    steps=steps, cfg_val=cfg_val, seed=seed, neg=neg, loras=loras,
                    lora_preset=lora_preset, free_vram=free_vram, job_record=rec,
                )
                data_items: list[dict[str, Any]] = []
                for desc in outputs:
                    item: dict[str, Any] = {
                        "filename": desc["filename"],
                        "subfolder": desc.get("subfolder", ""),
                        "mime_type": "video/mp4",
                        "url": _output_view_url(request, desc, len(data_items)),
                        "seed": used_seed,
                        **meta,
                    }
                    if resp_fmt != "url":
                        vid_bytes = await comfy_fetch_output_bytes(session, desc)
                        item["b64_json"] = await _b64encode_bytes(vid_bytes)
                    data_items.append(item)
                log_access(request.method, request.path, "videos_gen(wan22_hq_pipeline)", 200, t0)
                pipe_sync: dict[str, Any] = {
                    "created": int(time.time()),
                    "model": model_id,
                    "seed": used_seed,
                    **meta,
                    "data": data_items,
                }
                if prompt_compiled:
                    pipe_sync["prompt_compiled"] = True
                    pipe_sync["revised_prompt"] = prompt
                    pipe_sync["original_prompt"] = orig_prompt
                if ff_compiled and ff_prompt:
                    pipe_sync["first_frame_prompt_compiled"] = True
                    pipe_sync["revised_first_frame_prompt"] = ff_prompt
                return web.json_response(
                    pipe_sync,
                    status=200,
                    headers={"X-G4-Served-Model": model_id, "X-G4-Media-Count": str(len(data_items))},
                )

            fast = False
            steps: Optional[int] = None
            precision = "fp8"
            if is_h3:
                _check_h3_options(fields, neg, loras)
                precision = catalog.PRECISION.split(":")[1]
                w, h = comfy_workflows.parse_size(fields.get("size"), width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"), default=(1344, 768), step=32, minimum=320,
                    maximum=1344, preset_profile="h3_video", strict_bounds=True)
                fps = _opt_int(fields, "fps", 24)
                if fps != 24:
                    raise ValueError("H3 video requires 24 fps")
                steps = _opt_int(fields, "steps", 20)
                frames = comfy_workflows.h3_frame_count(duration, frames)
                duration = frames / fps
                digest = hashlib.sha256(img_sha256.encode())
                for kind, items in refs.items():
                    for data, _ in items:
                        digest.update(kind.encode() + hashlib.sha256(data).digest())
                req_fp = _video_request_fingerprint(model_id=model_id, family=family, prompt=prompt,
                    width=w, height=h, duration=duration, frames=frames, fps=fps, steps=steps, seed=seed,
                    image_sha256=digest.hexdigest())
            elif is_wan:
                wan_is_720 = _wan_portrait_720(active_comfy_packs)
                w, h = comfy_workflows.parse_size(
                    fields.get("size"),
                    width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"),
                    default=(720, 1280) if wan_is_720 else (832, 480),
                    step=16,
                    minimum=320,
                    maximum=1280,
                    preset_profile="video_720" if wan_is_720 else "video_480",
                    strict_bounds=True,
                )
                fps = _opt_int(fields, "fps", 16) or 16
                fast = _opt_bool(fields, "fast", False)
                steps = _opt_int(fields, "steps")
                cfg_val = _opt_float(fields, "cfg", None)
                precision = "fp16"
                req_fp = _video_request_fingerprint(
                    model_id=model_id,
                    family=family,
                    prompt=prompt,
                    width=w,
                    height=h,
                    duration=duration,
                    frames=frames,
                    fps=fps,
                    fast=fast,
                    steps=steps,
                    cfg=cfg_val,
                    seed=seed,
                    negative_prompt=neg,
                    loras=loras,
                    lora_preset=lora_preset,
                    image_sha256=img_sha256,
                )
            else:
                if loras:
                    raise ValueError("LoRAs are not supported for ltx-2.5-uncensored video generation")
                w, h = comfy_workflows.parse_size(
                    fields.get("size"),
                    width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"),
                    default=(1280, 704),
                    step=64,
                    minimum=512,
                    maximum=1920,
                    preset_profile="video_720",
                    strict_bounds=True,
                )
                fps = _opt_int(fields, "fps", 24) or 24
                strength = _opt_float(fields, "strength", 0.7)
                v_cfg = _opt_float(fields, "video_cfg", 1.0)
                a_cfg = _opt_float(fields, "audio_cfg", 1.0)
                video_vae = str(fields.get("video_vae") or comfy_workflows.DEFAULT_LTX25_UNC_VIDEO_VAE).strip()
                req_fp = _video_request_fingerprint(
                    model_id=model_id,
                    family=family,
                    prompt=prompt,
                    width=w,
                    height=h,
                    duration=duration,
                    frames=frames,
                    fps=fps,
                    strength=strength,
                    video_cfg=v_cfg,
                    audio_cfg=a_cfg,
                    video_vae=video_vae,
                    seed=seed,
                    negative_prompt=neg or comfy_workflows.DEFAULT_LTX25_NEGATIVE,
                    image_sha256=img_sha256,
                )

            if not force_submit:
                dup = _find_active_duplicate_video_job(jobs, req_fp)
                if dup is not None:
                    return _duplicate_conflict_response(dup[0], dup[1])

            uploaded_img: Optional[str] = None
            if img_bytes:
                uploaded_img = await comfy_upload_image(session, img_bytes, img_fname)

            if is_h3:
                if refs["videos"] or refs["audios"]:
                    await asyncio.to_thread(_check_reference_clips, refs)
                names = await _upload_refs(session, refs, extra_inputs)
                if uploaded_img:
                    names["images"].insert(0, uploaded_img)

            # Re-check atomically after await (image upload) before registering the new job.
            if not force_submit:
                dup = _find_active_duplicate_video_job(jobs, req_fp)
                if dup is not None:
                    _cleanup_temp_comfy_input(uploaded_img)
                    uploaded_img = None
                    return _duplicate_conflict_response(dup[0], dup[1])

            if is_h3:
                wf, used_seed, meta = comfy_workflows.build_h3_video_workflow(prompt, pack=family, width=w,
                    height=h, frames=frames, steps=steps, seed=seed, **names)
            elif is_wan:
                wf, used_seed, meta = comfy_workflows.build_wan22_video_workflow(
                    prompt,
                    image_filename=uploaded_img,
                    precision=precision,
                    fast=fast,
                    width=w,
                    height=h,
                    duration_sec=duration,
                    frames=frames,
                    fps=fps,
                    steps=steps,
                    cfg=cfg_val,
                    seed=seed,
                    negative_prompt=neg,
                    loras=loras,
                    lora_preset=lora_preset,
                )
            else:
                wf, used_seed, meta = comfy_workflows.build_ltx25_video_workflow(
                    prompt,
                    image_filename=uploaded_img,
                    width=w,
                    height=h,
                    duration_sec=duration,
                    frames=frames,
                    fps=fps,
                    seed=seed,
                    strength=strength,
                    video_cfg=v_cfg,
                    audio_cfg=a_cfg,
                    negative_prompt=neg or comfy_workflows.DEFAULT_LTX25_NEGATIVE,
                    unet_name=comfy_workflows.DEFAULT_LTX25_UNC_UNET,
                    clip_name=comfy_workflows.DEFAULT_LTX25_UNC_CLIP,
                    video_vae_name=video_vae,
                    audio_vae_name=comfy_workflows.DEFAULT_LTX25_UNC_AUDIO_VAE,
                    filename_prefix="video/api_ltx25_unc",
                )

            job_id = _new_media_id(request, "vid")
            request["media_job_id"] = job_id
            rec = {
                "id": job_id,
                "kind": "direct_bg",
                "status": "queued" if async_mode else "running",
                "phase": "queued" if async_mode else "generating_video",
                "model": model_id,
                "seed": used_seed,
                "fingerprint": req_fp,
                "meta": meta,
                "response_format": resp_fmt,
                "free_vram": free_vram,
                "created": int(time.time()),
                "started_at": None,
                "finished_at": None,
                "freed": False,
                "cancel_requested": False,
                "progress": None,
                "task": None,
            }
            register_job(rec)
            video_job_log(
                "submit",
                job_id=job_id,
                model=model_id,
                mode=meta["mode"],
                size=f"{w}x{h}",
                frames=frames,
                duration_s=duration,
                fps=fps,
                steps=steps,
                precision=precision,
                fast=fast,
                async_mode=async_mode,
                force=force_submit,
            )
            if not async_mode:
                video_job_log(
                    "sync_mode_hint",
                    job_id=job_id,
                    hint="prefer async=true + poll/watch to avoid Cloudflare 100s HTTP 524",
                )

            if async_mode:
                track_media_task(rec, asyncio.create_task(run_direct(rec, session, wf, family)),
                                 (uploaded_img, *extra_inputs))
                bg_owns_upload = True
                log_access(request.method, request.path, f"videos_gen({family}_async)", 202, t0)
                direct_async = {**_serialize_video_job_summary(job_id, rec), **meta}
                if prompt_compiled:
                    direct_async["prompt_compiled"] = True
                    direct_async["revised_prompt"] = prompt
                return web.json_response(
                    direct_async,
                    status=202,
                    headers={"X-G4-Served-Model": model_id, "X-G4-Media-Count": "1"},
                )

            outputs = await run_direct(rec, session, wf, family)
            data_items = []
            for desc in outputs:
                item = {
                    "filename": desc["filename"],
                    "subfolder": desc.get("subfolder", ""),
                    "mime_type": "video/mp4",
                    "url": _output_view_url(request, desc, len(data_items)),
                    "seed": used_seed,
                    **meta,
                }
                if resp_fmt != "url":
                    vid_bytes = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = await _b64encode_bytes(vid_bytes)
                data_items.append(item)
            log_access(request.method, request.path, f"videos_gen({family})", 200, t0)
            direct_sync: dict[str, Any] = {
                "created": int(time.time()),
                "model": model_id,
                "seed": used_seed,
                **meta,
                "data": data_items,
            }
            if prompt_compiled:
                direct_sync["prompt_compiled"] = True
                direct_sync["revised_prompt"] = prompt
                direct_sync["original_prompt"] = orig_prompt
            return web.json_response(
                direct_sync,
                status=200,
                headers={"X-G4-Served-Model": model_id, "X-G4-Media-Count": str(len(data_items))},
            )
        except web.HTTPException:
            raise
        except ValueError as exc:
            log_access(request.method, request.path, "videos_gen", 400, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        except TimeoutError as exc:
            log_access(request.method, request.path, "videos_gen", 504, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=504)
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "videos_gen", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)
        finally:
            if not bg_owns_upload:
                _cleanup_temp_comfy_input(uploaded_img)
                for name in extra_inputs:
                    _cleanup_temp_comfy_input(name)

    async def handle_videos_list(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        jobs: dict[str, dict[str, Any]] = app["video_jobs"]
        now_ts = int(time.time())
        active_items: list[dict[str, Any]] = []
        recent_items: list[dict[str, Any]] = []
        for jid, rec in jobs.items():
            if not isinstance(rec, dict) or (rec.get("kind") == "image") != request.path.startswith("/v1/images/"):
                continue
            item = _serialize_video_job_summary(jid, rec, now=now_ts)
            if item["status"] in ("queued", "running", "cancelling"):
                active_items.append(item)
            else:
                recent_items.append(item)
        active_items.sort(key=lambda x: int(x.get("created") or 0), reverse=True)
        recent_items.sort(key=lambda x: int(x.get("created") or 0), reverse=True)
        ordered = (active_items + recent_items)[:50]

        q_info: dict[str, Any] = {
            "running_count": 0,
            "pending_count": 0,
            "running_prompt_ids": [],
            "pending_prompt_ids": [],
        }
        st, qdata = await probe_json(session, f"{comfy_base}/queue", timeout_sec=3.0)
        if st == 200 and isinstance(qdata, dict):
            running = qdata.get("queue_running") or []
            pending = qdata.get("queue_pending") or []
            run_ids = [str(e[1]) for e in running if isinstance(e, list) and len(e) >= 2]
            pend_ids = [str(e[1]) for e in pending if isinstance(e, list) and len(e) >= 2]
            q_info = {
                "running_count": len(run_ids),
                "pending_count": len(pend_ids),
                "running_prompt_ids": run_ids,
                "pending_prompt_ids": pend_ids,
            }
        log_access(request.method, request.path, "videos_list", 200, t0)
        return web.json_response(
            {
                "object": "list",
                "active_count": len(active_items),
                "data": ordered,
                "queue": q_info,
            },
            status=200,
        )

    async def handle_videos_poll(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        clean_path: str,
        t0: int,
    ) -> "web.StreamResponse":
        image = clean_path.startswith("/v1/images/")
        prompt_id = clean_path.split("/generations/", 1)[1].strip("/")
        if not _is_valid_video_job_id(prompt_id):
            return web.json_response({"error": {"message": "invalid job id"}}, status=400)
        jobs: dict[str, dict[str, Any]] = app["video_jobs"]
        if image != prompt_id.startswith("img_"):
            return web.json_response({"error": {"message": "wrong media type"}}, status=404)
        tracked = prompt_id in jobs
        job_meta = jobs.get(prompt_id) or {}
        resp_fmt = (
            request.query.get("response_format", "").strip().lower()
            or str(job_meta.get("response_format") or "b64_json")
        )
        try:
            # Handle gateway-managed background video jobs (2-stage pipeline or async direct video)
            if tracked and job_meta.get("kind") in ("pipeline", "direct_bg", "image"):
                pstatus = str(job_meta.get("status") or "running")
                elapsed_sec = _video_job_elapsed_sec(job_meta, time.time())
                if pstatus == "failed":
                    return web.json_response(
                        {
                            "id": prompt_id,
                            "status": "failed",
                            "phase": job_meta.get("phase", "failed"),
                            "elapsed_sec": elapsed_sec,
                            "error": {"message": str(job_meta.get("error") or "video generation failed")},
                        },
                        status=200,
                    )
                if pstatus == "cancelled":
                    return web.json_response(
                        {
                            "id": prompt_id,
                            "status": "cancelled",
                            "phase": "cancelled",
                            "elapsed_sec": elapsed_sec,
                            "error": {"message": str(job_meta.get("error") or "Cancelled by request")},
                        },
                        status=200,
                    )
                if pstatus != "completed":
                    eff_status = (
                        "cancelling"
                        if job_meta.get("cancel_requested")
                        else ("queued" if job_meta.get("phase") == "queued" else "running")
                    )
                    running_payload: dict[str, Any] = {
                        "id": prompt_id,
                        "status": eff_status,
                        "phase": job_meta.get("phase", eff_status),
                        "model": job_meta.get("model", "wan2.2-hq"),
                        "seed": job_meta.get("seed"),
                        "elapsed_sec": elapsed_sec,
                        **(job_meta.get("meta") or {}),
                    }
                    if job_meta.get("first_frame_model"):
                        running_payload["first_frame_model"] = job_meta["first_frame_model"]
                    if job_meta.get("prompt_id"):
                        running_payload["prompt_id"] = job_meta["prompt_id"]
                    if isinstance(job_meta.get("progress"), dict):
                        running_payload["progress"] = job_meta["progress"]
                    return web.json_response(running_payload, status=200)
                outputs = job_meta.get("outputs") or []
                request["media_job_id"] = prompt_id
                if resp_fmt == "content":
                    index = _nonneg_int(request.query.get("index", "0"))
                    if index is None or index >= len(outputs):
                        return web.json_response({"error": {"message": "invalid output index"}}, status=400)
                    return web.Response(body=await comfy_fetch_output_bytes(session, outputs[index]),
                                        content_type="image/png" if image else "video/mp4")
            else:
                if not tracked and prompt_id.startswith(("vid_", "img_")):
                    log_access(request.method, request.path, "videos_poll", 404, t0)
                    return web.json_response(
                        {
                            "error": {
                                "message": f"media job {prompt_id!r} not found or expired",
                                "code": "job_not_found",
                            }
                        },
                        status=404,
                    )
                st, hdata = await probe_json(session, f"{comfy_base}/history/{prompt_id}", timeout_sec=10.0)
                if st != 200 or not isinstance(hdata, dict) or prompt_id not in hdata:
                    st_q, qdata = await probe_json(session, f"{comfy_base}/queue", timeout_sec=5.0)
                    in_running, in_pending, _ = _comfy_queue_prompt_state(
                        qdata if st_q == 200 else None, prompt_id
                    )
                    if not tracked and not (in_running or in_pending):
                        log_access(request.method, request.path, "videos_poll", 404, t0)
                        return web.json_response(
                            {
                                "error": {
                                    "message": f"video job {prompt_id!r} not found in ComfyUI history or queue",
                                    "code": "job_not_found",
                                }
                            },
                            status=404,
                        )
                    return web.json_response(
                        {
                            "id": prompt_id,
                            "status": "queued" if (in_pending and not in_running) else "running",
                            "model": job_meta.get("model", "ltx-2.5-uncensored"),
                            "seed": job_meta.get("seed"),
                            **(job_meta.get("meta") or {}),
                        },
                        status=200,
                    )
                entry = hdata[prompt_id]
                status_obj = entry.get("status") if isinstance(entry.get("status"), dict) else {}
                if str(status_obj.get("status_str") or "").lower() == "error":
                    if job_meta.get("free_vram", True) and not job_meta.get("freed"):
                        confirmed = await comfy_free_if_idle(session, unload_models=True)
                        if prompt_id in jobs:
                            jobs[prompt_id]["freed"] = confirmed
                    msgs = status_obj.get("messages") or []
                    return web.json_response(
                        {
                            "id": prompt_id,
                            "status": "failed",
                            "error": {"message": f"ComfyUI execution error: {json.dumps(msgs, ensure_ascii=False)[:500]}"},
                        },
                        status=200,
                    )
                outputs = comfy_workflows.extract_history_outputs(entry)
                if not outputs and not bool(status_obj.get("completed")):
                    return web.json_response({"id": prompt_id, "status": "running"}, status=200)

                if job_meta.get("free_vram", True) and not job_meta.get("freed"):
                    confirmed = await comfy_free_if_idle(session, unload_models=True)
                    if prompt_id in jobs:
                        jobs[prompt_id]["freed"] = confirmed

            data_items: list[dict[str, Any]] = []
            for desc in outputs:
                item: dict[str, Any] = {
                    "filename": desc["filename"],
                    "subfolder": desc.get("subfolder", ""),
                    "mime_type": "image/png" if image else "video/mp4",
                    "url": _output_view_url(request, desc, len(data_items)),
                    "seed": job_meta.get("seed"),
                    **(job_meta.get("meta") or {}),
                }
                if resp_fmt != "url":
                    vid_bytes = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = await _b64encode_bytes(vid_bytes)
                data_items.append(item)
            log_access(request.method, request.path, "videos_poll", 200, t0)
            return web.json_response(
                {
                    "id": prompt_id,
                    "status": "completed",
                    "created": job_meta.get("created", int(time.time())),
                    "model": job_meta.get("model", "ltx-2.5-uncensored"),
                    "seed": job_meta.get("seed"),
                    **(job_meta.get("meta") or {}),
                    "data": data_items,
                },
                status=200,
            )
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "videos_poll", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)

    async def handle_videos_cancel(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        clean_path: str,
        t0: int,
    ) -> "web.StreamResponse":
        raw_tail = clean_path.split("/generations/", 1)[1].strip("/")
        if raw_tail.endswith("/cancel"):
            raw_tail = raw_tail[: -len("/cancel")].strip("/")
        job_id = raw_tail
        if not _is_valid_video_job_id(job_id):
            return web.json_response({"error": {"message": "invalid job id"}}, status=400)
        jobs: dict[str, dict[str, Any]] = app["video_jobs"]
        job_meta = jobs.get(job_id)
        if (clean_path.startswith("/v1/images/") != job_id.startswith("img_")
                or (job_meta is None and job_id.startswith(("img_", "vid_")))):
            return web.json_response({"error": {"message": "media job not found"}}, status=404)
        try:
            if job_meta is not None:
                cur_status = str(job_meta.get("status") or "running")
                if cur_status in ("completed", "failed", "cancelled"):
                    log_access(request.method, request.path, "videos_cancel", 200, t0)
                    return web.json_response(
                        {
                            "id": job_id,
                            "status": cur_status,
                            "cancelled": cur_status == "cancelled",
                        },
                        status=200,
                    )
                already_cancelling = bool(job_meta.get("cancel_requested"))
                job_meta["cancel_requested"] = True
                checkpoint()
                wake_ev = job_meta.get("_wake_event")
                if isinstance(wake_ev, asyncio.Event):
                    wake_ev.set()
                video_job_log(
                    "cancel_requested",
                    job_id=job_id,
                    status=cur_status,
                    phase=job_meta.get("phase"),
                    prompt_id=job_meta.get("prompt_id"),
                    already_cancelling=already_cancelling,
                )
                task = job_meta.get("task")
                if isinstance(task, asyncio.Task) and not task.done():
                    if not already_cancelling:
                        task.cancel()
                # When task is None (synchronous request coroutine owns comfy_wait_prompt),
                # setting cancel_requested + wake_ev lets that coroutine cancel & finalize once
                # without double-calling comfy_cancel_prompt.
                log_access(request.method, request.path, "videos_cancel", 200, t0)
                return web.json_response(
                    {
                        "id": job_id,
                        "status": "cancelling",
                        "cancelled": True,
                        "prompt_id": job_meta.get("prompt_id"),
                    },
                    status=200,
                )

            # Fallback: allow cancelling a raw ComfyUI prompt_id currently in /queue.
            st, qdata = await probe_json(session, f"{comfy_base}/queue", timeout_sec=5.0)
            in_running, in_pending, _ = _comfy_queue_prompt_state(qdata if st == 200 else None, job_id)
            if in_running or in_pending:
                drained = await comfy_cancel_prompt(session, job_id, reason="api_cancel_raw", wait_sec=15.0)
                log_access(request.method, request.path, "videos_cancel", 200, t0)
                return web.json_response(
                    {"id": job_id, "status": "cancelled" if drained else "cancelling", "cancelled": True},
                    status=200,
                )
            log_access(request.method, request.path, "videos_cancel", 404, t0)
            return web.json_response({"error": {"message": f"video job not found: {job_id}"}}, status=404)
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "videos_cancel", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)

    async def handle_all(request: "web.Request") -> "web.StreamResponse":
        t0 = time.monotonic_ns()
        method = request.method
        path = request.path
        route, upstream_path = resolve_route(
            method,
            path,
            rag_enabled=rag_enabled,
            comfy_enabled=comfy_enabled,
            audio_enabled=audio_enabled,
        )

        if not check_allowed_host(request.headers.get("Host", ""), allowed_hosts):
            log_access(method, path, route, 403, t0)
            return web.json_response({"error": {"message": "forbidden host"}}, status=403)

        if route == "comfy_auth":
            return await handle_comfy_auth(request, upstream_path, t0)

        session: aiohttp.ClientSession = request.app["http_client"]

        if route == "health":
            basalt_headers = {}
            if host_hdr := request.headers.get("Host"):
                basalt_headers["Host"] = host_hdr
            (b_res, embed_ok, rerank_ok, comfy_ok, audio_res) = await asyncio.gather(
                probe_json(session, f"{basalt_base}/health", headers=basalt_headers, timeout_sec=3.0),
                check_llama_health(session, embed_base),
                check_llama_health(session, rerank_base),
                check_comfy_health(session),
                check_audio_status(session, timeout_sec=2.0),
            )
            b_status, b_body = b_res
            audio_ok, audio_health = audio_res
            status_code, payload = merge_health_payload(
                b_status,
                b_body,
                embed_ok,
                args.embed_alias,
                rerank_ok,
                args.rerank_alias,
                rag_enabled=rag_enabled,
                comfy_enabled=comfy_enabled,
                comfy_ok=comfy_ok,
                comfy_packs=comfy_packs,
                audio_enabled=audio_enabled,
                audio_ok=audio_ok,
                audio_packs=audio_packs,
                audio_health=audio_health,
                last_business_activity_ts=float(activity_state["last_business_activity_ts"]),
                active_video_jobs=bool(comfy_enabled and request.app["comfy_sem"].locked()),
            )
            if status_code != 200:
                log_access(method, path, "health", status_code, t0)
            return web.json_response(payload, status=status_code)

        is_chat = (route == "basalt" and method == "POST" and path.rstrip("/") in _CHAT_PATHS)
        if is_chat or route in ("models", "model_retrieve", "sys_hw", "sys_logs", "loras_list", "media_view", "embed", "rerank", "audio", "images_gen", "images_edit", "videos_gen", "videos_list", "videos_poll", "videos_cancel"):
            if not check_auth(request.headers, expected_key):
                log_access(method, path, route, 401, t0)
                return web.json_response({"error": {"message": "unauthorized"}}, status=401)

        if route in ("images_gen", "images_edit", "videos_gen"):
            activity_state["last_business_activity_ts"] = time.time()
            activity_state["business_requests"] = int(activity_state.get("business_requests") or 0) + 1

        is_proxied_business_req = (
            route in ("embed", "rerank")
            or (route == "audio" and method.upper() == "POST")
            or (route == "basalt" and path.startswith("/v1/") and method.upper() == "POST")
        )

        if route in ("sys_hw", "sys_logs"):
            if not is_local_sys_request(request.headers):
                log_access(method, path, route, 403, t0)
                return web.json_response({"error": {"message": "forbidden: local loopback tunnel only"}}, status=403)

        if route == "sys_hw":
            payload = await asyncio.to_thread(collect_sys_hw, default_port=args.port)
            return web.json_response(payload, status=200)

        if route == "sys_logs":
            target = (request.query.get("target") or "basalt").strip().lower()
            try:
                lines_n = int(request.query.get("lines") or "50")
            except ValueError:
                return web.json_response({"error": {"message": "invalid lines parameter"}}, status=400)
            t_mode = os.environ.get("TUNNEL_MODE", "cf")
            secrets_to_mask = tuple(
                s for s in (expected_key, comfy_key, os.environ.get("HF_TOKEN", "")) if s
            )
            text = await asyncio.to_thread(
                collect_sys_logs,
                target,
                lines_n,
                tunnel_mode=t_mode,
                extra_secrets=secrets_to_mask,
            )
            if text is None:
                return web.json_response({"error": {"message": f"unknown log target: {target}"}}, status=400)
            return web.Response(text=text, content_type="text/plain", charset="utf-8", status=200)

        if route == "loras_list":
            return await handle_loras_list(request, session, t0)
        if route == "images_gen":
            return await handle_images_gen(request, session, t0)
        if route == "images_edit":
            return await handle_images_edit(request, session, t0)
        if route == "videos_gen":
            return await handle_videos_gen(request, session, t0)
        if route == "videos_list":
            return await handle_videos_list(request, session, t0)
        if route == "videos_poll":
            return await handle_videos_poll(request, session, upstream_path, t0)
        if route == "videos_cancel":
            return await handle_videos_cancel(request, session, upstream_path, t0)

        rebuilt_view_query: Optional[str] = None
        if route == "media_view":
            cand_query = _validate_and_rebuild_view_query(request.query_string)
            if cand_query is None:
                log_access(method, path, "media_view", 400, t0)
                return web.json_response({"error": {"message": "invalid media view query"}}, status=400)
            rebuilt_view_query = cand_query

        if route == "comfyui":
            ok, auth_kind = check_comfy_auth(request.headers, comfy_key)
            if not ok and method.upper() in ("GET", "HEAD") and upstream_path == "/view":
                cand_query = _validate_and_rebuild_view_query(request.query_string)
                x_comfy = _header_get_ci(request.headers, "x-comfy-key").strip()
                if cand_query is not None and (
                    check_auth(request.headers, expected_key)
                    or (bool(comfy_key) and bool(x_comfy) and _const_time_str_eq(x_comfy, comfy_key))
                ):
                    ok = True
                    auth_kind = "header"
                    rebuilt_view_query = cand_query
            if not ok:
                if is_browser_html_request(method, path, request.headers):
                    next_q = urllib.parse.quote(request.rel_url.path_qs, safe="")
                    log_access(method, path, "comfyui", 302, t0)
                    return web.HTTPFound(f"/_comfy_auth/login?next={next_q}")
                log_access(method, path, "comfyui", 401, t0)
                return web.json_response(
                    {"error": {"message": "unauthorized"}},
                    status=401,
                    headers={"WWW-Authenticate": 'Basic realm="ComfyUI"'},
                )
            ws_req = is_websocket_upgrade(request.headers)
            if auth_kind == "cookie" and (ws_req or method.upper() not in ("GET", "HEAD", "OPTIONS")):
                if not check_cookie_origin(request.headers, allowed_hosts):
                    log_access(method, path, "comfyui", 403, t0)
                    return web.json_response({"error": {"message": "forbidden origin"}}, status=403)
            if ws_req:
                return await proxy_comfy_ws(request, session, upstream_path, t0)

        if route in ("models", "model_retrieve"):
            b_hdrs = {"Authorization": f"Bearer {expected_key}"}
            if host_hdr := request.headers.get("Host"):
                b_hdrs["Host"] = host_hdr
            llama_hdrs = {"Authorization": f"Bearer {expected_key}"} if expected_key else None
            if rag_enabled:
                (b_res, e_res, r_res, comfy_res, audio_res) = await asyncio.gather(
                    probe_json(session, f"{basalt_base}/v1/models", headers=b_hdrs, timeout_sec=5.0),
                    probe_json(session, f"{embed_base}/v1/models", headers=llama_hdrs, timeout_sec=2.0),
                    probe_json(session, f"{rerank_base}/v1/models", headers=llama_hdrs, timeout_sec=2.0),
                    check_comfy_status(session, timeout_sec=1.5),
                    check_audio_status(session, timeout_sec=1.5),
                )
            else:
                (b_res, comfy_res, audio_res) = await asyncio.gather(
                    probe_json(session, f"{basalt_base}/v1/models", headers=b_hdrs, timeout_sec=5.0),
                    check_comfy_status(session, timeout_sec=1.5),
                    check_audio_status(session, timeout_sec=1.5),
                )
                e_res = (503, None)
                r_res = (503, None)
            b_status, b_payload = b_res
            e_status, e_payload = e_res
            r_status, r_payload = r_res
            comfy_ok, comfy_sys_stats = comfy_res
            audio_ok, audio_health = audio_res
            if b_status != 200 or b_payload is None:
                err_status = b_status if b_status != 200 else 502
                err_body = b_payload if b_payload is not None else {"error": {"message": "basalt /v1/models unavailable"}}
                log_access(method, path, route, err_status, t0)
                return web.json_response(err_body, status=err_status)

            inst_meta = load_instance_meta(instance_meta_file)
            inst_meta_basalt_path = (
                inst_meta["basalt"]["model_path"]
                if isinstance(inst_meta.get("basalt"), dict) and isinstance(inst_meta["basalt"].get("model_path"), str)
                else ""
            )
            inst_meta_updated = str(inst_meta.get("updated_at") or "")

            raw_items = b_payload.get("data") if isinstance(b_payload.get("data"), list) else []
            first_item = raw_items[0] if raw_items and isinstance(raw_items[0], dict) else {}
            st_obj = first_item.get("status") if isinstance(first_item.get("status"), dict) else {}
            st_val = str(st_obj.get("value") or ("loaded" if (first_item and not first_item.get("asleep")) else "unloaded"))
            primary_loaded = bool(first_item) and st_val == "loaded" and not bool(first_item.get("asleep"))
            basalt_cache_key = (
                str(first_item.get("id") or ""),
                first_item.get("created"),
                primary_loaded,
                inst_meta_basalt_path,
                inst_meta_updated,
            )

            async def _read_file_meta_bounded(path_str: str) -> dict[str, Any]:
                if not path_str:
                    return {}
                try:
                    return await asyncio.wait_for(asyncio.to_thread(read_basalt_file_meta, path_str), timeout=0.8)
                except Exception:  # noqa: BLE001
                    return {}

            async def _fetch_basalt_aux() -> dict[str, Any]:
                # /v1/status, /metrics, and .basalt header read run concurrently; only probe /props when loaded.
                coros: list[Any] = [
                    probe_json(session, f"{basalt_base}/v1/status", headers=b_hdrs, timeout_sec=models_probe_timeout_sec),
                    probe_json(session, f"{basalt_base}/metrics", headers=b_hdrs, timeout_sec=models_probe_timeout_sec),
                    _read_file_meta_bounded(inst_meta_basalt_path),
                ]
                if primary_loaded:
                    coros.append(probe_json(session, f"{basalt_base}/props", headers=b_hdrs, timeout_sec=models_probe_timeout_sec))
                res = await asyncio.gather(*coros, return_exceptions=True)
                out: dict[str, Any] = {}
                if len(res) >= 1 and isinstance(res[0], tuple) and res[0][0] == 200 and isinstance(res[0][1], dict):
                    out["status"] = res[0][1]
                if len(res) >= 2 and isinstance(res[1], tuple) and res[1][0] == 200 and isinstance(res[1][1], dict):
                    out["metrics"] = res[1][1]
                if len(res) >= 3 and isinstance(res[2], dict) and res[2]:
                    out["file_meta"] = res[2]
                if len(res) >= 4 and isinstance(res[3], tuple) and res[3][0] == 200 and isinstance(res[3][1], dict):
                    out["props"] = res[3][1]
                # If /props reports a different model_path than instance_meta.json, read its header too.
                props_mpath = (
                    out["props"]["model_path"]
                    if isinstance(out.get("props"), dict) and isinstance(out["props"].get("model_path"), str)
                    else ""
                )
                if props_mpath and (props_mpath != inst_meta_basalt_path or "file_meta" not in out):
                    fmeta = await _read_file_meta_bounded(props_mpath)
                    if fmeta:
                        out["file_meta"] = fmeta
                return out

            async def _fetch_llama_props(base_url: str) -> dict[str, Any]:
                st_p, p_data = await probe_json(session, f"{base_url}/props", headers=llama_hdrs, timeout_sec=models_probe_timeout_sec)
                return p_data if (st_p == 200 and isinstance(p_data, dict)) else {}

            async def _fetch_comfy_aux() -> dict[str, Any]:
                folders = (
                    "diffusion_models",
                    "checkpoints",
                    "loras",
                    "text_encoders",
                    "vae",
                    "latent_upscale_models",
                )
                res_list = await asyncio.gather(
                    *(probe_json_any(session, f"{comfy_base}/models/{f}", timeout_sec=models_probe_timeout_sec) for f in folders),
                    return_exceptions=True,
                )
                out: dict[str, Any] = {}
                partial = False
                for fname, item in zip(folders, res_list, strict=False):
                    if isinstance(item, tuple) and len(item) == 2:
                        st_code, parsed_val = item
                        if st_code == 200 and isinstance(parsed_val, list):
                            out[fname] = parsed_val
                        elif st_code == 404:
                            # Older or mock ComfyUI lacking this folder category -> fail-open, not a transient failure
                            pass
                        else:
                            partial = True
                    else:
                        partial = True
                out["_partial"] = partial
                return out

            aux_names: list[str] = ["basalt"]
            aux_tasks: list[Any] = [
                basalt_aux_cache.get(
                    basalt_cache_key,
                    _fetch_basalt_aux,
                    is_complete=lambda d: ("status" in d and "metrics" in d and (not primary_loaded or "props" in d)),
                    partial_ttl_sec=2.0,
                )
            ]
            embed_healthy = rag_enabled and e_status == 200
            rerank_healthy = rag_enabled and r_status == 200
            comfy_healthy = comfy_enabled and comfy_ok

            if embed_healthy:
                e_first = (
                    e_payload["data"][0]
                    if isinstance(e_payload, dict) and isinstance(e_payload.get("data"), list) and e_payload["data"]
                    and isinstance(e_payload["data"][0], dict)
                    else {}
                )
                e_key = (args.embed_alias, e_first.get("created"))
                aux_names.append("embed")
                aux_tasks.append(embed_props_cache.get(e_key, lambda: _fetch_llama_props(embed_base)))
            if rerank_healthy:
                r_first = (
                    r_payload["data"][0]
                    if isinstance(r_payload, dict) and isinstance(r_payload.get("data"), list) and r_payload["data"]
                    and isinstance(r_payload["data"][0], dict)
                    else {}
                )
                r_key = (args.rerank_alias, r_first.get("created"))
                aux_names.append("rerank")
                aux_tasks.append(rerank_props_cache.get(r_key, lambda: _fetch_llama_props(rerank_base)))
            if comfy_healthy:
                c_ver = ""
                if isinstance(comfy_sys_stats, dict) and isinstance(comfy_sys_stats.get("system"), dict):
                    c_ver = str(comfy_sys_stats["system"].get("comfyui_version") or "")
                aux_names.append("comfy")
                aux_tasks.append(
                    comfy_aux_cache.get(
                        (comfy_packs, c_ver),
                        _fetch_comfy_aux,
                        is_complete=lambda d: (
                            all(k in d for k in ("diffusion_models", "checkpoints", "loras"))
                            and not bool(d.get("_partial"))
                        ),
                        partial_ttl_sec=2.0,
                    )
                )

            aux_map: dict[str, dict[str, Any]] = {}
            if aux_tasks:
                bounded_tasks = [asyncio.wait_for(t, timeout=models_aux_timeout_sec) for t in aux_tasks]
                aux_results = await asyncio.gather(*bounded_tasks, return_exceptions=True)
                for aname, aval in zip(aux_names, aux_results, strict=False):
                    if isinstance(aval, dict):
                        aux_map[aname] = aval

            b_aux = aux_map.get("basalt") or {}
            b_props = b_aux.get("props") if isinstance(b_aux.get("props"), dict) else None
            b_status_obj = b_aux.get("status") if isinstance(b_aux.get("status"), dict) else None
            b_metrics_obj = b_aux.get("metrics") if isinstance(b_aux.get("metrics"), dict) else None
            b_file_meta = b_aux.get("file_meta") if isinstance(b_aux.get("file_meta"), dict) else None

            c_probe_obj: Optional[dict[str, Any]] = None
            if comfy_healthy:
                c_probe_obj = dict(aux_map.get("comfy") or {})
                if isinstance(comfy_sys_stats, dict):
                    c_probe_obj["system_stats"] = comfy_sys_stats

            merged = merge_models_payload(
                b_payload,
                embed_healthy,
                args.embed_alias,
                rerank_healthy,
                args.rerank_alias,
                embed_payload=e_payload,
                rerank_payload=r_payload,
                comfy_ok=comfy_healthy,
                comfy_packs=comfy_packs,
                audio_ok=audio_ok,
                audio_health=audio_health,
                basalt_props=b_props,
                basalt_status=b_status_obj,
                basalt_metrics=b_metrics_obj,
                basalt_file_meta=b_file_meta,
                embed_props=aux_map.get("embed"),
                rerank_props=aux_map.get("rerank"),
                comfy_probe=c_probe_obj,
                instance_meta=inst_meta,
            )
            if any(row.get("task") == "chat" for row in merged["data"]):
                merged["data"].append({"id": "auto", "object": "model", "task": "chat", "dynamic": True, "owned_by": "g4"})
                if "models" in merged:
                    merged["models"] = list(merged["data"])
            if route == "model_retrieve":
                # Use raw_path (pre-decoding) so model IDs containing `%` are percent-decoded exactly once.
                raw_wire_path = (request.raw_path or "").split("?", 1)[0]
                if raw_wire_path.startswith("/v1/models/"):
                    raw_mid = raw_wire_path[len("/v1/models/"):]
                else:
                    raw_mid = upstream_path[len("/v1/models/"):]
                row = find_model_entry(merged, raw_mid)
                if row is None:
                    decoded = urllib.parse.unquote(raw_mid).strip("/")
                    log_access(method, path, route, 404, t0)
                    return web.json_response(
                        {
                            "error": {
                                "type": "invalid_request_error",
                                "param": "model",
                                "code": "model_not_found",
                                "message": f"The model '{decoded}' does not exist",
                            }
                        },
                        status=404,
                    )
                log_access(method, path, route, 200, t0)
                return web.json_response(row, status=200)

            log_access(method, path, "models", 200, t0)
            return web.json_response(merged, status=200)

        if route in ("embed", "rerank", "audio"):
            target_base = embed_base if route == "embed" else (rerank_base if route == "rerank" else audio_base)
            fwd_headers = filter_hop_by_hop_headers(
                request.headers, keep_host=False, drop_content_length=False
            )
            # Remove client auth headers before injecting canonical upstream bearer token.
            for hkey in [k for k in fwd_headers if k.lower() in ("authorization", "x-api-key", "cookie")]:
                del fwd_headers[hkey]
            fwd_headers["Authorization"] = f"Bearer {expected_key}"
        elif route in ("comfyui", "media_view"):
            target_base = comfy_base
            fwd_headers = filter_hop_by_hop_headers(
                request.headers, keep_host=False, drop_content_length=False
            )
            # Strip gateway auth headers, cookies, and client Origin (already verified by gateway) before forwarding to local ComfyUI.
            for hkey in [k for k in fwd_headers if k.lower() in ("authorization", "x-api-key", "x-comfy-key", "cookie", "origin", "x-g4-gateway-instance", "x-g4-media-instance")]:
                del fwd_headers[hkey]
        else:
            target_base = basalt_base
            fwd_headers = filter_hop_by_hop_headers(
                request.headers, keep_host=True, drop_content_length=False
            )
            for hkey in [k for k in fwd_headers if k.lower() == "cookie"]:
                del fwd_headers[hkey]

        target_url = f"{target_base}{upstream_path}"
        effective_query = rebuilt_view_query if rebuilt_view_query is not None else request.query_string
        if effective_query:
            target_url = f"{target_url}?{effective_query}"

        req_body: Any = None
        if method.upper() not in ("GET", "HEAD"):
            req_body = request.content

        chat_source = None
        served_alias = ""
        if is_chat:
            def reject(status: int, code: str, message: str) -> Any:
                if chat_source is not None and not isinstance(chat_source, bytearray):
                    chat_source.close()
                log_access(method, path, route, status, t0)
                return web.json_response(
                    {"error": {"type": code, "code": code, "param": "model", "message": message}},
                    status=status, headers={"X-G4-Model-Changed": "1"} if status == 503 else None,
                )

            try:
                chat_source, size, (requested, start, end) = await _read_chat(request)
            except OverflowError:
                return reject(413, "invalid_request_error", "request exceeds 512 MiB")
            except (ValueError, UnicodeError):
                return reject(400, "invalid_request_error", "specify one non-empty model, or use auto")
            except OSError:
                return reject(503, "model_unavailable", "request spool unavailable")
            try:
                served_alias, family, exact = await current_chat(session, request.headers.get("Host", ""))
            except ValueError:
                return reject(503, "model_unavailable", "cannot verify active deployment")
            except BaseException:
                if not isinstance(chat_source, bytearray):
                    chat_source.close()
                raise
            expected = request.headers.get("X-G4-Expected-Model")
            if expected and expected != (exact or served_alias):
                return reject(503, "model_unavailable", "deployment changed; refresh model catalog")
            if requested not in ("auto", served_alias, family, exact):
                if requested in _CHAT_NAMES:
                    return reject(503, "model_unavailable", "requested model is not active")
                return reject(404, "model_not_found", "unknown model")
            canonical = json.dumps(served_alias).encode()
            req_body = _chat_chunks(chat_source, start, end, canonical)
            for key in list(fwd_headers):
                if key.lower() in ("content-length", "content-encoding", "x-g4-expected-model"):
                    del fwd_headers[key]
            fwd_headers["Content-Length"] = str(size - (end - start) + len(canonical))

        is_comfy_prompt_post = (
            route == "comfyui"
            and method.upper() == "POST"
            and upstream_path.rstrip("/") in ("/prompt", "/api/prompt")
        )
        if is_comfy_prompt_post:
            _cancel_idle_unload()
            reaper_state.note_activity()
            activity_state["last_business_activity_ts"] = time.time()
            activity_state["business_requests"] = int(activity_state.get("business_requests") or 0) + 1
            comfy_state["last_family"] = ""

        prepared = False
        stream_resp: Optional[web.StreamResponse] = None
        try:
            async with session.request(
                method,
                target_url,
                headers=fwd_headers,
                data=req_body,
                allow_redirects=False,
            ) as upstream:
                if is_proxied_business_req and upstream.status not in (401, 403):
                    activity_state["last_business_activity_ts"] = time.time()
                    activity_state["business_requests"] = int(activity_state.get("business_requests") or 0) + 1
                resp_headers = filter_hop_by_hop_headers(
                    upstream.headers, keep_host=True, drop_content_length=False
                )
                if served_alias and 200 <= upstream.status < 300:
                    resp_headers["X-G4-Served-Model"] = served_alias
                stream_resp = web.StreamResponse(
                    status=upstream.status,
                    reason=upstream.reason,
                    headers=resp_headers,
                )
                await stream_resp.prepare(request)
                prepared = True
                async for chunk in upstream.content.iter_any():
                    if chunk:
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                if route in ("embed", "rerank", "audio") or upstream.status >= 400:
                    log_access(method, path, route, upstream.status, t0)
                return stream_resp
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, ConnectionResetError, BrokenPipeError) as exc:
            if prepared and stream_resp is not None:
                if stream_resp.transport is not None:
                    stream_resp.force_close()
                log_access(method, path, route, stream_resp.status, t0)
                return stream_resp
            log_access(method, path, route, 502, t0)
            return web.json_response(
                {"error": {"message": f"upstream {route} unreachable: {exc.__class__.__name__}"}},
                status=502,
            )
        finally:
            if chat_source is not None and not isinstance(chat_source, bytearray):
                chat_source.close()
            if is_comfy_prompt_post:
                _schedule_idle_unload(session)

    async def on_startup(app: "web.Application") -> None:
        connector = aiohttp.TCPConnector(
            limit=256,
            limit_per_host=128,
            keepalive_timeout=20,
            ttl_dns_cache=300,
            enable_cleanup_closed=True,
        )
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=None)
        app["http_client"] = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            auto_decompress=False,
        )
        app["comfy_sem"] = asyncio.Semaphore(1)
        app["video_jobs"] = {}
        app["bg_tasks"] = set()
        if comfy_enabled:
            restore_jobs()
        if comfy_enabled and comfy_idle_unload_sec > 0:
            reaper_task = asyncio.create_task(_comfy_idle_reaper_loop(app))
            app["bg_tasks"].add(reaper_task)
            reaper_task.add_done_callback(lambda t: app["bg_tasks"].discard(t))

    async def on_cleanup(app: "web.Application") -> None:
        nonlocal closing
        if comfy_enabled:
            checkpoint()
        closing = True
        _cancel_idle_unload()
        for cache in (basalt_aux_cache, embed_props_cache, rerank_props_cache, comfy_aux_cache):
            cache.cancel_all()
        pending_tasks = [t for t in list(app.get("bg_tasks") or ()) if not t.done()]
        for t in pending_tasks:
            t.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        client = app.get("http_client")
        if client is not None:
            await client.close()

    # Use explicit 512 MiB body cap (matching Nginx) rather than 0, because aiohttp 3.10+
    # multipart readers treat client_max_size=0 as 0-byte limit and raise HTTP 413.
    app = web.Application(client_max_size=512 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle_all)
    return app


def run_server(args: argparse.Namespace) -> int:
    try:
        from aiohttp import web
    except ImportError as exc:
        raise SystemExit(
            "[rag_gateway] FATAL: aiohttp is required to run the gateway server "
            f"(install via `uv pip install aiohttp`): {exc}"
        ) from exc

    app = build_web_app(args)
    basalt_base = args.basalt_url.rstrip("/")
    rag_enabled = not args.disable_rag
    embed_base = args.embed_url.rstrip("/")
    rerank_base = args.rerank_url.rstrip("/")
    comfy_enabled = bool(args.comfy_url and args.comfy_url.strip())
    comfy_base = (args.comfy_url or "").strip().rstrip("/")
    comfy_packs = (args.comfy_packs or "all").strip()
    meta_desc = f", meta={args.instance_meta_file}" if getattr(args, "instance_meta_file", "") else ""

    rag_desc = (
        f"embed={embed_base}[{args.embed_alias}], rerank={rerank_base}[{args.rerank_alias}]"
        if rag_enabled
        else "rag=off"
    )
    comfy_desc = f"comfyui={comfy_base}[{comfy_packs}]" if comfy_enabled else "comfyui=off"
    print(
        f"[rag-gateway] listening on http://{args.host}:{args.port} "
        f"(basalt={basalt_base}, {rag_desc}, {comfy_desc}{meta_desc})",
        flush=True,
    )
    web.run_app(app, host=args.host, port=args.port, print=None, access_log=None)
    return 0


def run_self_test() -> int:
    """Run offline self-tests covering routing, host filter, auth, CSRF origin, header filtering, and payload merges."""
    assert normalize_host("Example.COM:18060") == "example.com"
    assert normalize_host("127.0.0.1:18060") == "127.0.0.1"
    assert normalize_host("[::1]:18060") == "::1"
    assert normalize_host("[::1]") == "::1"
    assert normalize_host("") == ""

    allowed = parse_allowed_hosts_arg("gpu.example.com, 127.0.0.1, localhost, [::1]:18060")
    assert check_allowed_host("GPU.EXAMPLE.COM:443", allowed)
    assert check_allowed_host("127.0.0.1:18060", allowed)
    assert check_allowed_host("[::1]:18060", allowed)
    assert not check_allowed_host("evil.example.com", allowed)
    assert not check_allowed_host("", allowed)
    assert check_allowed_host("anything.example.com", set())

    assert check_auth({"authorization": "bearer secret-123"}, "secret-123")
    assert check_auth({"Authorization": "Bearer secret-123"}, "secret-123")
    assert check_auth({"X-API-Key": "secret-123"}, "secret-123")
    assert not check_auth({"Authorization": "Bearer wrong"}, "secret-123")
    assert not check_auth({}, "secret-123")
    assert not check_auth({"Authorization": "Bearer anything"}, "")

    # ComfyUI Cookie / Basic / Bearer auth + CSRF Origin checks
    tok = make_comfy_cookie_token("comfy-secret", issued_at=1_700_000_000)
    assert verify_comfy_cookie_token(tok, "comfy-secret", now=1_700_000_100)
    assert not verify_comfy_cookie_token(tok, "wrong-secret", now=1_700_000_100)
    assert not verify_comfy_cookie_token(tok, "comfy-secret", now=1_700_000_000 + _COMFY_COOKIE_TTL_SEC + 10)

    basic_hdr = "Basic " + base64.b64encode(b"user:comfy-secret").decode("ascii")
    assert check_comfy_auth({"Authorization": "Bearer comfy-secret"}, "comfy-secret") == (True, "header")
    assert check_comfy_auth({"Authorization": basic_hdr}, "comfy-secret") == (True, "basic")
    assert check_comfy_auth({"Cookie": f"foo=1; {_COMFY_COOKIE_NAME}={tok}"}, "comfy-secret", now=1_700_000_100) == (True, "cookie")
    assert check_comfy_auth({"Cookie": f"{_COMFY_COOKIE_NAME}=bad.token"}, "comfy-secret", now=1_700_000_100) == (False, "none")
    # Cookie must NOT authorize Basalt/RAG API check_auth
    assert not check_auth({"Cookie": f"{_COMFY_COOKIE_NAME}={tok}"}, "comfy-secret")

    assert check_cookie_origin({"Host": "gpu.example.com", "Origin": "https://gpu.example.com"}, allowed)
    assert check_cookie_origin(
        {"Host": "127.0.0.1", "X-Forwarded-Host": "gpu.example.com", "Origin": "https://gpu.example.com"},
        allowed,
    )
    assert not check_cookie_origin(
        {"Host": "127.0.0.1", "X-Forwarded-Host": "bot.example.com", "Origin": "https://bot.example.com"},
        allowed,
    )
    assert not check_cookie_origin({"Host": "gpu.example.com", "Origin": "https://evil.example.com"}, allowed)
    assert not check_cookie_origin({"Host": "gpu.example.com"}, allowed)
    assert not check_cookie_origin({"Host": "gpu.example.com", "Origin": "https://sub.gpu.example.com"}, allowed)

    assert sanitize_next_path("/?foo=1") == "/?foo=1"
    assert sanitize_next_path("//evil.com") == "/"
    assert sanitize_next_path("https://evil.com") == "/"
    assert sanitize_next_path("/_comfy_auth/login") == "/"

    # Classic RAG-only routing (comfy_enabled=False)
    assert resolve_route("GET", "/health") == ("health", "/health")
    assert resolve_route("GET", "/v1/health", rag_enabled=True, comfy_enabled=True) == ("health", "/health")
    assert resolve_route("GET", "/v1/sys/hw", rag_enabled=True, comfy_enabled=True) == ("sys_hw", "/v1/sys/hw")
    assert resolve_route("GET", "/v1/sys/logs?target=basalt&lines=20", rag_enabled=False, comfy_enabled=True) == ("sys_logs", "/v1/sys/logs")
    assert resolve_route("POST", "/v1/sys/hw", rag_enabled=True, comfy_enabled=True) == ("basalt", "/v1/sys/hw")
    assert resolve_route("GET", "/v1/models") == ("models", "/v1/models")
    assert resolve_route("POST", "/v1/models") == ("basalt", "/v1/models")

    # Bounded tail & log collection + secret redaction self-test
    import tempfile as _tf
    with _tf.TemporaryDirectory() as _td:
        _ld = Path(_td)
        (_ld / "basalt_server.log").write_text(
            "line1 Bearer supersecret123\nline2 token=my_secret_tok\nline3 Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt\n",
            encoding="utf-8",
        )
        _logs = collect_sys_logs("basalt", 2, log_dir=_ld, extra_secrets=("my_secret_tok",))
        assert _logs is not None
        assert "line1" not in _logs
        assert "my_secret_tok" not in _logs
        assert "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt" in _logs
        assert collect_sys_logs("../etc/passwd", 10, log_dir=_ld) is None
        _hw = collect_sys_hw(work_dir=_ld, default_port=18060)
        assert _hw["ok"] is True and _hw["status"] == "online" and "host" in _hw and "services" in _hw
    assert is_local_sys_request({"Host": "127.0.0.1:18095"})
    assert is_local_sys_request({"Host": "localhost:18060"})
    assert not is_local_sys_request({"Host": "gpu.example.com"})
    assert not is_local_sys_request({"Host": "127.0.0.1:18095", "CF-Connecting-IP": "1.2.3.4"})
    assert not is_local_sys_request({"Host": "127.0.0.1:18095", "X-Forwarded-For": "1.2.3.4"})
    assert resolve_route("POST", "/v1/embeddings") == ("embed", "/v1/embeddings")
    assert resolve_route("POST", "/embeddings") == ("embed", "/v1/embeddings")
    assert resolve_route("GET", "/embeddings", rag_enabled=True, comfy_enabled=False) == ("embed", "/v1/embeddings")
    assert resolve_route("POST", "/embedding") == ("embed", "/embedding")
    assert resolve_route("POST", "/v1/rerank") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/v1/reranking") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/rerank") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/reranking") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/v1/chat/completions") == ("basalt", "/v1/chat/completions")
    assert resolve_route("POST", "/v1/messages") == ("basalt", "/v1/messages")

    # Unified Basalt + RAG + ComfyUI routing (comfy_enabled=True)
    assert resolve_route("GET", "/", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/")
    assert resolve_route("GET", "/ws", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/ws")
    assert resolve_route("POST", "/prompt", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/prompt")
    assert resolve_route("POST", "/api/prompt", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/api/prompt")
    assert resolve_route("GET", "/system_stats", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/system_stats")
    assert resolve_route("GET", "/models", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/models")
    assert resolve_route("GET", "/models/checkpoints", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/models/checkpoints")
    assert resolve_route("GET", "/embeddings", rag_enabled=True, comfy_enabled=True) == ("comfyui", "/embeddings")
    assert resolve_route("POST", "/embeddings", rag_enabled=True, comfy_enabled=True) == ("embed", "/v1/embeddings")
    assert resolve_route("POST", "/v1/embeddings", rag_enabled=True, comfy_enabled=True) == ("embed", "/v1/embeddings")
    assert resolve_route("POST", "/v1/chat/completions", rag_enabled=True, comfy_enabled=True) == ("basalt", "/v1/chat/completions")
    assert resolve_route("GET", "/metrics", rag_enabled=True, comfy_enabled=True) == ("basalt", "/metrics")
    assert resolve_route("GET", "/api/state/stream", rag_enabled=True, comfy_enabled=True) == ("basalt", "/api/state/stream")
    assert resolve_route("GET", "/_comfy_auth/login", rag_enabled=True, comfy_enabled=True) == ("comfy_auth", "/_comfy_auth/login")
    # OpenAI-compatible media routes (active only when comfy_enabled=True)
    assert resolve_route("POST", "/v1/images/generations", rag_enabled=True, comfy_enabled=True) == ("images_gen", "/v1/images/generations")
    assert resolve_route("POST", "/v1/images/edits", rag_enabled=True, comfy_enabled=True) == ("images_edit", "/v1/images/edits")
    assert resolve_route("POST", "/v1/videos/generations", rag_enabled=True, comfy_enabled=True) == ("videos_gen", "/v1/videos/generations")
    assert resolve_route("GET", "/v1/videos/generations/pid-123", rag_enabled=True, comfy_enabled=True) == ("videos_poll", "/v1/videos/generations/pid-123")
    assert resolve_route("DELETE", "/v1/videos/generations/pid-123", rag_enabled=True, comfy_enabled=True) == ("videos_cancel", "/v1/videos/generations/pid-123")
    assert resolve_route("POST", "/v1/videos/generations/pid-123/cancel", rag_enabled=True, comfy_enabled=True) == ("videos_cancel", "/v1/videos/generations/pid-123/cancel")
    assert resolve_route("POST", "/v1/images/generations", rag_enabled=True, comfy_enabled=False) == ("basalt", "/v1/images/generations")
    # ComfyUI-only mode (rag_enabled=False, comfy_enabled=True)
    assert resolve_route("POST", "/v1/embeddings", rag_enabled=False, comfy_enabled=True) == ("basalt", "/v1/embeddings")
    assert resolve_route("GET", "/", rag_enabled=False, comfy_enabled=True) == ("comfyui", "/")

    assert is_websocket_upgrade({"Upgrade": "websocket", "Connection": "keep-alive, Upgrade"})
    assert not is_websocket_upgrade({"Connection": "keep-alive"})
    assert is_browser_html_request("GET", "/", {"Accept": "text/html,application/xhtml+xml"})
    assert not is_browser_html_request("GET", "/system_stats", {"Accept": "application/json"})
    assert not is_browser_html_request("POST", "/prompt", {"Accept": "text/html"})

    filtered = filter_hop_by_hop_headers(
        {
            "Host": "gpu.example.com",
            "Connection": "keep-alive, X-Custom-Hop",
            "X-Custom-Hop": "drop-me",
            "Transfer-Encoding": "chunked",
            "Content-Type": "application/json",
            "Content-Length": "42",
        },
        keep_host=False,
        drop_content_length=True,
    )
    assert "Host" not in filtered
    assert "Connection" not in filtered
    assert "X-Custom-Hop" not in filtered
    assert "Transfer-Encoding" not in filtered
    assert "Content-Length" not in filtered
    assert filtered.get("Content-Type") == "application/json"

    kept_host = filter_hop_by_hop_headers({"Host": "gpu.example.com", "Authorization": "Bearer k"}, keep_host=True)
    assert kept_host["Host"] == "gpu.example.com"
    assert kept_host["Authorization"] == "Bearer k"

    merged_models = merge_models_payload(
        {"object": "list", "data": [{"id": "qwen4", "object": "model", "owned_by": "basalt"}]},
        True,
        "qwen3-embed",
        True,
        "qwen3-rerank",
        embed_payload={"data": [{"id": "qwen3-embed", "object": "model", "owned_by": "llamacpp"}]},
    )
    ids = [m["id"] for m in merged_models["data"]]
    assert ids == ["qwen4", "qwen3-embed", "qwen3-rerank"], f"unexpected merged ids: {ids}"

    merged_with_comfy = merge_models_payload(
        {"object": "list", "data": [{"id": "qwen4", "object": "model", "owned_by": "basalt"}]},
        True,
        "qwen3-embed",
        True,
        "qwen3-rerank",
        comfy_ok=True,
        comfy_packs="all",
    )
    assert [m["id"] for m in merged_with_comfy["data"]] == [
        "qwen4",
        "qwen3-embed",
        "qwen3-rerank",
        "qwen-image-2.1",
        "ltx-2.5-uncensored",
    ]
    merged_qwen_only = merge_models_payload(
        {"object": "list", "data": [{"id": "qwen4"}]},
        False,
        "qwen3-embed",
        False,
        "qwen3-rerank",
        comfy_ok=True,
        comfy_packs="qwen_image",
    )
    assert [m["id"] for m in merged_qwen_only["data"]] == ["qwen4", "qwen-image-2.1"]
    # Legacy pack migration: krea2 -> qwen_image, chroma -> qwen_image_unc; illustrious & anima are first-class packs
    assert _expand_comfy_packs("krea2") == ["qwen_image"]
    assert _expand_comfy_packs("chroma,illustrious") == ["qwen_image_unc", "illustrious"]
    assert _expand_comfy_packs("anime_silent") == ["anima", "illustrious", "noobai", "wan22_hq"]
    assert _expand_comfy_packs("anime_audio") == ["anima", "illustrious", "noobai", "ltx25_unc"]
    assert _wan_portrait_720(_expand_comfy_packs("anime_silent")) is True
    assert _wan_portrait_720(_expand_comfy_packs("anime_audio")) is False

    dedup_models = merge_models_payload(
        {"object": "list", "data": [{"id": "qwen4"}, {"id": "qwen3-embed"}]},
        True,
        "qwen3-embed",
        False,
        "qwen3-rerank",
    )
    assert [m["id"] for m in dedup_models["data"]] == ["qwen4", "qwen3-embed"]

    h_status, h_payload = merge_health_payload(
        200,
        json.dumps({"status": "ok", "loaded": True, "max_context": 1048576}),
        True,
        "qwen3-embed",
        False,
        "qwen3-rerank",
        rag_enabled=True,
        comfy_enabled=True,
        comfy_ok=True,
        comfy_packs="all",
    )
    assert h_status == 200
    assert h_payload["status"] == "ok"
    assert h_payload["max_context"] == 1048576
    assert h_payload["rag"] == {
        "enabled": True,
        "embed": {"ok": True, "alias": "qwen3-embed"},
        "rerank": {"ok": False, "alias": "qwen3-rerank"},
    }
    assert h_payload["comfyui"] == {
        "enabled": True,
        "ok": True,
        "packs": "all",
        "h3_precision": catalog.PRECISION,
    }

    h_status2, h_payload2 = merge_health_payload(
        200,
        {"status": "ok"},
        False,
        "qwen3-embed",
        False,
        "qwen3-rerank",
        rag_enabled=False,
        comfy_enabled=True,
        comfy_ok=True,
        comfy_packs="qwen_image",
    )
    assert h_status2 == 200
    assert h_payload2["rag"] == {"enabled": False}
    assert h_payload2["comfyui"] == {
        "enabled": True,
        "ok": True,
        "packs": "qwen_image",
        "h3_precision": catalog.PRECISION,
    }

    h_status3, h_payload3 = merge_health_payload(
        200,
        {"status": "ok"},
        False,
        "qwen3-embed",
        False,
        "qwen3-rerank",
        rag_enabled=False,
        comfy_enabled=False,
    )
    assert h_status3 == 200
    assert h_payload3["rag"] == {"enabled": False}
    assert h_payload3["comfyui"] == {"enabled": False, "ok": False}
    assert "packs" not in h_payload3["comfyui"]

    # Pack expansion & backend routing checks
    assert resolve_route("GET", "/v1/loras", rag_enabled=False, comfy_enabled=True) == ("loras_list", "/v1/loras")
    assert _comfy_model_ids_for_packs("adult") == ["qwen-image-2.1-uncensored", "noobai-xl", "wan2.2-hq"]
    assert _comfy_model_ids_for_packs("adult_fp8") == ["qwen-image-2.1-uncensored", "noobai-xl", "wan2.2-hq"]
    assert _comfy_model_ids_for_packs("adult_img") == ["qwen-image-2.1-uncensored", "noobai-xl"]
    assert _expand_comfy_packs("ltx25") == ["ltx25_unc"]
    assert _expand_comfy_packs("wan22_fp8") == ["wan22_hq"]
    assert resolve_image_backend("auto", _expand_comfy_packs("adult")) == ("qwen_image_unc", "qwen-image-2.1-uncensored")
    assert resolve_image_backend("anime", _expand_comfy_packs("adult")) == ("noobai", "noobai-xl")
    assert resolve_image_backend("anime", ["noobai", "wan22_hq"]) == ("noobai", "noobai-xl")
    assert resolve_image_backend("anime", _expand_comfy_packs("anime_silent")) == ("illustrious", "wai-illustrious")
    assert resolve_image_backend("auto", _expand_comfy_packs("anime_silent")) == ("illustrious", "wai-illustrious")
    assert resolve_image_backend("anima", _expand_comfy_packs("anime_silent")) == ("anima", "anima")
    assert resolve_image_backend("wai", _expand_comfy_packs("anime_silent")) == ("illustrious", "wai-illustrious")
    # Prompt auto-compile decision & output cleaning checks
    assert _needs_prompt_compile("anima", "JK女高中生天台夕阳写真") is True
    assert _needs_prompt_compile("illustrious", "白衬衫黑丝百褶裙") is True
    assert _needs_prompt_compile("noobai", "猫耳少女") is True
    assert _needs_prompt_compile("ltx25_unc", "少女转身微笑，风吹起长发") is True
    assert _needs_prompt_compile("wan22_hq", "少女转身微笑", lora_preset="anime_nsfw") is True
    assert _needs_prompt_compile("wan22_hq", "少女转身微笑", lora_preset="") is False
    assert _needs_prompt_compile("qwen_image_unc", "夜市霓虹招牌") is False
    assert _needs_prompt_compile("anima", "1girl, rooftop sunset") is False
    assert _needs_prompt_compile("anima", "JK女高中生", raw_prompt=True) is False
    assert _clean_compiled_prompt("<think>thinking...</think>\n```text\nPrompt: \"1girl, solo, rooftop, sunset\"\n```") == "1girl, solo, rooftop, sunset"
    assert _clean_compiled_prompt("完全没有翻译的纯中文输出") == ""
    assert resolve_image_backend("realistic", ["qwen_image_unc", "wan22_hq"]) == ("qwen_image_unc", "qwen-image-2.1-uncensored")
    assert resolve_image_backend("photo", ["qwen_image", "ltx25_unc"]) == ("qwen_image", "qwen-image-2.1")
    assert resolve_image_backend("auto", _expand_comfy_packs("all")) == ("qwen_image", "qwen-image-2.1")
    assert resolve_image_backend("auto", ["qwen_image_unc", "ltx25_unc"]) == ("qwen_image_unc", "qwen-image-2.1-uncensored")
    assert resolve_video_backend("auto", _expand_comfy_packs("adult")) == ("wan22_hq", "wan2.2-hq")
    assert resolve_video_backend("auto", _expand_comfy_packs("anime_silent")) == ("wan22_hq", "wan2.2-hq")
    assert resolve_video_backend("auto", _expand_comfy_packs("anime_audio")) == ("ltx25_unc", "ltx-2.5-uncensored")
    assert resolve_video_backend("auto", _expand_comfy_packs("all")) == ("ltx25_unc", "ltx-2.5-uncensored")
    assert resolve_video_backend("auto", ["qwen_image_unc", "ltx25_unc"]) == ("ltx25_unc", "ltx-2.5-uncensored")
    for bad_img_model in ("flux-dev", "midjourney-v7", "unknown-model", "krea2", "chroma", "zimage"):
        try:
            resolve_image_backend(bad_img_model, _expand_comfy_packs("adult"))
            raise AssertionError(f"expected ValueError for unknown image model {bad_img_model}")
        except ValueError:
            pass
    for bad_vid_model in ("veo-9", "kling-unknown", "unknown-video", "wan2.2-fp8", "wan22_fp8"):
        try:
            resolve_video_backend(bad_vid_model, _expand_comfy_packs("adult"))
            raise AssertionError(f"expected ValueError for unknown video model {bad_vid_model}")
        except ValueError:
            pass

    # Strict _opt_int / _opt_float validation checks
    assert _opt_int({"n": "3"}, "n") == 3
    assert _opt_float({"cfg": "3.5"}, "cfg") == 3.5
    for bad_int in (True, False, [1], {"a": 1}, "nan", 1.5):
        try:
            _opt_int(bad_int)
            raise AssertionError(f"expected ValueError from _opt_int({bad_int!r})")
        except ValueError:
            pass
    for bad_flt in (True, False, "nan", "inf", "-inf", float("nan"), float("inf"), [1.0]):
        try:
            _opt_float(bad_flt)
            raise AssertionError(f"expected ValueError from _opt_float({bad_flt!r})")
        except ValueError:
            pass

    # _prune_video_jobs preserves all active queued/running/cancelling jobs while evicting oldest terminal records
    prune_map: dict[str, dict[str, Any]] = {
        "vid_run_old": {"status": "running", "created": 10},
        "vid_queue_old": {"status": "queued", "created": 11},
        "vid_done_1": {"status": "completed", "created": 20},
        "vid_fail_2": {"status": "failed", "created": 30},
        "vid_canc_3": {"status": "cancelled", "created": 40},
        "vid_done_4": {"status": "completed", "created": 50},
    }
    evicted = _prune_video_jobs(prune_map, max_entries=3)
    assert evicted == 3
    assert set(prune_map.keys()) == {"vid_run_old", "vid_queue_old", "vid_done_4"}

    # Secondary VAE/CLIP weight readiness check (fail-closed when secondary folder probed and missing a weight)
    qi_missing_vae = build_comfy_model_entry(
        "qwen_image_unc",
        ["qwen_image_unc"],
        comfy_probe={
            "diffusion_models": [comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_UNET],
            "text_encoders": [comfy_workflows.DEFAULT_QWEN_IMAGE_CLIP],
            "vae": [],
        },
    )
    assert qi_missing_vae["comfyui"]["assets_ready"] is False
    assert _comfy_model_ids_for_packs("anime") == ["noobai-xl", "wan2.2-hq"]
    assert _comfy_model_ids_for_packs("photo") == ["qwen-image-2.1-uncensored", "wan2.2-hq"]
    assert resolve_image_backend("auto", _expand_comfy_packs("anime")) == ("noobai", "noobai-xl")
    assert resolve_image_backend("auto", _expand_comfy_packs("photo")) == ("qwen_image_unc", "qwen-image-2.1-uncensored")
    assert resolve_image_backend("anime", _expand_comfy_packs("adult")) == ("noobai", "noobai-xl")
    assert resolve_image_backend("noobai", _expand_comfy_packs("anime")) == ("noobai", "noobai-xl")
    wan_c = build_comfy_model_entry("wan22_hq", ["noobai", "wan22_hq"])
    assert wan_c["parameters"]["default_width"] == 720 and wan_c["parameters"]["default_height"] == 1280
    assert wan_c["parameters"]["default_first_frame_model"] == "noobai-xl"
    wan_d = build_comfy_model_entry("wan22_hq", ["qwen_image_unc", "wan22_hq"])
    assert wan_d["parameters"]["default_width"] == 720 and wan_d["parameters"]["default_height"] == 1280
    assert wan_d["parameters"]["default_first_frame_model"] == "qwen-image-2.1-uncensored"
    wan_b = build_comfy_model_entry("wan22_hq", ["qwen_image_unc", "noobai", "wan22_hq"])
    assert wan_b["parameters"]["default_width"] == 832 and wan_b["parameters"]["default_height"] == 480
    assert _wan_portrait_720(["wan22_hq"])
    assert _wan_portrait_720(["noobai", "wan22_hq"]) and _wan_portrait_720(["qwen_image_unc", "wan22_hq"])
    assert not _wan_portrait_720(["qwen_image_unc", "noobai", "wan22_hq"])
    assert not _wan_portrait_720(["wan22_hq", "ltx25_unc"])

    # Installed-pack validation checks (prevents broken LTX-2.5 workflows on Plan B instances)
    validate_requested_comfy_pack("wan22_hq", "wan2.2-hq", _expand_comfy_packs("adult"), media_kind="video")
    validate_requested_comfy_pack("qwen_image_unc", "qwen-image-2.1-uncensored", _expand_comfy_packs("adult"), media_kind="image")
    validate_requested_comfy_pack("ltx25_unc", "ltx-2.5-uncensored", [], media_kind="video")  # standalone graceful degrade
    try:
        validate_requested_comfy_pack("ltx25_unc", "ltx-2.5-uncensored", _expand_comfy_packs("adult"), media_kind="video")
        raise AssertionError("expected ValueError for uninstalled ltx25_unc on Plan B")
    except ValueError as exc:
        assert "wan2.2-hq" in str(exc) and "ltx-2.5-uncensored" in str(exc)
    try:
        validate_requested_comfy_pack("qwen_image", "qwen-image-2.1", _expand_comfy_packs("adult"), media_kind="image")
        raise AssertionError("expected ValueError for uninstalled qwen_image on Plan B")
    except ValueError as exc:
        assert "qwen-image-2.1-uncensored" in str(exc) and "qwen-image-2.1" in str(exc)

    # Idle-VRAM reaper state machine & /system_stats parser checks
    assert _extract_comfy_torch_vram_bytes({"devices": [{"torch_vram_total": 28_000_000_000}]}) == 28_000_000_000
    assert _extract_comfy_torch_vram_bytes({"devices": []}) == 0
    r_state = _ComfyIdleReaperState(threshold_bytes=512 * 1024 * 1024, growth_rearm_bytes=256 * 1024 * 1024)
    gb = 1024 * 1024 * 1024
    assert not r_state.observe(100.0, queue_idle=False, torch_reserved_bytes=28 * gb, idle_unload_sec=60)
    assert not r_state.observe(110.0, queue_idle=True, torch_reserved_bytes=28 * gb, idle_unload_sec=60)
    assert not r_state.observe(169.0, queue_idle=True, torch_reserved_bytes=28 * gb, idle_unload_sec=60)
    assert r_state.observe(170.0, queue_idle=True, torch_reserved_bytes=28 * gb, idle_unload_sec=60)
    # Post-free residual above threshold (e.g. 600 MiB custom node cache) must NOT spam /free.
    r_state.mark_freed(600 * 1024 * 1024)
    assert not r_state.observe(240.0, queue_idle=True, torch_reserved_bytes=600 * 1024 * 1024, idle_unload_sec=60)
    assert not r_state.observe(300.0, queue_idle=True, torch_reserved_bytes=700 * 1024 * 1024, idle_unload_sec=60)
    # A new model load (+5 GiB) re-arms cleanly and triggers after idle_unload_sec.
    assert not r_state.observe(310.0, queue_idle=True, torch_reserved_bytes=6 * gb, idle_unload_sec=60)
    assert r_state.observe(371.0, queue_idle=True, torch_reserved_bytes=6 * gb, idle_unload_sec=60)

    # /v1/models trailing slash, HEAD, and /v1/models/{id} routing (without colliding with ComfyUI /models/*)
    assert resolve_route("GET", "/v1/models/") == ("models", "/v1/models")
    assert resolve_route("HEAD", "/v1/models") == ("models", "/v1/models")
    assert resolve_route("GET", "/v1/models/qwen4") == ("model_retrieve", "/v1/models/qwen4")
    assert resolve_route("HEAD", "/v1/models/qwen4") == ("model_retrieve", "/v1/models/qwen4")
    assert resolve_route("GET", "/v1/models/org%2Fmodel") == ("model_retrieve", "/v1/models/org%2Fmodel")
    assert resolve_route("GET", "/v1/models/qwen4", rag_enabled=False, comfy_enabled=True) == (
        "model_retrieve",
        "/v1/models/qwen4",
    )
    assert resolve_route("GET", "/models/loras", rag_enabled=False, comfy_enabled=True) == ("comfyui", "/models/loras")

    # Filename quant / PLE / variant inference
    assert _infer_quant_from_filename("Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt") == "NVFP4"
    assert _infer_ple_quant_from_filename("Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt") == "Q8_0"
    assert _infer_quant_from_filename("Qwen4-35B-A3B-MXFP8.basalt") == "MXFP8"
    assert _infer_quant_from_filename("Qwen3-Embedding-4B-Q6_K.gguf") == "Q6_K"
    assert _infer_quant_from_filename("Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt") == "NVFP4"
    assert _infer_ple_quant_from_filename("Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt") == "Q8_0"
    assert _infer_model_variant("Swift-Qwen4-35B-A3B-Heretic-NVFP4-Q8PLE-Multilingual-Fix.basalt", "CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt") == "swift-heretic"
    assert _infer_model_variant("Swift-Qwen4-35B-A3B-MXFP8.basalt", "ukisai/Swift-Qwen4-35B-A3B-Basalt") == "swift"
    assert _infer_model_variant("Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt", "nokeepai/Qwen4-35B-A3B-Unbound-Basalt") == "unbound"
    assert _infer_model_variant("Qwen4-35B-A3B-MXFP8.basalt", "jesdga/Qwen4-35B-A3B-Basalt") == "official"
    assert _infer_model_variant("Custom-Model.basalt", "someone/custom") == ""

    # .basalt v2 binary header reader: truncated / wrong-version fail-open + recovery on atomic replace + instance_meta reload
    import tempfile

    with tempfile.TemporaryDirectory(prefix="rag_gw_test_") as td:
        td_path = Path(td)
        basalt_f = td_path / "test.basalt"
        basalt_f.write_bytes(b"SHORT")
        assert read_basalt_file_meta(str(basalt_f)) == {}

        # Non-v2 version must fail open without sticky negative cache
        bad_hdr = _BASALT_HEADER_STRUCT.pack(_BASALT_FILE_MAGIC, 1, 1, _BASALT_HEADER_BYTES + 16, b"\0" * 40)
        basalt_f.write_bytes(bad_hdr + b"\0" * (_BASALT_HEADER_BYTES - len(bad_hdr) + 16))
        assert read_basalt_file_meta(str(basalt_f)) == {}

        # Atomically replace with a valid synthetic v2 .basalt file
        meta_json = json.dumps(
            {
                "name": "Qwen4-35B-A3B",
                "gguf_kv": {
                    "general.architecture": "qwen4exp",
                    "qwen4exp.context_length": 1048576,
                    "qwen4exp.block_count": 40,
                    "qwen4exp.embedding_length": 2048,
                    "qwen4exp.attention.head_count": 16,
                    "qwen4exp.attention.head_count_kv": 2,
                    "qwen4exp.expert_count": 256,
                    "qwen4exp.expert_used_count": 8,
                    "qwen4exp.vocab_size": 248320,
                },
            }
        ).encode("utf-8")
        meta_off = _BASALT_HEADER_BYTES
        total_len = meta_off + len(meta_json)
        hdr = bytearray(_BASALT_HEADER_BYTES)
        _BASALT_HEADER_STRUCT.pack_into(hdr, 0, _BASALT_FILE_MAGIC, 2, 3, total_len, b"\0" * 40)
        _BASALT_ENTRY_STRUCT.pack_into(hdr, _BASALT_HEADER_STRUCT.size, b"meta", meta_off, len(meta_json), b"\0" * 32, b"\0" * 16)
        _BASALT_ENTRY_STRUCT.pack_into(
            hdr, _BASALT_HEADER_STRUCT.size + _BASALT_ENTRY_STRUCT.size, b"vision/mmproj", meta_off, 0, b"\0" * 32, b"\0" * 16
        )
        _BASALT_ENTRY_STRUCT.pack_into(
            hdr, _BASALT_HEADER_STRUCT.size + 2 * _BASALT_ENTRY_STRUCT.size, b"dflash2", meta_off, 0, b"\0" * 32, b"\0" * 16
        )
        tmp_f = td_path / "test.basalt.tmp"
        tmp_f.write_bytes(bytes(hdr) + meta_json)
        os.replace(tmp_f, basalt_f)

        fmeta = read_basalt_file_meta(str(basalt_f))
        assert fmeta["model_name"] == "Qwen4-35B-A3B"
        assert fmeta["architecture"] == "qwen4exp"
        assert fmeta["n_layer"] == 40 and fmeta["n_expert"] == 256 and fmeta["n_expert_used"] == 8
        assert fmeta["n_vocab"] == 248320 and fmeta["file_size_bytes"] == total_len
        assert fmeta["has_vision_mmproj"] is True and fmeta["has_dflash2"] is True

        # instance_meta.json stat-cache reload test
        im_path = td_path / "instance_meta.json"
        im_path.write_text(json.dumps({"basalt": {"alias": "qwen4", "kv_dtype": "int8"}}), encoding="utf-8")
        assert load_instance_meta(str(im_path))["basalt"]["kv_dtype"] == "int8"
        im_path.write_text(
            json.dumps({"basalt": {"alias": "qwen4", "kv_dtype": "nvfp4", "hf_repo": "nokeepai/Qwen4-35B-A3B-Unbound-Basalt"}}),
            encoding="utf-8",
        )
        assert load_instance_meta(str(im_path))["basalt"]["kv_dtype"] == "nvfp4"

    # Full enriched /v1/models merge: Basalt + RAG + Plan B ComfyUI + top-level `models` sync
    sample_inst_meta = {
        "basalt": {
            "alias": "qwen4",
            "model_source": "hf",
            "hf_repo": "nokeepai/Qwen4-35B-A3B-Unbound-Basalt",
            "weight_file": "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt",
            "model_path": "/content/work/Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt",
            "max_context": 1048576,
            "kv_dtype": "nvfp4",
            "vision_mode": "dynamic",
            "drafter": "dflash2",
            "max_running": 2,
            "fit_max_tokens": True,
            "answer_room": 0,
            "more_samplers": True,
            "vram_reserve_mib": 43008,
            "kv_pool": "1048576",
            "ram_reserve_mib": 24576,
            "checkpoint_pool_mib": 12288,
            "conversation_cache_mib": 16384,
            "conversation_cache_slots": 12,
        },
        "rag": {
            "enabled": True,
            "profile": "compact",
            "ctx_size": 8192,
            "batch_size": 4096,
            "ubatch_size": 4096,
            "parallel": 2,
            "embed": {
                "alias": "qwen3-embed",
                "hf_repo": "Qwen/Qwen3-Embedding-4B-GGUF",
                "weight_file": "Qwen3-Embedding-4B-Q6_K.gguf",
                "pooling": "last",
            },
            "rerank": {
                "alias": "qwen3-rerank",
                "hf_repo": "Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp",
                "weight_file": "Qwen3-Reranker-4B-Q6_K.gguf",
                "pooling": "rank",
            },
        },
        "comfyui": {
            "enabled": True,
            "packs": "adult",
            "active_packs": ["qwen_image_unc", "noobai", "wan22_hq"],
            "reserve_vram_gib": 4.0,
            "idle_unload_sec": 60,
        },
    }
    enriched = merge_models_payload(
        {
            "object": "list",
            "data": [
                {
                    "id": "qwen4",
                    "object": "model",
                    "created": 1797058035,
                    "owned_by": "basalt",
                    "status": {"value": "loaded"},
                    "asleep": False,
                    "meta": {"n_ctx": 1048576},
                    "architecture": {"input_modalities": ["text", "image", "video"], "output_modalities": ["text"]},
                    "reasoning": {"supported_efforts": ["max", "xhigh", "high", "medium", "low", "none"]},
                    "basalt": {"gpus": 1, "kv": "nvfp4", "slots": 2, "video": True},
                    "context_length": 1048576,
                }
            ],
            "models": [{"id": "qwen4"}],
        },
        True,
        "qwen3-embed",
        True,
        "qwen3-rerank",
        embed_payload={
            "data": [
                {
                    "id": "qwen3-embed",
                    "object": "model",
                    "owned_by": "llamacpp",
                    "meta": {"n_ctx": 4096, "n_ctx_train": 32768, "n_embd": 2560, "n_params": 4022468096, "size": 3300000000},
                }
            ]
        },
        rerank_payload={
            "data": [
                {
                    "id": "qwen3-rerank",
                    "object": "model",
                    "owned_by": "llamacpp",
                    "meta": {"n_ctx": 4096, "n_ctx_train": 32768, "n_params": 4022468096, "size": 3300000000},
                }
            ]
        },
        comfy_ok=True,
        comfy_packs="adult",
        basalt_props={
            "model_alias": "qwen4",
            "model_path": "/content/work/Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt",
            "total_slots": 2,
            "default_generation_settings": {
                "n_ctx": 1048576,
                "params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "n_predict": -1},
            },
            "modalities": {"vision": True, "video": True},
            "chat_template_caps": {
                "supports_tool_calls": True,
                "supports_parallel_tool_calls": True,
                "supports_reasoning_effort": True,
                "supports_system_role": True,
                "supports_preserve_reasoning": True,
            },
            "basalt": {"version": "0.7.3", "capabilities": ["answer_now", "logprobs", "documents", "video"]},
        },
        basalt_status={
            "model": "qwen4",
            "engine": "0.7.3",
            "context": {"native": 1048576, "max_positions": 1048576, "elastic_kv_ceiling": 2097152},
            "concurrency": {"serving": 2, "requested": 2},
            "structured_output": {"formats": ["json_object", "json_schema"], "constrained_decoding": True},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": True, "available": True},
            "machine": {"gpu": {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "total_mib": 97887.0}},
        },
        basalt_metrics={
            "engine": {
                "model": "qwen4",
                "quant": "NVFP4",
                "version": "0.7.3",
                "commit": "35b7a4bb42",
                "kv": "nvfp4",
                "batch_slots": 2,
                "spec": 8,
                "expert_slots": 10240,
                "expert_total": 10240,
                "spill": None,
                "logit_bias": 248320,
                "conversation_cache_mib": 16384,
                "conversation_cache_slots": 12,
            },
            "hardware_static": {"gpus": [{"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}], "cuda": "13.0"},
        },
        basalt_file_meta=fmeta,
        embed_props={"total_slots": 2, "model_path": "/content/work/Qwen3-Embedding-4B-Q6_K.gguf"},
        rerank_props={"total_slots": 2, "model_path": "/content/work/Qwen3-Reranker-4B-Q6_K.gguf"},
        comfy_probe={
            "system_stats": {"system": {"comfyui_version": "0.3.99"}},
            "diffusion_models": [
                comfy_workflows.DEFAULT_QWEN_IMAGE_UNC_UNET,
                comfy_workflows.DEFAULT_WAN22_I2V_HIGH_FP16,
                comfy_workflows.DEFAULT_WAN22_I2V_LOW_FP16,
            ],
            "checkpoints": [comfy_workflows.DEFAULT_NOOBAI_CKPT],
            "loras": ["style_a.safetensors", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"],
        },
        instance_meta=sample_inst_meta,
    )
    assert enriched["models"] == enriched["data"], "top-level `models` must match `data`"
    assert "/content/work" not in json.dumps(enriched), "internal host filesystem path leaked into /v1/models"
    # Verify upstream root/meta.model_path host path sanitization
    sanitized_row = enrich_llama_model_entry(
        {"id": "qwen3-embed", "root": "/content/work/Qwen3-Embedding-4B-Q6_K.gguf", "meta": {"model_path": "/content/work/Qwen3-Embedding-4B-Q6_K.gguf"}},
        role="embed",
    )
    assert "/content/work" not in json.dumps(sanitized_row)
    assert sanitized_row["root"] == "Qwen3-Embedding-4B-Q6_K.gguf"
    assert sanitized_row["meta"]["model_path"] == "Qwen3-Embedding-4B-Q6_K.gguf"
    by_id = {m["id"]: m for m in enriched["data"]}
    q = by_id["qwen4"]
    assert q["max_model_len"] == 1048576 and q["context_length"] == 1048576
    assert q["meta"]["elastic_kv_ceiling"] == 2097152 and q["meta"]["n_layer"] == 40 and q["meta"]["n_expert"] == 256
    assert q["default_sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert q["capabilities"]["tools"] is True and q["capabilities"]["vision"] is True and q["capabilities"]["structured_outputs"] is True
    assert q["weights"]["file"] == "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt"
    assert q["weights"]["quantization"] == "NVFP4" and q["weights"]["ple_quantization"] == "Q8_0"
    assert q["weights"]["variant"] == "unbound"
    assert q["basalt"]["expert_slots"] == 10240 and q["basalt"]["expert_spill"] == 0
    assert q["basalt"]["gpu_vram_total_mib"] == 97887 and q["basalt"]["cuda_version"] == "13.0"
    assert q["basalt"]["vram_reserve_mib"] == 43008
    assert q["basalt"]["kv_pool"] == "1048576"

    emb = by_id["qwen3-embed"]
    assert emb["task"] == "embedding" and emb["dimensions"] == 2560 and emb["context_length"] == 4096
    assert emb["weights"]["quantization"] == "Q6_K" and emb["llamacpp"]["slots"] == 2 and emb["llamacpp"]["pooling"] == "last"

    rr = by_id["qwen3-rerank"]
    assert rr["task"] == "rerank" and "dimensions" not in rr and rr["context_length"] == 4096
    assert rr["llamacpp"]["pooling"] == "rank"

    qu = by_id["qwen-image-2.1-uncensored"]
    assert qu["default_for"] == ["image"] and qu["comfyui"]["assets_ready"] is True and qu["comfyui"]["loras_available"] == 2
    assert qu["parameters"]["default_steps"] == 4 and qu["parameters"]["default_cfg"] == 1.0

    wan = by_id["wan2.2-hq"]
    assert wan["default_for"] == ["video"] and wan["capabilities"]["t2i_to_i2v_chain"] is True
    assert wan["architecture"]["input_modalities"] == ["text", "image"]
    assert wan["parameters"]["default_first_frame_model"] == "qwen-image-2.1-uncensored"
    assert wan["comfyui"]["assets_ready"] is True

    # Wan 2.2 HQ without any T2I pack must report image-only input modality (no false text_to_video claim)
    wan_only = build_comfy_model_entry("wan22_hq", ["wan22_hq"])
    assert wan_only["architecture"]["input_modalities"] == ["image"]
    assert wan_only["capabilities"]["text_to_video"] is False
    assert wan_only["capabilities"]["t2i_to_i2v_chain"] is False

    # Regression checks: NoobAI min_size=512, Qwen-Image sampler/scheduler, Wan2.2 FP8 4-weight readiness, bool reserve guard
    nb_entry = build_comfy_model_entry("noobai", ["noobai"], instance_meta={"comfyui": {"reserve_vram_gib": True}})
    assert nb_entry["parameters"]["min_size"] == 512
    assert "reserve_vram_gib" not in nb_entry["comfyui"]
    qi_entry = build_comfy_model_entry("qwen_image", ["qwen_image"])
    assert qi_entry["parameters"]["sampler"] == "euler" and qi_entry["parameters"]["scheduler"] == "simple"
    # Regression checks: secondary Basalt row must NOT receive primary's file_meta; missing `spill` computes expert_total - expert_slots
    secondary_row = enrich_basalt_model_entry(
        {"id": "other-model", "object": "model"},
        props={"model_alias": "qwen4", "model_path": "/content/work/Qwen4.basalt"},
        instance_meta=sample_inst_meta,
        file_meta=fmeta,
    )
    assert "n_layer" not in (secondary_row.get("meta") or {}), "primary file_meta must not bleed onto secondary model row"
    spill_row = enrich_basalt_model_entry(
        {"id": "qwen4", "object": "model"},
        metrics={"engine": {"model": "qwen4", "expert_slots": 1227, "expert_total": 10240}},
    )
    assert spill_row["basalt"]["expert_spill"] == 9013

    # Upstream payloads without `models` must stay pure OpenAI shape (no unexpected extra `models` key)
    no_models_key = merge_models_payload({"object": "list", "data": [{"id": "qwen4"}]}, False, "qwen3-embed", False, "qwen3-rerank")
    assert "models" not in no_models_key

    # Model retrieval lookup by canonical ID, alias, weight file, and URL-encoded slash ID
    assert find_model_entry(enriched, "qwen4")["id"] == "qwen4"  # type: ignore[index]
    assert find_model_entry(enriched, "qwen_image_unc")["id"] == "qwen-image-2.1-uncensored"  # type: ignore[index]
    assert find_model_entry(enriched, "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt")["id"] == "qwen4"  # type: ignore[index]
    assert find_model_entry(enriched, "does-not-exist") is None
    slash_payload = {"object": "list", "data": [{"id": "org/model", "object": "model"}]}
    assert find_model_entry(slash_payload, "org%2Fmodel")["id"] == "org/model"  # type: ignore[index]
    assert len(json.dumps(enriched["data"], separators=(",", ":")).encode("utf-8")) < 10240, (
        "enriched /v1/models data array should stay compact (<10 KiB)"
    )
    assert len(json.dumps(enriched, separators=(",", ":")).encode("utf-8")) < 20480, (
        "enriched /v1/models mirrored payload should stay compact (<20 KiB)"
    )

    # Queue inspection & ComfyUI /ws progress parsing checks
    sample_q = {
        "queue_running": [[0, "pid-run", {}, {}, ["108"]]],
        "queue_pending": [[1, "pid-q0", {}, {}, ["108"]], [2, "pid-q1", {}, {}, ["108"]]],
    }
    assert _comfy_queue_prompt_state(sample_q, "pid-run") == (True, False, -1)
    assert _comfy_queue_prompt_state(sample_q, "pid-q1") == (False, True, 1)
    assert _comfy_queue_prompt_state(sample_q, "pid-missing") == (False, False, -1)
    ws_st: dict[str, Any] = {}
    assert _parse_comfy_ws_event(json.dumps({"type": "executing", "data": {"prompt_id": "p1", "node": "86"}}), target_prompt_id="p1", state=ws_st, now=100) is None
    # Progress without inline prompt_id attributes to active executing prompt_id/node
    p_ev = _parse_comfy_ws_event(json.dumps({"type": "progress", "data": {"value": 8, "max": 10}}), target_prompt_id="p1", state=ws_st, now=101)
    assert p_ev == {"node": "86", "step": 8, "max_steps": 10, "percent": 80.0, "updated_at": 101}
    # Progress for a different prompt must be ignored
    assert _parse_comfy_ws_event(json.dumps({"type": "progress", "data": {"prompt_id": "p2", "node": "86", "value": 2, "max": 10}}), target_prompt_id="p1", state=ws_st, now=102) is None
    # ComfyUI 0.48 progress_state format
    ps_ev = _parse_comfy_ws_event(
        json.dumps({"type": "progress_state", "data": {"prompt_id": "p1", "nodes": {"85": {"value": 3, "max": 10, "state": "running", "node_id": "85"}}}}),
        target_prompt_id="p1",
        state=ws_st,
        now=103,
    )
    assert ps_ev == {"node": "85", "step": 3, "max_steps": 10, "percent": 30.0, "updated_at": 103}
    assert set(_COMFY_IMAGE_FAMILIES) == {"anima", "illustrious", "qwen_image_unc", "qwen_image", "noobai", "h3_image"}
    assert set(_COMFY_VIDEO_FAMILIES) == {"wan22_hq", "ltx25_unc", "h3_video", "h3_ref"}
    # Stall watchdog checks
    assert _check_comfy_stall(500.0, None, None, 300.0) == (False, 0.0)
    assert _check_comfy_stall(500.0, 100.0, None, 0.0) == (False, 0.0)
    assert _check_comfy_stall(350.0, 100.0, None, 300.0) == (False, 250.0)
    assert _check_comfy_stall(401.0, 100.0, None, 300.0) == (True, 301.0)
    assert _check_comfy_stall(401.0, 100.0, 350.0, 300.0) == (False, 51.0)
    assert _check_comfy_stall(660.0, 100.0, 350.0, 300.0) == (True, 310.0)
    assert resolve_route("GET", "/v1/videos/generations", comfy_enabled=True) == ("videos_list", "/v1/videos/generations")
    assert build_comfy_model_entry("qwen_image", ["qwen_image"])["capabilities"]["negative_prompt_requires_cfg_gt_1"] is True
    assert build_comfy_model_entry("qwen_image_unc", ["qwen_image_unc"])["capabilities"]["negative_prompt_requires_cfg_gt_1"] is True

    # Video deduplication fingerprint & active-job lookup checks
    fp1 = _video_request_fingerprint(
        model_id="wan2.2-hq", family="wan22_hq", prompt="gentle breeze",
        width=720, height=1280, duration=5.0, frames=None, fps=16, seed=42, image_sha256="abc",
    )
    fp2 = _video_request_fingerprint(
        model_id="wan2.2-hq", family="wan22_hq", prompt="gentle breeze",
        width=720, height=1280, duration=5.0, frames=None, fps=16, seed=42, image_sha256="abc",
    )
    fp3 = _video_request_fingerprint(
        model_id="wan2.2-hq", family="wan22_hq", prompt="gentle breeze",
        width=720, height=1280, duration=5.0, frames=None, fps=16, seed=43, image_sha256="abc",
    )
    fp4 = _video_request_fingerprint(
        model_id="wan2.2-hq", family="wan22_hq", prompt="gentle breeze",
        width=720, height=1280, duration=5.0, frames=None, fps=16, seed=42, lora_preset="anime_nsfw", image_sha256="abc",
    )
    assert fp1 == fp2 and fp1 != fp3 and fp1 != fp4
    mock_jobs = {
        "vid_done": {"status": "completed", "fingerprint": fp1, "created": 100},
        "vid_canc": {"status": "running", "cancel_requested": True, "fingerprint": fp1, "created": 101},
        "vid_live": {"status": "running", "phase": "generating_video", "fingerprint": fp1, "created": 102, "meta": {"width": 720, "height": 1280}},
    }
    dup_hit = _find_active_duplicate_video_job(mock_jobs, fp1)
    assert dup_hit is not None and dup_hit[0] == "vid_live"
    assert _find_active_duplicate_video_job(mock_jobs, fp3) is None
    assert _serialize_video_job_summary("vid_live", mock_jobs["vid_live"], now=162)["elapsed_sec"] == 60
    assert _video_job_elapsed_sec({"created": 100, "finished_at": 150.0}, now=999) == 50
    assert _serialize_video_job_summary("vid_done", {"status": "completed", "created": 100, "finished_at": 150.0}, now=999)["elapsed_sec"] == 50

    # Structured video job log appends human-readable lines to video_jobs.log
    import tempfile as _vlog_tf
    with _vlog_tf.TemporaryDirectory(prefix="rag_gw_vlog_") as _vlog_td:
        _old_vlog_path = os.environ.get("COMFYUI_VIDEO_LOG_FILE")
        os.environ["COMFYUI_VIDEO_LOG_FILE"] = str(Path(_vlog_td) / "video_jobs.log")
        try:
            _vline = video_job_log("submit", job_id="vid_test", model="wan2.2-hq", size="832x480")
            _vtext = (Path(_vlog_td) / "video_jobs.log").read_text(encoding="utf-8")
            assert "[video] submit" in _vline and "job=vid_test" in _vline
            assert "[video] submit" in _vtext and "size=832x480" in _vtext
        finally:
            if _old_vlog_path is None:
                os.environ.pop("COMFYUI_VIDEO_LOG_FILE", None)
            else:
                os.environ["COMFYUI_VIDEO_LOG_FILE"] = _old_vlog_path

    # Aimdo-aware idle reaper: initial card baseline recorded on idle startup; card VRAM growth re-arms even without observed queue busy.
    boot_idle_reaper = _ComfyIdleReaperState()
    assert boot_idle_reaper.observe(10.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=46 << 30) is False
    assert boot_idle_reaper.card_freed_baseline == (46 << 30)
    assert boot_idle_reaper.observe(25.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=64 << 30) is False
    assert boot_idle_reaper.observe(86.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=64 << 30) is True

    # Aimdo-aware idle reaper: Web UI activity arms reap even when torch_vram_total == 0; card VRAM growth re-arms.
    aimdo_reaper = _ComfyIdleReaperState()
    assert aimdo_reaper.observe(10.0, queue_idle=False, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=60 << 30) is False
    assert aimdo_reaper.observe(20.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=60 << 30) is False
    assert aimdo_reaper.observe(85.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=60 << 30) is True
    aimdo_reaper.mark_freed(0, 26 << 30)
    # No spam when card VRAM stays at baseline or drops slightly (downward ratchet).
    assert aimdo_reaper.observe(200.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=25 << 30) is False
    # Re-arms if card VRAM jumps > 1 GiB (e.g., aimdo model staged without queue observation).
    assert aimdo_reaper.observe(210.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=30 << 30) is False
    assert aimdo_reaper.observe(275.0, queue_idle=True, torch_reserved_bytes=0, idle_unload_sec=60, card_used_bytes=30 << 30) is True

    assert resolve_route("POST", "/v1/audio/speech", audio_enabled=True) == ("audio", "/v1/audio/speech")
    assert resolve_route("POST", "/v1/audio/transcriptions", audio_enabled=True) == ("audio", "/v1/audio/transcriptions")
    assert resolve_route("POST", "/v1/audio/translations", audio_enabled=True) == ("audio", "/v1/audio/translations")
    assert resolve_route("GET", "/v1/audio/voices", audio_enabled=True) == ("audio", "/v1/audio/voices")
    assert resolve_route("POST", "/v1/audio/speech", audio_enabled=False) == ("basalt", "/v1/audio/speech")
    h_st, h_pl = merge_health_payload(
        200, {"status": "ok"}, True, "qwen3-embed", True, "qwen3-rerank",
        audio_enabled=True, audio_ok=True, audio_packs="standard",
        audio_health={"state": "idle", "active_model": None, "available_models": ["qwen3-asr", "qwen3-tts", "qwen3-tts-clone"]},
    )
    assert h_st == 200 and h_pl["audio"]["enabled"] is True and h_pl["audio"]["ok"] is True
    h_st2, h_pl2 = merge_health_payload(
        200, {"status": "ok"}, False, "qwen3-embed", False, "qwen3-rerank",
        audio_enabled=True, audio_ok=True, audio_packs="full",
        audio_health={
            "state": "ready",
            "residency": "resident",
            "active_model": "qwen3-tts-clone",
            "loaded_models": ["qwen3-asr", "qwen3-tts", "qwen3-tts-clone"],
            "available_models": ["qwen3-asr", "qwen3-tts", "qwen3-tts-clone"],
        },
    )
    assert h_st2 == 200 and h_pl2["audio"]["residency"] == "resident"
    assert "qwen3-asr" in h_pl2["audio"]["loaded_models"]
    m_audio = merge_models_payload(
        {"object": "list", "data": [{"id": "qwen4", "object": "model"}]},
        False, "qwen3-embed", False, "qwen3-rerank",
        audio_ok=True,
        audio_health={
            "state": "ready",
            "residency": "resident",
            "active_model": "qwen3-tts-clone",
            "loaded_models": ["qwen3-asr", "qwen3-tts", "qwen3-tts-clone"],
            "available_models": ["qwen3-asr", "qwen3-tts", "qwen3-tts-clone"],
        },
    )
    audio_ids = [x["id"] for x in m_audio["data"]]
    assert "qwen3-asr" in audio_ids and "qwen3-tts" in audio_ids and "qwen3-tts-design" not in audio_ids
    row_asr = find_model_entry(m_audio, "qwen3-asr")
    assert row_asr is not None
    assert row_asr["hf_repo"] == "Qwen/Qwen3-ASR-1.7B"
    assert row_asr["runtime"]["residency"] == "gpu_resident"
    assert row_asr["runtime"]["loaded"] is True
    assert "/v1/audio/transcriptions" in row_asr["endpoints"]
    row_tts = find_model_entry(m_audio, "qwen3-tts")
    assert row_tts is not None and row_tts["capabilities"].get("custom_voice") is True

    # WS completion event detection
    ws_done_st: dict[str, Any] = {}
    assert _parse_comfy_ws_event(json.dumps({"type": "executing", "data": {"prompt_id": "p1", "node": None}}), target_prompt_id="p1", state=ws_done_st, now=200) is None
    assert ws_done_st.get("done") is True
    # Empty target_prompt_id window must NOT mark done=True or emit progress from unrelated tasks.
    ws_empty_st: dict[str, Any] = {}
    assert _parse_comfy_ws_event(json.dumps({"type": "executing", "data": {"prompt_id": "p_other", "node": None}}), target_prompt_id="", state=ws_empty_st, now=200) is None
    assert not ws_empty_st.get("done")
    assert _parse_comfy_ws_event(json.dumps({"type": "execution_success", "data": {"prompt_id": "p_other"}}), target_prompt_id="", state=ws_empty_st, now=200) is None
    assert not ws_empty_st.get("done")
    assert _parse_comfy_ws_event(json.dumps({"type": "progress", "data": {"prompt_id": "p_other", "value": 1, "max": 5}}), target_prompt_id="", state=ws_empty_st, now=200) is None
    ws_done_st2: dict[str, Any] = {}
    assert _parse_comfy_ws_event(json.dumps({"type": "execution_success", "data": {"prompt_id": "p2"}}), target_prompt_id="p1", state=ws_done_st2, now=201) is None
    assert not ws_done_st2.get("done")
    assert _parse_comfy_ws_event(json.dumps({"type": "execution_success", "data": {"prompt_id": "p1"}}), target_prompt_id="p1", state=ws_done_st2, now=202) is None
    assert ws_done_st2.get("done") is True

    # STQ quantization, Muse Glimmer GGUF KV vision/dflash2 detection, enrich model_arch/single_slot_boost/spec fallback.
    assert _infer_quant_from_filename("Muse-Glimmer-1.5-30B-STQ.basalt") == "STQ"
    with _vlog_tf.TemporaryDirectory(prefix="rag_gw_mg_meta_") as _mg_td:
        mg_file = Path(_mg_td) / "Muse-Glimmer-1.5-30B-STQ.basalt"
        mg_meta_bytes = json.dumps({
            "name": "Muse-Glimmer-1.5-30B",
            "gguf_kv": {
                "general.architecture": "museglimmer",
                "museglimmer.vision.block_count": 24,
                "museglimmer.dflash.block_count": 4,
                "museglimmer.context_length": 262144,
            },
        }).encode("utf-8")
        mg_hdr = bytearray(_BASALT_HEADER_BYTES)
        _BASALT_HEADER_STRUCT.pack_into(mg_hdr, 0, _BASALT_FILE_MAGIC, _BASALT_FILE_VERSION, 1, _BASALT_HEADER_BYTES + len(mg_meta_bytes), b"\x00" * 40)
        _BASALT_ENTRY_STRUCT.pack_into(mg_hdr, _BASALT_HEADER_STRUCT.size, b"meta", _BASALT_HEADER_BYTES, len(mg_meta_bytes), b"\x00" * 32, b"\x00" * 16)
        mg_file.write_bytes(bytes(mg_hdr) + mg_meta_bytes)
        mg_fmeta = read_basalt_file_meta(str(mg_file))
        assert mg_fmeta.get("has_vision_mmproj") is True and mg_fmeta.get("has_dflash2") is True, mg_fmeta
        mg_row = enrich_basalt_model_entry(
            {"id": "glimmer", "object": "model"},
            instance_meta={"basalt": {"alias": "glimmer", "model_arch": "museglimmer", "single_slot_boost": True, "spec": 16, "weight_file": "Muse-Glimmer-1.5-30B-STQ.basalt"}},
            file_meta=mg_fmeta,
        )
        assert mg_row["basalt"]["model_arch"] == "museglimmer"
        assert mg_row["basalt"]["single_slot_boost"] is True
        assert mg_row["basalt"]["spec_max_tokens"] == 16
        assert mg_row["weights"]["quantization"] == "STQ"

    # /v1/sys/hw boot_ready forwards model_arch, single_slot_boost, max_running, spec.
    with _vlog_tf.TemporaryDirectory(prefix="rag_gw_syshw_") as _hw_td:
        (Path(_hw_td) / ".boot_ready").write_text(
            json.dumps({
                "alias": "glimmer", "model": "Muse-Glimmer-1.5-30B-NVFP4.basalt",
                "model_arch": "museglimmer", "single_slot_boost": True, "max_running": 1, "spec": 16,
            }),
            encoding="utf-8",
        )
        hw_snap = collect_sys_hw(work_dir=Path(_hw_td), default_port=18060)
        br_out = hw_snap["services"]["boot_ready"]
        assert br_out["model_arch"] == "museglimmer"
        assert br_out["single_slot_boost"] is True
        assert br_out["max_running"] == 1
        assert br_out["spec"] == 16

    # /view HPP & path traversal guard + video job ID regex guard.
    assert _validate_and_rebuild_view_query("filename=ok.mp4&subfolder=video&type=output") == "filename=ok.mp4&subfolder=video&type=output"
    assert _validate_and_rebuild_view_query("filename=ok.mp4&extra=1") == "filename=ok.mp4&subfolder=&type=output"
    assert _validate_and_rebuild_view_query("type=output&type=input&filename=ok.mp4") is None
    assert _validate_and_rebuild_view_query("filename=a.mp4&filename=b.mp4&type=output") is None
    assert _validate_and_rebuild_view_query("filename=sub/ok.mp4&type=output") is None
    assert _validate_and_rebuild_view_query("filename=sub\\ok.mp4&type=output") is None
    assert _validate_and_rebuild_view_query("filename=ok.mp4&subfolder=a&subfolder=b") is None
    assert _is_valid_video_job_id("vid_abc-123.ok")
    assert not _is_valid_video_job_id(".") and not _is_valid_video_job_id("..") and not _is_valid_video_job_id("vid/bad") and not _is_valid_video_job_id("vid?x=1")

    # Health payload business activity & idle_sec reporting
    now_t = time.time()
    _, h_act = merge_health_payload(
        200, {"status": "ok"}, False, "qwen3-embed", False, "qwen3-rerank",
        rag_enabled=False, last_business_activity_ts=now_t - 125.0, active_video_jobs=False,
    )
    assert h_act["idle_sec"] >= 124 and abs(h_act["last_business_activity_ts"] - (now_t - 125.0)) < 1.0
    _, h_busy = merge_health_payload(
        200, {"status": "ok"}, False, "qwen3-embed", False, "qwen3-rerank",
        rag_enabled=False, last_business_activity_ts=now_t - 500.0, active_video_jobs=True,
    )
    assert h_busy["idle_sec"] == 0

    # ComfyUI output LRU pruner preserves fresh files and evicts oldest terminal artifacts above cap
    with _vlog_tf.TemporaryDirectory(prefix="rag_gw_out_lru_") as _out_td:
        od = Path(_out_td)
        (od / "video").mkdir(parents=True, exist_ok=True)
        f_old = od / "video" / "old.mp4"
        f_mid = od / "mid.png"
        f_fresh = od / "fresh.mp4"
        f_old.write_bytes(b"a" * 600)
        f_mid.write_bytes(b"b" * 600)
        f_fresh.write_bytes(b"c" * 600)
        os.utime(f_old, (1000.0, 1000.0))
        os.utime(f_mid, (2000.0, 2000.0))
        os.utime(f_fresh, (2950.0, 2950.0))
        del_n, freed_b = prune_comfy_output_dir(od, max_bytes=1000, min_age_sec=180.0, now=3000.0)
        assert del_n == 2 and freed_b == 1200
        assert not f_old.exists() and not f_mid.exists() and f_fresh.exists()
        assert not (od / "video").exists()

    print("RAG_GATEWAY_SELF_TEST_OK")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18060)
    ap.add_argument("--basalt-url", default="http://127.0.0.1:18069")
    ap.add_argument("--embed-url", default="http://127.0.0.1:18061")
    ap.add_argument("--rerank-url", default="http://127.0.0.1:18062")
    ap.add_argument("--embed-alias", default="qwen3-embed")
    ap.add_argument("--rerank-alias", default="qwen3-rerank")
    ap.add_argument("--disable-rag", action="store_true", help="Disable RAG embed/rerank routing")
    ap.add_argument("--comfy-url", default="", help="Optional local ComfyUI URL (e.g. http://127.0.0.1:8188)")
    ap.add_argument("--comfy-packs", default="all", help="Active ComfyUI model packs label for /health")
    ap.add_argument("--comfy-key-file", default="", help="Optional dedicated ComfyUI auth key file (defaults to --api-key-file)")
    ap.add_argument("--audio-url", default="", help="Optional local audio_server.py URL (e.g. http://127.0.0.1:18063)")
    ap.add_argument("--audio-packs", default="standard", help="Active Audio packs label for /health")
    ap.add_argument("--instance-meta-file", default="", help="Optional non-secret instance metadata JSON written by boot_g4.py")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--allowed-hosts", default="")
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()
    return run_server(args)


if __name__ == "__main__":
    raise SystemExit(main())
