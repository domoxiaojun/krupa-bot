#!/usr/bin/env python3
"""Unified single-port HTTP/WebSocket gateway for Basalt + llama.cpp RAG + optional ComfyUI.

Listens on a single loopback port (default 18060) behind Cloudflare and/or SSH tunnels,
enabling shared-domain access across both CF and SSH tunnel domains:
  - `GET /health`                                    -> aggregated Basalt + RAG + ComfyUI health
  - `GET /v1/models`                                 -> merged model list (Basalt + embed/rerank aliases)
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
import hashlib
import hmac
import html
import json
import os
import secrets
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Mapping, Optional

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import comfy_workflows  # noqa: E402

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


def check_auth(headers: Mapping[str, str], expected_key: str) -> bool:
    """Validate client API key using constant-time digest comparison (fails closed when expected_key empty)."""
    if not expected_key:
        return False
    got = extract_client_key(headers)
    if not got:
        return False
    return hmac.compare_digest(got.encode("utf-8"), expected_key.encode("utf-8"))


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
        if hmac.compare_digest(pwd.encode("utf-8"), expected_key.encode("utf-8")) or hmac.compare_digest(
            user.encode("utf-8"), expected_key.encode("utf-8")
        ):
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
    if xf_host and origin_host == xf_host:
        if not allowed_hosts or xf_host in allowed_hosts or req_host in ("127.0.0.1", "localhost", "::1"):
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
) -> tuple[str, str]:
    """Map HTTP (method, path) to (route_name, upstream_path)."""
    clean = (path or "/").split("?", 1)[0] or "/"
    m = (method or "").upper()

    if clean in ("/health", "/v1/health"):
        return ("health", "/health")
    if clean == "/v1/models" and m == "GET":
        return ("models", "/v1/models")

    if comfy_enabled and clean in ("/_comfy_auth/login", "/_comfy_auth/logout"):
        return ("comfy_auth", clean)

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
        if m == "POST" and clean == "/v1/images/generations":
            return ("images_gen", "/v1/images/generations")
        if m == "POST" and clean == "/v1/images/edits":
            return ("images_edit", "/v1/images/edits")
        if m == "POST" and clean == "/v1/videos/generations":
            return ("videos_gen", "/v1/videos/generations")
        if m == "GET" and clean.startswith("/v1/videos/generations/") and len(clean) > len("/v1/videos/generations/"):
            return ("videos_poll", clean)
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
    return {"id": alias, "object": "model", "owned_by": "llama.cpp"}


_COMFY_META_PACKS: dict[str, tuple[str, ...]] = {
    "all": ("krea2", "ltx25"),
    "adult": ("chroma", "illustrious", "wan22_hq"),
    "adult_fp8": ("chroma", "illustrious", "wan22_fp8"),
    "adult_img": ("chroma", "illustrious"),
}

_COMFY_PACK_TO_MODEL_ID: dict[str, str] = {
    "chroma": "chroma1-hd",
    "illustrious": "wai-illustrious",
    "wan22_hq": "wan2.2-hq",
    "wan22_fp8": "wan2.2-fp8",
    "krea2": "krea2-turbo",
    "ltx25": "ltx-2.5",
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
        expanded = _COMFY_META_PACKS.get(p, (p,))
        for sub in expanded:
            if sub in _COMFY_PACK_TO_MODEL_ID and sub not in out:
                out.append(sub)
    return out


def _comfy_model_ids_for_packs(comfy_packs: str) -> list[str]:
    return [_COMFY_PACK_TO_MODEL_ID[p] for p in _expand_comfy_packs(comfy_packs)]


def resolve_image_backend(requested_model: str, active_packs: list[str]) -> tuple[str, str]:
    """Resolve requested image model string to (family, canonical_model_id)."""
    m = (requested_model or "").strip().lower()
    if m in ("chroma", "chroma1", "chroma1-hd", "chroma-hd", "realistic"):
        return ("chroma", "chroma1-hd")
    if m in ("illustrious", "wai-illustrious", "wai", "anime", "sdxl", "noobai"):
        return ("illustrious", "wai-illustrious")
    if m in ("krea2", "krea2-turbo", "krea"):
        return ("krea2", "krea2-turbo")
    # Default / "auto" / generic OpenAI aliases (e.g. dall-e-3 / gpt-image-1): pick best installed image family.
    for pack, fam, cid in (
        ("chroma", "chroma", "chroma1-hd"),
        ("illustrious", "illustrious", "wai-illustrious"),
        ("krea2", "krea2", "krea2-turbo"),
    ):
        if pack in active_packs:
            return (fam, cid)
    return ("krea2", "krea2-turbo")


def resolve_video_backend(requested_model: str, active_packs: list[str]) -> tuple[str, str]:
    """Resolve requested video model string to (family, canonical_model_id)."""
    m = (requested_model or "").strip().lower()
    if m in ("wan2.2-hq", "wan22-hq", "wan22_hq", "wan-hq"):
        return ("wan22_hq", "wan2.2-hq")
    if m in ("wan2.2-fp8", "wan22-fp8", "wan22_fp8", "wan-fp8", "wan2.2-t2v"):
        return ("wan22_fp8", "wan2.2-fp8")
    if m in ("wan", "wan2.2", "wan22", "wan2.2-i2v"):
        if "wan22_hq" in active_packs:
            return ("wan22_hq", "wan2.2-hq")
        if "wan22_fp8" in active_packs:
            return ("wan22_fp8", "wan2.2-fp8")
        return ("wan22_hq", "wan2.2-hq")
    if m in ("ltx", "ltx2.5", "ltx-2.5", "ltx25"):
        return ("ltx25", "ltx-2.5")
    # Default / "auto": pick best installed video family.
    for pack, cid in (("wan22_hq", "wan2.2-hq"), ("wan22_fp8", "wan2.2-fp8"), ("ltx25", "ltx-2.5")):
        if pack in active_packs:
            return (pack, cid)
    return ("ltx25", "ltx-2.5")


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
) -> dict[str, Any]:
    """Merge Basalt /v1/models list (first/primary) with healthy embed/rerank and ComfyUI media aliases."""
    merged: dict[str, Any] = {}
    if isinstance(basalt_payload, dict):
        merged.update(basalt_payload)
    merged.setdefault("object", "list")

    raw_data = merged.get("data")
    data: list[Any] = list(raw_data) if isinstance(raw_data, list) else []
    seen_ids = {
        str(item["id"])
        for item in data
        if isinstance(item, dict) and item.get("id") is not None
    }

    for ok, alias, src_payload in (
        (embed_ok, embed_alias, embed_payload),
        (rerank_ok, rerank_alias, rerank_payload),
    ):
        if ok and alias and alias not in seen_ids:
            data.append(_pick_model_entry(src_payload, alias))
            seen_ids.add(alias)

    if comfy_ok:
        for mid in _comfy_model_ids_for_packs(comfy_packs):
            if mid not in seen_ids:
                data.append({"id": mid, "object": "model", "owned_by": "comfyui"})
                seen_ids.add(mid)

    merged["data"] = data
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
    if comfy_enabled:
        payload["comfyui"] = {
            "enabled": True,
            "ok": bool(comfy_ok),
            "packs": comfy_packs or "all",
        }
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


def run_server(args: argparse.Namespace) -> int:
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

    async def probe_json(
        session: "aiohttp.ClientSession",
        url: str,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout_sec: float = 3.0,
    ) -> tuple[int, Optional[dict[str, Any]]]:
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
                return resp.status, (parsed if isinstance(parsed, dict) else None)
        except Exception:  # noqa: BLE001
            return 503, None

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

    async def check_comfy_health(session: "aiohttp.ClientSession") -> bool:
        if not comfy_enabled:
            return False
        status, parsed = await probe_json(session, f"{comfy_base}/system_stats", timeout_sec=3.0)
        return status == 200 and isinstance(parsed, dict)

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
            form = await request.post()
            submitted = str(form.get("key", "")).strip()
            next_path = sanitize_next_path(str(form.get("next", "/")))
            if comfy_key and hmac.compare_digest(submitted.encode("utf-8"), comfy_key.encode("utf-8")):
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
        xf_host = request.headers.get("X-Forwarded-Host", "").split(",", 1)[0].strip()
        host = xf_host or request.headers.get("Host", "").strip()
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
        if ext not in (".png", ".jpg", ".jpeg", ".webp"):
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
    ) -> None:
        try:
            async with session.post(
                f"{comfy_base}/free",
                json={"unload_models": bool(unload_models), "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=10),
            ):
                pass
        except Exception:  # noqa: BLE001
            pass

    comfy_idle_unload_sec = max(0, int(os.environ.get("COMFYUI_IDLE_UNLOAD_SEC", "60")))
    comfy_state: dict[str, Any] = {"last_family": "", "idle_task": None, "idle_gen": 0}

    def _cancel_idle_unload() -> None:
        comfy_state["idle_gen"] = int(comfy_state.get("idle_gen") or 0) + 1
        t = comfy_state.get("idle_task")
        if t is not None and not t.done():
            t.cancel()
        comfy_state["idle_task"] = None

    def _schedule_idle_unload(session: "aiohttp.ClientSession") -> None:
        if comfy_idle_unload_sec <= 0:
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
                    await comfy_free_memory(session, unload_models=True)
                    comfy_state["last_family"] = ""
                    print(
                        f"[rag_gateway] idle-unloaded ComfyUI models after {comfy_idle_unload_sec}s",
                        flush=True,
                    )
            except asyncio.CancelledError:
                return
            except Exception:  # noqa: BLE001
                return

        comfy_state["idle_task"] = asyncio.create_task(_delayed())

    async def comfy_submit_workflow(
        session: "aiohttp.ClientSession",
        workflow: dict[str, Any],
        *,
        family: str = "",
    ) -> str:
        _cancel_idle_unload()
        # When switching ComfyUI model families (e.g. Krea-2 <-> LTX-2.5), unload previous weights
        # proactively so both ~35 GB families never co-reside inside the shared VRAM budget.
        last_family = str(comfy_state.get("last_family") or "")
        if family and last_family and last_family != family:
            await comfy_free_memory(session, unload_models=True)
        if family:
            comfy_state["last_family"] = family

        client_id = f"g4gw-{secrets.token_hex(6)}"
        async with session.post(
            f"{comfy_base}/prompt",
            json={"prompt": workflow, "client_id": client_id},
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
    comfy_input_dir = Path(os.environ.get("COMFYUI_INPUT_DIR", "/content/work/ComfyUI/input"))

    async def comfy_wait_prompt(
        session: "aiohttp.ClientSession",
        prompt_id: str,
        *,
        timeout_sec: float = 900.0,
    ) -> list[dict[str, str]]:
        deadline = time.monotonic() + timeout_sec
        history_entry: Optional[dict[str, Any]] = None
        while time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            st, hdata = await probe_json(session, f"{comfy_base}/history/{prompt_id}", timeout_sec=10.0)
            if st == 200 and isinstance(hdata, dict) and prompt_id in hdata:
                entry = hdata[prompt_id]
                if isinstance(entry, dict):
                    status_obj = entry.get("status") if isinstance(entry.get("status"), dict) else {}
                    status_str = str(status_obj.get("status_str") or "").lower()
                    if status_str == "error":
                        msgs = status_obj.get("messages") or []
                        raise RuntimeError(f"ComfyUI execution error: {json.dumps(msgs, ensure_ascii=False)[:500]}")
                    outs = comfy_workflows.extract_history_outputs(entry)
                    if outs or bool(status_obj.get("completed")):
                        history_entry = entry
                        break
        if history_entry is None:
            raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {int(timeout_sec)}s")
        outputs = comfy_workflows.extract_history_outputs(history_entry)
        if not outputs:
            raise RuntimeError(f"ComfyUI prompt {prompt_id} completed without output files")
        return outputs

    async def comfy_execute_workflow(
        session: "aiohttp.ClientSession",
        workflow: dict[str, Any],
        *,
        family: str = "",
        timeout_sec: float = 300.0,
        free_vram: bool = False,
    ) -> list[dict[str, str]]:
        sem: asyncio.Semaphore = app["comfy_sem"]
        is_video_family = family in ("ltx25", "wan22_hq", "wan22_fp8")
        async with sem:
            prompt_id = await comfy_submit_workflow(session, workflow, family=family)
            try:
                outputs = await comfy_wait_prompt(session, prompt_id, timeout_sec=timeout_sec)
            finally:
                if free_vram or is_video_family:
                    await comfy_free_memory(session, unload_models=is_video_family)
                    if is_video_family:
                        comfy_state["last_family"] = ""
                elif family in ("krea2", "chroma", "illustrious"):
                    _schedule_idle_unload(session)
            return outputs

    def _cleanup_temp_comfy_input(filename: Optional[str]) -> None:
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            return
        if not filename.startswith("_tmp_t2v_"):
            return
        try:
            p = comfy_input_dir / filename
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

    def _output_view_url(request: "web.Request", desc: dict[str, str]) -> str:
        qs = urllib.parse.urlencode(
            {
                "filename": desc["filename"],
                "subfolder": desc.get("subfolder", ""),
                "type": desc.get("type", "output"),
            }
        )
        base = public_base_url(request)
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
                    files[name] = (data, part.filename)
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

    def _opt_int(fields: dict[str, Any], key: str, default: Optional[int] = None) -> Optional[int]:
        v = fields.get(key)
        if v is None or v == "":
            return default
        return int(v)

    def _opt_float(fields: dict[str, Any], key: str, default: float) -> float:
        v = fields.get(key)
        if v is None or v == "":
            return default
        return float(v)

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

    async def handle_images_gen(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        try:
            fields, _files = await _read_media_request(request)
            prompt = str(fields.get("prompt") or "").strip()
            if not prompt:
                return web.json_response({"error": {"message": "prompt is required"}}, status=400)
            family, model_id = resolve_image_backend(str(fields.get("model") or "auto"), active_comfy_packs)
            default_size = (896, 1152) if family == "illustrious" else (1024, 1024)
            step_align = 8 if family == "illustrious" else 16
            w, h = comfy_workflows.parse_size(
                fields.get("size"),
                width=_opt_int(fields, "width"),
                height=_opt_int(fields, "height"),
                default=default_size,
                step=step_align,
            )
            n = _opt_int(fields, "n", 1) or 1
            seed = _opt_int(fields, "seed")
            neg = str(fields.get("negative_prompt") or "")
            loras = _parse_loras_field(fields)
            resp_fmt = str(fields.get("response_format") or "b64_json").strip().lower()
            free_vram = _opt_bool(fields, "free_vram", False)

            if family == "chroma":
                steps = _opt_int(fields, "steps", 26) or 26
                cfg_val = _opt_float(fields, "cfg", 3.5)
                wf, used_seed = comfy_workflows.build_chroma_t2i_workflow(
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
            else:
                steps = _opt_int(fields, "steps", 8) or 8
                cfg_val = _opt_float(fields, "cfg", 1.0)
                wf, used_seed = comfy_workflows.build_krea2_t2i_workflow(
                    prompt, width=w, height=h, batch_size=n, steps=steps, cfg=cfg_val,
                    seed=seed, negative_prompt=neg, loras=loras,
                )

            outputs = await comfy_execute_workflow(
                session, wf, family=family, timeout_sec=360.0, free_vram=free_vram
            )
            data_items: list[dict[str, Any]] = []
            for desc in outputs:
                item: dict[str, Any] = {
                    "revised_prompt": prompt,
                    "seed": used_seed,
                    "filename": desc["filename"],
                    "url": _output_view_url(request, desc),
                }
                if resp_fmt != "url":
                    img_bytes = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = base64.b64encode(img_bytes).decode("ascii")
                data_items.append(item)
            log_access(request.method, request.path, f"images_gen({family})", 200, t0)
            return web.json_response(
                {
                    "created": int(time.time()),
                    "model": model_id,
                    "width": w,
                    "height": h,
                    "seed": used_seed,
                    "data": data_items,
                },
                status=200,
            )
        except ValueError as exc:
            log_access(request.method, request.path, "images_gen", 400, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        except TimeoutError as exc:
            log_access(request.method, request.path, "images_gen", 504, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=504)
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "images_gen", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)

    async def handle_images_edit(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        try:
            fields, files = await _read_media_request(request)
            prompt = str(fields.get("prompt") or "").strip()
            if not prompt:
                return web.json_response({"error": {"message": "prompt is required"}}, status=400)

            family, model_id = resolve_image_backend(str(fields.get("model") or "auto"), active_comfy_packs)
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

            uploaded_img = await comfy_upload_image(session, img_bytes, img_fname)
            uploaded_mask: Optional[str] = None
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
            resp_fmt = str(fields.get("response_format") or "b64_json").strip().lower()
            free_vram = _opt_bool(fields, "free_vram", False)

            if family == "chroma":
                steps = _opt_int(fields, "steps", 26) or 26
                cfg_val = _opt_float(fields, "cfg", 3.5)
                wf, used_seed = comfy_workflows.build_chroma_edit_workflow(
                    prompt, uploaded_img, mask_filename=uploaded_mask, mask_from_alpha=mask_from_alpha,
                    denoise=denoise, steps=steps, cfg=cfg_val, seed=seed, negative_prompt=neg, loras=loras,
                )
            elif family == "illustrious":
                steps = _opt_int(fields, "steps", 28) or 28
                cfg_val = _opt_float(fields, "cfg", 5.5)
                wf, used_seed = comfy_workflows.build_illustrious_edit_workflow(
                    prompt, uploaded_img, mask_filename=uploaded_mask, mask_from_alpha=mask_from_alpha,
                    denoise=denoise, steps=steps, cfg=cfg_val, seed=seed, negative_prompt=neg, loras=loras,
                )
            else:
                steps = _opt_int(fields, "steps", 8) or 8
                cfg_val = _opt_float(fields, "cfg", 1.0)
                wf, used_seed = comfy_workflows.build_krea2_edit_workflow(
                    prompt, uploaded_img, mask_filename=uploaded_mask, mask_from_alpha=mask_from_alpha,
                    denoise=denoise, steps=steps, cfg=cfg_val, seed=seed, negative_prompt=neg, loras=loras,
                )

            outputs = await comfy_execute_workflow(
                session, wf, family=family, timeout_sec=360.0, free_vram=free_vram
            )
            data_items: list[dict[str, Any]] = []
            for desc in outputs:
                item: dict[str, Any] = {
                    "revised_prompt": prompt,
                    "seed": used_seed,
                    "denoise": denoise,
                    "filename": desc["filename"],
                    "url": _output_view_url(request, desc),
                }
                if resp_fmt != "url":
                    out_bytes = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = base64.b64encode(out_bytes).decode("ascii")
                data_items.append(item)
            log_access(request.method, request.path, f"images_edit({family})", 200, t0)
            return web.json_response(
                {
                    "created": int(time.time()),
                    "model": model_id,
                    "seed": used_seed,
                    "denoise": denoise,
                    "data": data_items,
                },
                status=200,
            )
        except ValueError as exc:
            log_access(request.method, request.path, "images_edit", 400, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        except TimeoutError as exc:
            log_access(request.method, request.path, "images_edit", 504, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=504)
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "images_edit", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)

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
        free_vram: bool,
        job_record: Optional[dict[str, Any]] = None,
    ) -> tuple[list[dict[str, str]], int, dict[str, Any]]:
        """Two-stage T2I (~1MP keyframe) -> /free unload -> Wan 2.2 14B I2V under a single semaphore hold."""
        kw, kh = comfy_workflows.keyframe_size_for_video(w, h)
        kf_prompt = first_frame_prompt.strip() or prompt
        if ff_family == "illustrious":
            kf_wf, kf_seed = comfy_workflows.build_illustrious_t2i_workflow(
                kf_prompt, width=kw, height=kh, seed=seed, negative_prompt=neg
            )
        elif ff_family == "krea2":
            kf_wf, kf_seed = comfy_workflows.build_krea2_t2i_workflow(
                kf_prompt, width=kw, height=kh, seed=seed
            )
        else:
            kf_wf, kf_seed = comfy_workflows.build_chroma_t2i_workflow(
                kf_prompt, width=kw, height=kh, seed=seed, negative_prompt=neg
            )

        tmp_name: Optional[str] = None
        async with app["comfy_sem"]:
            try:
                if job_record is not None:
                    job_record["phase"] = "generating_keyframe"
                    job_record["first_frame_model"] = ff_model_id
                kf_pid = await comfy_submit_workflow(session, kf_wf, family=ff_family)
                kf_outs = await comfy_wait_prompt(session, kf_pid, timeout_sec=360.0)
                kf_bytes = await comfy_fetch_output_bytes(session, kf_outs[0])

                # Explicitly evict Step-1 T2I backbone & text encoder from VRAM+RAM before loading Wan 2.2 14B.
                await comfy_free_memory(session, unload_models=True)
                comfy_state["last_family"] = ""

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
                )
                meta["pipeline"] = f"t2i({ff_model_id})->wan2.2({precision})"
                meta["first_frame_model"] = ff_model_id
                meta["first_frame_seed"] = kf_seed
                if job_record is not None:
                    job_record["phase"] = "generating_video"
                    job_record["seed"] = used_seed
                    job_record["meta"] = meta

                vid_pid = await comfy_submit_workflow(session, wan_wf, family=video_family)
                if job_record is not None:
                    job_record["prompt_id"] = vid_pid
                outputs = await comfy_wait_prompt(session, vid_pid, timeout_sec=1200.0)
                if job_record is not None:
                    job_record["status"] = "completed"
                    job_record["phase"] = "completed"
                    job_record["outputs"] = outputs
                return outputs, used_seed, meta
            except Exception as exc:  # noqa: BLE001
                if job_record is not None:
                    job_record["status"] = "failed"
                    job_record["phase"] = "failed"
                    job_record["error"] = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                raise
            finally:
                _cleanup_temp_comfy_input(tmp_name)
                if free_vram:
                    await comfy_free_memory(session, unload_models=True)
                    comfy_state["last_family"] = ""

    async def handle_videos_gen(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        t0: int,
    ) -> "web.StreamResponse":
        try:
            fields, files = await _read_media_request(request)
            prompt = str(fields.get("prompt") or "").strip()
            if not prompt:
                return web.json_response({"error": {"message": "prompt is required"}}, status=400)

            family, model_id = resolve_video_backend(str(fields.get("model") or "auto"), active_comfy_packs)
            is_wan = family in ("wan22_hq", "wan22_fp8")

            img_bytes: Optional[bytes] = None
            img_fname = "start.png"
            if "image" in files:
                img_bytes, img_fname = files["image"]
            elif fields.get("image_b64"):
                img_bytes = _decode_b64_payload(str(fields["image_b64"]))

            uploaded_img: Optional[str] = None
            if img_bytes:
                uploaded_img = await comfy_upload_image(session, img_bytes, img_fname)

            duration = _opt_float(fields, "duration", 5.0)
            frames = _opt_int(fields, "frames")
            seed = _opt_int(fields, "seed")
            neg = str(fields.get("negative_prompt") or "")
            loras = _parse_loras_field(fields)
            resp_fmt = str(fields.get("response_format") or "b64_json").strip().lower()
            free_vram = _opt_bool(fields, "free_vram", True)
            async_mode = _opt_bool(fields, "async", False)

            # Wan 2.2 HQ (full FP16 I2V) without an input image automatically runs 2-stage T2I -> I2V!
            if family == "wan22_hq" and not uploaded_img:
                if not any(p in active_comfy_packs for p in ("chroma", "illustrious", "krea2")):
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
                w, h = comfy_workflows.parse_size(
                    fields.get("size"),
                    width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"),
                    default=(832, 480),
                    step=16,
                    minimum=320,
                    maximum=1280,
                )
                fps = _opt_int(fields, "fps", 16) or 16
                fast = _opt_bool(fields, "fast", False)
                steps = _opt_int(fields, "steps")
                cfg_val = float(fields["cfg"]) if fields.get("cfg") not in (None, "") else None
                style = str(fields.get("style") or "").strip().lower()
                ff_req = str(fields.get("first_frame_model") or ("illustrious" if style == "anime" else "auto"))
                ff_family, ff_model_id = resolve_image_backend(ff_req, active_comfy_packs)
                ff_prompt = str(fields.get("first_frame_prompt") or "")

                job_id = f"vid_{secrets.token_hex(8)}"
                if async_mode:
                    jobs: dict[str, dict[str, Any]] = app["video_jobs"]
                    if len(jobs) > 200:
                        for old_k in list(jobs.keys())[:50]:
                            jobs.pop(old_k, None)
                    rec: dict[str, Any] = {
                        "kind": "pipeline",
                        "status": "running",
                        "phase": "queued",
                        "model": model_id,
                        "first_frame_model": ff_model_id,
                        "seed": seed,
                        "meta": {"mode": "t2i->i2v", "width": w, "height": h, "fps": fps, "fast": fast},
                        "response_format": resp_fmt,
                        "free_vram": free_vram,
                        "created": int(time.time()),
                        "freed": True,
                    }
                    jobs[job_id] = rec
                    task = asyncio.create_task(
                        _run_t2i_then_wan_i2v(
                            session, job_id, prompt=prompt, first_frame_prompt=ff_prompt,
                            ff_family=ff_family, ff_model_id=ff_model_id,
                            video_family=family, precision="fp16", fast=fast,
                            w=w, h=h, duration=duration, frames=frames, fps=fps,
                            steps=steps, cfg_val=cfg_val, seed=seed, neg=neg, loras=loras,
                            free_vram=free_vram, job_record=rec,
                        )
                    )
                    def _on_bg_done(t: asyncio.Task[Any]) -> None:
                        app["bg_tasks"].discard(t)
                        if not t.cancelled():
                            _ = t.exception()

                    app["bg_tasks"].add(task)
                    task.add_done_callback(_on_bg_done)
                    log_access(request.method, request.path, "videos_gen(wan22_hq_pipeline_async)", 202, t0)
                    return web.json_response(
                        {
                            "id": job_id,
                            "status": "queued",
                            "phase": "generating_keyframe",
                            "poll_url": f"/v1/videos/generations/{job_id}",
                            "model": model_id,
                            "first_frame_model": ff_model_id,
                            "width": w,
                            "height": h,
                            "fps": fps,
                            "fast": fast,
                        },
                        status=202,
                    )

                outputs, used_seed, meta = await _run_t2i_then_wan_i2v(
                    session, job_id, prompt=prompt, first_frame_prompt=ff_prompt,
                    ff_family=ff_family, ff_model_id=ff_model_id,
                    video_family=family, precision="fp16", fast=fast,
                    w=w, h=h, duration=duration, frames=frames, fps=fps,
                    steps=steps, cfg_val=cfg_val, seed=seed, neg=neg, loras=loras,
                    free_vram=free_vram,
                )
                data_items: list[dict[str, Any]] = []
                for desc in outputs:
                    item: dict[str, Any] = {
                        "filename": desc["filename"],
                        "subfolder": desc.get("subfolder", ""),
                        "mime_type": "video/mp4",
                        "url": _output_view_url(request, desc),
                        "seed": used_seed,
                        **meta,
                    }
                    if resp_fmt != "url":
                        vid_bytes = await comfy_fetch_output_bytes(session, desc)
                        item["b64_json"] = base64.b64encode(vid_bytes).decode("ascii")
                    data_items.append(item)
                log_access(request.method, request.path, "videos_gen(wan22_hq_pipeline)", 200, t0)
                return web.json_response(
                    {"created": int(time.time()), "model": model_id, "seed": used_seed, **meta, "data": data_items},
                    status=200,
                )

            if is_wan:
                w, h = comfy_workflows.parse_size(
                    fields.get("size"),
                    width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"),
                    default=(832, 480),
                    step=16,
                    minimum=320,
                    maximum=1280,
                )
                fps = _opt_int(fields, "fps", 16) or 16
                fast = _opt_bool(fields, "fast", False)
                steps = _opt_int(fields, "steps")
                cfg_val = float(fields["cfg"]) if fields.get("cfg") not in (None, "") else None
                precision = "fp8" if family == "wan22_fp8" else "fp16"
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
                )
            else:
                w, h = comfy_workflows.parse_size(
                    fields.get("size"),
                    width=_opt_int(fields, "width"),
                    height=_opt_int(fields, "height"),
                    default=(1280, 704),
                    step=64,
                    minimum=512,
                    maximum=1920,
                )
                fps = _opt_int(fields, "fps", 24) or 24
                strength = _opt_float(fields, "strength", 0.7)
                v_cfg = _opt_float(fields, "video_cfg", 1.0)
                a_cfg = _opt_float(fields, "audio_cfg", 1.0)
                video_vae = str(fields.get("video_vae") or comfy_workflows.DEFAULT_LTX25_VIDEO_VAE).strip()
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
                    video_vae_name=video_vae,
                )

            if async_mode:
                async with app["comfy_sem"]:
                    prompt_id = await comfy_submit_workflow(session, wf, family=family)
                jobs = app["video_jobs"]
                if len(jobs) > 200:
                    for old_k in list(jobs.keys())[:50]:
                        jobs.pop(old_k, None)
                jobs[prompt_id] = {
                    "kind": "direct",
                    "model": model_id,
                    "seed": used_seed,
                    "meta": meta,
                    "response_format": resp_fmt,
                    "free_vram": free_vram,
                    "created": int(time.time()),
                    "freed": False,
                }
                log_access(request.method, request.path, f"videos_gen({family}_async)", 202, t0)
                return web.json_response(
                    {
                        "id": prompt_id,
                        "status": "queued",
                        "poll_url": f"/v1/videos/generations/{prompt_id}",
                        "model": model_id,
                        "seed": used_seed,
                        **meta,
                    },
                    status=202,
                )

            outputs = await comfy_execute_workflow(
                session, wf, family=family, timeout_sec=1200.0, free_vram=free_vram
            )
            data_items = []
            for desc in outputs:
                item = {
                    "filename": desc["filename"],
                    "subfolder": desc.get("subfolder", ""),
                    "mime_type": "video/mp4",
                    "url": _output_view_url(request, desc),
                    "seed": used_seed,
                    **meta,
                }
                if resp_fmt != "url":
                    vid_bytes = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = base64.b64encode(vid_bytes).decode("ascii")
                data_items.append(item)
            log_access(request.method, request.path, f"videos_gen({family})", 200, t0)
            return web.json_response(
                {
                    "created": int(time.time()),
                    "model": model_id,
                    "seed": used_seed,
                    **meta,
                    "data": data_items,
                },
                status=200,
            )
        except ValueError as exc:
            log_access(request.method, request.path, "videos_gen", 400, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        except TimeoutError as exc:
            log_access(request.method, request.path, "videos_gen", 504, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=504)
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "videos_gen", 502, t0)
            return web.json_response({"error": {"message": str(exc)}}, status=502)

    async def handle_videos_poll(
        request: "web.Request",
        session: "aiohttp.ClientSession",
        clean_path: str,
        t0: int,
    ) -> "web.StreamResponse":
        prompt_id = clean_path.split("/v1/videos/generations/", 1)[1].strip("/")
        if not prompt_id or "/" in prompt_id:
            return web.json_response({"error": {"message": "invalid job id"}}, status=400)
        jobs: dict[str, dict[str, Any]] = app["video_jobs"]
        job_meta = jobs.get(prompt_id) or {}
        resp_fmt = (
            request.query.get("response_format", "").strip().lower()
            or str(job_meta.get("response_format") or "b64_json")
        )
        try:
            # Handle 2-stage pipeline jobs (T2I -> Wan 2.2 I2V FP16)
            if job_meta.get("kind") == "pipeline":
                pstatus = str(job_meta.get("status") or "running")
                if pstatus == "failed":
                    return web.json_response(
                        {
                            "id": prompt_id,
                            "status": "failed",
                            "phase": job_meta.get("phase", "failed"),
                            "error": {"message": str(job_meta.get("error") or "pipeline failed")},
                        },
                        status=200,
                    )
                if pstatus != "completed":
                    return web.json_response(
                        {
                            "id": prompt_id,
                            "status": "running",
                            "phase": job_meta.get("phase", "running"),
                            "model": job_meta.get("model", "wan2.2-hq"),
                            "first_frame_model": job_meta.get("first_frame_model"),
                            "seed": job_meta.get("seed"),
                            **(job_meta.get("meta") or {}),
                        },
                        status=200,
                    )
                outputs = job_meta.get("outputs") or []
            else:
                st, hdata = await probe_json(session, f"{comfy_base}/history/{prompt_id}", timeout_sec=10.0)
                if st != 200 or not isinstance(hdata, dict) or prompt_id not in hdata:
                    return web.json_response(
                        {
                            "id": prompt_id,
                            "status": "running",
                            "model": job_meta.get("model", "ltx-2.5"),
                            "seed": job_meta.get("seed"),
                            **(job_meta.get("meta") or {}),
                        },
                        status=200,
                    )
                entry = hdata[prompt_id]
                status_obj = entry.get("status") if isinstance(entry.get("status"), dict) else {}
                if str(status_obj.get("status_str") or "").lower() == "error":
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
                    await comfy_free_memory(session, unload_models=True)
                    comfy_state["last_family"] = ""
                    if prompt_id in jobs:
                        jobs[prompt_id]["freed"] = True

            data_items: list[dict[str, Any]] = []
            for desc in outputs:
                item: dict[str, Any] = {
                    "filename": desc["filename"],
                    "subfolder": desc.get("subfolder", ""),
                    "mime_type": "video/mp4",
                    "url": _output_view_url(request, desc),
                    "seed": job_meta.get("seed"),
                    **(job_meta.get("meta") or {}),
                }
                if resp_fmt != "url":
                    vid_bytes = await comfy_fetch_output_bytes(session, desc)
                    item["b64_json"] = base64.b64encode(vid_bytes).decode("ascii")
                data_items.append(item)
            log_access(request.method, request.path, "videos_poll", 200, t0)
            return web.json_response(
                {
                    "id": prompt_id,
                    "status": "completed",
                    "created": job_meta.get("created", int(time.time())),
                    "model": job_meta.get("model", "ltx-2.5"),
                    "seed": job_meta.get("seed"),
                    **(job_meta.get("meta") or {}),
                    "data": data_items,
                },
                status=200,
            )
        except Exception as exc:  # noqa: BLE001
            log_access(request.method, request.path, "videos_poll", 502, t0)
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
            (b_res, embed_ok, rerank_ok, comfy_ok) = await asyncio.gather(
                probe_json(session, f"{basalt_base}/health", headers=basalt_headers, timeout_sec=3.0),
                check_llama_health(session, embed_base),
                check_llama_health(session, rerank_base),
                check_comfy_health(session),
            )
            b_status, b_body = b_res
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
            )
            if status_code != 200:
                log_access(method, path, "health", status_code, t0)
            return web.json_response(payload, status=status_code)

        if route in ("models", "loras_list", "embed", "rerank", "images_gen", "images_edit", "videos_gen", "videos_poll"):
            if not check_auth(request.headers, expected_key):
                log_access(method, path, route, 401, t0)
                return web.json_response({"error": {"message": "unauthorized"}}, status=401)

        if route == "loras_list":
            return await handle_loras_list(request, session, t0)
        if route == "images_gen":
            return await handle_images_gen(request, session, t0)
        if route == "images_edit":
            return await handle_images_edit(request, session, t0)
        if route == "videos_gen":
            return await handle_videos_gen(request, session, t0)
        if route == "videos_poll":
            return await handle_videos_poll(request, session, upstream_path, t0)

        if route == "comfyui":
            ok, auth_kind = check_comfy_auth(request.headers, comfy_key)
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

        if route == "models":
            b_hdrs = {"Authorization": f"Bearer {expected_key}"}
            if host_hdr := request.headers.get("Host"):
                b_hdrs["Host"] = host_hdr
            if rag_enabled:
                llama_hdrs = {"Authorization": f"Bearer {expected_key}"}
                (b_res, e_res, r_res, comfy_ok) = await asyncio.gather(
                    probe_json(session, f"{basalt_base}/v1/models", headers=b_hdrs, timeout_sec=5.0),
                    probe_json(session, f"{embed_base}/v1/models", headers=llama_hdrs, timeout_sec=3.0),
                    probe_json(session, f"{rerank_base}/v1/models", headers=llama_hdrs, timeout_sec=3.0),
                    check_comfy_health(session),
                )
            else:
                (b_res, comfy_ok) = await asyncio.gather(
                    probe_json(session, f"{basalt_base}/v1/models", headers=b_hdrs, timeout_sec=5.0),
                    check_comfy_health(session),
                )
                e_res = (503, None)
                r_res = (503, None)
            b_status, b_payload = b_res
            e_status, e_payload = e_res
            r_status, r_payload = r_res
            if b_status != 200 or b_payload is None:
                err_status = b_status if b_status != 200 else 502
                err_body = b_payload if b_payload is not None else {"error": {"message": "basalt /v1/models unavailable"}}
                log_access(method, path, "models", err_status, t0)
                return web.json_response(err_body, status=err_status)

            merged = merge_models_payload(
                b_payload,
                rag_enabled and e_status == 200,
                args.embed_alias,
                rag_enabled and r_status == 200,
                args.rerank_alias,
                embed_payload=e_payload,
                rerank_payload=r_payload,
                comfy_ok=comfy_enabled and comfy_ok,
                comfy_packs=comfy_packs,
            )
            log_access(method, path, "models", 200, t0)
            return web.json_response(merged, status=200)

        if route in ("embed", "rerank"):
            target_base = embed_base if route == "embed" else rerank_base
            fwd_headers = filter_hop_by_hop_headers(
                request.headers, keep_host=False, drop_content_length=False
            )
            # Remove client auth headers before injecting canonical llama-server bearer token.
            for hkey in [k for k in fwd_headers if k.lower() in ("authorization", "x-api-key", "cookie")]:
                del fwd_headers[hkey]
            fwd_headers["Authorization"] = f"Bearer {expected_key}"
        elif route == "comfyui":
            target_base = comfy_base
            fwd_headers = filter_hop_by_hop_headers(
                request.headers, keep_host=False, drop_content_length=False
            )
            # Strip gateway auth headers, cookies, and client Origin (already verified by gateway) before forwarding to local ComfyUI.
            for hkey in [k for k in fwd_headers if k.lower() in ("authorization", "x-api-key", "cookie", "origin")]:
                del fwd_headers[hkey]
        else:
            target_base = basalt_base
            fwd_headers = filter_hop_by_hop_headers(
                request.headers, keep_host=True, drop_content_length=False
            )
            for hkey in [k for k in fwd_headers if k.lower() == "cookie"]:
                del fwd_headers[hkey]

        target_url = f"{target_base}{upstream_path}"
        if request.query_string:
            target_url = f"{target_url}?{request.query_string}"

        req_body: Any = None
        if method.upper() not in ("GET", "HEAD"):
            req_body = request.content

        try:
            async with session.request(
                method,
                target_url,
                headers=fwd_headers,
                data=req_body,
                allow_redirects=False,
            ) as upstream:
                resp_headers = filter_hop_by_hop_headers(
                    upstream.headers, keep_host=True, drop_content_length=False
                )
                stream_resp = web.StreamResponse(
                    status=upstream.status,
                    reason=upstream.reason,
                    headers=resp_headers,
                )
                await stream_resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if chunk:
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                if route in ("embed", "rerank") or upstream.status >= 400:
                    log_access(method, path, route, upstream.status, t0)
                return stream_resp
        except asyncio.CancelledError:
            raise
        except aiohttp.ClientError as exc:
            log_access(method, path, route, 502, t0)
            return web.json_response(
                {"error": {"message": f"upstream {route} unreachable: {exc.__class__.__name__}"}},
                status=502,
            )

    async def on_startup(app: "web.Application") -> None:
        connector = aiohttp.TCPConnector(limit=128)
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=None)
        app["http_client"] = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            auto_decompress=False,
        )
        app["comfy_sem"] = asyncio.Semaphore(1)
        app["video_jobs"] = {}
        app["bg_tasks"] = set()

    async def on_cleanup(app: "web.Application") -> None:
        _cancel_idle_unload()
        for t in list(app.get("bg_tasks") or ()):
            if not t.done():
                t.cancel()
        client = app.get("http_client")
        if client is not None:
            await client.close()

    # Use explicit 512 MiB body cap (matching Nginx) rather than 0, because aiohttp 3.10+
    # multipart readers treat client_max_size=0 as 0-byte limit and raise HTTP 413.
    app = web.Application(client_max_size=512 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle_all)

    rag_desc = (
        f"embed={embed_base}[{args.embed_alias}], rerank={rerank_base}[{args.rerank_alias}]"
        if rag_enabled
        else "rag=off"
    )
    comfy_desc = f"comfyui={comfy_base}[{comfy_packs}]" if comfy_enabled else "comfyui=off"
    print(
        f"[rag-gateway] listening on http://{args.host}:{args.port} "
        f"(basalt={basalt_base}, {rag_desc}, {comfy_desc})",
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
    assert resolve_route("GET", "/v1/models") == ("models", "/v1/models")
    assert resolve_route("POST", "/v1/models") == ("basalt", "/v1/models")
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
        "krea2-turbo",
        "ltx-2.5",
    ]
    merged_krea_only = merge_models_payload(
        {"object": "list", "data": [{"id": "qwen4"}]},
        False,
        "qwen3-embed",
        False,
        "qwen3-rerank",
        comfy_ok=True,
        comfy_packs="krea2",
    )
    assert [m["id"] for m in merged_krea_only["data"]] == ["qwen4", "krea2-turbo"]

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
        comfy_packs="krea2",
    )
    assert h_status2 == 200
    assert "rag" not in h_payload2
    assert h_payload2["comfyui"] == {"enabled": True, "ok": True, "packs": "krea2"}

    # Plan B (Adult Max-Quality) pack expansion & backend routing checks
    assert resolve_route("GET", "/v1/loras", rag_enabled=False, comfy_enabled=True) == ("loras_list", "/v1/loras")
    assert _comfy_model_ids_for_packs("adult") == ["chroma1-hd", "wai-illustrious", "wan2.2-hq"]
    assert _comfy_model_ids_for_packs("adult_fp8") == ["chroma1-hd", "wai-illustrious", "wan2.2-fp8"]
    assert _comfy_model_ids_for_packs("adult_img") == ["chroma1-hd", "wai-illustrious"]
    assert resolve_image_backend("auto", _expand_comfy_packs("adult")) == ("chroma", "chroma1-hd")
    assert resolve_image_backend("anime", _expand_comfy_packs("adult")) == ("illustrious", "wai-illustrious")
    assert resolve_image_backend("auto", _expand_comfy_packs("all")) == ("krea2", "krea2-turbo")
    assert resolve_video_backend("auto", _expand_comfy_packs("adult")) == ("wan22_hq", "wan2.2-hq")
    assert resolve_video_backend("auto", _expand_comfy_packs("adult_fp8")) == ("wan22_fp8", "wan2.2-fp8")
    assert resolve_video_backend("auto", _expand_comfy_packs("all")) == ("ltx25", "ltx-2.5")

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
