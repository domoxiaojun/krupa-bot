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
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Mapping, Optional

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

    if clean == "/health":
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


def merge_models_payload(
    basalt_payload: Optional[dict[str, Any]],
    embed_ok: bool,
    embed_alias: str,
    rerank_ok: bool,
    rerank_alias: str,
    embed_payload: Optional[dict[str, Any]] = None,
    rerank_payload: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Merge Basalt /v1/models list (first/primary) with healthy embed/rerank aliases."""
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

        if route in ("models", "embed", "rerank"):
            if not check_auth(request.headers, expected_key):
                log_access(method, path, route, 401, t0)
                return web.json_response({"error": {"message": "unauthorized"}}, status=401)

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
                (b_res, e_res, r_res) = await asyncio.gather(
                    probe_json(session, f"{basalt_base}/v1/models", headers=b_hdrs, timeout_sec=5.0),
                    probe_json(session, f"{embed_base}/v1/models", headers=llama_hdrs, timeout_sec=3.0),
                    probe_json(session, f"{rerank_base}/v1/models", headers=llama_hdrs, timeout_sec=3.0),
                )
            else:
                b_res = await probe_json(session, f"{basalt_base}/v1/models", headers=b_hdrs, timeout_sec=5.0)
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

    async def on_cleanup(app: "web.Application") -> None:
        client = app.get("http_client")
        if client is not None:
            await client.close()

    # Disable aiohttp's 1 MiB body limit to support 1M context prompts, base64 images, and ComfyUI uploads.
    app = web.Application(client_max_size=0)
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
