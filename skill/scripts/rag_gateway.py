#!/usr/bin/env python3
"""Unified single-port HTTP gateway for Basalt + llama.cpp (Embedding + Reranker).

Listens on a single loopback port (default 18060) behind Cloudflare/SSH tunnels:
  - `/health`                              -> aggregated Basalt + Embed + Rerank health
  - `GET /v1/models`                       -> merged model list (Basalt + embed/rerank aliases)
  - `/v1/embeddings`, `/embeddings`, `/embedding` -> llama-embed
  - `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking` -> llama-rerank (/v1/rerank)
  - All other paths (`/v1/chat/completions`, `/v1/messages`, ...) -> true streaming passthrough to Basalt

Pure routing/auth/header/merge logic has zero external dependencies so `--self-test`
runs cleanly without `aiohttp` or network/loopback sockets.
"""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import sys
import time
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


def check_auth(headers: Mapping[str, str], expected_key: str) -> bool:
    """Validate client API key using constant-time digest comparison (fails closed when expected_key empty)."""
    if not expected_key:
        return False
    got = extract_client_key(headers)
    if not got:
        return False
    return hmac.compare_digest(got.encode("utf-8"), expected_key.encode("utf-8"))


def resolve_route(method: str, path: str) -> tuple[str, str]:
    """Map HTTP (method, path) to (route_name, upstream_path)."""
    clean = (path or "/").split("?", 1)[0] or "/"
    if clean == "/health":
        return ("health", "/health")
    if clean == "/v1/models" and (method or "").upper() == "GET":
        return ("models", "/v1/models")
    if clean in ("/v1/embeddings", "/embeddings"):
        return ("embed", "/v1/embeddings")
    if clean == "/embedding":
        return ("embed", "/embedding")
    if clean in ("/v1/rerank", "/v1/reranking", "/rerank", "/reranking"):
        return ("rerank", "/v1/rerank")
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
) -> tuple[int, dict[str, Any]]:
    """Preserve Basalt /health fields while attaching non-breaking `rag` sub-status."""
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

    payload["rag"] = {
        "enabled": True,
        "embed": {"ok": bool(embed_ok), "alias": embed_alias},
        "rerank": {"ok": bool(rerank_ok), "alias": rerank_alias},
    }
    return status_code, payload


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
    allowed_hosts = parse_allowed_hosts_arg(args.allowed_hosts)
    basalt_base = args.basalt_url.rstrip("/")
    embed_base = args.embed_url.rstrip("/")
    rerank_base = args.rerank_url.rstrip("/")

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
        hdrs = {"Authorization": f"Bearer {expected_key}"} if expected_key else None
        status, parsed = await probe_json(session, f"{base_url}/health", headers=hdrs, timeout_sec=3.0)
        if status != 200:
            return False
        if parsed and parsed.get("status") in ("error", "loading model", "unavailable"):
            return False
        return True

    def log_access(method: str, path: str, route: str, status: int, start_ns: int) -> None:
        ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        print(
            f"[rag-gateway] {method} {path} -> {route} status={status} {ms:.1f}ms",
            flush=True,
        )

    async def handle_all(request: "web.Request") -> "web.StreamResponse":
        t0 = time.monotonic_ns()
        method = request.method
        path = request.path
        route, upstream_path = resolve_route(method, path)

        if not check_allowed_host(request.headers.get("Host", ""), allowed_hosts):
            log_access(method, path, route, 403, t0)
            return web.json_response({"error": {"message": "forbidden host"}}, status=403)

        session: aiohttp.ClientSession = request.app["http_client"]

        if route == "health":
            basalt_headers = {}
            if host_hdr := request.headers.get("Host"):
                basalt_headers["Host"] = host_hdr
            (b_res, embed_ok, rerank_ok) = await asyncio.gather(
                probe_json(session, f"{basalt_base}/health", headers=basalt_headers, timeout_sec=3.0),
                check_llama_health(session, embed_base),
                check_llama_health(session, rerank_base),
            )
            b_status, b_body = b_res
            status_code, payload = merge_health_payload(
                b_status,
                b_body,
                embed_ok,
                args.embed_alias,
                rerank_ok,
                args.rerank_alias,
            )
            if status_code != 200:
                log_access(method, path, "health", status_code, t0)
            return web.json_response(payload, status=status_code)

        if route in ("models", "embed", "rerank"):
            if not check_auth(request.headers, expected_key):
                log_access(method, path, route, 401, t0)
                return web.json_response({"error": {"message": "unauthorized"}}, status=401)

        if route == "models":
            b_hdrs = {"Authorization": f"Bearer {expected_key}"}
            if host_hdr := request.headers.get("Host"):
                b_hdrs["Host"] = host_hdr
            llama_hdrs = {"Authorization": f"Bearer {expected_key}"}
            (b_res, e_res, r_res) = await asyncio.gather(
                probe_json(session, f"{basalt_base}/v1/models", headers=b_hdrs, timeout_sec=5.0),
                probe_json(session, f"{embed_base}/v1/models", headers=llama_hdrs, timeout_sec=3.0),
                probe_json(session, f"{rerank_base}/v1/models", headers=llama_hdrs, timeout_sec=3.0),
            )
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
                e_status == 200,
                args.embed_alias,
                r_status == 200,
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
            for hkey in [k for k in fwd_headers if k.lower() in ("authorization", "x-api-key")]:
                del fwd_headers[hkey]
            fwd_headers["Authorization"] = f"Bearer {expected_key}"
        else:
            target_base = basalt_base
            fwd_headers = filter_hop_by_hop_headers(
                request.headers, keep_host=True, drop_content_length=False
            )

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

    # Disable aiohttp's 1 MiB body limit to support 1M context prompts and base64 images.
    app = web.Application(client_max_size=0)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle_all)

    print(
        f"[rag-gateway] listening on http://{args.host}:{args.port} "
        f"(basalt={basalt_base}, embed={embed_base}[{args.embed_alias}], "
        f"rerank={rerank_base}[{args.rerank_alias}])",
        flush=True,
    )
    web.run_app(app, host=args.host, port=args.port, print=None, access_log=None)
    return 0


def run_self_test() -> int:
    """Run offline self-tests covering routing, host filter, auth, header filtering, and payload merges."""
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

    assert resolve_route("GET", "/health") == ("health", "/health")
    assert resolve_route("GET", "/v1/models") == ("models", "/v1/models")
    assert resolve_route("POST", "/v1/models") == ("basalt", "/v1/models")
    assert resolve_route("POST", "/v1/embeddings") == ("embed", "/v1/embeddings")
    assert resolve_route("POST", "/embeddings") == ("embed", "/v1/embeddings")
    assert resolve_route("POST", "/embedding") == ("embed", "/embedding")
    assert resolve_route("POST", "/v1/rerank") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/v1/reranking") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/rerank") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/reranking") == ("rerank", "/v1/rerank")
    assert resolve_route("POST", "/v1/chat/completions") == ("basalt", "/v1/chat/completions")
    assert resolve_route("POST", "/v1/messages") == ("basalt", "/v1/messages")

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
    )
    assert h_status == 200
    assert h_payload["status"] == "ok"
    assert h_payload["max_context"] == 1048576
    assert h_payload["rag"] == {
        "enabled": True,
        "embed": {"ok": True, "alias": "qwen3-embed"},
        "rerank": {"ok": False, "alias": "qwen3-rerank"},
    }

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
