#!/usr/bin/env python3
"""Universal zero-dependency ComfyUI media client: CLI + MCP stdio server.

Talks to the unified G4 gateway (`rag_gateway.py`) over your shared CF or SSH tunnel domain:
  - GET  /v1/models & /v1/models/{id}  (Live enriched Basalt LLM, RAG & ComfyUI model metadata)
  - GET  /v1/loras                     (Installed .safetensors LoRAs in ComfyUI/models/loras)
  - POST /v1/images/generations        (Plan B: chroma1-hd BF16, wai-illustrious FP16; Plan A: krea2-turbo BF16)
  - POST /v1/images/edits              (Img2Img / Masked Inpainting across chroma1-hd, wai-illustrious, krea2-turbo)
  - POST /v1/videos/generations        (Plan B: wan2.2-hq 14B FP16 / wan2.2-fp8; Plan A: ltx-2.5 INT8 w/ audio; async polling)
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
import io
import json
import mimetypes
import os
import secrets
import shutil
import signal
import subprocess
import types
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

SERVER_NAME = "comfy-media"
SERVER_VERSION = "2.2.0"
DEFAULT_OUTPUT_DIR = "comfy_outputs"

_MODEL_SUMMARY_KEYS = (
    "id",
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
    "endpoints",
)


def _summarize_model_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Keep rich non-secret metadata fields returned by gateway /v1/models."""
    summary: dict[str, Any] = {}
    for k in _MODEL_SUMMARY_KEYS:
        if k in entry and entry[k] is not None:
            summary[k] = entry[k]
    return summary


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a dotenv file (ignoring comments and blank lines)."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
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
    if resolved_url.endswith("/v1"):
        resolved_url = resolved_url[:-3]
    resolved_url = resolved_url.rstrip("/")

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
        self.json_body: Optional[dict[str, Any]] = None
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
    _atomic_write_bytes(dst, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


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
    if parsed.path.startswith("/view") and (
        host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")
        or parsed.netloc != base_parsed.netloc
        or parsed.scheme != base_parsed.scheme
    ):
        qs = f"?{parsed.query}" if parsed.query else ""
        return f"{base_clean}{parsed.path}{qs}"
    return u


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip authorization headers when redirecting to a different scheme/host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and (old.scheme.lower(), old.netloc.lower()) != (new.scheme.lower(), new.netloc.lower()):
            for hdr in list(new_req.headers):
                if hdr.lower() in ("authorization", "proxy-authorization", "x-comfy-key"):
                    del new_req.headers[hdr]
            for hdr in list(new_req.unredirected_hdrs):
                if hdr.lower() in ("authorization", "proxy-authorization", "x-comfy-key"):
                    del new_req.unredirected_hdrs[hdr]
        return new_req


def _http_request(
    method: str,
    url: str,
    *,
    headers: Optional[dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 300.0,
) -> tuple[int, bytes, str]:
    parsed = urllib.parse.urlsplit(str(url or ""))
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"unsupported URL scheme for media request: {url!r}")
    req = urllib.request.Request(url, data=body, method=method.upper())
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


def _http_json(
    method: str,
    url: str,
    *,
    api_key: str = "",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body: Optional[bytes] = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _status, raw, _ctype = _http_request(method, url, headers=headers, body=body, timeout=timeout)
    try:
        parsed = json.loads(raw.decode("utf-8", "replace"))
    except ValueError as exc:
        raise RuntimeError(f"Invalid JSON from {url}: {raw[:300]!r}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected non-object JSON from {url}")
    return parsed


def _build_multipart_body(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = f"----ComfyMedia{secrets.token_hex(12)}"
    buf = io.BytesIO()
    for name, val in fields.items():
        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        buf.write(val.encode("utf-8"))
        buf.write(b"\r\n")
    for name, (fname, data, ctype) in files.items():
        safe_fname = Path(fname).name.replace('"', "_")
        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(
            f'Content-Disposition: form-data; name="{name}"; filename="{safe_fname}"\r\n'.encode("utf-8")
        )
        buf.write(f"Content-Type: {ctype}\r\n\r\n".encode("ascii"))
        buf.write(data)
        buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode("ascii"))
    return buf.getvalue(), f"multipart/form-data; boundary={boundary}"


def _resolve_output_path(
    output_path: Optional[str],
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


class ComfyMediaClient:
    """High-level client shared by CLI commands and MCP server tools."""

    def __init__(self, base_url: str, api_key: str, comfy_key: str = "") -> None:
        self.base_url, self.api_key = _require_connection(base_url, api_key)
        self.comfy_key = comfy_key or self.api_key

    def status(self, *, model_id: Optional[str] = None) -> dict[str, Any]:
        if model_id and model_id.strip():
            return self.get_model(model_id.strip())
        health: Optional[dict[str, Any]] = None
        for ep in ("/health", "/v1/health"):
            try:
                health = _http_json("GET", f"{self.base_url}{ep}", timeout=15.0)
                break
            except RuntimeError:
                continue
        models = _http_json("GET", f"{self.base_url}/v1/models", api_key=self.api_key, timeout=15.0)
        raw_items = [m for m in (models.get("data") or []) if isinstance(m, dict)]
        out: dict[str, Any] = {
            "base_url": self.base_url,
            "health": health or {"note": "health endpoint not proxied on this host; /v1/models reachable"},
            "models": [m.get("id") for m in raw_items if m.get("id")],
            "model_details": [_summarize_model_entry(m) for m in raw_items],
        }
        try:
            vids = _http_json("GET", f"{self.base_url}/v1/videos/generations", api_key=self.api_key, timeout=5.0)
            active = [
                j for j in (vids.get("data") or [])
                if isinstance(j, dict) and str(j.get("status") or "").lower() in ("queued", "running", "cancelling")
            ]
            if active or (isinstance(vids.get("queue"), dict) and (vids["queue"].get("running_count") or vids["queue"].get("pending_count"))):
                out["active_videos"] = active
                if isinstance(vids.get("queue"), dict):
                    out["video_queue"] = vids["queue"]
        except RuntimeError:
            pass
        return out

    def list_videos(self) -> dict[str, Any]:
        """List active and recent gateway video jobs plus live ComfyUI /queue status."""
        try:
            res = _http_json("GET", f"{self.base_url}/v1/videos/generations", api_key=self.api_key, timeout=15.0)
            res.setdefault("base_url", self.base_url)
            return res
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
        size: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: Optional[int] = None,
        n: int = 1,
        negative_prompt: str = "",
        loras: Optional[list[Any]] = None,
        output_path: Optional[str] = None,
        free_vram: bool = False,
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

        res = _http_json(
            "POST",
            f"{self.base_url}/v1/images/generations",
            api_key=self.api_key,
            payload=payload,
            timeout=390.0,
        )
        items = res.get("data") or []
        used_model = str(res.get("model") or model or "image")
        prefix = used_model.replace(".", "_").replace("-", "_")
        saved: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            b64 = str(item.get("b64_json") or "")
            if not b64:
                continue
            raw = base64.b64decode(b64)
            dst = _resolve_output_path(output_path, prefix=prefix, ext="png", index=idx, total=len(items))
            dst.write_bytes(raw)
            saved.append(
                {
                    "path": str(dst.resolve()),
                    "bytes": len(raw),
                    "url": item.get("url", ""),
                    "seed": item.get("seed", res.get("seed")),
                    "b64_json": b64,
                    "mime_type": "image/png",
                }
            )
        return {
            "model": used_model,
            "width": res.get("width"),
            "height": res.get("height"),
            "seed": res.get("seed"),
            "prompt": prompt,
            "files": saved,
        }

    def edit_image(
        self,
        image_path: str,
        prompt: str,
        *,
        model: str = "auto",
        mask_path: Optional[str] = None,
        mask_channel: str = "",
        denoise: Optional[float] = None,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: Optional[int] = None,
        negative_prompt: str = "",
        loras: Optional[list[Any]] = None,
        output_path: Optional[str] = None,
        free_vram: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "auto",
            "prompt": prompt,
            "image_b64": _encode_file_b64(image_path),
            "response_format": "b64_json",
            "free_vram": free_vram,
        }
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

        res = _http_json(
            "POST",
            f"{self.base_url}/v1/images/edits",
            api_key=self.api_key,
            payload=payload,
            timeout=390.0,
        )
        items = res.get("data") or []
        used_model = str(res.get("model") or model or "edit")
        prefix = f"{used_model.replace('.', '_').replace('-', '_')}_edit"
        saved: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            b64 = str(item.get("b64_json") or "")
            if not b64:
                continue
            raw = base64.b64decode(b64)
            dst = _resolve_output_path(output_path, prefix=prefix, ext="png", index=idx, total=len(items))
            dst.write_bytes(raw)
            saved.append(
                {
                    "path": str(dst.resolve()),
                    "bytes": len(raw),
                    "url": item.get("url", ""),
                    "seed": item.get("seed", res.get("seed")),
                    "denoise": item.get("denoise", res.get("denoise")),
                    "b64_json": b64,
                    "mime_type": "image/png",
                }
            )
        return {
            "model": used_model,
            "seed": res.get("seed"),
            "denoise": res.get("denoise"),
            "prompt": prompt,
            "source_image": str(Path(image_path).expanduser().resolve()),
            "files": saved,
        }

    def _download_video_outputs(
        self,
        res: dict[str, Any],
        *,
        output_path: Optional[str],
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
            raw: Optional[bytes] = None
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
        output_path: Optional[str] = None,
        timeout_sec: Optional[float] = None,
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
        encoded = urllib.parse.quote(jid, safe="")
        poll_path = f"/v1/videos/generations/{encoded}"
        deadline = time.monotonic() + float(timeout_sec)
        last_prog_sig: Optional[tuple[Any, ...]] = None
        res: Optional[dict[str, Any]] = None

        try:
            with _install_interrupt_signals(True):
                while time.monotonic() < deadline:
                    polled = _http_json(
                        "GET",
                        f"{self.base_url}{poll_path}?response_format=url",
                        api_key=self.api_key,
                        timeout=60.0,
                    )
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
                    time.sleep(2.0)
                else:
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
        model: str = "auto",
        image_path: Optional[str] = None,
        size: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        duration_sec: float = 5.0,
        frames: Optional[int] = None,
        fps: Optional[int] = None,
        strength: float = 0.7,
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        fast: bool = False,
        style: str = "",
        first_frame_prompt: str = "",
        first_frame_model: str = "",
        loras: Optional[list[Any]] = None,
        seed: Optional[int] = None,
        negative_prompt: str = "",
        video_vae: str = "",
        output_path: Optional[str] = None,
        free_vram: bool = True,
        timeout_sec: Optional[float] = None,
        detach: bool = False,
        force: bool = False,
        attach_existing: bool = True,
        cancel_on_exit: bool = True,
        on_job_id: Optional[Callable[[str, bool], None]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "auto",
            "prompt": prompt,
            "duration": duration_sec,
            "strength": strength,
            "fast": bool(fast),
            "response_format": "url",
            "free_vram": free_vram,
            "async": True,
        }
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
            f"{self.base_url}/v1/videos/generations/{encoded}",
            api_key=self.api_key,
            timeout=15.0,
        )

    def extend_video(
        self,
        prompts: list[str],
        *,
        image_path: Optional[str] = None,
        model: str = "auto",
        size: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        segment_duration: float = 5.0,
        fps: Optional[int] = None,
        fast: bool = False,
        style: str = "",
        first_frame_model: str = "",
        loras: Optional[list[Any]] = None,
        negative_prompt: str = "",
        seed: Optional[int] = None,
        output_path: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        resume_dir: Optional[str] = None,
        force: bool = False,
        cancel_on_exit: Optional[bool] = None,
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

                res: Optional[dict[str, Any]] = None
                if persistent and seg_rec.get("completed") and seg_out.is_file() and seg_out.stat().st_size > 0:
                    print(
                        f"[comfy-media] resume: reusing completed segment {idx + 1}/{len(clean_prompts)} ({seg_out.name})",
                        file=sys.stderr,
                        flush=True,
                    )
                    res = {
                        "seed": seg_rec.get("seed", seg_seed),
                        "duration_sec": seg_rec.get("duration_sec", segment_duration),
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
                    def _record_job_id(jid: str, _owned: bool, _sk: str = seg_key, _sr: dict[str, Any] = seg_rec) -> None:
                        _sr["active_job_id"] = jid
                        _sr["prompt"] = seg_prompt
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
                                check=False, capture_output=True,
                            )
                            if not tmp_frame.is_file() or tmp_frame.stat().st_size == 0:
                                tmp_frame.unlink(missing_ok=True)
                                subprocess.run(
                                    [ffmpeg_bin, "-y", "-v", "error", "-i", str(seg_path),
                                     "-map", "0:v:0", "-update", "1", str(tmp_frame)],
                                    check=False, capture_output=True,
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
                            capture_output=True, text=True,
                        )
                        return bool(probe.stdout.strip())
                    probe = subprocess.run(
                        [ffmpeg_bin, "-hide_banner", "-i", str(seg_path)],
                        capture_output=True, text=True,
                    )
                    return "Stream #" in probe.stderr and "Audio:" in probe.stderr

                has_audio = all(_segment_has_audio(sf) for sf in seg_files)
                eff_fps = float(fps or 16)
                audio_trim = 1.0 / max(1.0, eff_fps)
                inputs: list[str] = []
                filters: list[str] = []
                concat_refs: list[str] = []
                for idx, sf in enumerate(seg_files):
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
                try:
                    subprocess.check_call(
                        [
                            ffmpeg_bin, "-y", "-v", "error",
                            *inputs,
                            "-filter_complex", ";".join(filters),
                            *map_args,
                            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(tmp_dst),
                        ]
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
        upload_images: Optional[dict[str, str]] = None,
        output_dir: Optional[str] = None,
        timeout_sec: float = 600.0,
    ) -> dict[str, Any]:
        wf_text = json.dumps(workflow, ensure_ascii=False)
        uploaded_map: dict[str, str] = {}
        for placeholder, local_path in (upload_images or {}).items():
            remote_name = self.upload_image(local_path)
            uploaded_map[placeholder] = remote_name
            wf_text = wf_text.replace(placeholder, remote_name)
        wf_final = json.loads(wf_text)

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
        entry: Optional[dict[str, Any]] = None
        while time.monotonic() < deadline:
            time.sleep(0.75)
            hist = _http_json("GET", f"{self.base_url}/history/{prompt_id}", api_key=self.comfy_key, timeout=15.0)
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
        reference_audio: Optional[str] = None,
        reference_text: str = "",
        x_vector_only_mode: bool = False,
        output_path: Optional[str] = None,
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

        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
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
        response_format: str = "verbose_json",
        translate: bool = False,
        timeout_sec: float = 300.0,
    ) -> dict[str, Any]:
        src = Path(audio_path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"audio file not found: {audio_path}")
        endpoint = "/v1/audio/translations" if translate else "/v1/audio/transcriptions"
        boundary = f"----QwenAudioBoundary{secrets.token_hex(8)}"
        mime = mimetypes.guess_type(src.name)[0] or "application/octet-stream"
        parts: list[bytes] = []

        def add_field(k: str, v: str) -> None:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
            )

        add_field("model", model or "qwen3-asr")
        add_field("response_format", response_format or "verbose_json")
        if language:
            add_field("language", language)
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{src.name}\"\r\n"
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
            + src.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        mp_body = b"".join(parts)
        status, body, ctype = _http_request(
            "POST",
            f"{self.base_url}{endpoint}",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            body=mp_body,
            timeout=timeout_sec,
        )
        if status != 200:
            raise RuntimeError(f"POST {endpoint} failed (HTTP {status}): {body.decode('utf-8', 'replace')[:500]}")
        if response_format == "text":
            return {"text": body.decode("utf-8", "replace"), "content_type": ctype}
        return json.loads(body.decode("utf-8", "replace"))


# ----------------------------- MCP stdio Server -----------------------------

_DISCOVERY = "Call comfy_status({}) once before each new media task. Use live model_details: match task/endpoints and capabilities; skip assets_ready=false (missing means unknown). Prefer default_for unless requested otherwise. Never silently substitute an unavailable requested model. Refresh after server changes, not on polls or cancellation."
_PREFLIGHT = "First call comfy_status({}) for this new task; use only compatible live models. "

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "comfy_status",
        "description": (
            "Call without model_id before each new media task. Check G4 server health (Basalt LLM, RAG, ComfyUI) and live enriched /v1/models metadata "
            "(model IDs, default_for, parameters, comfyui.assets_ready, weights, basalt runtime). "
            "Optionally pass model_id to inspect one model in full via GET /v1/models/{id}."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {
                    "type": "string",
                    "description": "Optional canonical model ID, alias, or weight filename to retrieve full details from GET /v1/models/{id}.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "comfy_list_loras",
        "description": "List all .safetensors LoRA files currently available in ComfyUI/models/loras on the server.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "comfy_generate_image",
        "description": (
            _PREFLIGHT + "Generate a PNG and return an inline preview. auto uses the server default, not style detection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Detailed English image generation prompt (or booru tags for wai-illustrious)."},
                "model": {"type": "string", "description": "Target model: 'auto' (default), 'chroma1-hd' (realistic), 'wai-illustrious' (anime SDXL), 'noobai-xl' (Plan C anime), 'anima-turbo' (optional anime), 'z-image' (optional photoreal), or 'krea2-turbo'."},
                "size": {"type": "string", "description": "WIDTHxHEIGHT or preset ('1024x1024', '3:4', '9:16', '16:9', 'portrait', 'landscape')."},
                "width": {"type": "integer", "description": "Optional explicit output width (overrides size width)."},
                "height": {"type": "integer", "description": "Optional explicit output height (overrides size height)."},
                "steps": {"type": "integer", "description": "Optional sampling steps (omit for live model default)."},
                "cfg": {"type": "number", "description": "Optional guidance scale (omit for live model default)."},
                "seed": {"type": "integer", "description": "Optional deterministic seed (>=0)."},
                "n": {"type": "integer", "description": "Batch count 1..4 (default 1)."},
                "negative_prompt": {"type": "string", "description": "Optional negative prompt."},
                "loras": {
                    "type": "array",
                    "description": "Optional LoRA specs (e.g. ['my_style.safetensors:0.8']).",
                    "items": {"type": "string"},
                },
                "output_path": {"type": "string", "description": "Optional local file path or directory to save PNG."},
                "return_image": {"type": "boolean", "description": "Include inline base64 image block for visual inspection (default true)."},
                "free_vram": {"type": "boolean", "description": "Free VRAM immediately after generation (default false; auto-unloads after 60s idle)."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "comfy_edit_image",
        "description": (
            _PREFLIGHT + "Edit a local image using a model listing /v1/images/edits. "
            "Saves edited PNG locally and returns inline image preview for visual verification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to the local input image (PNG/JPG/WEBP)."},
                "prompt": {"type": "string", "description": "Detailed English prompt describing the desired edited result."},
                "model": {"type": "string", "description": "Target model: 'auto' (default), 'chroma1-hd', 'wai-illustrious', 'noobai-xl', 'anima-turbo', 'z-image', or 'krea2-turbo'."},
                "mask_path": {"type": "string", "description": "Optional mask PNG (transparent alpha=0 or white pixels mark edit area)."},
                "mask_channel": {"type": "string", "description": "Optional mask interpretation: 'auto' (default), 'alpha', or 'red'/'grayscale'."},
                "denoise": {"type": "number", "description": "Edit strength 0.05..1.0 (default 0.60 img2img / 0.75 inpaint)."},
                "steps": {"type": "integer", "description": "Optional sampling steps (omitted uses model optimum)."},
                "cfg": {"type": "number", "description": "Optional guidance scale (omitted uses model optimum)."},
                "seed": {"type": "integer", "description": "Optional deterministic seed."},
                "negative_prompt": {"type": "string", "description": "Optional negative prompt."},
                "loras": {"type": "array", "description": "Optional LoRA specs.", "items": {"type": "string"}},
                "output_path": {"type": "string", "description": "Optional local path to save the edited PNG."},
                "return_image": {"type": "boolean", "description": "Include inline image preview (default true)."},
                "free_vram": {"type": "boolean", "description": "Ask ComfyUI to free cached VRAM after edit (default false)."},
            },
            "required": ["image_path", "prompt"],
        },
    },
    {
        "name": "comfy_generate_video",
        "description": (
            _PREFLIGHT + "Generate MP4 asynchronously. For wan2.2-hq without an image, verify t2i_to_i2v_chain and a ready first-frame model. Check audio support if needed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Cinematic English description of subject, motion, camera, and lighting."},
                "model": {"type": "string", "description": "Target video model: 'auto' (default), 'wan2.2-hq', 'wan2.2-fp8', or 'ltx-2.5'."},
                "image_path": {"type": "string", "description": "Optional local first-frame image path for Image-to-Video (I2V)."},
                "size": {"type": "string", "description": "Optional WIDTHxHEIGHT or video preset ('720x1280', '1280x720', '480x832', '832x480', '3:4', '9:16', '16:9')."},
                "width": {"type": "integer", "description": "Optional output width."},
                "height": {"type": "integer", "description": "Optional output height."},
                "duration_sec": {"type": "number", "description": "Target clip duration in seconds (default 5.0; up to 10s Wan 2.2 / 20s LTX-2.5)."},
                "frames": {"type": "integer", "description": "Optional explicit frame count (4k+1 for Wan 2.2; 8k+1 for LTX-2.5)."},
                "fps": {"type": "integer", "description": "Optional FPS (omitted uses model native: 16 for Wan 2.2, 24 for LTX-2.5)."},
                "steps": {"type": "integer", "description": "Optional sampling steps (omitted uses model optimum: Wan 2.2 20 full / 4 fast)."},
                "cfg": {"type": "number", "description": "Optional guidance scale (omitted uses model optimum: Wan 2.2 3.5 full / 1.0 fast)."},
                "fast": {"type": "boolean", "description": "Wan 2.2 fast 4-step LightX2V LoRA mode (default false = 20-step full quality)."},
                "style": {"type": "string", "description": "Wan HQ style hint only. Prefer explicit first_frame_model from ready image models."},
                "first_frame_prompt": {"type": "string", "description": "Optional dedicated prompt for Step-1 keyframe generation."},
                "first_frame_model": {"type": "string", "description": "Optional explicit Step-1 T2I model ('chroma1-hd', 'wai-illustrious', 'noobai-xl', 'anima-turbo', 'z-image', or 'krea2-turbo')."},
                "loras": {"type": "array", "description": "Optional LoRA specs (e.g. ['motion.safetensors:0.8:both']).", "items": {"type": "string"}},
                "strength": {"type": "number", "description": "LTX-2.5 I2V conditioning strength 0..1 (default 0.7)."},
                "seed": {"type": "integer", "description": "Optional deterministic seed."},
                "negative_prompt": {"type": "string", "description": "Optional negative prompt."},
                "video_vae": {"type": "string", "description": "Optional LTX-2.5 video VAE override filename."},
                "output_path": {"type": "string", "description": "Optional local path to save the MP4."},
                "free_vram": {"type": "boolean", "description": "Unload video weights after render (default true)."},
                "timeout_sec": {"type": "number", "description": "Optional client polling timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)."},
                "detach": {"type": "boolean", "description": "Submit async job and return job_id immediately without waiting (use comfy_watch_video to download later)."},
                "force": {"type": "boolean", "description": "Bypass duplicate-job protection (default false auto-attaches to an identical active job)."},
                "cancel_on_exit": {"type": "boolean", "description": "Cancel the remote video job when this tool call is interrupted or times out (default false in MCP so host call timeouts do not destroy running 720p renders)."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "comfy_list_videos",
        "description": "List active and recent gateway async video jobs plus live ComfyUI /queue counts. Use before submitting long 720p videos to avoid duplicate queueing.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "comfy_watch_video",
        "description": "Watch an existing async video job by job_id and download the finished MP4 locally without re-submitting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Gateway video job ID (vid_...)."},
                "output_path": {"type": "string", "description": "Optional local path to save the MP4."},
                "timeout_sec": {"type": "number", "description": "Optional client polling timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)."},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "comfy_cancel_video",
        "description": "Cancel a queued or running async video job (or raw ComfyUI prompt_id) and interrupt ComfyUI immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Gateway video job ID (vid_...) or ComfyUI prompt_id."},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "comfy_extend_video",
        "description": (
            _PREFLIGHT + "Generate a long seamless multi-segment video (e.g. 15s, 20s, 30s+) by chaining each segment's last frame "
            "into the next I2V segment and stitching cleanly with ffmpeg (dropping duplicate boundary frames). Pass resume_dir for crash-safe resumption across short tool timeouts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompts": {
                    "type": "array",
                    "description": "Ordered list of per-segment motion prompts (e.g. 3 prompts x 5s = 15s video).",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "image_path": {"type": "string", "description": "Optional starting first-frame image for segment 1."},
                "model": {"type": "string", "description": "Target model: 'auto' (default), 'wan2.2-hq', 'wan2.2-fp8', or 'ltx-2.5'."},
                "size": {"type": "string", "description": "Optional WIDTHxHEIGHT or video preset ('720x1280', '1280x720', '3:4', '9:16', '16:9')."},
                "width": {"type": "integer", "description": "Optional output width."},
                "height": {"type": "integer", "description": "Optional output height."},
                "segment_duration": {"type": "number", "description": "Seconds per segment (default 5.0)."},
                "fps": {"type": "integer", "description": "Optional FPS (omitted uses model native: 16 for Wan 2.2, 24 for LTX-2.5)."},
                "fast": {"type": "boolean", "description": "Wan 2.2 fast 4-step mode (default false = max quality)."},
                "style": {"type": "string", "description": "Optional 'realistic' or 'anime' for segment 1 keyframe."},
                "first_frame_model": {"type": "string", "description": "Optional explicit T2I model for segment 1 keyframe."},
                "loras": {"type": "array", "description": "Optional LoRA specs.", "items": {"type": "string"}},
                "negative_prompt": {"type": "string", "description": "Optional negative prompt applied to all segments."},
                "seed": {"type": "integer", "description": "Optional base seed."},
                "output_path": {"type": "string", "description": "Optional local path for the stitched MP4."},
                "timeout_sec": {"type": "number", "description": "Optional per-segment client polling timeout seconds."},
                "resume_dir": {"type": "string", "description": "Optional persistent directory to cache completed segments & active job_id for crash-safe resumption."},
                "force": {"type": "boolean", "description": "Bypass duplicate-job protection when submitting segments (default false)."},
            },
            "required": ["prompts"],
        },
    },
    {
        "name": "comfy_run_workflow",
        "description": (
            _PREFLIGHT + "Execute a ComfyUI API workflow; verify exact assets and nodes separately. "
            "Optionally upload local images and replace placeholder strings before submission."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workflow": {"type": "object", "description": "ComfyUI API prompt JSON object (node_id -> {class_type, inputs})."},
                "upload_images": {
                    "type": "object",
                    "description": "Optional map of placeholder string -> local image path to upload and substitute.",
                    "additionalProperties": {"type": "string"},
                },
                "output_dir": {"type": "string", "description": "Optional directory to save downloaded outputs."},
                "timeout_sec": {"type": "number", "description": "Execution timeout seconds (default 600)."},
                "return_images": {"type": "boolean", "description": "Include inline image previews for generated image outputs (default true)."},
            },
            "required": ["workflow"],
        },
    },
    {
        "name": "audio_list_voices",
        "description": "Call comfy_status({}) first to confirm audio models are enabled; list built-in Qwen3-TTS voices, OpenAI voice aliases, supported formats, and cloning/design availability.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "audio_tts",
        "description": (
            _PREFLIGHT
            + "Synthesize speech with Qwen3-TTS (/v1/audio/speech). Supports built-in CustomVoice speakers "
            "(Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan, Aiden, Ono_Anna, Sohee + OpenAI aliases), "
            "zero-shot voice cloning via reference_audio (+ optional reference_text), and VoiceDesign via model='qwen3-tts-design' + instructions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to synthesize."},
                "model": {"type": "string", "description": "qwen3-tts (default), qwen3-tts-clone, or qwen3-tts-design."},
                "voice": {"type": "string", "description": "Speaker name or OpenAI alias (default Vivian)."},
                "language": {"type": "string", "description": "Language name or ISO code (default Auto)."},
                "instructions": {"type": "string", "description": "Optional emotion/style instruction (CustomVoice) or voice persona description (VoiceDesign)."},
                "response_format": {"type": "string", "description": "mp3 (default), wav, opus, aac, flac, pcm."},
                "speed": {"type": "number", "description": "Playback speed 0.25..4.0 (default 1.0)."},
                "reference_audio": {"type": "string", "description": "Local path to reference audio clip for zero-shot voice cloning."},
                "reference_text": {"type": "string", "description": "Transcript of reference_audio (recommended for best cloning quality; if omitted uses x_vector_only_mode)."},
                "x_vector_only_mode": {"type": "boolean", "description": "Force speaker-embedding-only cloning without reference_text."},
                "output_path": {"type": "string", "description": "Optional local output file path."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "audio_stt",
        "description": _PREFLIGHT + "Transcribe or translate an audio file using Qwen3-ASR (/v1/audio/transcriptions or /v1/audio/translations).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_path": {"type": "string", "description": "Local path to input audio file (wav/mp3/m4a/ogg/flac/webm)."},
                "language": {"type": "string", "description": "Optional language hint (e.g. zh, en, ja); auto-detected when omitted."},
                "response_format": {"type": "string", "description": "verbose_json (default), json, or text."},
                "translate": {"type": "boolean", "description": "If true, use /v1/audio/translations to translate speech to English."},
            },
            "required": ["audio_path"],
        },
    },
]


def _strip_b64_for_text(obj: dict[str, Any]) -> dict[str, Any]:
    clean = dict(obj)
    if isinstance(clean.get("files"), list):
        clean["files"] = [
            {k: v for k, v in f.items() if k != "b64_json"}
            for f in clean["files"]
            if isinstance(f, dict)
        ]
    return clean


def dispatch_mcp_request(
    req: dict[str, Any],
    *,
    client_factory: Any,
) -> Optional[dict[str, Any]]:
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
                res = client.status(model_id=args.get("model_id"))
                content.append({"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)})
            elif name == "comfy_list_loras":
                res = client.list_loras()
                content.append({"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)})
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
                    output_path=args.get("output_path"),
                    free_vram=bool(args.get("free_vram", False)),
                )
                content.append({"type": "text", "text": json.dumps(_strip_b64_for_text(res), indent=2, ensure_ascii=False)})
                if bool(args.get("return_image", True)):
                    max_inline = int(os.environ.get("COMFY_MCP_MAX_IMAGE_BYTES", "2000000"))
                    for f in res.get("files") or []:
                        if f.get("b64_json") and int(f.get("bytes") or 0) <= max_inline:
                            content.append(
                                {"type": "image", "data": f["b64_json"], "mimeType": f.get("mime_type", "image/png")}
                            )
            elif name == "comfy_edit_image":
                res = client.edit_image(
                    str(args["image_path"]),
                    str(args["prompt"]),
                    model=str(args.get("model") or "auto"),
                    mask_path=args.get("mask_path"),
                    mask_channel=str(args.get("mask_channel") or ""),
                    denoise=float(args["denoise"]) if args.get("denoise") is not None else None,
                    steps=int(args["steps"]) if args.get("steps") is not None else None,
                    cfg=float(args["cfg"]) if args.get("cfg") is not None else None,
                    seed=int(args["seed"]) if args.get("seed") is not None else None,
                    negative_prompt=str(args.get("negative_prompt") or ""),
                    loras=args.get("loras"),
                    output_path=args.get("output_path"),
                    free_vram=bool(args.get("free_vram", False)),
                )
                content.append({"type": "text", "text": json.dumps(_strip_b64_for_text(res), indent=2, ensure_ascii=False)})
                if bool(args.get("return_image", True)):
                    max_inline = int(os.environ.get("COMFY_MCP_MAX_IMAGE_BYTES", "2000000"))
                    for f in res.get("files") or []:
                        if f.get("b64_json") and int(f.get("bytes") or 0) <= max_inline:
                            content.append(
                                {"type": "image", "data": f["b64_json"], "mimeType": f.get("mime_type", "image/png")}
                            )
            elif name == "comfy_generate_video":
                res = client.generate_video(
                    str(args["prompt"]),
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
                    strength=float(args.get("strength", 0.7)),
                    seed=int(args["seed"]) if args.get("seed") is not None else None,
                    negative_prompt=str(args.get("negative_prompt") or ""),
                    video_vae=str(args.get("video_vae") or ""),
                    output_path=args.get("output_path"),
                    free_vram=bool(args.get("free_vram", True)),
                    timeout_sec=float(args["timeout_sec"]) if args.get("timeout_sec") is not None else None,
                    detach=bool(args.get("detach", False)),
                    force=bool(args.get("force", False)),
                    cancel_on_exit=bool(args.get("cancel_on_exit", False)),
                )
                content.append({"type": "text", "text": json.dumps(_strip_b64_for_text(res), indent=2, ensure_ascii=False)})
            elif name == "comfy_list_videos":
                res = client.list_videos()
                content.append({"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)})
            elif name == "comfy_watch_video":
                res = client.watch_video(
                    str(args["job_id"]),
                    output_path=args.get("output_path"),
                    timeout_sec=float(args["timeout_sec"]) if args.get("timeout_sec") is not None else None,
                )
                content.append({"type": "text", "text": json.dumps(_strip_b64_for_text(res), indent=2, ensure_ascii=False)})
            elif name == "comfy_cancel_video":
                res = client.cancel_video(str(args["job_id"]))
                content.append({"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)})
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
                    negative_prompt=str(args.get("negative_prompt") or ""),
                    seed=int(args["seed"]) if args.get("seed") is not None else None,
                    output_path=args.get("output_path"),
                    timeout_sec=float(args["timeout_sec"]) if args.get("timeout_sec") is not None else None,
                    resume_dir=args.get("resume_dir"),
                    force=bool(args.get("force", False)),
                )
                content.append({"type": "text", "text": json.dumps(_strip_b64_for_text(res), indent=2, ensure_ascii=False)})
            elif name == "comfy_run_workflow":
                res = client.run_workflow(
                    args["workflow"],
                    upload_images=args.get("upload_images"),
                    output_dir=args.get("output_dir"),
                    timeout_sec=float(args.get("timeout_sec", 600.0)),
                )
                content.append({"type": "text", "text": json.dumps(_strip_b64_for_text(res), indent=2, ensure_ascii=False)})
                if bool(args.get("return_images", True)):
                    max_inline = int(os.environ.get("COMFY_MCP_MAX_IMAGE_BYTES", "2000000"))
                    for f in res.get("files") or []:
                        if (
                            f.get("b64_json")
                            and str(f.get("mime_type", "")).startswith("image/")
                            and int(f.get("bytes") or 0) <= max_inline
                        ):
                            content.append(
                                {"type": "image", "data": f["b64_json"], "mimeType": f["mime_type"]}
                            )
            elif name == "audio_list_voices":
                res = client.list_voices()
                content.append({"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)})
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
                content.append({"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)})
            elif name == "audio_stt":
                res = client.speech_to_text(
                    str(args["audio_path"]),
                    language=str(args.get("language") or ""),
                    response_format=str(args.get("response_format") or "verbose_json"),
                    translate=bool(args.get("translate", False)),
                )
                content.append({"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)})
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

    def make_client() -> ComfyMediaClient:
        url, key, ckey = resolve_connection(
            base_url=args.base_url,
            api_key=args.api_key,
            comfy_key=args.comfy_key,
            env_file=args.env_file,
        )
        return ComfyMediaClient(url, key, ckey)

    def write_msg(payload: dict[str, Any], framed: bool) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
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
    with tempfile.TemporaryDirectory(prefix="comfy_media_test_") as td:
        envp = Path(td) / ".env"
        envp.write_text('PUBLIC_HOST="demo.example.com"\nBASALT_KEY=test-key-123\n', encoding="utf-8")
        old_env = {k: os.environ.pop(k, None) for k in ("COMFY_API_BASE", "COMFY_API_KEY", "PUBLIC_URL", "PUBLIC_HOST", "BASALT_KEY", "COMFYUI_KEY")}
        try:
            u, k, ck = resolve_connection(env_file=str(envp))
            assert u == "https://demo.example.com", f"unexpected url: {u}"
            assert k == "test-key-123" and ck == "test-key-123"
        finally:
            for k_env, v_env in old_env.items():
                if v_env is not None:
                    os.environ[k_env] = v_env

        # MCP protocol handshake + tools/list + mock tools/call with inline image & enriched status verification
        tiny_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
        recorded_calls: list[tuple[str, dict[str, Any]]] = []

        class _FakeClient:
            def status(self, *, model_id: Optional[str] = None) -> dict[str, Any]:
                recorded_calls.append(("status", {"model_id": model_id}))
                if model_id:
                    return {
                        "base_url": "https://demo.example.com",
                        "model": {"id": model_id, "task": "video", "comfyui": {"assets_ready": True}},
                    }
                return {
                    "base_url": "https://demo.example.com",
                    "models": ["qwen4", "chroma1-hd", "wan2.2-hq"],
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

            def generate_image(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("generate_image", {"prompt": prompt, **kwargs}))
                p = Path(td) / "out.png"
                p.write_bytes(base64.b64decode(tiny_png))
                return {
                    "model": "chroma1-hd",
                    "width": kwargs.get("width") or 1024,
                    "height": kwargs.get("height") or 1024,
                    "seed": 42,
                    "prompt": prompt,
                    "files": [{"path": str(p), "bytes": 12, "b64_json": tiny_png, "mime_type": "image/png"}],
                }

            def edit_image(self, image_path: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("edit_image", {"image_path": image_path, "prompt": prompt, **kwargs}))
                p = Path(td) / "edit.png"
                p.write_bytes(base64.b64decode(tiny_png))
                return {
                    "model": "chroma1-hd",
                    "seed": 7,
                    "denoise": 0.6,
                    "prompt": prompt,
                    "files": [{"path": str(p), "bytes": 12, "b64_json": tiny_png, "mime_type": "image/png"}],
                }

            def generate_video(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("generate_video", {"prompt": prompt, **kwargs}))
                if kwargs.get("detach"):
                    return {"id": "vid_detached1", "status": "queued", "poll_url": "/v1/videos/generations/vid_detached1"}
                return {"model": "wan2.2-hq", "mode": "t2i->i2v", "files": [{"path": str(Path(td) / "v.mp4"), "bytes": 99}]}

            def list_videos(self) -> dict[str, Any]:
                recorded_calls.append(("list_videos", {}))
                return {"object": "list", "active_count": 1, "data": [{"id": "vid_live1", "status": "running"}]}

            def watch_video(self, job_id: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("watch_video", {"job_id": job_id, **kwargs}))
                return {"id": job_id, "model": "wan2.2-hq", "files": [{"path": str(Path(td) / "watched.mp4"), "bytes": 99}]}

            def cancel_video(self, job_id: str) -> dict[str, Any]:
                recorded_calls.append(("cancel_video", {"job_id": job_id}))
                return {"id": job_id, "status": "cancelling", "cancelled": True}

            def extend_video(self, prompts: list[str], **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("extend_video", {"prompts": prompts, **kwargs}))
                return {"model": "wan2.2-hq", "total_segments": len(prompts), "files": [{"path": str(Path(td) / "ext.mp4"), "bytes": 199}]}

            def list_voices(self) -> dict[str, Any]:
                recorded_calls.append(("list_voices", {}))
                return {"object": "list", "voices": [{"id": "Vivian"}], "voice_cloning": True, "voice_design": True}

            def text_to_speech(self, text: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("text_to_speech", {"text": text, **kwargs}))
                return {"path": str(Path(td) / "tts.mp3"), "bytes": 12, "format": "mp3", "model": kwargs.get("model") or "qwen3-tts"}

            def speech_to_text(self, audio_path: str, **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("speech_to_text", {"audio_path": audio_path, **kwargs}))
                return {"text": "hello", "language": "English"}

        init_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            client_factory=_FakeClient,
        )
        assert init_resp and init_resp["result"]["protocolVersion"] == "2025-03-26"
        assert init_resp["result"]["serverInfo"]["version"] == SERVER_VERSION
        assert dispatch_mcp_request({"jsonrpc": "2.0", "method": "notifications/initialized"}, client_factory=_FakeClient) is None

        list_resp = dispatch_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, client_factory=_FakeClient)
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        assert "comfy_status" in init_resp["result"]["instructions"]
        for tool in list_resp["result"]["tools"]:
            if tool["name"] not in {"comfy_status", "comfy_list_loras", "comfy_list_videos", "comfy_watch_video", "comfy_cancel_video"}:
                assert "comfy_status" in tool["description"]
        assert tool_names == [
            "comfy_status",
            "comfy_list_loras",
            "comfy_generate_image",
            "comfy_edit_image",
            "comfy_generate_video",
            "comfy_list_videos",
            "comfy_watch_video",
            "comfy_cancel_video",
            "comfy_extend_video",
            "comfy_run_workflow",
            "audio_list_voices",
            "audio_tts",
            "audio_stt",
        ]

        st_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "comfy_status", "arguments": {}}},
            client_factory=_FakeClient,
        )
        st_json = json.loads(st_resp["result"]["content"][0]["text"])
        assert st_json["models"] == ["qwen4", "chroma1-hd", "wan2.2-hq"]
        assert st_json["model_details"][0]["weights"]["ple_quantization"] == "Q8_0"
        assert "ignored_internal" not in st_json["model_details"][0]

        st_one = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {"name": "comfy_status", "arguments": {"model_id": "wan2.2-hq"}}},
            client_factory=_FakeClient,
        )
        assert json.loads(st_one["result"]["content"][0]["text"])["model"]["comfyui"]["assets_ready"] is True

        call_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "comfy_generate_image", "arguments": {"prompt": "a red panda", "width": 896, "height": 1152}},
            },
            client_factory=_FakeClient,
        )
        assert not call_resp["result"]["isError"]
        blocks = call_resp["result"]["content"]
        assert len(blocks) == 2 and blocks[0]["type"] == "text" and blocks[1]["type"] == "image"
        assert "b64_json" not in blocks[0]["text"]
        assert blocks[1]["data"] == tiny_png

        edit_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "comfy_edit_image",
                    "arguments": {"image_path": "a.png", "prompt": "refine lighting", "mask_channel": "red"},
                },
            },
            client_factory=_FakeClient,
        )
        assert not edit_resp["result"]["isError"]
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
                        "first_frame_model": "wai-illustrious",
                        "video_vae": "custom_vae.safetensors",
                    },
                },
            },
            client_factory=_FakeClient,
        )
        assert not vid_resp["result"]["isError"]
        assert recorded_calls[-1][1]["steps"] == 24
        assert recorded_calls[-1][1]["cfg"] == 4.0
        assert recorded_calls[-1][1]["first_frame_model"] == "wai-illustrious"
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
                        "first_frame_model": "chroma1-hd",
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
        assert recorded_calls[-1][1]["first_frame_model"] == "chroma1-hd"
        assert recorded_calls[-1][1]["width"] == 480 and recorded_calls[-1][1]["height"] == 832

        cancel_resp = dispatch_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "comfy_cancel_video", "arguments": {"job_id": "vid_abc123"}},
            },
            client_factory=_FakeClient,
        )
        assert not cancel_resp["result"]["isError"]
        assert recorded_calls[-1] == ("cancel_video", {"job_id": "vid_abc123"})

        jobs_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "comfy_list_videos", "arguments": {}}},
            client_factory=_FakeClient,
        )
        assert not jobs_resp["result"]["isError"] and json.loads(jobs_resp["result"]["content"][0]["text"])["active_count"] == 1

        watch_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "comfy_watch_video", "arguments": {"job_id": "vid_live1"}}},
            client_factory=_FakeClient,
        )
        assert not watch_resp["result"]["isError"] and recorded_calls[-1][0] == "watch_video"

        # Audio MCP tools dispatch checks
        voices_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "audio_list_voices", "arguments": {}}},
            client_factory=_FakeClient,
        )
        assert not voices_resp["result"]["isError"] and json.loads(voices_resp["result"]["content"][0]["text"])["voice_cloning"] is True
        tts_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "audio_tts", "arguments": {"text": "你好", "model": "qwen3-tts-clone", "reference_audio": "ref.wav", "reference_text": "参考"}}},
            client_factory=_FakeClient,
        )
        assert not tts_resp["result"]["isError"]
        assert recorded_calls[-1][1]["model"] == "qwen3-tts-clone" and recorded_calls[-1][1]["reference_audio"] == "ref.wav"
        stt_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "audio_stt", "arguments": {"audio_path": "sample.mp3", "language": "zh", "response_format": "verbose_json"}}},
            client_factory=_FakeClient,
        )
        assert not stt_resp["result"]["isError"]
        assert recorded_calls[-1][0] == "speech_to_text" and recorded_calls[-1][1]["audio_path"] == "sample.mp3"
        assert recorded_calls[-1][1]["language"] == "zh"

        # Real HTTP audio client contract test against a local stub server
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _THS

        seen_audio: dict[str, Any] = {}

        class _AudioStub(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/audio/voices":
                    assert self.headers.get("Authorization") == "Bearer k1"
                    payload = json.dumps({"object": "list", "voices": [{"id": "Vivian"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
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
                    payload = json.dumps({"text": "识别测试", "language": "Chinese"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

        stub_srv = _THS(("127.0.0.1", 0), _AudioStub)
        stub_port = stub_srv.server_address[1]
        stub_t = threading.Thread(target=stub_srv.serve_forever, daemon=True)
        stub_t.start()
        try:
            audio_client = ComfyMediaClient(f"http://127.0.0.1:{stub_port}", "k1")
            v_res = audio_client.list_voices()
            assert v_res["voices"][0]["id"] == "Vivian"
            ref_wav = Path(td) / "ref.wav"
            ref_wav.write_bytes(b"RIFFref")
            out_wav = Path(td) / "tts_out.wav"
            tts_out = audio_client.text_to_speech(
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
            stt_out = audio_client.speech_to_text(str(in_wav), language="zh", response_format="verbose_json")
            assert stt_out["text"] == "识别测试" and stt_out["language"] == "Chinese"
            assert seen_audio["transcribe_ct"].startswith("multipart/form-data; boundary=")
            assert b'name="model"' in seen_audio["transcribe_body"] and b"RIFFin" in seen_audio["transcribe_body"]
        finally:
            stub_srv.shutdown()
            stub_srv.server_close()


        # URL normalization behind reverse proxy / Cloudflare Tunnel
        assert _normalize_media_download_url("https://g4.example.com", "/view?filename=a.mp4") == "https://g4.example.com/view?filename=a.mp4"
        assert _normalize_media_download_url("https://g4.example.com", "http://127.0.0.1:18060/view?filename=a.mp4") == "https://g4.example.com/view?filename=a.mp4"

        # Ownership-aware signal cancellation + 409 duplicate auto-attach + crash-safe resume_dir
        test_client = ComfyMediaClient("https://g4.example.com", "k1")
        cancelled_ids: list[str] = []
        orig_http_json = globals()["_http_json"]
        orig_cancel = test_client.cancel_video
        try:
            test_client.cancel_video = lambda jid: (cancelled_ids.append(jid) or {"id": jid, "cancelled": True})  # type: ignore[method-assign]

            # 1) Owned blocking job cancels on _SignalInterrupted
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

            # 2) HTTP 409 duplicate auto-attaches as observer (does NOT cancel on interrupt!)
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

            # 3) Crash-safe extend_video --resume-dir skips completed segment 0 and re-attaches segment 1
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

            def _mock_watch(jid: str, *, output_path: Optional[str] = None, **_kw: Any) -> dict[str, Any]:
                watched_jids.append(jid)
                assert output_path is not None
                Path(output_path).write_bytes(b"FAKE_MP4_SEG1")
                return {"id": jid, "seed": 101, "duration_sec": 5.0, "files": [{"path": str(Path(output_path).resolve()), "bytes": 13}]}

            test_client.watch_video = _mock_watch  # type: ignore[method-assign]
            orig_sub_call = subprocess.check_call
            orig_sub_run = subprocess.run
            orig_which = shutil.which
            try:
                shutil.which = lambda name: "/usr/bin/fake_ffmpeg" if name in ("ffmpeg", "ffprobe") else None  # type: ignore[assignment]
                subprocess.run = lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="")  # type: ignore[assignment]
                def _fake_ffmpeg(cmd: list[str], *_a: Any, **_kw: Any) -> int:
                    Path(cmd[-1]).write_bytes(b"STITCHED_MP4")
                    return 0
                subprocess.check_call = _fake_ffmpeg  # type: ignore[assignment]
                ext_out = Path(td) / "final_resumed.mp4"
                ext_res = test_client.extend_video(["p0", "p1"], resume_dir=str(rdir), output_path=str(ext_out))
                assert watched_jids == ["vid_seg1_inflight"]
                assert ext_res["total_segments"] == 2 and ext_out.read_bytes() == b"STITCHED_MP4"
            finally:
                shutil.which = orig_which  # type: ignore[assignment]
                subprocess.run = orig_sub_run  # type: ignore[assignment]
                subprocess.check_call = orig_sub_call  # type: ignore[assignment]
                test_client.watch_video = orig_watch  # type: ignore[method-assign]
        finally:
            globals()["_http_json"] = orig_http_json
            test_client.cancel_video = orig_cancel  # type: ignore[method-assign]

        # 4) Security & MCP protocol self-tests
        try:
            _http_request("GET", "file:///etc/passwd")
            raise AssertionError("expected ValueError for file:// URL")
        except ValueError:
            pass

        # Redirect handler strips Authorization when crossing origins, keeps it same-origin
        h = _SafeRedirectHandler()
        req_same = urllib.request.Request("https://gw.example/a", headers={"Authorization": "Bearer secret"})
        nr_same = h.redirect_request(req_same, None, 302, "Found", {}, "https://gw.example/b")
        assert nr_same is not None and nr_same.headers.get("Authorization") == "Bearer secret"
        req_cross = urllib.request.Request("https://gw.example/a", headers={"Authorization": "Bearer secret", "X-Comfy-Key": "ck"})
        nr_cross = h.redirect_request(req_cross, None, 302, "Found", {}, "https://evil.example/b")
        assert nr_cross is not None
        assert nr_cross.headers.get("Authorization") is None and nr_cross.headers.get("X-Comfy-Key") is None

        # MCP notification without id must return None
        assert dispatch_mcp_request({"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {}}, client_factory=_FakeClient) is None
        # MCP generate_video defaults cancel_on_exit=False
        recorded_calls.clear()
        gv_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 91, "method": "tools/call", "params": {"name": "comfy_generate_video", "arguments": {"prompt": "test clip"}}},
            client_factory=_FakeClient,
        )
        assert gv_resp and not gv_resp["result"]["isError"], gv_resp
        gv_call = [c for c in recorded_calls if c[0] == "generate_video"][-1][1]
        assert gv_call.get("cancel_on_exit") is False, gv_call
        # MCP stdio handles Content-Type before Content-Length
        import io as _io
        framed_payload = json.dumps({"jsonrpc": "2.0", "id": 77, "method": "ping"}).encode("utf-8")
        wire = (
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(framed_payload)}\r\n\r\n".encode("ascii")
            + framed_payload
        )
        old_stdin, old_stdout = sys.stdin, sys.stdout
        try:
            sin = _io.BytesIO(wire)
            sout = _io.BytesIO()
            sin_buf = _io.BufferedReader(sin)
            class _W:
                buffer = sout
            sys.stdin = types.SimpleNamespace(buffer=sin_buf)
            sys.stdout = _W()
            ns = argparse.Namespace(base_url="https://demo.example.com", api_key="k", comfy_key="", env_file="")
            rc = run_mcp_stdio(ns)
            assert rc == 0
            out_bytes = sout.getvalue()
            assert b"Content-Length:" in out_bytes and b'"id": 77' in out_bytes, out_bytes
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
    p_st = sub.add_parser("status", help="Inspect server /health and enriched /v1/models (or single /v1/models/{id})")
    p_st.add_argument("--model", default=None, help="Optional model ID / alias to retrieve full metadata via /v1/models/{id}")
    sub.add_parser("loras", help="List available .safetensors LoRAs on ComfyUI server")

    p_t2i = sub.add_parser("t2i", help="Text-to-Image (auto / chroma1-hd / wai-illustrious / noobai-xl / anima-turbo / z-image / krea2-turbo)")
    p_t2i.add_argument("prompt")
    p_t2i.add_argument("-o", "--output", default=None)
    p_t2i.add_argument("--model", default="auto", help="auto | chroma1-hd | wai-illustrious | noobai-xl | anima-turbo | z-image | krea2-turbo")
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
    p_i2i.add_argument("--model", default="auto", help="auto | chroma1-hd | wai-illustrious | noobai-xl | anima-turbo | z-image | krea2-turbo")
    p_i2i.add_argument("--mask", default=None, help="Optional mask PNG path")
    p_i2i.add_argument("--mask-channel", default="", help="Optional mask channel: auto | alpha | red | grayscale")
    p_i2i.add_argument("--denoise", type=float, default=None)
    p_i2i.add_argument("--steps", type=int, default=None)
    p_i2i.add_argument("--cfg", type=float, default=None)
    p_i2i.add_argument("--seed", type=int, default=-1)
    p_i2i.add_argument("--negative", default="")
    p_i2i.add_argument("--lora", action="append", default=[], help="LoRA spec (repeatable)")
    p_i2i.add_argument("--free-vram", action="store_true")

    p_t2v = sub.add_parser("t2v", help="Text-to-Video (auto / wan2.2-hq / wan2.2-fp8 / ltx-2.5)")
    p_t2v.add_argument("prompt")
    p_t2v.add_argument("-o", "--output", default=None)
    p_t2v.add_argument("--model", default="auto", help="auto | wan2.2-hq | wan2.2-fp8 | ltx-2.5")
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
    p_t2v.add_argument("--first-frame-model", default="", help="Optional explicit Step-1 T2I model (chroma1-hd | wai-illustrious | noobai-xl | anima-turbo | z-image | krea2-turbo)")
    p_t2v.add_argument("--lora", action="append", default=[], help="LoRA spec e.g. motion.safetensors:0.8:both")
    p_t2v.add_argument("--seed", type=int, default=-1)
    p_t2v.add_argument("--negative", default="")
    p_t2v.add_argument("--video-vae", default="")
    p_t2v.add_argument("--timeout", type=float, default=None, help="Client poll timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)")
    p_t2v.add_argument("--detach", action="store_true", help="Submit async job and return job_id immediately (use `watch <job_id>` later)")
    p_t2v.add_argument("--force", action="store_true", help="Bypass duplicate-job protection and queue a new job anyway")
    p_t2v.add_argument("--no-attach-existing", action="store_true", help="Fail with HTTP 409 instead of attaching to an identical running job")
    p_t2v.add_argument("--no-cancel-on-exit", action="store_true", help="Leave remote job running if this CLI receives SIGTERM/SIGINT")

    p_i2v = sub.add_parser("i2v", help="Image-to-Video (auto / wan2.2-hq / wan2.2-fp8 / ltx-2.5)")
    p_i2v.add_argument("image", help="Local first-frame image path")
    p_i2v.add_argument("prompt")
    p_i2v.add_argument("-o", "--output", default=None)
    p_i2v.add_argument("--model", default="auto", help="auto | wan2.2-hq | wan2.2-fp8 | ltx-2.5")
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
    p_i2v.add_argument("--strength", type=float, default=0.7)
    p_i2v.add_argument("--seed", type=int, default=-1)
    p_i2v.add_argument("--negative", default="")
    p_i2v.add_argument("--video-vae", default="")
    p_i2v.add_argument("--timeout", type=float, default=None, help="Client poll timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)")
    p_i2v.add_argument("--detach", action="store_true", help="Submit async job and return job_id immediately (use `watch <job_id>` later)")
    p_i2v.add_argument("--force", action="store_true", help="Bypass duplicate-job protection and queue a new job anyway")
    p_i2v.add_argument("--no-attach-existing", action="store_true", help="Fail with HTTP 409 instead of attaching to an identical running job")
    p_i2v.add_argument("--no-cancel-on-exit", action="store_true", help="Leave remote job running if this CLI receives SIGTERM/SIGINT")

    sub.add_parser("jobs", help="List active & recent gateway async video jobs plus ComfyUI /queue status")

    p_watch = sub.add_parser("watch", help="Attach to an existing async video job and download MP4 on completion")
    p_watch.add_argument("job_id", help="Video job ID (vid_...)")
    p_watch.add_argument("-o", "--output", default=None)
    p_watch.add_argument("--timeout", type=float, default=None, help="Client poll timeout seconds (default COMFY_MEDIA_VIDEO_POLL_SEC or 3900)")
    p_watch.add_argument("--cancel-on-exit", action="store_true", help="Also cancel remote job if interrupted (default leaves it running)")

    p_cancel = sub.add_parser("cancel", help="Cancel a queued or running async video job (vid_... or ComfyUI prompt_id)")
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

    p_stt = sub.add_parser("stt", help="Transcribe or translate audio with Qwen3-ASR")
    p_stt.add_argument("audio", help="Input audio file path")
    p_stt.add_argument("-l", "--language", default="", help="Optional language hint (auto-detected if omitted)")
    p_stt.add_argument("--format", dest="response_format", default="verbose_json", choices=("verbose_json", "json", "text"))
    p_stt.add_argument("--translate", action="store_true", help="Translate speech to English (/v1/audio/translations)")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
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
        res = client.status(model_id=args.model)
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
                output_path=args.output,
                free_vram=args.free_vram,
            )
        )
    elif args.cmd == "i2i":
        res = _strip_b64_for_text(
            client.edit_image(
                args.image,
                args.prompt,
                model=args.model,
                mask_path=args.mask,
                mask_channel=args.mask_channel,
                denoise=args.denoise,
                steps=args.steps,
                cfg=args.cfg,
                seed=args.seed if args.seed >= 0 else None,
                negative_prompt=args.negative,
                loras=args.lora or None,
                output_path=args.output,
                free_vram=args.free_vram,
            )
        )
    elif args.cmd == "t2v":
        res = _strip_b64_for_text(
            client.generate_video(
                args.prompt,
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
                seed=args.seed if args.seed >= 0 else None,
                negative_prompt=args.negative,
                video_vae=args.video_vae,
                output_path=args.output,
                timeout_sec=args.timeout,
                detach=args.detach,
                force=args.force,
                attach_existing=not args.no_attach_existing,
                cancel_on_exit=not args.no_cancel_on_exit,
            )
        )
    elif args.cmd == "i2v":
        res = _strip_b64_for_text(
            client.generate_video(
                args.prompt,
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
                strength=args.strength,
                seed=args.seed if args.seed >= 0 else None,
                negative_prompt=args.negative,
                video_vae=args.video_vae,
                output_path=args.output,
                timeout_sec=args.timeout,
                detach=args.detach,
                force=args.force,
                attach_existing=not args.no_attach_existing,
                cancel_on_exit=not args.no_cancel_on_exit,
            )
        )
    elif args.cmd == "jobs":
        res = client.list_videos()
    elif args.cmd == "watch":
        res = _strip_b64_for_text(
            client.watch_video(
                args.job_id,
                output_path=args.output,
                timeout_sec=args.timeout,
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
