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
import io
import json
import mimetypes
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

SERVER_NAME = "comfy-media"
SERVER_VERSION = "2.1.0"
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


def _http_request(
    method: str,
    url: str,
    *,
    headers: Optional[dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: float = 300.0,
) -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, data=body, method=method.upper())
    req.add_header("User-Agent", f"{SERVER_NAME}/{SERVER_VERSION}")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, resp.read(), ctype
    except urllib.error.HTTPError as exc:
        err_body = exc.read()
        msg = err_body.decode("utf-8", "replace")[:600]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {msg}") from exc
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
        return {
            "base_url": self.base_url,
            "health": health or {"note": "health endpoint not proxied on this host; /v1/models reachable"},
            "models": [m.get("id") for m in raw_items if m.get("id")],
            "model_details": [_summarize_model_entry(m) for m in raw_items],
        }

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
        timeout_sec: float = 1800.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "auto",
            "prompt": prompt,
            "duration": duration_sec,
            "strength": strength,
            "fast": bool(fast),
            "response_format": "b64_json",
            "free_vram": free_vram,
            "async": True,
        }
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

        # Use async submit + short polling so long Wan 2.2 / LTX-2.5 renders never hit Cloudflare's ~100s HTTP 524 limit.
        res = _http_json(
            "POST",
            f"{self.base_url}/v1/videos/generations",
            api_key=self.api_key,
            payload=payload,
            timeout=60.0,
        )
        if res.get("status") in ("queued", "running") and res.get("id"):
            job_id = str(res["id"])
            poll_path = str(res.get("poll_url") or f"/v1/videos/generations/{job_id}")
            deadline = time.monotonic() + float(timeout_sec)
            while time.monotonic() < deadline:
                time.sleep(2.0)
                polled = _http_json(
                    "GET",
                    f"{self.base_url}{poll_path}?response_format=b64_json",
                    api_key=self.api_key,
                    timeout=90.0,
                )
                st = str(polled.get("status") or "").lower()
                if st == "failed":
                    err_msg = (polled.get("error") or {}).get("message") if isinstance(polled.get("error"), dict) else str(polled)
                    raise RuntimeError(f"Video generation failed: {err_msg}")
                if st == "completed" or polled.get("data"):
                    res = polled
                    break
            else:
                raise TimeoutError(f"Video job {job_id} timed out after {int(timeout_sec)}s")
        items = res.get("data") or []
        used_model = str(res.get("model") or model or "video")
        prefix = used_model.replace(".", "_").replace("-", "_")
        saved: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            b64 = str(item.get("b64_json") or "")
            if not b64:
                continue
            raw = base64.b64decode(b64)
            ext = Path(str(item.get("filename") or "out.mp4")).suffix.lstrip(".") or "mp4"
            dst = _resolve_output_path(output_path, prefix=prefix, ext=ext, index=idx, total=len(items))
            dst.write_bytes(raw)
            saved.append(
                {
                    "path": str(dst.resolve()),
                    "bytes": len(raw),
                    "url": item.get("url", ""),
                    "seed": item.get("seed", res.get("seed")),
                    "mime_type": item.get("mime_type", "video/mp4"),
                }
            )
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
    ) -> dict[str, Any]:
        """Generate a multi-segment long video via lossless last-frame chaining (dropping frame 0 of segments 2..N)."""
        clean_prompts = [p.strip() for p in prompts if str(p).strip()]
        if not clean_prompts:
            raise ValueError("at least one segment prompt is required")
        ffmpeg_bin = shutil.which("ffmpeg")
        if len(clean_prompts) > 1 and not ffmpeg_bin:
            raise RuntimeError("ffmpeg is required locally to chain and stitch multi-segment videos")

        seg_files: list[Path] = []
        seg_meta: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="comfy_extend_") as td:
            td_path = Path(td)
            cur_img = image_path
            for idx, seg_prompt in enumerate(clean_prompts):
                seg_out = td_path / f"seg_{idx:02d}.mp4"
                seg_seed = (seed + idx) if (seed is not None and seed >= 0) else None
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
                )
                if not res.get("files"):
                    raise RuntimeError(f"segment {idx + 1} returned no video file")
                seg_path = Path(res["files"][0]["path"])
                seg_files.append(seg_path)
                seg_meta.append({"segment": idx + 1, "prompt": seg_prompt, "seed": res.get("seed"), "duration_sec": res.get("duration_sec")})
                if idx < len(clean_prompts) - 1:
                    last_frame = td_path / f"last_{idx:02d}.png"
                    assert ffmpeg_bin
                    subprocess.check_call(
                        [ffmpeg_bin, "-y", "-v", "error", "-sseof", "-0.1", "-i", str(seg_path), "-update", "1", "-frames:v", "1", str(last_frame)]
                    )
                    cur_img = str(last_frame)

            dst = _resolve_output_path(output_path, prefix="extended", ext="mp4")
            if len(seg_files) == 1:
                shutil.copy2(seg_files[0], dst)
            else:
                assert ffmpeg_bin
                # Drop frame 0 of segments 2..N to prevent a 1-frame freeze at every boundary seam.
                ffprobe_bin = shutil.which("ffprobe")
                has_audio = False
                if ffprobe_bin:
                    probe = subprocess.run(
                        [ffprobe_bin, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(seg_files[0])],
                        capture_output=True, text=True,
                    )
                    has_audio = bool(probe.stdout.strip())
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
                        filters.append(f"[{idx}:a]asetpts=PTS-STARTPTS[a{idx}]")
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
                subprocess.check_call(
                    [
                        ffmpeg_bin, "-y", "-v", "error",
                        *inputs,
                        "-filter_complex", ";".join(filters),
                        *map_args,
                        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(dst),
                    ]
                )

        return {
            "model": model,
            "segments": seg_meta,
            "total_segments": len(seg_meta),
            "files": [{"path": str(dst.resolve()), "bytes": dst.stat().st_size, "mime_type": "video/mp4"}],
        }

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


# ----------------------------- MCP stdio Server -----------------------------

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "comfy_status",
        "description": (
            "Check G4 server health (Basalt LLM, RAG, ComfyUI) and live enriched /v1/models metadata "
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
            "Generate an image on ComfyUI (auto-selects installed flagship: chroma1-hd BF16 for uncensored photorealistic, "
            "wai-illustrious FP16 for anime/illustration, or krea2-turbo BF16). Saves PNG locally and returns inline image preview."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Detailed English image generation prompt (or booru tags for wai-illustrious)."},
                "model": {"type": "string", "description": "Target model: 'auto' (default), 'chroma1-hd' (realistic), 'wai-illustrious' (anime SDXL), 'noobai-xl' (Plan C anime), 'anima-turbo' (optional anime), 'z-image' (optional photoreal), or 'krea2-turbo'."},
                "size": {"type": "string", "description": "WIDTHxHEIGHT or preset ('1024x1024', '3:4', '9:16', '16:9', 'portrait', 'landscape')."},
                "width": {"type": "integer", "description": "Optional explicit output width (overrides size width)."},
                "height": {"type": "integer", "description": "Optional explicit output height (overrides size height)."},
                "steps": {"type": "integer", "description": "Optional sampling steps (omitted uses model optimum: Chroma 26, Illustrious 28, Krea-2 8)."},
                "cfg": {"type": "number", "description": "Optional guidance scale (omitted uses model optimum: Chroma 3.5, Illustrious 5.5, Krea-2 1.0)."},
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
            "Edit or refine an existing local image (img2img or masked inpainting) using chroma1-hd, wai-illustrious, or krea2-turbo. "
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
            "Generate an MP4 video clip using Wan 2.2 14B FP16/FP8 (Plan B uncensored max-quality; auto T2I->I2V when image_path omitted on wan2.2-hq) "
            "or LTX-2.5 INT8 (Plan A with synced audio up to 20s). Uses async polling (immune to Cloudflare 524)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Cinematic English description of subject, motion, camera, and lighting."},
                "model": {"type": "string", "description": "Target video model: 'auto' (default), 'wan2.2-hq', 'wan2.2-fp8', or 'ltx-2.5'."},
                "image_path": {"type": "string", "description": "Optional local first-frame image path for Image-to-Video (I2V)."},
                "size": {"type": "string", "description": "Optional WIDTHxHEIGHT or preset ('832x480', '480x832', '768x512', '3:4', '9:16', '16:9')."},
                "width": {"type": "integer", "description": "Optional output width."},
                "height": {"type": "integer", "description": "Optional output height."},
                "duration_sec": {"type": "number", "description": "Target clip duration in seconds (default 5.0; up to 10s Wan 2.2 / 20s LTX-2.5)."},
                "frames": {"type": "integer", "description": "Optional explicit frame count (4k+1 for Wan 2.2; 8k+1 for LTX-2.5)."},
                "fps": {"type": "integer", "description": "Optional FPS (omitted uses model native: 16 for Wan 2.2, 24 for LTX-2.5)."},
                "steps": {"type": "integer", "description": "Optional sampling steps (omitted uses model optimum: Wan 2.2 20 full / 4 fast)."},
                "cfg": {"type": "number", "description": "Optional guidance scale (omitted uses model optimum: Wan 2.2 3.5 full / 1.0 fast)."},
                "fast": {"type": "boolean", "description": "Wan 2.2 fast 4-step LightX2V LoRA mode (default false = 20-step full quality)."},
                "style": {"type": "string", "description": "For wan2.2-hq auto T2I->I2V: 'realistic' (Chroma1-HD) or 'anime' (WAI-Illustrious)."},
                "first_frame_prompt": {"type": "string", "description": "Optional dedicated prompt for Step-1 keyframe generation."},
                "first_frame_model": {"type": "string", "description": "Optional explicit Step-1 T2I model ('chroma1-hd', 'wai-illustrious', 'anima-turbo', 'z-image', or 'krea2-turbo')."},
                "loras": {"type": "array", "description": "Optional LoRA specs (e.g. ['motion.safetensors:0.8:both']).", "items": {"type": "string"}},
                "strength": {"type": "number", "description": "LTX-2.5 I2V conditioning strength 0..1 (default 0.7)."},
                "seed": {"type": "integer", "description": "Optional deterministic seed."},
                "negative_prompt": {"type": "string", "description": "Optional negative prompt."},
                "video_vae": {"type": "string", "description": "Optional LTX-2.5 video VAE override filename."},
                "output_path": {"type": "string", "description": "Optional local path to save the MP4."},
                "free_vram": {"type": "boolean", "description": "Unload video weights after render (default true)."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "comfy_extend_video",
        "description": (
            "Generate a long seamless multi-segment video (e.g. 15s, 20s, 30s+) by chaining each segment's last frame "
            "into the next I2V segment and stitching cleanly with ffmpeg (dropping duplicate boundary frames)."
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
                "size": {"type": "string", "description": "Optional WIDTHxHEIGHT or aspect preset."},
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
            },
            "required": ["prompts"],
        },
    },
    {
        "name": "comfy_run_workflow",
        "description": (
            "Execute an arbitrary ComfyUI API-format workflow JSON on the remote server. "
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

    if method.startswith("notifications/"):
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
                )
                content.append({"type": "text", "text": json.dumps(_strip_b64_for_text(res), indent=2, ensure_ascii=False)})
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
                    for f in res.get("files") or []:
                        if f.get("b64_json") and str(f.get("mime_type", "")).startswith("image/"):
                            content.append(
                                {"type": "image", "data": f["b64_json"], "mimeType": f["mime_type"]}
                            )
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
        if stripped.lower().startswith(b"content-length:"):
            framed = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin_buf.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin_buf.read(length)
            if not body:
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
    return 0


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
                return {"model": "wan2.2-hq", "mode": "t2i->i2v", "files": [{"path": str(Path(td) / "v.mp4"), "bytes": 99}]}

            def extend_video(self, prompts: list[str], **kwargs: Any) -> dict[str, Any]:
                recorded_calls.append(("extend_video", {"prompts": prompts, **kwargs}))
                return {"model": "wan2.2-hq", "total_segments": len(prompts), "files": [{"path": str(Path(td) / "ext.mp4"), "bytes": 199}]}

        init_resp = dispatch_mcp_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            client_factory=_FakeClient,
        )
        assert init_resp and init_resp["result"]["protocolVersion"] == "2025-03-26"
        assert init_resp["result"]["serverInfo"]["version"] == SERVER_VERSION
        assert dispatch_mcp_request({"jsonrpc": "2.0", "method": "notifications/initialized"}, client_factory=_FakeClient) is None

        list_resp = dispatch_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, client_factory=_FakeClient)
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        assert tool_names == [
            "comfy_status",
            "comfy_list_loras",
            "comfy_generate_image",
            "comfy_edit_image",
            "comfy_generate_video",
            "comfy_extend_video",
            "comfy_run_workflow",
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

    p_i2v = sub.add_parser("i2v", help="Image-to-Video (auto / wan2.2-hq / wan2.2-fp8 / ltx-2.5)")
    p_i2v.add_argument("image", help="Local first-frame image path")
    p_i2v.add_argument("prompt")
    p_i2v.add_argument("-o", "--output", default=None)
    p_i2v.add_argument("--model", default="auto", help="auto | wan2.2-hq | wan2.2-fp8 | ltx-2.5")
    p_i2v.add_argument("--size", default=None, help="WIDTHxHEIGHT or preset")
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

    p_wf = sub.add_parser("workflow", help="Run a custom ComfyUI API workflow JSON file")
    p_wf.add_argument("workflow_json")
    p_wf.add_argument("-o", "--output-dir", default=None)
    p_wf.add_argument("--upload", action="append", default=[], help="PLACEHOLDER=/path/to/img.png (repeatable)")
    p_wf.add_argument("--timeout", type=float, default=600.0)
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
            )
        )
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
