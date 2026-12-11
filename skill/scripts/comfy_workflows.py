#!/usr/bin/env python3
"""Pure-Python ComfyUI API workflow builders for Plan A models (Krea-2 Turbo BF16 & LTX-2.5 INT8).

Node class_types and input keys are verified directly against upstream ComfyUI core nodes and
Comfy-Org/workflow_templates (`image_krea2_turbo_t2i`, `video_ltx2_5_t2v`, `video_ltx2_5_i2v`).
Zero third-party dependencies so `--self-test` runs offline anywhere.
"""
from __future__ import annotations

import secrets
import struct
import zlib
from typing import Any, Optional

DEFAULT_KREA2_UNET = "krea2_turbo_bf16.safetensors"
DEFAULT_KREA2_CLIP = "qwen3vl_4b_bf16.safetensors"
DEFAULT_KREA2_VAE = "qwen_image_vae.safetensors"

DEFAULT_LTX25_UNET = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
DEFAULT_LTX25_CLIP = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
DEFAULT_LTX25_VIDEO_VAE = "ltx-2.5-video-vae-bf16.safetensors"
DEFAULT_LTX25_AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
DEFAULT_LTX25_UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
DEFAULT_LTX25_NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"

_SIZE_PRESETS: dict[str, tuple[int, int]] = {
    "auto": (1024, 1024),
    "square": (1024, 1024),
    "landscape": (1280, 768),
    "portrait": (768, 1280),
}


def align_multiple(value: int, step: int, *, minimum: int, maximum: int) -> int:
    """Clamp and snap an integer dimension down/nearest to a multiple of `step`."""
    clamped = max(minimum, min(maximum, int(value)))
    snapped = (clamped // step) * step
    return max(minimum, snapped)


def parse_size(
    size: Optional[str],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    default: tuple[int, int] = (1024, 1024),
    step: int = 16,
    minimum: int = 256,
    maximum: int = 2048,
) -> tuple[int, int]:
    """Parse OpenAI-style `WxH` size string or explicit width/height into aligned dimensions."""
    w, h = default
    if size:
        s = str(size).strip().lower()
        if s in _SIZE_PRESETS:
            w, h = _SIZE_PRESETS[s]
        elif "x" in s:
            parts = s.split("x", 1)
            try:
                w = int(parts[0].strip())
                h = int(parts[1].strip())
            except ValueError as exc:
                raise ValueError(f"invalid size {size!r}; expected WIDTHxHEIGHT (e.g. 1024x1024)") from exc
        else:
            raise ValueError(f"invalid size {size!r}; expected WIDTHxHEIGHT (e.g. 1024x1024)")
    if width is not None:
        w = int(width)
    if height is not None:
        h = int(height)
    return (
        align_multiple(w, step, minimum=minimum, maximum=maximum),
        align_multiple(h, step, minimum=minimum, maximum=maximum),
    )


def resolve_seed(seed: Optional[int]) -> int:
    """Normalize caller seed or generate a fresh positive 48-bit seed."""
    if seed is None or int(seed) < 0:
        return secrets.randbelow((1 << 48) - 1) + 1
    return int(seed) & ((1 << 53) - 1)


def align_ltx_frames(frames: Optional[int], duration_sec: float, fps: int) -> int:
    """Align LTX-2.5 frame count to 8*k + 1 within safe single-GPU bounds [25, 241]."""
    raw = int(frames) if frames is not None and int(frames) > 0 else int(round(duration_sec * fps)) + 1
    raw = max(25, min(241, raw))
    k = max(3, round((raw - 1) / 8))
    return min(241, k * 8 + 1)


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _png_alpha_has_transparency(
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
    idat_bytes: bytes,
) -> Optional[bool]:
    """Decompress 8-bit GrayAlpha (4) or RGBA (6) PNG scanlines and check if any pixel has alpha < 255."""
    if bit_depth != 8 or color_type not in (4, 6) or width <= 0 or height <= 0:
        return None
    # Guard memory for huge malformed headers; fall back to header heuristic above 64 MP.
    if width * height > 64_000_000:
        return None
    bpp = 2 if color_type == 4 else 4
    stride = width * bpp
    expected_len = height * (1 + stride)
    try:
        raw = zlib.decompress(idat_bytes)
    except zlib.error:
        return None
    if len(raw) < expected_len:
        return None

    prev = bytearray(stride)
    pos = 0
    for _row in range(height):
        ftype = raw[pos]
        pos += 1
        cur = bytearray(raw[pos : pos + stride])
        pos += stride
        if ftype == 0:
            pass
        elif ftype == 1:  # Sub
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            return None

        # Check alpha channel bytes (last byte of every pixel).
        for idx in range(bpp - 1, stride, bpp):
            if cur[idx] < 255:
                return True
        prev = cur
    return False


def png_has_alpha(data: bytes) -> bool:
    """Return True iff PNG carries actual transparent pixels (alpha < 255 or non-opaque tRNS).

    Opaque 32-bit RGBA PNGs (alpha == 255 everywhere, common from PIL/Canvas grayscale mask exports)
    return False so mask routing falls back to ImageToMask(channel="red") instead of an all-zero mask.
    """
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    if data[12:16] != b"IHDR":
        return False
    width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", data[16:29])

    idat_chunks: list[bytes] = []
    has_trns_transparent = False
    pos = 8
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        if ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"tRNS":
            if color_type == 3:
                has_trns_transparent = any(b < 255 for b in cdata)
            else:
                has_trns_transparent = len(cdata) > 0
        elif ctype == b"IEND":
            break
        pos += 12 + length

    if color_type in (4, 6):
        if interlace == 0 and idat_chunks:
            checked = _png_alpha_has_transparency(width, height, bit_depth, color_type, b"".join(idat_chunks))
            if checked is not None:
                return checked
        return True
    return has_trns_transparent


def build_krea2_t2i_workflow(
    prompt: str,
    *,
    width: int = 1024,
    height: int = 1024,
    batch_size: int = 1,
    steps: int = 8,
    cfg: float = 1.0,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    unet_name: str = DEFAULT_KREA2_UNET,
    clip_name: str = DEFAULT_KREA2_CLIP,
    vae_name: str = DEFAULT_KREA2_VAE,
    filename_prefix: str = "api_krea2_t2i",
) -> tuple[dict[str, Any], int]:
    """Build ComfyUI API prompt graph for Krea-2 Turbo BF16 Text-to-Image."""
    used_seed = resolve_seed(seed)
    w = align_multiple(width, 16, minimum=256, maximum=2048)
    h = align_multiple(height, 16, minimum=256, maximum=2048)
    n = max(1, min(4, int(batch_size)))
    st = max(1, min(60, int(steps)))
    cfg_val = max(0.5, min(15.0, float(cfg)))

    wf: dict[str, Any] = {
        "10": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "11": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "krea2", "device": "default"},
        },
        "12": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["11", 0]},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": n},
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": used_seed,
                "steps": st,
                "cfg": cfg_val,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["10", 0],
                "positive": ["6", 0],
                "negative": ["13", 0],
                "latent_image": ["5", 0],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["12", 0]},
        },
        "29": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]},
        },
    }
    if negative_prompt.strip() and cfg_val > 1.0:
        wf["13"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt.strip(), "clip": ["11", 0]},
        }
    else:
        wf["13"] = {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["6", 0]},
        }
    return wf, used_seed


def build_krea2_edit_workflow(
    prompt: str,
    image_filename: str,
    *,
    mask_filename: Optional[str] = None,
    mask_from_alpha: bool = True,
    denoise: float = 0.65,
    steps: int = 8,
    cfg: float = 1.0,
    seed: Optional[int] = None,
    negative_prompt: str = "",
    unet_name: str = DEFAULT_KREA2_UNET,
    clip_name: str = DEFAULT_KREA2_CLIP,
    vae_name: str = DEFAULT_KREA2_VAE,
    filename_prefix: str = "api_krea2_edit",
) -> tuple[dict[str, Any], int]:
    """Build ComfyUI API prompt graph for Krea-2 Img2Img / Masked Inpainting edit."""
    used_seed = resolve_seed(seed)
    dn = max(0.05, min(1.0, float(denoise)))
    st = max(1, min(60, int(steps)))
    cfg_val = max(0.5, min(15.0, float(cfg)))

    wf: dict[str, Any] = {
        "10": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "11": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "krea2", "device": "default"},
        },
        "12": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["11", 0]},
        },
        "20": {
            "class_type": "LoadImage",
            "inputs": {"image": image_filename},
        },
        "21": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["20", 0], "vae": ["12", 0]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["12", 0]},
        },
        "29": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]},
        },
    }
    if negative_prompt.strip() and cfg_val > 1.0:
        wf["13"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt.strip(), "clip": ["11", 0]},
        }
    else:
        wf["13"] = {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["6", 0]},
        }

    latent_ref: list[Any] = ["21", 0]
    if mask_filename:
        wf["22"] = {
            "class_type": "LoadImage",
            "inputs": {"image": mask_filename},
        }
        if mask_from_alpha:
            # OpenAI edit convention: transparent pixels (alpha=0) are edited, matching LoadImage slot 1 MASK.
            mask_ref: list[Any] = ["22", 1]
        else:
            # Grayscale/RGB mask: bright pixels (red channel) mark edited region.
            wf["23"] = {
                "class_type": "ImageToMask",
                "inputs": {"image": ["22", 0], "channel": "red"},
            }
            mask_ref = ["23", 0]
        wf["24"] = {
            "class_type": "SetLatentNoiseMask",
            "inputs": {"samples": ["21", 0], "mask": mask_ref},
        }
        latent_ref = ["24", 0]

    wf["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": used_seed,
            "steps": st,
            "cfg": cfg_val,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": dn,
            "model": ["10", 0],
            "positive": ["6", 0],
            "negative": ["13", 0],
            "latent_image": latent_ref,
        },
    }
    return wf, used_seed


def build_ltx25_video_workflow(
    prompt: str,
    *,
    image_filename: Optional[str] = None,
    width: int = 1280,
    height: int = 720,
    duration_sec: float = 5.0,
    frames: Optional[int] = None,
    fps: int = 24,
    seed: Optional[int] = None,
    strength: float = 0.7,
    video_cfg: float = 1.0,
    audio_cfg: float = 1.0,
    negative_prompt: str = DEFAULT_LTX25_NEGATIVE,
    unet_name: str = DEFAULT_LTX25_UNET,
    clip_name: str = DEFAULT_LTX25_CLIP,
    video_vae_name: str = DEFAULT_LTX25_VIDEO_VAE,
    audio_vae_name: str = DEFAULT_LTX25_AUDIO_VAE,
    upscaler_name: str = DEFAULT_LTX25_UPSCALER,
    filename_prefix: str = "video/api_ltx25",
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """Build two-stage LTX-2.5 INT8 distilled T2V/I2V workflow with synced audio & Tiled VAE Decode."""
    used_seed = resolve_seed(seed)
    # Output width/height must be divisible by 64 so Stage-1 half-res is divisible by 32.
    out_w = align_multiple(width, 64, minimum=512, maximum=1920)
    out_h = align_multiple(height, 64, minimum=384, maximum=1280)
    s1_w = out_w // 2
    s1_h = out_h // 2
    fps_val = max(12, min(50, int(fps)))
    length = align_ltx_frames(frames, float(duration_sec), fps_val)
    i2v_strength = max(0.0, min(1.0, float(strength)))
    v_cfg = max(0.5, min(10.0, float(video_cfg)))
    a_cfg = max(0.5, min(10.0, float(audio_cfg)))

    wf: dict[str, Any] = {
        "384": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "387": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "ltxv", "device": "default"},
        },
        "385": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": video_vae_name},
        },
        "386": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": audio_vae_name},
        },
        "371": {
            "class_type": "LatentUpscaleModelLoader",
            "inputs": {"model_name": upscaler_name},
        },
        "364": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["387", 0]},
        },
        "373": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt or DEFAULT_LTX25_NEGATIVE, "clip": ["387", 0]},
        },
        "365": {
            "class_type": "LTXVConditioning",
            "inputs": {
                "positive": ["364", 0],
                "negative": ["373", 0],
                "frame_rate": float(fps_val),
            },
        },
        "356": {
            "class_type": "EmptyLTXVLatentVideo",
            "inputs": {"width": s1_w, "height": s1_h, "length": length, "batch_size": 1},
        },
        "366": {
            "class_type": "LTXVEmptyLatentAudio",
            "inputs": {
                "audio_vae": ["386", 0],
                "frames_number": length,
                "frame_rate": fps_val,
                "batch_size": 1,
            },
        },
        "339": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": used_seed},
        },
        "352": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler_ancestral"},
        },
        "404": {
            "class_type": "ManualSigmas",
            "inputs": {
                "sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
            },
        },
        "388": {
            "class_type": "LTXVDualCFGGuider",
            "inputs": {
                "model": ["384", 0],
                "positive": ["365", 0],
                "negative": ["365", 1],
                "video_cfg": v_cfg,
                "audio_cfg": a_cfg,
            },
        },
        "344": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["339", 0],
                "guider": ["388", 0],
                "sampler": ["352", 0],
                "sigmas": ["404", 0],
                "latent_image": ["377", 0],
            },
        },
        "367": {
            "class_type": "LTXVSeparateAVLatent",
            "inputs": {"av_latent": ["344", 0]},
        },
        "348": {
            "class_type": "LTXVLatentUpsampler",
            "inputs": {
                "samples": ["367", 0],
                "upscale_model": ["371", 0],
                "vae": ["385", 0],
            },
        },
        "338": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": (used_seed + 42) & ((1 << 53) - 1)},
        },
        "341": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler_ancestral"},
        },
        "395": {
            "class_type": "ManualSigmas",
            "inputs": {"sigmas": "0.85, 0.7250, 0.4219, 0.0"},
        },
        "391": {
            "class_type": "LTXVDualCFGGuider",
            "inputs": {
                "model": ["384", 0],
                "positive": ["365", 0],
                "negative": ["365", 1],
                "video_cfg": v_cfg,
                "audio_cfg": a_cfg,
            },
        },
        "368": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["338", 0],
                "guider": ["391", 0],
                "sampler": ["341", 0],
                "sigmas": ["395", 0],
                "latent_image": ["340", 0],
            },
        },
        "369": {
            "class_type": "LTXVSeparateAVLatent",
            "inputs": {"av_latent": ["368", 0]},
        },
        "374": {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["369", 0],
                "vae": ["385", 0],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 16,
            },
        },
        "358": {
            "class_type": "LTXVAudioVAEDecode",
            "inputs": {"samples": ["369", 1], "audio_vae": ["386", 0]},
        },
        "370": {
            "class_type": "CreateVideo",
            "inputs": {
                "images": ["374", 0],
                "audio": ["358", 0],
                "fps": float(fps_val),
            },
        },
        "75": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["370", 0],
                "filename_prefix": filename_prefix,
                "format": "auto",
                "codec": "auto",
            },
        },
    }

    if image_filename:
        wf["395_img"] = {
            "class_type": "LoadImage",
            "inputs": {"image": image_filename},
        }
        wf["350"] = {
            "class_type": "LTXVPreprocess",
            "inputs": {"image": ["395_img", 0], "img_compression": 18},
        }
        wf["357"] = {
            "class_type": "LTXVImgToVideoInplace",
            "inputs": {
                "vae": ["385", 0],
                "image": ["350", 0],
                "latent": ["356", 0],
                "strength": i2v_strength,
                "bypass": False,
            },
        }
        wf["349"] = {
            "class_type": "LTXVImgToVideoInplace",
            "inputs": {
                "vae": ["385", 0],
                "image": ["350", 0],
                "latent": ["348", 0],
                "strength": 1.0,
                "bypass": False,
            },
        }
        s1_video_ref: list[Any] = ["357", 0]
        s2_video_ref: list[Any] = ["349", 0]
    else:
        s1_video_ref = ["356", 0]
        s2_video_ref = ["348", 0]

    wf["377"] = {
        "class_type": "LTXVConcatAVLatent",
        "inputs": {"video_latent": s1_video_ref, "audio_latent": ["366", 0]},
    }
    wf["340"] = {
        "class_type": "LTXVConcatAVLatent",
        "inputs": {"video_latent": s2_video_ref, "audio_latent": ["367", 1]},
    }

    meta = {
        "mode": "i2v" if image_filename else "t2v",
        "width": out_w,
        "height": out_h,
        "frames": length,
        "fps": fps_val,
        "duration_sec": round((length - 1) / fps_val, 2),
    }
    return wf, used_seed, meta


def extract_history_outputs(history_entry: dict[str, Any]) -> list[dict[str, str]]:
    """Extract ordered generated media descriptors from a ComfyUI /history/{prompt_id} entry."""
    outputs = history_entry.get("outputs")
    if not isinstance(outputs, dict):
        return []
    found: list[dict[str, str]] = []
    for node_id in sorted(outputs.keys()):
        node_out = outputs[node_id]
        if not isinstance(node_out, dict):
            continue
        for kind in ("videos", "gifs", "images", "audio"):
            entries = node_out.get(kind)
            if not isinstance(entries, list):
                continue
            for item in entries:
                if not isinstance(item, dict):
                    continue
                fname = str(item.get("filename") or "").strip()
                if not fname:
                    continue
                found.append(
                    {
                        "node_id": str(node_id),
                        "kind": kind,
                        "filename": fname,
                        "subfolder": str(item.get("subfolder") or ""),
                        "type": str(item.get("type") or "output"),
                    }
                )
    return found


def run_self_test() -> int:
    assert parse_size("1024x1024") == (1024, 1024)
    assert parse_size("1280x720", step=64) == (1280, 704)
    assert parse_size("landscape") == (1280, 768)
    assert parse_size(None, width=805, height=605) == (800, 592)
    assert align_ltx_frames(None, 5.0, 24) == 121
    assert align_ltx_frames(97, 5.0, 24) == 97
    assert align_ltx_frames(100, 5.0, 24) == 97

    # Real 1x1 PNG alpha transparency verification (transparent RGBA vs opaque RGBA vs RGB)
    def _make_png(w: int, h: int, color_type: int, pixel_bytes: bytes) -> bytes:
        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
        idat = zlib.compress(b"\x00" + pixel_bytes)
        return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")

    rgba_transparent = _make_png(1, 1, 6, bytes([255, 255, 255, 0]))
    rgba_opaque = _make_png(1, 1, 6, bytes([255, 255, 255, 255]))
    rgb_opaque = _make_png(1, 1, 2, bytes([255, 255, 255]))
    assert png_has_alpha(rgba_transparent), "expected transparent RGBA PNG -> True"
    assert not png_has_alpha(rgba_opaque), "expected fully opaque RGBA PNG (alpha=255) -> False"
    assert not png_has_alpha(rgb_opaque), "expected RGB PNG -> False"

    wf_t2i, s1 = build_krea2_t2i_workflow("cyberpunk ramen shop", seed=42)
    assert s1 == 42
    assert wf_t2i["11"]["inputs"]["type"] == "krea2"
    assert wf_t2i["3"]["inputs"]["steps"] == 8
    assert wf_t2i["13"]["class_type"] == "ConditioningZeroOut"

    wf_edit_alpha, _ = build_krea2_edit_workflow(
        "replace cup with red mug", "in.png", mask_filename="mask.png", mask_from_alpha=True, seed=7
    )
    assert wf_edit_alpha["24"]["class_type"] == "SetLatentNoiseMask"
    assert wf_edit_alpha["24"]["inputs"]["mask"] == ["22", 1]

    wf_edit_gray, _ = build_krea2_edit_workflow(
        "replace cup with red mug", "in.png", mask_filename="mask.png", mask_from_alpha=False, seed=7
    )
    assert wf_edit_gray["23"]["class_type"] == "ImageToMask"
    assert wf_edit_gray["24"]["inputs"]["mask"] == ["23", 0]

    wf_t2v, s2, meta_t2v = build_ltx25_video_workflow("ocean waves at sunset", duration_sec=4, fps=24, seed=99)
    assert s2 == 99 and meta_t2v["mode"] == "t2v" and meta_t2v["frames"] == 97
    assert wf_t2v["387"]["inputs"]["type"] == "ltxv"
    assert wf_t2v["374"]["class_type"] == "VAEDecodeTiled"
    assert wf_t2v["377"]["inputs"]["video_latent"] == ["356", 0]

    wf_i2v, _, meta_i2v = build_ltx25_video_workflow(
        "camera slowly zooms in", image_filename="start.png", width=1280, height=720, seed=100
    )
    assert meta_i2v["mode"] == "i2v"
    assert wf_i2v["357"]["class_type"] == "LTXVImgToVideoInplace"
    assert wf_i2v["377"]["inputs"]["video_latent"] == ["357", 0]
    assert wf_i2v["340"]["inputs"]["video_latent"] == ["349", 0]

    outs = extract_history_outputs(
        {
            "outputs": {
                "29": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]},
                "75": {"videos": [{"filename": "b.mp4", "subfolder": "video", "type": "output"}]},
            }
        }
    )
    assert [o["filename"] for o in outs] == ["a.png", "b.mp4"]
    print("COMFY_WORKFLOWS_SELF_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())
